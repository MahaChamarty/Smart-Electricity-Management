"""Facility Manager Dashboard (Streamlit + Plotly) — M6."""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
for p in (str(ROOT_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from emgmt.config import load_app_config  # noqa: E402
from emgmt.dashboard.data_provider import (  # noqa: E402
    DummyScenarioSession,
    apply_live_alert_action,
    apply_live_setting_update,
    build_dummy_snapshot,
    load_live_snapshot,
    load_static_reference_tables,
)
from emgmt.savings.report import (  # noqa: E402
    export_weekly_report_pdf,
    render_weekly_report_html,
)
from emgmt.stream.storage import EventStore  # noqa: E402
from emgmt.units import w_to_kw  # noqa: E402

st.set_page_config(
    page_title="Smart Electricity Management — Facility Console",
    page_icon="⚡",
    layout="wide",
)


@st.cache_data(show_spinner="Loading training baseline & test reference tables...")
def _cached_reference_tables(root_str: str) -> dict[str, Any]:
    cfg = load_app_config(Path(root_str) / "config")
    return load_static_reference_tables(Path(root_str), cfg)


def _init_session_state(default_day: str, default_mode: str) -> None:
    if "data_mode" not in st.session_state:
        has_real = (ROOT_DIR / "data" / "processed" / "cubems_test_eval_cache.parquet").exists()
        st.session_state["data_mode"] = (
            "Live / Recorded Data" if has_real else "Dummy Data Prototype"
        )
    if "live_day" not in st.session_state:
        st.session_state["live_day"] = default_day
    if "dummy_session" not in st.session_state:
        st.session_state["dummy_session"] = DummyScenarioSession(
            day_str=default_day, approval_mode=default_mode
        )
    if "live_play_running" not in st.session_state:
        st.session_state["live_play_running"] = False
    if "live_cursor_bin" not in st.session_state:
        st.session_state["live_cursor_bin"] = 96
    if "live_speed" not in st.session_state:
        st.session_state["live_speed"] = 1.0
    if "live_camera_override" not in st.session_state:
        st.session_state["live_camera_override"] = False
    if "force_offline_weather" not in st.session_state:
        st.session_state["force_offline_weather"] = False


def _plot_actual_expected_action(
    df: pd.DataFrame,
    title: str,
    show_action_line: bool = True,
) -> go.Figure:
    fig = go.Figure()
    if df.empty:
        fig.update_layout(title=title, height=340)
        return fig

    ts = pd.to_datetime(df["bin_end"] if "bin_end" in df.columns else df["sim_timestamp"])
    rec_kw = w_to_kw(pd.to_numeric(df["recorded_w"], errors="coerce").fillna(0.0))
    exp_kw = w_to_kw(pd.to_numeric(df["expected_w"], errors="coerce").fillna(0.0))
    act_kw = w_to_kw(
        pd.to_numeric(df["simulated_with_action_w"], errors="coerce").fillna(
            pd.to_numeric(df["recorded_w"], errors="coerce").fillna(0.0)
        )
    )

    fig.add_trace(
        go.Scatter(
            x=ts,
            y=exp_kw,
            name="Expected (Forecast)",
            line=dict(color="#64748b", width=2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=rec_kw,
            name="What actually happened (Recorded)",
            line=dict(color="#0284c7", width=2.5),
        )
    )
    if show_action_line and (act_kw - rec_kw).abs().max() > 1e-3:
        fig.add_trace(
            go.Scatter(
                x=ts,
                y=act_kw,
                name="If the action had been taken (Simulated 'with action')",
                line=dict(color="#16a34a", width=2.5),
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Time (15-minute completed bins)",
        yaxis_title="Power (kW)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=40, r=20, t=55, b=40),
        height=350,
    )
    return fig


def _render_overview_tab(snap: dict[str, Any]) -> None:
    tel: pd.DataFrame = snap["telemetry"]
    alerts: pd.DataFrame = snap["alerts"]
    sav: dict[str, Any] = snap["savings"]
    weather: dict[str, Any] = snap["weather"]
    res_df: pd.DataFrame = snap["residual"]
    test_days: pd.DataFrame = snap["test_days_summary"]
    acc_df: pd.DataFrame = snap["forecast_accuracy"]

    monthly_err: pd.DataFrame = snap.get("monthly_forecast_error", pd.DataFrame())
    drift: dict[str, Any] = snap.get("drift_panel", {})

    # Held-out badge + Data source line with original recording dates + Live Weather Card
    badge = snap.get("held_out_badge", "Held-out test period (model never saw this data)")
    st.success(f"**{badge}**")
    w_col1, w_col2 = st.columns([3, 1])
    with w_col1:
        st.caption(
            f"**Data source:** {snap['mode_label']} | Hero demo day (`2019-09-20`) was selected "
            "from M4 natural waste analysis; held-out test metrics are shown below."
        )
    with w_col2:
        t_str = f"{weather['temperature_c']} °C" if weather["temperature_c"] is not None else "N/A"
        rh_str = f"{weather['humidity_pct']}%" if weather.get("humidity_pct") is not None else "N/A"
        st.info(
            f"**Outside Weather (Separate from Model)**\n\n"
            f"{weather['location']}: **{t_str}** | Humidity: {rh_str}\n\n"
            f"Status: `{weather['status_badge']}` ({weather['observed_at']})"
        )

    # Top KPI row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Recorded Energy (Scenario)", f"{sav.get('recorded_kwh', 0.0):,.1f} kWh")
    k2.metric("Recorded Peak Power", f"{sav.get('recorded_peak_kw', 0.0):,.1f} kW")
    waste_n = int((alerts["waste_label"] == "waste").sum()) if not alerts.empty else 0
    k3.metric("Flags Raised (Waste / Total)", f"{waste_n} / {len(alerts)}")
    s100 = sav.get("scenarios", {}).get("100%", {})
    s25 = sav.get("scenarios", {}).get("25%", {})
    k4.metric(
        "Savings Range (25%–100% Accept)",
        f"{s25.get('saved_kwh', 0.0):.2f} – {s100.get('saved_kwh', 0.0):.2f} kWh",
    )

    # Whole Building Predicted vs Recorded vs Simulated 'with action'
    if not tel.empty:
        ts_col = "bin_end" if "bin_end" in tel.columns else "sim_timestamp"
        bldg = (
            tel.groupby(ts_col, as_index=False)
            .agg(
                recorded_w=("recorded_w", "sum"),
                expected_w=("expected_w", "sum"),
                simulated_with_action_w=("simulated_with_action_w", "sum"),
            )
            .sort_values(ts_col)
        )
        fig_b = _plot_actual_expected_action(
            bldg.rename(columns={ts_col: "bin_end"}),
            "Whole Building Electricity Use (kW)",
        )
        st.plotly_chart(fig_b, width="stretch")

    # Unmetered Residual Panel (where building main meter exists, e.g. I-BLEND / prototype)
    st.subheader(f"Unmetered Load Gap ({snap.get('residual_label', 'Residual')})")
    if not res_df.empty:
        r_fig = go.Figure()
        r_fig.add_trace(
            go.Scatter(
                x=pd.to_datetime(res_df["bin_end"]),
                y=w_to_kw(res_df["unmetered_residual_w"]),
                name="Unmetered Residual (Main Meter - Sum of Submeters)",
                line=dict(color="#ea580c", width=2),
            )
        )
        if "expected_residual_w" in res_df.columns:
            r_fig.add_trace(
                go.Scatter(
                    x=pd.to_datetime(res_df["bin_end"]),
                    y=w_to_kw(res_df["expected_residual_w"]),
                    name="Expected Residual",
                    line=dict(color="#64748b", width=2, dash="dash"),
                )
            )
        r_fig.update_layout(
            xaxis_title="Time",
            yaxis_title="Residual Power (kW)",
            height=260,
            margin=dict(l=40, r=20, t=25, b=35),
        )
        st.plotly_chart(r_fig, width="stretch")
    else:
        st.info("No building-level unmetered residual series available for this selection.")

    # Results Across All Held-Out Test Days & Forecast Accuracy Per Load
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("All Held-Out Test Days")
        st.dataframe(test_days, width="stretch", hide_index=True)
    with c_right:
        st.subheader("Forecast Accuracy by Load (Model vs Baseline)")
        st.dataframe(acc_df, width="stretch", hide_index=True)

    # Monthly Forecast Error Across Held-Out Test Period
    st.subheader("Forecast Error per Month (Held-Out Test Period)")
    if not monthly_err.empty:
        m_left, m_right = st.columns([1.2, 1.5])
        with m_left:
            m_fig = go.Figure()
            m_fig.add_trace(
                go.Bar(
                    x=monthly_err["Month"],
                    y=monthly_err["WAPE (%)"],
                    name="Monthly WAPE (%)",
                    marker_color="#0284c7",
                )
            )
            m_fig.update_layout(
                xaxis_title="Held-Out Test Month",
                yaxis_title="Forecast WAPE (%)",
                height=260,
                margin=dict(l=40, r=20, t=20, b=35),
            )
            st.plotly_chart(m_fig, width="stretch")
        with m_right:
            st.dataframe(monthly_err, width="stretch", hide_index=True)
    else:
        st.info("Monthly forecast error breakdown requires held-out evaluation rows.")

    # Model Drift Monitor Panel (Recent 7-Day Error vs Validation Baseline & Retraining Rule)
    st.subheader("Model Drift Panel (Recent 7-Day Error vs Validation Baseline)")
    if drift:
        st.info(f"**Retraining Rule:** {drift.get('retraining_rule', '')}")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Loads Monitored", f"{drift.get('n_loads_monitored', 0)}")
        d2.metric(
            "Median Validation Baseline WAPE",
            f"{drift.get('median_val_wape_pct', 0.0):.2f}%",
        )
        d3.metric(
            "Median Recent 7-Day WAPE",
            f"{drift.get('median_recent_wape_pct', 0.0):.2f}%",
            f"{drift.get('recent_vs_val_ratio', 1.0):.2f}x val",
        )
        d4.metric("Loads Triggering Retrain", f"{drift.get('n_flagged_retrain', 0)}")
        drift_tbl = drift.get("table", pd.DataFrame())
        if isinstance(drift_tbl, pd.DataFrame) and not drift_tbl.empty:
            st.dataframe(drift_tbl, width="stretch", hide_index=True)


def _render_zones_loads_tab(snap: dict[str, Any]) -> None:
    tel: pd.DataFrame = snap["telemetry"]
    if tel.empty:
        st.info("No telemetry points available yet for the current playback position.")
        return

    ts_col = "bin_end" if "bin_end" in tel.columns else "sim_timestamp"

    # By Load Type
    st.subheader("Power by Equipment Type (kW)")
    by_class = (
        tel.groupby([ts_col, "load_class"], as_index=False)
        .agg(recorded_w=("recorded_w", "sum"), expected_w=("expected_w", "sum"))
        .sort_values(ts_col)
    )
    fig_cls = go.Figure()
    for lcls, grp in by_class.groupby("load_class"):
        fig_cls.add_trace(
            go.Scatter(
                x=pd.to_datetime(grp[ts_col]),
                y=w_to_kw(grp["recorded_w"]),
                name=f"{lcls} (Recorded)",
            )
        )
    fig_cls.update_layout(height=320, yaxis_title="Power (kW)", xaxis_title="Time")
    st.plotly_chart(fig_cls, width="stretch")

    # Filter by Floor / Zone / Specific Load
    c1, c2, c3 = st.columns(3)
    floors = sorted(tel["floor"].astype(str).unique().tolist())
    sel_floor = c1.selectbox("Floor", ["All"] + floors)
    sub = tel if sel_floor == "All" else tel[tel["floor"].astype(str) == sel_floor]
    zones = sorted(sub["zone"].astype(str).unique().tolist())
    sel_zone = c2.selectbox("Zone", ["All"] + zones)
    sub_z = sub if sel_zone == "All" else sub[sub["zone"].astype(str) == sel_zone]
    loads = sorted(sub_z["load_id"].astype(str).unique().tolist())
    sel_load = c3.selectbox("Equipment / Load", loads)

    zone_agg = (
        sub_z.groupby(ts_col, as_index=False)
        .agg(
            recorded_w=("recorded_w", "sum"),
            expected_w=("expected_w", "sum"),
            simulated_with_action_w=("simulated_with_action_w", "sum"),
        )
        .sort_values(ts_col)
    )
    st.plotly_chart(
        _plot_actual_expected_action(
            zone_agg.rename(columns={ts_col: "bin_end"}),
            f"Zone Aggregate: {sel_zone} on {sel_floor}",
        ),
        width="stretch",
    )

    if sel_load:
        load_df = sub_z[sub_z["load_id"].astype(str) == sel_load].sort_values(ts_col)
        diff = (
            (
                pd.to_numeric(load_df["recorded_w"], errors="coerce").fillna(0.0)
                - pd.to_numeric(load_df["simulated_with_action_w"], errors="coerce").fillna(0.0)
            )
            .abs()
            .max()
        )
        vstate = (
            "Action Simulated (Off / Setback)"
            if diff > 1e-3
            else "Matches Recorded State (On / Normal)"
        )
        st.caption(f"Virtual Load State for **{sel_load}**: `{vstate}`")
        st.plotly_chart(
            _plot_actual_expected_action(
                load_df.rename(columns={ts_col: "bin_end"}),
                f"Load Detail: {sel_load}",
            ),
            width="stretch",
        )


def _render_alerts_tab(snap: dict[str, Any], handlers: dict[str, Any]) -> None:
    alerts: pd.DataFrame = snap["alerts"]
    st.subheader("Active & Historical Alerts")
    st.caption(
        "Only confirmed **waste** alerts can trigger automatic switches or count toward savings. "
        "'Check this' notices require operator review."
    )

    if alerts.empty:
        st.success("No anomalies flagged in this window.")
        return

    floors = ["All"] + sorted(alerts["floor"].astype(str).unique().tolist())
    sel_f = st.selectbox("Filter by Floor", floors, key="alert_floor_filter")
    filt = alerts if sel_f == "All" else alerts[alerts["floor"].astype(str) == sel_f]

    for _, row in filt.iterrows():
        aid = str(row["alert_id"])
        lid = str(row["load_id"])
        al_ts = str(row.get("timestamp", ""))
        w_label = "WASTE (actionable)" if row["waste_label"] == "waste" else "CHECK THIS (unusual)"
        tag = str(row.get("source_tag", "natural"))
        dec = str(row.get("decision", "pending"))

        with st.container(border=True):
            top = st.columns([4, 2, 1.5])
            top[0].markdown(
                f"**{lid}** ({row['floor']} / {row['zone']}) — `{w_label}` | Tag: `{tag}`"
            )
            top[1].markdown(f"Estimated Waste: **{float(row.get('estimated_kwh', 0.0)):.2f} kWh**")
            top[2].markdown(f"Status: **{dec}**")
            st.write(str(row["reason"]))

            btns = st.columns(4)
            if btns[0].button("Approve", key=f"app_{aid}"):
                handlers["approve"](aid, lid, al_ts)
                st.rerun()
            if btns[1].button("Reject", key=f"rej_{aid}"):
                handlers["reject"](aid, lid, al_ts)
                st.rerun()
            if btns[2].button("This was expected", key=f"exp_{aid}"):
                handlers["expected"](aid, lid, al_ts)
                st.rerun()
            if btns[3].button("Undo", key=f"undo_{aid}"):
                handlers["undo"](aid, lid, al_ts)
                st.rerun()


def _render_savings_budget_tab(snap: dict[str, Any]) -> None:
    sav: dict[str, Any] = snap["savings"]
    budget: dict[str, Any] = snap["budget"]
    train_base: dict[str, Any] = snap["train_baseline"]
    rep_data: dict[str, Any] = snap["report_data"]

    st.subheader("Tariff, Budget & Peak Demand Tracker")
    st.info(
        f"**Tariff Region:** {budget.get('region', sav.get('region'))} | "
        f"**Category:** {budget.get('consumer_category', sav.get('consumer_category'))} | "
        f"**PF:** {budget.get('power_factor_assumption', sav.get('power_factor_assumption'))}\n\n"
        f"**Baseline Source (Earlier Training Period — Never Test Days):** "
        f"`{train_base.get('source_period')}` ({train_base.get('n_days')} days) -> "
        f"**{train_base.get('mean_daily_kwh', 0.0):,.1f} kWh/day**, "
        f"Training Peak **{train_base.get('peak_kw', 0.0):,.1f} kW**.\n\n"
        "*Honesty note: kWh and peak kW are the primary measurements. "
        "Currency figures (INR) are illustrative because CU-BEMS is a Bangkok office building.*"
    )

    b1, b2, b3 = st.columns(3)
    b1.metric(
        "Test Daily Energy vs Training Baseline",
        f"{budget.get('test_mean_daily_kwh', 0.0):,.1f} kWh/day",
        f"{budget.get('daily_kwh_vs_baseline_pct', 0.0):+.1f}%",
    )
    b2.metric(
        "Test Peak vs Training Peak",
        f"{budget.get('test_peak_kw', 0.0):,.1f} kW",
        f"{budget.get('peak_kw_vs_baseline_pct', 0.0):+.1f}%",
    )
    b3.metric("Test Period Illustrative Bill", f"INR {budget.get('test_total_bill', 0.0):,.2f}")

    st.subheader("Action Savings Ranges (Natural Waste Only)")
    st.caption(
        f"Assumptions: {sav.get('response_delay_bins', 1)}-bin action delay, "
        f"{sav.get('rebound_share', 0.15) * 100:.0f}% post-action rebound, "
        f"{sav.get('setpoint_assumption', '')}"
    )
    scens = sav.get("scenarios", {})
    rows = []
    for k in ("100%", "50%", "25%"):
        if k in scens:
            s = scens[k]
            rows.append(
                {
                    "Acceptance Level": k,
                    "With-Action Energy (kWh)": s["with_action_kwh"],
                    "Saved Energy (kWh)": s["saved_kwh"],
                    "Saved (%)": s["saved_pct"],
                    "With-Action Peak (kW)": s["with_action_peak_kw"],
                    "Peak Reduction (kW)": s["peak_kw_reduction"],
                    "Illustrative Savings (INR)": s["estimated_bill_savings"],
                }
            )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    if isinstance(budget.get("monthly_table"), pd.DataFrame) and not budget["monthly_table"].empty:
        st.subheader("Monthly Billing Breakdown (Test Period)")
        st.dataframe(budget["monthly_table"], width="stretch", hide_index=True)

    # Weekly Waste Report Export (HTML & PDF)
    st.subheader("Weekly Waste Report Export")
    html_bytes = render_weekly_report_html(rep_data).encode("utf-8")
    pdf_cache_key = (
        f"{rep_data.get('scenario_id')}_{rep_data.get('window_label')}_"
        f"{rep_data.get('decision_counts')}"
    )
    if st.session_state.get("_pdf_cache_key") != pdf_cache_key:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
            pdf_path = Path(tf.name)
        export_weekly_report_pdf(rep_data, pdf_path)
        st.session_state["_pdf_cache_key"] = pdf_cache_key
        st.session_state["_pdf_cache_bytes"] = pdf_path.read_bytes()
    pdf_bytes = st.session_state["_pdf_cache_bytes"]

    e1, e2 = st.columns(2)
    e1.download_button(
        "Download Weekly Report (HTML)",
        data=html_bytes,
        file_name="weekly_waste_report.html",
        mime="text/html",
    )
    e2.download_button(
        "Download Weekly Report (PDF)",
        data=pdf_bytes,
        file_name="weekly_waste_report.pdf",
        mime="application/pdf",
    )


def _render_occupancy_tab(snap: dict[str, Any], handlers: dict[str, Any]) -> None:
    st.subheader("Privacy-Preserving Zone Occupancy (3-Source Trust Order)")
    st.markdown(
        "**Trust order:** `1. Opted-in Camera People-Count (local integer only)` → "
        "`2. Zone Aggregate Count` → `3. Working Schedule`.  \n"
        "*Zero video saved, zero face recognition. Sensitive areas (washrooms, changing rooms, "
        "private offices, medical rooms) are strictly excluded.*"
    )

    if st.button("Trigger Scripted Demo 'Live Override' (Floor6_z1 Camera Count = 2)"):
        handlers["toggle_camera_override"]()
        st.rerun()

    occ_rows = []
    for st_obj in snap["occupancy"]:
        tag = "LIVE OVERRIDE (demo-only)" if st_obj.live_override else st_obj.active_source
        if st_obj.fallback_used:
            tag = f"FALLBACK -> {st_obj.active_source}"
        occ_rows.append(
            {
                "Zone": st_obj.zone,
                "Occupied Now": "Yes" if st_obj.occupied else "No",
                "Active Source": st_obj.active_source,
                "Count": str(st_obj.count) if st_obj.count is not None else "—",
                "Schedule Expected": "Occupied" if st_obj.schedule_occupied else "Empty",
                "Status / Override": tag,
                "Note": st_obj.note,
            }
        )
    st.dataframe(pd.DataFrame(occ_rows), width="stretch", hide_index=True)


def _render_settings_tab(
    cfg: Any,
    snap: dict[str, Any],
    handlers: dict[str, Any],
    current_mode: str,
    kill_active: bool,
) -> None:
    st.subheader("Automation & Safety Controls")
    modes = ["suggest_only", "auto_after_hours", "auto_allow_listed"]
    idx = modes.index(current_mode) if current_mode in modes else 0
    new_mode = st.radio(
        "Approval Mode",
        modes,
        index=idx,
        help=(
            "Default is suggest_only. Restricted loads (server, lab, medical, lift, emergency) "
            "are never auto-controlled."
        ),
    )
    if new_mode != current_mode:
        handlers["set_approval_mode"](new_mode)
        st.rerun()

    new_kill = st.toggle(
        "Global Kill Switch (Force All Actions Back to Suggestions Immediately)",
        value=kill_active,
    )
    if new_kill != kill_active:
        handlers["set_kill_switch"](new_kill)
        st.rerun()

    st.subheader("Manual Override (Pauses Automation on Selected Load)")
    tel: pd.DataFrame = snap["telemetry"]
    load_choices = sorted(tel["load_id"].astype(str).unique().tolist()) if not tel.empty else []
    if load_choices:
        c1, c2 = st.columns([3, 1])
        ov_load = c1.selectbox("Select Load to Override", load_choices)
        if c2.button("Apply Manual Override"):
            handlers["manual_override"](ov_load)
            st.success(
                f"Manual override active on {ov_load} for "
                f"{cfg.settings.control.manual_override_pause_minutes} minutes."
            )
            st.rerun()


def main() -> None:
    cfg = load_app_config(ROOT_DIR / "config")
    _init_session_state(
        cfg.settings.stream.hero_demo_day, cfg.settings.control.default_approval_mode
    )

    st.title("Smart Electricity Management Console")
    st.caption(
        "Real-time monitoring, plain-language anomaly detection, "
        "safety-gated control, and budget tracking."
    )

    # Sidebar: Mode selector + Scenario Controls
    with st.sidebar:
        st.header("Scenario Controls")
        mode_choice = st.radio(
            "Dashboard Data Source",
            ["Live / Recorded Data", "Dummy Data Prototype"],
            index=0 if st.session_state["data_mode"] == "Live / Recorded Data" else 1,
        )
        st.session_state["data_mode"] = mode_choice

        if mode_choice == "Dummy Data Prototype":
            ds: DummyScenarioSession = st.session_state["dummy_session"]
            snap = build_dummy_snapshot(cfg, ds, split_path=ROOT_DIR / "config" / "split.json")

            chosen_day = st.selectbox(
                "Scenario Day (Held-Out Test Period Only)",
                snap["available_days"],
                index=len(snap["available_days"]) - 1,
            )
            if chosen_day != ds.day_str:
                ds.day_str = chosen_day
                ds.alert_decisions.clear()
                ds.approved_loads.clear()
                snap = build_dummy_snapshot(cfg, ds, split_path=ROOT_DIR / "config" / "split.json")

            b1, b2, b3 = st.columns(3)
            if b1.button("Jump"):
                ds.play_cursor_bin = 48
                ds.is_playing = False
                st.rerun()
            if b2.button("Play"):
                ds.is_playing = True
            if b3.button("Pause"):
                ds.is_playing = False

            ds.speed_multiplier = st.select_slider(
                "Playback Speed", options=[0.5, 1.0, 2.0, 4.0], value=ds.speed_multiplier
            )
            ds.play_cursor_bin = st.slider("Scenario Time Bin (15-min)", 12, 96, ds.play_cursor_bin)

            handlers = {
                "approve": lambda aid, lid, _ts="": (
                    ds.alert_decisions.__setitem__(aid, "approved"),
                    ds.approved_loads.add(lid),
                ),
                "reject": lambda aid, _lid, _ts="": ds.alert_decisions.__setitem__(aid, "rejected"),
                "expected": lambda aid, _lid, _ts="": ds.alert_decisions.__setitem__(
                    aid, "marked_expected"
                ),
                "undo": lambda aid, lid, _ts="": (
                    ds.alert_decisions.__setitem__(aid, "undone"),
                    ds.approved_loads.discard(lid),
                ),
                "set_approval_mode": lambda m: setattr(ds, "approval_mode", m),
                "set_kill_switch": lambda flag: setattr(ds, "kill_switch_active", flag),
                "manual_override": lambda lid: ds.manual_overrides.__setitem__(lid, "active"),
                "toggle_camera_override": lambda: setattr(
                    ds, "camera_live_override_triggered", not ds.camera_live_override_triggered
                ),
            }
            current_mode = ds.approval_mode
            kill_active = ds.kill_switch_active
            is_playing = ds.is_playing
            cur_bin = ds.play_cursor_bin
            speed = ds.speed_multiplier
        else:
            ref_tables = _cached_reference_tables(str(ROOT_DIR))
            avail = ref_tables["available_days"]
            default_idx = (
                avail.index(st.session_state["live_day"])
                if st.session_state["live_day"] in avail
                else 0
            )
            chosen_day = st.selectbox(
                "Scenario Day (Held-Out Test Period Only)", avail, index=default_idx
            )
            if chosen_day != st.session_state["live_day"]:
                st.session_state["live_day"] = chosen_day
                st.session_state["live_cursor_bin"] = 96
                st.session_state["live_play_running"] = False

            b1, b2, b3 = st.columns(3)
            if b1.button("Jump"):
                st.session_state["live_cursor_bin"] = 48
                st.session_state["live_play_running"] = False
                store = EventStore(ROOT_DIR / cfg.settings.storage.sqlite_path)
                store.enqueue_ui_command("jump_day", {"day": chosen_day})
                store.close()
                st.rerun()
            if b2.button("Play"):
                st.session_state["live_play_running"] = True
            if b3.button("Pause"):
                st.session_state["live_play_running"] = False

            st.session_state["live_speed"] = st.select_slider(
                "Playback Speed", options=[0.5, 1.0, 2.0, 4.0], value=st.session_state["live_speed"]
            )
            st.session_state["live_cursor_bin"] = st.slider(
                "Scenario Time Bin (15-min)", 12, 96, st.session_state["live_cursor_bin"]
            )
            st.session_state["force_offline_weather"] = st.checkbox(
                "Simulate Offline Weather Cache", value=st.session_state["force_offline_weather"]
            )

            snap = load_live_snapshot(
                ROOT_DIR,
                cfg,
                ref_tables,
                chosen_day=chosen_day,
                cursor_bin=st.session_state["live_cursor_bin"],
                trigger_camera_override=st.session_state["live_camera_override"],
                force_offline_weather=st.session_state["force_offline_weather"],
            )
            scen_id = snap["scenario_id"]

            def _toggle_live_cam() -> None:
                nxt = not st.session_state["live_camera_override"]
                st.session_state["live_camera_override"] = nxt
                store = EventStore(ROOT_DIR / cfg.settings.storage.sqlite_path)
                store.set_runtime_state("camera_live_override", nxt)
                store.close()

            handlers = {
                "approve": lambda aid, lid, al_ts="": apply_live_alert_action(
                    ROOT_DIR, cfg, scen_id, aid, lid, "approved", al_ts
                ),
                "reject": lambda aid, lid, al_ts="": apply_live_alert_action(
                    ROOT_DIR, cfg, scen_id, aid, lid, "rejected", al_ts
                ),
                "expected": lambda aid, lid, al_ts="": apply_live_alert_action(
                    ROOT_DIR, cfg, scen_id, aid, lid, "marked_expected", al_ts
                ),
                "undo": lambda aid, lid, al_ts="": apply_live_alert_action(
                    ROOT_DIR, cfg, scen_id, aid, lid, "undone", al_ts
                ),
                "set_approval_mode": lambda m: apply_live_setting_update(
                    ROOT_DIR, cfg, scen_id, "approval_mode", m
                ),
                "set_kill_switch": lambda flag: apply_live_setting_update(
                    ROOT_DIR, cfg, scen_id, "kill_switch", flag
                ),
                "manual_override": lambda lid: apply_live_setting_update(
                    ROOT_DIR, cfg, scen_id, "manual_override", lid
                ),
                "toggle_camera_override": _toggle_live_cam,
            }
            current_mode = snap["approval_mode"]
            kill_active = snap["kill_switch_active"]
            is_playing = st.session_state["live_play_running"]
            cur_bin = st.session_state["live_cursor_bin"]
            speed = st.session_state["live_speed"]

    tab_names = [
        "Overview",
        "Zones and loads",
        "Alerts",
        "Savings and budget",
        "Occupancy",
        "Settings",
    ]
    active_tab = st.segmented_control(
        "Navigation",
        tab_names,
        default="Overview",
        label_visibility="collapsed",
    )
    if not active_tab:
        active_tab = "Overview"

    if active_tab == "Overview":
        _render_overview_tab(snap)
    elif active_tab == "Zones and loads":
        _render_zones_loads_tab(snap)
    elif active_tab == "Alerts":
        _render_alerts_tab(snap, handlers)
    elif active_tab == "Savings and budget":
        _render_savings_budget_tab(snap)
    elif active_tab == "Occupancy":
        _render_occupancy_tab(snap, handlers)
    elif active_tab == "Settings":
        _render_settings_tab(cfg, snap, handlers, current_mode, kill_active)

    if is_playing and cur_bin < 96:
        time.sleep(max(0.2, 0.8 / speed))
        if st.session_state["data_mode"] == "Dummy Data Prototype":
            st.session_state["dummy_session"].play_cursor_bin = min(96, cur_bin + 4)
        else:
            st.session_state["live_cursor_bin"] = min(96, cur_bin + 4)
        st.rerun()


if __name__ == "__main__":
    main()
