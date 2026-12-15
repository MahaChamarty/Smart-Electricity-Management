"""Standalone BOPTEST Closed-Loop Demo Panel (port 8502). Does not modify main dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

SANDBOX_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = SANDBOX_DIR / "outputs"
REPO_ROOT = SANDBOX_DIR.parents[1]
SRC_DIR = REPO_ROOT / "src"
for p in (str(REPO_ROOT), str(SRC_DIR), str(SANDBOX_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from emgmt.units import w_to_kw, wh_to_kwh  # noqa: E402

st.set_page_config(
    page_title="Simulated building (BOPTEST) — Closed-Loop Demo",
    layout="wide",
)

st.title("Simulated building (BOPTEST)")
st.warning(
    "Simulated building (BOPTEST), not real data — IBPSA `bestest_air` (48 m² single-zone HVAC). "
    "Fault event and resulting savings are from an **injected, synthetic** after-hours cooling override "
    "remediated under **scripted approval** (`auto_after_hours`)."
)

summary_path = OUTPUTS_DIR / "g5_summary.json"
no_act_path = OUTPUTS_DIR / "g5_no_action.parquet"
with_act_path = OUTPUTS_DIR / "g5_with_action.parquet"
no_fault_path = OUTPUTS_DIR / "g5_no_fault_no_action.parquet"
metrics_path = OUTPUTS_DIR / "g4_forecast_metrics.csv"
hourly_path = OUTPUTS_DIR / "g5_hourly_hvac_wh.csv"

if not (summary_path.exists() and no_act_path.exists() and with_act_path.exists()):
    st.error("Closed-loop outputs not found yet. Run `python sandbox/boptest_demo/run.py g5` first.")
    st.stop()

summary = json.loads(summary_path.read_text(encoding="utf-8"))
df_a = pd.read_parquet(no_act_path)
df_b = pd.read_parquet(with_act_path)
df_c = pd.read_parquet(no_fault_path) if no_fault_path.exists() else None
df_a["bin_end"] = pd.to_datetime(df_a["bin_end"])
df_b["bin_end"] = pd.to_datetime(df_b["bin_end"])
if df_c is not None:
    df_c["bin_end"] = pd.to_datetime(df_c["bin_end"])

fw_start = pd.Timestamp(summary["fault_window"]["start"])
fw_end = pd.Timestamp(summary["fault_window"]["end"])
det_act = summary["detection_and_action"]
fw_energy = summary["fault_window_energy"]
ep_kpi = summary["episode_48h_and_boptest_kpi"]

# Top KPI Cards (BOPTEST /kpi tdis_tot used directly with definition label)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric(
    "Detection Delay",
    f"{det_act['detection_delay_bins']} bins",
    f"{det_act['detection_delay_minutes']} min (scripted approval)",
)
c2.metric(
    "Fault Window HVAC (No Action)",
    f"{fw_energy['hvac_no_action_wh']:.1f} Wh",
    f"Clean ref (no fault): {fw_energy.get('hvac_no_fault_wh', 0.0):.1f} Wh",
)
c3.metric(
    "Fault Window HVAC (With Action)",
    f"{fw_energy['hvac_with_action_wh']:.1f} Wh",
    f"-{fw_energy['hvac_saved_wh']:.1f} Wh ({fw_energy['hvac_saved_pct']:.1f}%)",
)
c4.metric(
    "Peak HVAC Power",
    f"{ep_kpi['measured_peak_hvac_w_with_action']:.0f} W",
    f"No action: {ep_kpi['measured_peak_hvac_w_no_action']:.0f} W",
)
c5.metric(
    "Thermal Discomfort (/kpi tdis_tot)",
    f"{ep_kpi['boptest_tdis_tot_with_action']:.4f} Kh",
    f"No action: {ep_kpi['boptest_tdis_tot_no_action']:.4f} | No fault: {ep_kpi.get('boptest_tdis_tot_no_fault', 0.0):.4f}",
)

series_mode = st.radio(
    "Power stream to plot",
    ["HVAC (fcu_cool + fcu_fan) in W", "Whole building (all 4 submeters) in W"],
    horizontal=True,
)
if series_mode.startswith("HVAC"):
    y_a = df_a["fcu_cool_w"] + df_a["fcu_fan_w"]
    y_b = df_b["fcu_cool_w"] + df_b["fcu_fan_w"]
    y_c = (df_c["fcu_cool_w"] + df_c["fcu_fan_w"]) if df_c is not None else None
    y_label = "HVAC Power (W)"
else:
    y_a = df_a["total_power_w"]
    y_b = df_b["total_power_w"]
    y_c = df_c["total_power_w"] if df_c is not None else None
    y_label = "Whole-Building Power (W)"

fig = go.Figure()
fig.add_vrect(
    x0=fw_start,
    x1=fw_end,
    fillcolor="rgba(245, 158, 11, 0.16)",
    line_width=0,
    annotation_text="Fault window (injected, synthetic)",
    annotation_position="top left",
)
fig.add_trace(
    go.Scatter(
        x=df_a["bin_end"],
        y=y_a,
        name="what happened without action",
        mode="lines",
        line=dict(color="#dc2626", width=2.5, dash="dot"),
    )
)
fig.add_trace(
    go.Scatter(
        x=df_b["bin_end"],
        y=y_b,
        name="if the action had been taken",
        mode="lines",
        line=dict(color="#0f766e", width=2.5, dash="solid"),
    )
)
if y_c is not None and df_c is not None:
    fig.add_trace(
        go.Scatter(
            x=df_c["bin_end"],
            y=y_c,
            name="no fault, no action (clean reference)",
            mode="lines",
            line=dict(color="#475569", width=1.6, dash="dash"),
        )
    )
if det_act["actions"]:
    act_ts = pd.Timestamp(det_act["actions"][0]["bin_end"])
    fig.add_vline(x=act_ts, line_width=1.5, line_dash="dash", line_color="#1d4ed8")
    fig.add_annotation(
        x=act_ts,
        y=max(float(y_a.max()), float(y_b.max())) * 0.92,
        text="Scripted approval setback applied",
        showarrow=True,
        arrowhead=2,
    )

fig.update_layout(
    title="Simulated building (BOPTEST) — Three-Run Power Trajectory (W)",
    xaxis_title="Simulated Time (15-min completed bins)",
    yaxis_title=y_label,
    height=420,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
st.plotly_chart(fig, use_container_width=True)

# Indoor Temperature Check
fig_t = go.Figure()
fig_t.add_vrect(
    x0=fw_start,
    x1=fw_end,
    fillcolor="rgba(245, 158, 11, 0.12)",
    line_width=0,
)
fig_t.add_trace(
    go.Scatter(
        x=df_a["bin_end"],
        y=df_a["indoor_temp_c"],
        name="what happened without action",
        mode="lines",
        line=dict(color="#dc2626", width=2.2, dash="dot"),
    )
)
fig_t.add_trace(
    go.Scatter(
        x=df_b["bin_end"],
        y=df_b["indoor_temp_c"],
        name="if the action had been taken",
        mode="lines",
        line=dict(color="#0f766e", width=2.2, dash="solid"),
    )
)
if df_c is not None:
    fig_t.add_trace(
        go.Scatter(
            x=df_c["bin_end"],
            y=df_c["indoor_temp_c"],
            name="no fault, no action",
            mode="lines",
            line=dict(color="#475569", width=1.4, dash="dash"),
        )
    )
fig_t.add_trace(
    go.Scatter(
        x=df_b["bin_end"],
        y=df_b["upper_setp_c"],
        name="Cooling Upper Limit (C)",
        mode="lines",
        line=dict(color="#94a3b8", width=1.2, dash="dash"),
    )
)
fig_t.update_layout(
    title="Simulated building (BOPTEST) — Zone Air Temperature (C)",
    xaxis_title="Simulated Time",
    yaxis_title="Indoor Temperature (C)",
    height=320,
)
st.plotly_chart(fig_t, use_container_width=True)

# Three-Run Comparison & Discomfort / Rebound Notes
st.subheader("Three-Run Comparison (48h & Fault Window)")
three_run_rows = [
    {
        "Run": "(a) Fault, No Action",
        "Fault-Window HVAC (Wh)": f"{fw_energy['hvac_no_action_wh']:.2f}",
        "48h HVAC Measured (kWh)": f"{ep_kpi['measured_hvac_no_action_kwh']:.4f}",
        "48h BOPTEST /kpi ener_tot (kWh)": f"{ep_kpi['boptest_ener_tot_no_action_kwh']:.4f}",
        "Peak HVAC (W)": f"{ep_kpi['measured_peak_hvac_w_no_action']:.2f}",
        "/kpi tdis_tot (Kh)": f"{ep_kpi['boptest_tdis_tot_no_action']:.4f}",
        "Discrete 15m Occ Discomfort (Kh)": f"{ep_kpi['occupied_discomfort_kh_no_action']:.4f}",
    },
    {
        "Run": "(b) Fault, With Action (scripted approval)",
        "Fault-Window HVAC (Wh)": f"{fw_energy['hvac_with_action_wh']:.2f}",
        "48h HVAC Measured (kWh)": f"{ep_kpi['measured_hvac_with_action_kwh']:.4f}",
        "48h BOPTEST /kpi ener_tot (kWh)": f"{ep_kpi['boptest_ener_tot_with_action_kwh']:.4f}",
        "Peak HVAC (W)": f"{ep_kpi['measured_peak_hvac_w_with_action']:.2f}",
        "/kpi tdis_tot (Kh)": f"{ep_kpi['boptest_tdis_tot_with_action']:.4f}",
        "Discrete 15m Occ Discomfort (Kh)": f"{ep_kpi['occupied_discomfort_kh_with_action']:.4f}",
    },
    {
        "Run": "(c) No Fault, No Action",
        "Fault-Window HVAC (Wh)": f"{fw_energy.get('hvac_no_fault_wh', 0.0):.2f}",
        "48h HVAC Measured (kWh)": f"{ep_kpi.get('measured_hvac_no_fault_kwh', 0.0):.4f}",
        "48h BOPTEST /kpi ener_tot (kWh)": f"{ep_kpi.get('boptest_ener_tot_no_fault_kwh', 0.0):.4f}",
        "Peak HVAC (W)": f"{ep_kpi.get('measured_peak_hvac_w_no_fault', 0.0):.2f}",
        "/kpi tdis_tot (Kh)": f"{ep_kpi.get('boptest_tdis_tot_no_fault', 0.0):.4f}",
        "Discrete 15m Occ Discomfort (Kh)": f"{ep_kpi.get('occupied_discomfort_kh_no_fault', 0.0):.4f}",
    },
]
st.dataframe(pd.DataFrame(three_run_rows), use_container_width=True, hide_index=True)

rebound_info = summary.get("rebound_48h_explanation", {})
if rebound_info:
    st.info(
        f"**Why 48h net saving ({rebound_info.get('net_48h_saved_wh', 0.0)/1000:.3f} kWh) < fault-window saving "
        f"({rebound_info.get('fault_window_saved_wh', 0.0)/1000:.3f} kWh):** After shutting off overnight waste cooling, "
        f"zone thermal mass stays warmer overnight and uses **+{rebound_info.get('next_day_rebound_wh', 0.0):.1f} Wh** more "
        f"during daytime cooldown ({rebound_info.get('rebound_start_hour')} to {rebound_info.get('rebound_end_hour')})."
    )

# Alerts & Actions Section
st.subheader("Triggered Alerts & Scripted Approval Actions")
alerts = det_act.get("alerts", [])
actions = det_act.get("actions", [])
if alerts:
    first_alert = alerts[0]
    st.error(
        f"**[{first_alert['tag']}]** `{first_alert['alert_type']}` / `{first_alert['rule_fired']}` "
        f"({first_alert['waste_label']}) at `{first_alert['bin_end']}`\n\n"
        f"**Reason:** {first_alert['reason']}"
    )
    st.dataframe(pd.DataFrame(alerts), use_container_width=True, hide_index=True)

if actions:
    st.success(
        f"Scripted approval: `ActionEngine` (`auto_after_hours`) issued & ACKed {len(actions)} command(s) through BOPTEST."
    )
    st.dataframe(pd.DataFrame(actions), use_container_width=True, hide_index=True)

# Onboarding Metrics
if metrics_path.exists():
    st.subheader("G4 Onboarded Model Metrics (35-Day Baseline)")
    st.dataframe(pd.read_csv(metrics_path), use_container_width=True, hide_index=True)

if hourly_path.exists():
    with st.expander("Hourly HVAC Wh Breakdown: (a) vs (b) vs (c)"):
        st.dataframe(pd.read_csv(hourly_path), use_container_width=True, hide_index=True)
