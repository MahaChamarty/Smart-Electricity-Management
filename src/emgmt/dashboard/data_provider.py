"""Dashboard data provider: clean dummy prototype state first, extensible to live SQLite/MQTT."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from emgmt.config import AppConfig
from emgmt.data.quality import FLAG_OK
from emgmt.data.splits import (
    filter_held_out_test_days,
    get_split_bounds,
    validate_day_in_test_period,
    validate_replay_in_test_period,
)
from emgmt.detect.pipeline import DetectorBundle
from emgmt.io.live_weather import fetch_live_outside_temperature
from emgmt.models.metrics import relative_bias, smape, wape
from emgmt.occupancy.resolver import OccupancyResolver
from emgmt.savings.budget import compute_training_baseline, evaluate_test_budget_and_peak
from emgmt.savings.calculator import compute_savings_report
from emgmt.savings.report import build_weekly_waste_report_data
from emgmt.stream.protocol import DEFAULT_TOPIC_PREFIX, make_envelope, publish_json, topic_control
from emgmt.stream.storage import EventStore
from emgmt.units import power_w_to_energy_wh, w_to_kw, wh_to_kwh

HELD_OUT_BADGE = "Held-out test period (model never saw this data)"
RETRAINING_RULE_TEXT = (
    "Retrain when (1) rolling 7-day WAPE stays above 1.5x its validation baseline "
    "for 7 consecutive days, (2) alert rate reaches >= 2.0x baseline, or (3) the same "
    "alert pattern is marked 'this was expected' >= 3 times; promote the new model only "
    "if it beats the active model on the latest held-out week."
)


@dataclass
class DummyScenarioSession:
    """In-memory dummy facility scenario for Phase 1 dashboard verification (labelled dummy)."""

    day_str: str = "2019-09-20"
    play_cursor_bin: int = 96
    is_playing: bool = False
    speed_multiplier: float = 1.0
    approval_mode: str = "suggest_only"
    kill_switch_active: bool = False
    manual_overrides: dict[str, str] = field(default_factory=dict)
    alert_decisions: dict[str, str] = field(default_factory=dict)
    approved_loads: set[str] = field(default_factory=set)
    camera_live_override_triggered: bool = False
    audit_log: list[str] = field(default_factory=list)


def build_dummy_snapshot(
    cfg: AppConfig,
    session: DummyScenarioSession,
    split_path: str | Path | None = Path("config/split.json"),
) -> dict[str, Any]:
    """Generate consistent dummy facility manager data strictly within held-out test dates."""
    if split_path is not None and Path(split_path).exists():
        validate_day_in_test_period(session.day_str, split_path=split_path)
        bounds = get_split_bounds(split_path)
        orig_rec = (
            f"{bounds['train_start'].date().isoformat()} to "
            f"{(bounds['test_end'] - pd.Timedelta(seconds=1)).date().isoformat()}"
        )
        test_win = (
            f"{bounds['test_start'].date().isoformat()} to "
            f"{(bounds['test_end'] - pd.Timedelta(seconds=1)).date().isoformat()}"
        )
        avail_days = filter_held_out_test_days(
            ["2019-09-18", "2019-09-19", "2019-09-20"], split_path=split_path
        )
    else:
        orig_rec = "2018-07-01 to 2019-12-31"
        test_win = "2019-09-15 to 2019-12-31"
        avail_days = ["2019-09-18", "2019-09-19", "2019-09-20"]

    rng = np.random.default_rng(cfg.settings.random_seed)
    idx = pd.date_range(
        f"{session.day_str} 00:00:00+07:00",
        periods=96,
        freq="15min",
    )
    hours = np.asarray(idx.hour + idx.minute / 60.0, dtype="float64")
    work_shape = np.where((hours >= 8.0) & (hours < 18.0), 1.0, 0.22)
    expected_bldg_w = 180000.0 * work_shape + 12000.0 * np.maximum(
        0.0, np.sin((hours - 6.0) * np.pi / 12.0)
    )
    actual_bldg_w = expected_bldg_w + rng.normal(0.0, 4500.0, size=96)
    # Inject a realistic evening waste spike at 18:00 - 21:00 for demonstration
    waste_mask = (hours >= 18.0) & (hours < 21.0)
    actual_bldg_w = np.where(waste_mask, actual_bldg_w + 38000.0, actual_bldg_w)

    load_specs = [
        ("Floor6_z1_AC1", "Floor6", "Floor6_z1", "ac_cyclic", True, 0.30, True),
        ("Floor6_z1_Light", "Floor6", "Floor6_z1", "lighting", True, 0.14, True),
        ("Floor3_z2_AC1", "Floor3", "Floor3_z2", "ac_inverter", True, 0.32, False),
        ("Floor2_z1_Plug", "Floor2", "Floor2_z1", "plug", False, 0.24, False),
    ]

    tel_rows: list[dict[str, Any]] = []
    for ts_i, ts in enumerate(idx):
        if ts_i >= session.play_cursor_bin:
            break
        is_work = bool(8 <= ts.hour < 18)
        for lid, flr, zn, lcls, allow_auto, share, has_waste in load_specs:
            exp_w = float(expected_bldg_w[ts_i] * share)
            act_w = float(actual_bldg_w[ts_i] * share)
            if has_waste and 18 <= ts.hour < 21:
                act_w += 18000.0 if lid == "Floor6_z1_AC1" else 4200.0
            sim_w = act_w
            if (
                lid in session.approved_loads
                and (18 <= ts.hour < 21)
                and not session.kill_switch_active
            ):
                # Simulated line after action (respects response delay & off-hours turnoff)
                if ts_i >= (18 * 4 + 1):
                    sim_w = exp_w * 0.85
            tel_rows.append(
                {
                    "scenario_id": f"DUMMY_{session.day_str}",
                    "sim_timestamp": ts.isoformat(),
                    "bin_end": ts,
                    "building": "Chamchuri_5",
                    "floor": flr,
                    "zone": zn,
                    "load_id": lid,
                    "load_class": lcls,
                    "recorded_w": round(act_w, 1),
                    "simulated_with_action_w": round(sim_w, 1),
                    "expected_w": round(exp_w, 1),
                    "quality_flag": "ok",
                    "is_outage": False,
                    "is_working_hour": is_work,
                    "is_weekend": ts.day_of_week >= 5,
                    "is_holiday": False,
                    "auto_control_allowed": allow_auto,
                }
            )
    tel_df = pd.DataFrame(tel_rows)

    alerts = [
        {
            "alert_id": "DUMMY_ALT_001",
            "scenario_id": f"DUMMY_{session.day_str}",
            "timestamp": f"{session.day_str}T18:15:00+07:00",
            "floor": "Floor6",
            "zone": "Floor6_z1",
            "load_id": "Floor6_z1_AC1",
            "rule_fired": "after_hours_load",
            "alert_type": "rule_alert",
            "waste_label": "waste",
            "notice_type": "waste_actionable",
            "action_eligible": True,
            "actual_w": 24600.0,
            "expected_w": 5200.0,
            "excess_w": 19400.0,
            "estimated_kwh": round(19.4 * 0.25 * 12, 2),
            "source_tag": "demo-only",
            "is_injected": False,
            "is_demo_only": True,
            "suppressed_by_override": "Floor6_z1_AC1" in session.manual_overrides,
            "reason": (
                "Floor6_z1_AC1 in Floor6_z1 used 24.6 kW vs 5.2 kW expected at 18:15 after "
                "working hours (no active occupancy detected). [DUMMY PROTOTYPE]"
            ),
            "decision": session.alert_decisions.get("DUMMY_ALT_001", "pending"),
        },
        {
            "alert_id": "DUMMY_ALT_002",
            "scenario_id": f"DUMMY_{session.day_str}",
            "timestamp": f"{session.day_str}T18:30:00+07:00",
            "floor": "Floor6",
            "zone": "Floor6_z1",
            "load_id": "Floor6_z1_Light",
            "rule_fired": "after_hours_load",
            "alert_type": "rule_alert",
            "waste_label": "waste",
            "notice_type": "waste_actionable",
            "action_eligible": True,
            "actual_w": 7100.0,
            "expected_w": 1800.0,
            "excess_w": 5300.0,
            "estimated_kwh": round(5.3 * 0.25 * 10, 2),
            "source_tag": "demo-only",
            "is_injected": False,
            "is_demo_only": True,
            "suppressed_by_override": "Floor6_z1_Light" in session.manual_overrides,
            "reason": (
                "Floor6_z1_Light in Floor6_z1 remained on at 7.1 kW vs 1.8 kW expected "
                "outside working hours."
            ),
            "decision": session.alert_decisions.get("DUMMY_ALT_002", "pending"),
        },
        {
            "alert_id": "DUMMY_ALT_003",
            "scenario_id": f"DUMMY_{session.day_str}",
            "timestamp": f"{session.day_str}T14:30:00+07:00",
            "floor": "Floor3",
            "zone": "Floor3_z2",
            "load_id": "Floor3_z2_AC1",
            "rule_fired": "threshold_exceeded",
            "alert_type": "residual_spike",
            "waste_label": "unusual_but_plausible",
            "notice_type": "check this",
            "action_eligible": False,
            "actual_w": 68900.0,
            "expected_w": 57600.0,
            "excess_w": 11300.0,
            "estimated_kwh": 2.83,
            "source_tag": "demo-only",
            "is_injected": False,
            "is_demo_only": True,
            "suppressed_by_override": False,
            "reason": (
                "Floor3_z2_AC1 ran 19% above normal afternoon cooling during peak outside heat; "
                "check if extra meeting in zone."
            ),
            "decision": session.alert_decisions.get("DUMMY_ALT_003", "pending"),
        },
    ]
    alerts_df = pd.DataFrame(alerts)

    # Dummy unmetered residual (demonstrating UI card layout cleanly)
    residual_df = pd.DataFrame(
        {
            "bin_end": idx[: session.play_cursor_bin],
            "main_meter_w": (actual_bldg_w[: session.play_cursor_bin] * 1.12).round(1),
            "metered_sum_w": actual_bldg_w[: session.play_cursor_bin].round(1),
            "unmetered_residual_w": (actual_bldg_w[: session.play_cursor_bin] * 0.12).round(1),
            "expected_residual_w": (expected_bldg_w[: session.play_cursor_bin] * 0.12).round(1),
        }
    )

    savings = compute_savings_report(
        tel_df,
        alerts_df,
        tariff=cfg.tariff,
        bin_minutes=cfg.settings.bin_minutes,
        response_delay_bins=cfg.settings.control.response_delay_bins,
        rebound_share=cfg.settings.control.rebound_share,
    )

    # Disjoint dummy training baseline vs test budget
    train_idx = pd.date_range("2019-04-01 00:00:00+07:00", periods=96 * 7, freq="15min")
    train_df = pd.DataFrame(
        {
            "bin_end": train_idx,
            "split": "train",
            "mean_power_w": 112000.0 + 30000.0 * np.sin((train_idx.hour) * np.pi / 24.0),
        }
    )
    train_base = compute_training_baseline(
        train_df, cfg.tariff, bin_minutes=cfg.settings.bin_minutes
    )
    test_budget_input = (
        tel_df.groupby("bin_end", as_index=False)["recorded_w"]
        .sum()
        .rename(columns={"recorded_w": "mean_power_w"})
    )
    budget = evaluate_test_budget_and_peak(
        test_budget_input, train_base, cfg.tariff, bin_minutes=cfg.settings.bin_minutes
    )

    # Occupancy demo with live override support
    resolver = OccupancyResolver(cfg.settings.occupancy)
    sim_now = idx[min(session.play_cursor_bin - 1, len(idx) - 1)]
    if session.camera_live_override_triggered:
        resolver.ingest_camera_reading(
            "Floor6_z1", 2, sim_now - pd.Timedelta(seconds=15), 0.91, True, True
        )
        resolver.ingest_camera_reading("Floor6_z1", 2, sim_now, 0.93, True, True)
    else:
        resolver.ingest_camera_reading(
            "Floor6_z1", 0, sim_now - pd.Timedelta(seconds=15), 0.91, True, True
        )
        resolver.ingest_camera_reading("Floor6_z1", 0, sim_now, 0.92, True, True)

    occ_states = [
        resolver.resolve("Floor6_z1", sim_now, schedule_occupied=False, allow_demo_camera=True),
        resolver.resolve("Floor3_z2", sim_now, schedule_occupied=False, allow_demo_camera=False),
        resolver.resolve(
            "Floor2_Private_Office", sim_now, schedule_occupied=False, allow_demo_camera=True
        ),
    ]

    forecast_acc = pd.DataFrame(
        [
            {
                "entity_level": "load",
                "entity_id": "Floor6_z1_AC1",
                "load_class": "ac_cyclic",
                "selected_source": "model",
                "selected_wape": 0.068,
                "selected_smape": 0.141,
                "selected_bias": 0.004,
            },
            {
                "entity_level": "load",
                "entity_id": "Floor6_z1_Light",
                "load_class": "lighting",
                "selected_source": "model",
                "selected_wape": 0.049,
                "selected_smape": 0.112,
                "selected_bias": -0.002,
            },
            {
                "entity_level": "load",
                "entity_id": "Floor3_z2_AC1",
                "load_class": "ac_inverter",
                "selected_source": "model",
                "selected_wape": 0.074,
                "selected_smape": 0.155,
                "selected_bias": 0.009,
            },
            {
                "entity_level": "load",
                "entity_id": "Floor2_z1_Plug",
                "load_class": "plug",
                "selected_source": "seasonal_mean_4w",
                "selected_wape": 0.148,
                "selected_smape": 0.210,
                "selected_bias": 0.015,
            },
        ]
    )
    test_days_summary = pd.DataFrame(
        [
            {
                "date": "2019-09-18",
                "recorded_kwh": 6120.4,
                "peak_kw": 612.3,
                "waste_alerts": 2,
                "note": "Normal weekday",
            },
            {
                "date": "2019-09-19",
                "recorded_kwh": 6215.8,
                "peak_kw": 619.1,
                "waste_alerts": 1,
                "note": "Normal weekday",
            },
            {
                "date": "2019-09-20",
                "recorded_kwh": 6279.6,
                "peak_kw": 625.0,
                "waste_alerts": 3,
                "note": "Chosen hero day",
            },
        ]
    )

    feedback_recs = [
        {"alert_id": aid, "decision": dec} for aid, dec in session.alert_decisions.items()
    ]
    report_data = build_weekly_waste_report_data(
        tel_df,
        alerts_df,
        cfg.tariff,
        feedback_records=feedback_recs,
        scenario_id=f"DUMMY_{session.day_str}",
        window_label=f"Dummy Prototype Day ({session.day_str})",
    )

    monthly_err_df = pd.DataFrame(
        [
            {
                "Month": "2019-09",
                "Completed Bins": 1528,
                "Actual Mean (kW)": 221.4,
                "Expected Mean (kW)": 220.6,
                "WAPE (%)": 4.09,
                "sMAPE (%)": 4.92,
                "Bias (%)": -0.36,
            }
        ]
    )
    drift_tbl = pd.DataFrame(
        [
            {
                "Load": "Floor6_z1_AC1",
                "Val Baseline WAPE (%)": 14.2,
                "Recent 7-Day WAPE (%)": 15.8,
                "Error Ratio (Recent/Val)": 1.11,
                "High-Error Days": 0,
                "Max Feature PSI": 0.42,
                "Retrain Needed": False,
                "Triggers": "ok",
            },
            {
                "Load": "Floor1_z1_Plug",
                "Val Baseline WAPE (%)": 21.1,
                "Recent 7-Day WAPE (%)": 38.4,
                "Error Ratio (Recent/Val)": 1.82,
                "High-Error Days": 8,
                "Max Feature PSI": 1.45,
                "Retrain Needed": True,
                "Triggers": "rolling_7d_wape>1.5x_val_for_8_days",
            },
        ]
    )

    return {
        "mode_label": (
            f"DUMMY DATA PROTOTYPE (UI layout verification; original recording {orig_rec}, "
            f"held-out test window {test_win})"
        ),
        "held_out_badge": HELD_OUT_BADGE,
        "original_recording_dates": orig_rec,
        "test_window_dates": test_win,
        "available_days": avail_days,
        "telemetry": tel_df,
        "alerts": alerts_df,
        "residual": residual_df,
        "residual_label": "Dummy Residual Stream",
        "savings": savings,
        "budget": budget,
        "train_baseline": train_base,
        "occupancy": occ_states,
        "forecast_accuracy": forecast_acc,
        "monthly_forecast_error": monthly_err_df,
        "drift_panel": {
            "retraining_rule": RETRAINING_RULE_TEXT,
            "n_loads_monitored": 4,
            "n_flagged_retrain": 1,
            "median_val_wape_pct": 17.7,
            "median_recent_wape_pct": 27.1,
            "recent_vs_val_ratio": 1.53,
            "table": drift_tbl,
        },
        "test_days_summary": test_days_summary,
        "report_data": report_data,
        "weather": {
            "location": "Bangkok (Dummy Cached)",
            "temperature_c": 31.4,
            "humidity_pct": 68.0,
            "observed_at": f"{session.day_str}T14:00",
            "is_cached": True,
            "status_badge": "CACHED (dummy prototype)",
            "separate_from_model": True,
        },
    }


def _try_publish_mqtt(cfg: AppConfig, topic: str, payload: dict[str, Any]) -> None:
    """Best-effort MQTT control publish when broker is running; never crashes UI if offline."""
    try:
        import paho.mqtt.client as mqtt

        client = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2)
        client.connect(cfg.settings.mqtt.host, cfg.settings.mqtt.port, keepalive=15)
        client.loop_start()
        publish_json(client, topic, payload, wait_for_pub=True)
        client.loop_stop()
        client.disconnect()
    except Exception:
        pass


def load_static_reference_tables(root_dir: Path, cfg: AppConfig) -> dict[str, Any]:
    """Load training baseline, held-out test budget, monthly errors, drift & residual."""
    proc = root_dir / cfg.settings.storage.processed_dir
    reports = root_dir / "reports"
    split_path = root_dir / "config" / "split.json"

    agg_path = proc / "cubems_15min_aggregates.parquet"
    eval_path = proc / "cubems_test_eval_cache.parquet"
    res_path = proc / "iblend_15min_residual.parquet"
    iblend_bldg_path = proc / "iblend_15min_buildings.parquet"
    fcast_path = reports / "forecast_metrics.csv"
    drift_path = reports / "drift_test_summary.csv"
    nat_path = reports / "natural_alerts_test.csv"

    bounds = get_split_bounds(split_path) if split_path.exists() else None
    if bounds is not None:
        orig_rec = (
            f"{bounds['train_start'].date().isoformat()} to "
            f"{(bounds['test_end'] - pd.Timedelta(seconds=1)).date().isoformat()}"
        )
        test_win = (
            f"{bounds['test_start'].date().isoformat()} to "
            f"{(bounds['test_end'] - pd.Timedelta(seconds=1)).date().isoformat()}"
        )
    else:
        orig_rec = "2018-07-01 to 2019-12-31"
        test_win = "2019-09-15 to 2019-12-31"

    train_base: dict[str, Any] = {
        "source_period": "unavailable",
        "n_days": 0,
        "mean_daily_kwh": 0.0,
        "peak_kw": 0.0,
    }
    all_test_budget: dict[str, Any] = {
        "daily_table": pd.DataFrame(),
        "monthly_table": pd.DataFrame(),
    }
    test_days_summary = pd.DataFrame()

    if agg_path.exists():
        agg_df = pd.read_parquet(agg_path)
        tr = agg_df[agg_df["split"].astype(str) == "train"].copy()
        te = agg_df[agg_df["split"].astype(str) == "test"].copy()
        if bounds is not None:
            te = te[(te["bin_end"] > bounds["val_end"]) & (te["bin_end"] <= bounds["test_end"])]
        train_base = compute_training_baseline(tr, cfg.tariff, bin_minutes=cfg.settings.bin_minutes)
        all_test_budget = evaluate_test_budget_and_peak(
            te, train_base, cfg.tariff, bin_minutes=cfg.settings.bin_minutes
        )

        # Merge natural waste alert counts per test day if available
        daily_tbl = all_test_budget.get("daily_table", pd.DataFrame()).copy()
        if not daily_tbl.empty:
            daily_tbl["daily_kwh"] = daily_tbl["daily_kwh"].round(1)
            if nat_path.exists():
                nat = pd.read_csv(nat_path)
                nat_waste = nat[nat["waste_label"].astype(str) == "waste"].copy()
                nat_waste["date_str"] = pd.to_datetime(nat_waste["start_bin"]).dt.date.astype(str)
                cnt = (
                    nat_waste.groupby("date_str", as_index=False)
                    .size()
                    .rename(columns={"size": "natural_waste_episodes"})
                )
                daily_tbl = daily_tbl.merge(cnt, on="date_str", how="left")
                daily_tbl["natural_waste_episodes"] = (
                    daily_tbl["natural_waste_episodes"].fillna(0).astype(int)
                )
            else:
                daily_tbl["natural_waste_episodes"] = 0
            daily_tbl["note"] = daily_tbl["date_str"].map(
                lambda d: (
                    "Chosen hero day"
                    if d == cfg.settings.stream.hero_demo_day
                    else "Held-out test day"
                )
            )
            test_days_summary = daily_tbl[
                ["date_str", "daily_kwh", "daily_peak_kw", "natural_waste_episodes", "note"]
            ].rename(
                columns={
                    "date_str": "Date",
                    "daily_kwh": "Recorded kWh",
                    "daily_peak_kw": "Peak kW",
                    "natural_waste_episodes": "Natural Waste Episodes",
                    "note": "Note",
                }
            )

    available_days: list[str] = [cfg.settings.stream.hero_demo_day]
    monthly_forecast_error = pd.DataFrame()
    if eval_path.exists():
        eval_cols = pd.read_parquet(
            eval_path, columns=["bin_end", "mean_power_w", "expected_w", "quality_flag"]
        )
        if bounds is not None:
            eval_cols = eval_cols[
                (eval_cols["bin_end"] > bounds["val_end"])
                & (eval_cols["bin_end"] <= bounds["test_end"])
            ].copy()
        raw_days = sorted(eval_cols["bin_end"].dt.date.astype(str).unique().tolist())
        available_days = (
            filter_held_out_test_days(raw_days, split_path=split_path)
            if split_path.exists()
            else raw_days
        )

        # Monthly forecast error across held-out test period ('ok' bins only)
        ok_bins = eval_cols[eval_cols["quality_flag"].astype(str) == FLAG_OK].copy()
        if not ok_bins.empty:
            ok_bins["month"] = (ok_bins["bin_end"] - pd.Timedelta(seconds=1)).dt.strftime("%Y-%m")
            bldg_m = ok_bins.groupby(["month", "bin_end"], as_index=False)[
                ["mean_power_w", "expected_w"]
            ].sum()
            m_rows: list[dict[str, Any]] = []
            for m_key, grp in bldg_m.groupby("month", sort=True):
                act = grp["mean_power_w"].to_numpy(dtype="float64")
                exp = grp["expected_w"].to_numpy(dtype="float64")
                m_rows.append(
                    {
                        "Month": str(m_key),
                        "Completed Bins": int(len(grp)),
                        "Actual Mean (kW)": round(float(w_to_kw(act).mean()), 1),
                        "Expected Mean (kW)": round(float(w_to_kw(exp).mean()), 1),
                        "WAPE (%)": round(wape(act, exp) * 100.0, 2),
                        "sMAPE (%)": round(smape(act, exp) * 100.0, 2),
                        "Bias (%)": round(relative_bias(act, exp) * 100.0, 2),
                    }
                )
            monthly_forecast_error = pd.DataFrame(m_rows)

    drift_panel: dict[str, Any] = {
        "retraining_rule": RETRAINING_RULE_TEXT,
        "n_loads_monitored": 0,
        "n_flagged_retrain": 0,
        "median_val_wape_pct": 0.0,
        "median_recent_wape_pct": 0.0,
        "recent_vs_val_ratio": 1.0,
        "table": pd.DataFrame(),
    }
    if drift_path.exists():
        ddf = pd.read_csv(drift_path)
        if not ddf.empty:
            val_w = pd.to_numeric(ddf["val_wape"], errors="coerce")
            rec_w = pd.to_numeric(ddf["latest_7d_wape"], errors="coerce")
            ratio = np.where(val_w > 1e-4, rec_w / val_w, np.where(rec_w > 1e-4, np.inf, 1.0))
            ddf["val_wape_pct"] = (val_w * 100.0).round(2)
            ddf["recent_7d_wape_pct"] = (rec_w * 100.0).round(2)
            ddf["error_ratio"] = pd.Series(ratio).round(2)
            ddf["max_psi"] = pd.to_numeric(ddf["max_psi"], errors="coerce").round(2)
            ddf["triggers"] = ddf["triggers"].fillna("").replace("", "ok")
            med_val = float(val_w.median())
            med_rec = float(rec_w.median())
            drift_tbl = (
                ddf[
                    [
                        "load_id",
                        "val_wape_pct",
                        "recent_7d_wape_pct",
                        "error_ratio",
                        "sustained_high_error_days",
                        "max_psi",
                        "needs_retrain",
                        "triggers",
                    ]
                ]
                .sort_values(
                    ["needs_retrain", "sustained_high_error_days", "error_ratio"],
                    ascending=[False, False, False],
                )
                .rename(
                    columns={
                        "load_id": "Load",
                        "val_wape_pct": "Val Baseline WAPE (%)",
                        "recent_7d_wape_pct": "Recent 7-Day WAPE (%)",
                        "error_ratio": "Error Ratio (Recent/Val)",
                        "sustained_high_error_days": "High-Error Days",
                        "max_psi": "Max Feature PSI",
                        "needs_retrain": "Retrain Needed",
                        "triggers": "Triggers",
                    }
                )
            )
            drift_panel = {
                "retraining_rule": RETRAINING_RULE_TEXT,
                "n_loads_monitored": int(len(ddf)),
                "n_flagged_retrain": int(ddf["needs_retrain"].astype(bool).sum()),
                "median_val_wape_pct": round(med_val * 100.0, 2),
                "median_recent_wape_pct": round(med_rec * 100.0, 2),
                "recent_vs_val_ratio": round(med_rec / max(med_val, 1e-6), 2),
                "table": drift_tbl,
            }

    fcast_df = pd.DataFrame()
    if fcast_path.exists():
        fcast_df = pd.read_csv(fcast_path)[
            [
                "entity_level",
                "entity_id",
                "load_class",
                "selected_source",
                "selected_wape",
                "selected_smape",
                "selected_bias",
            ]
        ]

    res_df = pd.DataFrame()
    if res_path.exists():
        r_all = pd.read_parquet(res_path).sort_values("bin_end")
        # Latest 4 days (384 bins) of I-BLEND unmetered residual for crisp visual inspection
        res_df = r_all.tail(96 * 4).copy()

    iblend_occ_sample: dict[str, Any] = {"zone": "I-BLEND_Academic_Block", "count": 42, "ts": None}
    if iblend_bldg_path.exists():
        ib = pd.read_parquet(
            iblend_bldg_path,
            columns=["bin_end", "building", "occupancy_count"],
        )
        ib_ok = ib[ib["occupancy_count"].notna()].tail(1)
        if not ib_ok.empty:
            r0 = ib_ok.iloc[0]
            iblend_occ_sample = {
                "zone": f"I-BLEND_{r0['building']}",
                "count": int(round(float(r0["occupancy_count"]))),
                "ts": pd.Timestamp(r0["bin_end"]),
            }

    return {
        "train_baseline": train_base,
        "all_test_budget": all_test_budget,
        "test_days_summary": test_days_summary,
        "available_days": available_days,
        "forecast_accuracy": fcast_df,
        "monthly_forecast_error": monthly_forecast_error,
        "drift_panel": drift_panel,
        "original_recording_dates": orig_rec,
        "test_window_dates": test_win,
        "residual": res_df,
        "iblend_occ_sample": iblend_occ_sample,
    }


def _find_scenario_for_day(db_path: Path, day_str: str) -> str | None:
    if not db_path.exists():
        return None
    compact = day_str.replace("-", "")
    with sqlite3.connect(str(db_path)) as conn:
        rows = conn.execute(
            "SELECT DISTINCT scenario_id FROM telemetry_streams "
            "WHERE scenario_id LIKE ? ORDER BY id DESC",
            (f"%{compact}%",),
        ).fetchall()
    return str(rows[0][0]) if rows else None


def load_live_snapshot(
    root_dir: Path,
    cfg: AppConfig,
    ref_tables: dict[str, Any],
    chosen_day: str,
    cursor_bin: int = 96,
    trigger_camera_override: bool = False,
    force_offline_weather: bool = False,
) -> dict[str, Any]:
    """Load real recorded + simulated 'with action' snapshot from SQLite/Parquet + weather."""
    split_path = root_dir / "config" / "split.json"
    if split_path.exists():
        validate_day_in_test_period(chosen_day, split_path=split_path)
    db_path = root_dir / cfg.settings.storage.sqlite_path
    store = EventStore(db_path)
    try:
        active_scen = store.get_runtime_state("active_scenario_id")
        day_scen = _find_scenario_for_day(db_path, chosen_day)
        scen_id = (
            active_scen
            if active_scen and chosen_day.replace("-", "") in str(active_scen)
            else day_scen
        )
        approval_mode = str(
            store.get_runtime_state("approval_mode", cfg.settings.control.default_approval_mode)
        )
        kill_switch = bool(store.get_runtime_state("kill_switch_active", False))
        manual_overrides = dict(store.get_runtime_state("manual_overrides", {}) or {})
        cam_override_state = bool(
            store.get_runtime_state("camera_live_override", trigger_camera_override)
        )
        if trigger_camera_override != cam_override_state:
            cam_override_state = trigger_camera_override

        tel_df = pd.DataFrame()
        alerts_df = pd.DataFrame()
        feedback_map: dict[str, str] = {}

        if scen_id:
            tel_rows = store.read_table("telemetry_streams", scen_id)
            al_rows = store.read_table("alerts", scen_id)
            feedback_map = store.get_alert_feedback_map(scen_id)
            if tel_rows:
                tel_df = pd.DataFrame(tel_rows)
                tel_df["bin_end"] = pd.to_datetime(tel_df["sim_timestamp"])
            if al_rows:
                alerts_df = pd.DataFrame(al_rows)

        if tel_df.empty:
            # Load held-out day from Parquet eval cache & run M4 DetectorBundle transparently
            scen_id = f"cubems_{chosen_day.replace('-', '')}_eval"
            eval_path = (
                root_dir / cfg.settings.storage.processed_dir / "cubems_test_eval_cache.parquet"
            )
            bundle_path = root_dir / "models" / "detector_bundle.joblib"
            if eval_path.exists():
                full_eval = pd.read_parquet(eval_path)
                day_df = full_eval[full_eval["bin_end"].dt.date.astype(str) == chosen_day].copy()
                if not day_df.empty:
                    if bundle_path.exists():
                        bundle: DetectorBundle = joblib.load(bundle_path)
                        scored, al_out = bundle.score_and_classify(day_df)
                        tel_df = scored.rename(columns={"mean_power_w": "recorded_w"}).copy()
                        tel_df["sim_timestamp"] = tel_df["bin_end"].astype(str)
                        tel_df["simulated_with_action_w"] = tel_df["recorded_w"]
                        tel_df["scenario_id"] = scen_id
                        if not al_out.empty:
                            al_out = al_out.reset_index(drop=True)
                            al_out["alert_id"] = [f"PARQ_{i + 1:05d}" for i in range(len(al_out))]
                            al_out["scenario_id"] = scen_id
                            al_out["timestamp"] = al_out["bin_end"].astype(str)
                            al_out["actual_w"] = al_out["mean_power_w"]
                            al_out["excess_w"] = (al_out["actual_w"] - al_out["expected_w"]).clip(
                                lower=0.0
                            )
                            al_out["suppressed_by_override"] = False
                            alerts_df = al_out
                    else:
                        tel_df = day_df.rename(columns={"mean_power_w": "recorded_w"}).copy()
                        tel_df["sim_timestamp"] = tel_df["bin_end"].astype(str)
                        tel_df["simulated_with_action_w"] = tel_df["recorded_w"]
                        tel_df["scenario_id"] = scen_id
            feedback_map = store.get_alert_feedback_map(scen_id)
            if not tel_df.empty and feedback_map:
                # Reapply persisted UI approvals directly onto Parquet view
                for idx_r, row_al in alerts_df.iterrows():
                    aid = str(row_al["alert_id"])
                    if feedback_map.get(aid) == "approved":
                        lid = str(row_al["load_id"])
                        t_start = pd.Timestamp(row_al["timestamp"]) + pd.Timedelta(
                            minutes=cfg.settings.control.response_delay_bins
                            * cfg.settings.bin_minutes
                        )
                        mask = (tel_df["load_id"].astype(str) == lid) & (
                            tel_df["bin_end"] >= t_start
                        )
                        tel_df.loc[mask, "simulated_with_action_w"] = 0.0

        # Slice to cursor_bin unique timestamps and enforce held-out test window
        if not tel_df.empty:
            if split_path.exists():
                validate_replay_in_test_period(tel_df, split_path=split_path, time_col="bin_end")
            uniq_ts = sorted(tel_df["bin_end"].unique())
            keep_ts = set(uniq_ts[: max(1, min(cursor_bin, len(uniq_ts)))])
            tel_df = tel_df[tel_df["bin_end"].isin(keep_ts)].sort_values(["bin_end", "load_id"])

        # Enrich alerts with UI fields (floor, source_tag, estimated_kwh, decision)
        reg_floor = {e.load: e.floor for e in cfg.registry.loads}
        if not alerts_df.empty:
            if "floor" not in alerts_df.columns:
                alerts_df["floor"] = (
                    alerts_df["load_id"].astype(str).map(lambda x: reg_floor.get(x, "Unknown"))
                )
            alerts_df["estimated_kwh"] = wh_to_kwh(
                power_w_to_energy_wh(
                    pd.to_numeric(alerts_df.get("excess_w", 0.0), errors="coerce").fillna(0.0),
                    bin_minutes=cfg.settings.bin_minutes,
                )
            ).round(3)
            alerts_df["source_tag"] = alerts_df.apply(
                lambda r: (
                    "injected"
                    if bool(r.get("is_injected", False))
                    else ("demo-only" if bool(r.get("is_demo_only", False)) else "natural")
                ),
                axis=1,
            )
            # Mark alerts backed by commands table as auto_executed unless explicitly overridden
            cmd_rows = store.read_table("commands", scen_id or "")
            auto_loads = {str(c["load_id"]) for c in cmd_rows if c.get("status") == "acked"}
            aid_col = "alert_id" if "alert_id" in alerts_df.columns else "load_id"
            alerts_df["decision"] = alerts_df.apply(
                lambda r: (
                    feedback_map[str(r[aid_col])]
                    if str(r[aid_col]) in feedback_map
                    else ("auto_executed" if str(r["load_id"]) in auto_loads else "pending")
                ),
                axis=1,
            )
            if "timestamp" not in alerts_df.columns and "sim_timestamp" in alerts_df.columns:
                alerts_df["timestamp"] = alerts_df["sim_timestamp"]

        savings = compute_savings_report(
            tel_df,
            alerts_df,
            tariff=cfg.tariff,
            bin_minutes=cfg.settings.bin_minutes,
            response_delay_bins=cfg.settings.control.response_delay_bins,
            rebound_share=cfg.settings.control.rebound_share,
        )

        feedback_recs = [{"alert_id": aid, "decision": dec} for aid, dec in feedback_map.items()]
        report_data = build_weekly_waste_report_data(
            tel_df,
            alerts_df,
            cfg.tariff,
            feedback_records=feedback_recs,
            scenario_id=str(scen_id),
            window_label=f"CU-BEMS Scenario {chosen_day}",
            bin_minutes=cfg.settings.bin_minutes,
            response_delay_bins=cfg.settings.control.response_delay_bins,
            rebound_share=cfg.settings.control.rebound_share,
        )

        # Occupancy 3-tier resolution (camera Floor6_z1, real I-BLEND aggregate, schedule)
        resolver = OccupancyResolver(cfg.settings.occupancy)
        sim_now = (
            pd.Timestamp(tel_df["bin_end"].max())
            if not tel_df.empty
            else pd.Timestamp(f"{chosen_day}T18:30:00+07:00")
        )
        # Check live SQLite occupancy_events first
        occ_db = store.read_table("occupancy_events", scen_id or "")
        if occ_db:
            for ev in occ_db[-4:]:
                if ev["source"] == "camera":
                    resolver.ingest_camera_reading(
                        str(ev["zone"]),
                        int(ev["count"] or 0),
                        sim_now,
                        float(ev.get("confidence") or 0.9),
                        bool(ev.get("is_demo_only", True)),
                        allow_if_opted_in=True,
                    )
        if trigger_camera_override:
            resolver.ingest_camera_reading(
                "Floor6_z1", 2, sim_now - pd.Timedelta(seconds=15), 0.93, True, True
            )
            resolver.ingest_camera_reading("Floor6_z1", 2, sim_now, 0.95, True, True)
        elif not occ_db:
            resolver.ingest_camera_reading(
                "Floor6_z1", 0, sim_now - pd.Timedelta(seconds=15), 0.91, True, True
            )
            resolver.ingest_camera_reading("Floor6_z1", 0, sim_now, 0.92, True, True)

        ib_samp = ref_tables["iblend_occ_sample"]
        resolver.ingest_aggregate_reading(
            ib_samp["zone"], ib_samp["count"], sim_now - pd.Timedelta(seconds=15)
        )
        resolver.ingest_aggregate_reading(ib_samp["zone"], ib_samp["count"], sim_now)

        sched_occ_now = bool(8 <= sim_now.hour < 18 and sim_now.day_of_week < 5)
        occ_states = [
            resolver.resolve(
                "Floor6_z1", sim_now, schedule_occupied=sched_occ_now, allow_demo_camera=True
            ),
            resolver.resolve(
                ib_samp["zone"], sim_now, schedule_occupied=sched_occ_now, allow_demo_camera=False
            ),
            resolver.resolve(
                "Floor3_z2", sim_now, schedule_occupied=sched_occ_now, allow_demo_camera=False
            ),
            resolver.resolve(
                "Floor2_Private_Office",
                sim_now,
                schedule_occupied=sched_occ_now,
                allow_demo_camera=True,
            ),
        ]

        weather = fetch_live_outside_temperature(
            lat=cfg.settings.weather.bangkok_lat,
            lon=cfg.settings.weather.bangkok_lon,
            cache_path=root_dir / cfg.settings.weather.bangkok_cache_path,
            location_label="Bangkok (Chulalongkorn)",
            timeout_sec=cfg.settings.weather.api_timeout_sec,
            force_offline=force_offline_weather,
        )

        orig_rec = ref_tables.get("original_recording_dates", "2018-07-01 to 2019-12-31")
        test_win = ref_tables.get("test_window_dates", "2019-09-15 to 2019-12-31")
        # Single-day budget summary vs overall held-out test budget
        all_budget = ref_tables["all_test_budget"]
        return {
            "mode_label": (
                f"REAL RECORDED CU-BEMS DATA (scenario={scen_id}; original recording {orig_rec}; "
                f"replaying held-out test period {test_win})"
            ),
            "held_out_badge": HELD_OUT_BADGE,
            "original_recording_dates": orig_rec,
            "test_window_dates": test_win,
            "scenario_id": str(scen_id),
            "available_days": ref_tables["available_days"],
            "telemetry": tel_df,
            "alerts": alerts_df,
            "residual": ref_tables["residual"],
            "residual_label": "I-BLEND Main Meter Minus Submeters (Building-Level Residual)",
            "savings": savings,
            "budget": all_budget,
            "train_baseline": ref_tables["train_baseline"],
            "occupancy": occ_states,
            "forecast_accuracy": ref_tables["forecast_accuracy"],
            "monthly_forecast_error": ref_tables.get("monthly_forecast_error", pd.DataFrame()),
            "drift_panel": ref_tables.get("drift_panel", {}),
            "test_days_summary": ref_tables["test_days_summary"],
            "report_data": report_data,
            "weather": weather,
            "approval_mode": approval_mode,
            "kill_switch_active": kill_switch,
            "manual_overrides": manual_overrides,
        }
    finally:
        store.close()


def apply_live_alert_action(
    root_dir: Path,
    cfg: AppConfig,
    scenario_id: str,
    alert_id: str,
    load_id: str,
    action: str,
    alert_timestamp: str = "",
) -> None:
    """Persist operator Approve / Reject / Expected / Undo decision to SQLite & MQTT."""
    store = EventStore(root_dir / cfg.settings.storage.sqlite_path)
    try:
        store.log_alert_feedback(scenario_id, alert_id, load_id, action, note=f"UI {action}")
        if action == "approved":
            ts = alert_timestamp or f"{scenario_id[:8]}T18:00:00+07:00"
            store.apply_simulated_load_action_in_db(
                scenario_id=scenario_id,
                load_id=load_id,
                start_ts=ts,
                target_state="off",
                undo=False,
                response_delay_bins=cfg.settings.control.response_delay_bins,
                bin_minutes=cfg.settings.bin_minutes,
            )
        elif action == "undone":
            ts = alert_timestamp or f"{scenario_id[:8]}T18:00:00+07:00"
            store.apply_simulated_load_action_in_db(
                scenario_id=scenario_id,
                load_id=load_id,
                start_ts=ts,
                target_state="on",
                undo=True,
                response_delay_bins=cfg.settings.control.response_delay_bins,
                bin_minutes=cfg.settings.bin_minutes,
            )
        elif action == "marked_expected":
            fb_path = root_dir / "models" / "expected_feedback.json"
            items = json.loads(fb_path.read_text(encoding="utf-8")) if fb_path.exists() else []
            items.append({"scenario_id": scenario_id, "alert_id": alert_id, "load_id": load_id})
            fb_path.write_text(json.dumps(items, indent=2), encoding="utf-8")
        store.enqueue_ui_command(
            f"alert_{action}",
            {"scenario_id": scenario_id, "alert_id": alert_id, "load_id": load_id},
        )
    finally:
        store.close()


def apply_live_setting_update(
    root_dir: Path,
    cfg: AppConfig,
    scenario_id: str,
    key: str,
    value: Any,
) -> None:
    """Persist Settings tab changes (approval_mode, kill_switch, manual_override) & publish MQTT."""
    store = EventStore(root_dir / cfg.settings.storage.sqlite_path)
    try:
        if key == "approval_mode":
            store.set_runtime_state("approval_mode", str(value))
            _try_publish_mqtt(
                cfg,
                topic_control("approval_mode", DEFAULT_TOPIC_PREFIX),
                make_envelope(
                    scenario_id, "system", pd.Timestamp.now(tz="Asia/Bangkok"), 1, mode=str(value)
                ),
            )
        elif key == "kill_switch":
            store.set_runtime_state("kill_switch_active", bool(value))
            _try_publish_mqtt(
                cfg,
                topic_control("kill_switch", DEFAULT_TOPIC_PREFIX),
                make_envelope(
                    scenario_id,
                    "system",
                    pd.Timestamp.now(tz="Asia/Bangkok"),
                    1,
                    active=bool(value),
                ),
            )
        elif key == "manual_override":
            cur = dict(store.get_runtime_state("manual_overrides", {}) or {})
            now_ts = pd.Timestamp.now(tz="Asia/Bangkok")
            pause_until = now_ts + pd.Timedelta(
                minutes=cfg.settings.control.manual_override_pause_minutes
            )
            cur[str(value)] = pause_until.isoformat()
            store.set_runtime_state("manual_overrides", cur)
            _try_publish_mqtt(
                cfg,
                topic_control("override", DEFAULT_TOPIC_PREFIX),
                make_envelope(
                    scenario_id, str(value), now_ts, 1, reason="Facility manager manual override"
                ),
            )
        store.enqueue_ui_command(key, {"scenario_id": scenario_id, "value": value})
    finally:
        store.close()
