"""Compute full held-out test-set (109 days) savings ranges and budget summary (M7)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
for p in (str(ROOT_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from emgmt.config import load_app_config  # noqa: E402
from emgmt.control.engine import ActionEngine  # noqa: E402
from emgmt.detect.pipeline import DetectorBundle  # noqa: E402
from emgmt.savings.budget import compute_training_baseline, evaluate_test_budget_and_peak  # noqa: E402
from emgmt.savings.calculator import compute_savings_report  # noqa: E402
from emgmt.stream.virtual_loads import VirtualLoadManager  # noqa: E402


def _simulate_policy_on_scored_bins(
    scored_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
    cfg: Any,
    approval_mode: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run causal ActionEngine + VirtualLoadManager across scored bins for a policy mode."""
    reg_map = {e.load: e for e in cfg.registry.loads}
    scen_id = f"full_test_{approval_mode}"
    vloads = VirtualLoadManager.from_registry(cfg.registry.loads, scenario_id=scen_id)
    engine = ActionEngine(
        registry_by_load=reg_map,
        control_cfg=cfg.settings.control,
        scenario_id=scen_id,
        approval_mode=approval_mode,
    )

    tel = scored_df[
        ["bin_end", "load_id", "mean_power_w", "quality_flag", "is_outage", "is_working_hour"]
    ].copy()
    tel = tel.rename(columns={"bin_end": "sim_timestamp", "mean_power_w": "recorded_w"})
    tel["recorded_w"] = pd.to_numeric(tel["recorded_w"], errors="coerce")
    tel["simulated_with_action_w"] = tel["recorded_w"]

    scored_bins_alerts = scored_df[scored_df["alert_fired"]].copy()
    alert_lookup: dict[tuple[str, Any], dict[str, Any]] = {}
    waste_loads: set[str] = set()
    for row in scored_bins_alerts.itertuples(index=False):
        lid = str(row.load_id)
        if str(row.waste_label) == "waste":
            waste_loads.add(lid)
        alert_lookup[(lid, row.bin_end)] = {
            "scenario_id": scen_id,
            "load_id": lid,
            "zone": str(getattr(row, "zone", "")),
            "waste_label": str(row.waste_label),
            "action_eligible": bool(row.action_eligible),
            "is_working_hour": bool(row.is_working_hour),
            "is_weekend": bool(row.is_weekend),
            "is_holiday": bool(row.is_holiday),
            "is_demo_only": bool(row.is_demo_only),
            "reason": str(row.reason),
        }

    # Only loads with at least one waste alert can change state from recorded_w
    sub = (
        tel[tel["load_id"].astype(str).isin(waste_loads)]
        .sort_values(["sim_timestamp", "load_id"])
        .copy()
    )
    sim_vals = []
    n_commands = 0
    wall_t = 0.0
    for row in sub.itertuples(index=False):
        ts = row.sim_timestamp
        lid = str(row.load_id)
        rec_w = 0.0 if pd.isna(row.recorded_w) else float(row.recorded_w)
        pair = vloads.apply_recorded_bin(
            scenario_id=scen_id,
            load_id=lid,
            sim_ts=ts,
            recorded_w=rec_w,
            quality_flag=str(row.quality_flag),
            is_outage=bool(row.is_outage),
            is_working_hour=bool(row.is_working_hour),
        )
        with_w = rec_w if pair is None else pair[1]
        sim_vals.append(row.recorded_w if pd.isna(row.recorded_w) else with_w)

        al_msg = alert_lookup.get((lid, ts))
        if al_msg is not None:
            wall_t += 0.01
            cur_st = vloads.loads[lid].state if lid in vloads.loads else "on"
            dec = engine.evaluate_alert(al_msg, cur_st, ts, wall_t)
            if dec.get("decision") == "command_issued":
                n_commands += 1
                ack = vloads.handle_command(dec["payload"], ts)
                engine.process_ack(ack)

    tel.loc[sub.index, "simulated_with_action_w"] = sim_vals

    # Format scored alert bins for compute_savings_report
    al_fmt = scored_bins_alerts.copy()
    if not al_fmt.empty:
        al_fmt["timestamp"] = pd.to_datetime(al_fmt["bin_end"]).astype(str)
        al_fmt["is_injected"] = False

    report = compute_savings_report(
        tel,
        al_fmt,
        tariff=cfg.tariff,
        bin_minutes=cfg.settings.bin_minutes,
        response_delay_bins=cfg.settings.control.response_delay_bins,
        rebound_share=cfg.settings.control.rebound_share,
    )
    report["commands_issued"] = n_commands
    report["suggestions_count"] = len(engine.suggestions)
    return tel, report


def main() -> int:
    cfg = load_app_config(ROOT_DIR / "config")
    proc = ROOT_DIR / cfg.settings.storage.processed_dir
    bundle: DetectorBundle = joblib.load(ROOT_DIR / "models" / "detector_bundle.joblib")
    eval_df = pd.read_parquet(proc / "cubems_test_eval_cache.parquet")
    agg_df = pd.read_parquet(proc / "cubems_15min_aggregates.parquet")

    scored, episodes = bundle.score_and_classify(eval_df)
    scored_alerts = scored[scored["alert_fired"]].copy()

    _, rep_after_hours = _simulate_policy_on_scored_bins(
        scored, scored_alerts, cfg, approval_mode="auto_after_hours"
    )
    _, rep_allow_listed = _simulate_policy_on_scored_bins(
        scored, scored_alerts, cfg, approval_mode="auto_allow_listed"
    )

    # Budget baseline from earlier training period vs full test period
    tr = agg_df[agg_df["split"].astype(str) == "train"].copy()
    te = agg_df[agg_df["split"].astype(str) == "test"].copy()
    train_base = compute_training_baseline(tr, cfg.tariff, bin_minutes=cfg.settings.bin_minutes)
    test_budget = evaluate_test_budget_and_peak(
        te, train_base, cfg.tariff, bin_minutes=cfg.settings.bin_minutes
    )

    # Remove non-JSON DataFrames from test_budget summary
    test_budget_clean = {
        k: v for k, v in test_budget.items() if k not in ("daily_table", "monthly_table")
    }
    monthly_rows = (
        test_budget["monthly_table"].to_dict(orient="records")
        if not test_budget["monthly_table"].empty
        else []
    )

    out = {
        "n_test_days": int(eval_df["bin_end"].dt.date.nunique()),
        "test_start": str(eval_df["bin_end"].min().isoformat()),
        "test_end": str(eval_df["bin_end"].max().isoformat()),
        "natural_episodes_total": int(len(episodes)),
        "natural_waste_episodes": int((episodes["waste_label"] == "waste").sum())
        if not episodes.empty
        else 0,
        "natural_alerts_total_bins": int(len(scored_alerts)),
        "natural_waste_alert_bins": int((scored_alerts["waste_label"] == "waste").sum())
        if not scored_alerts.empty
        else 0,
        "auto_after_hours": rep_after_hours,
        "auto_allow_listed": rep_allow_listed,
        "training_baseline": train_base,
        "test_budget": test_budget_clean,
        "test_monthly_bills": monthly_rows,
    }
    out_path = ROOT_DIR / "reports" / "full_test_savings.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
