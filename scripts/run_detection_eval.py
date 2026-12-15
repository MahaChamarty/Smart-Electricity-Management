"""Fit M4 detectors, calibrate on clean val days, inject faults, evaluate CU-BEMS & LEAD1.0."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
for p in (str(ROOT_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.inject_faults import generate_injected_faults  # noqa: E402

from emgmt.config import load_registry, load_settings  # noqa: E402
from emgmt.data.quality import FLAG_OK  # noqa: E402
from emgmt.data.splits import apply_split_from_bounds, load_split_config  # noqa: E402
from emgmt.detect.drift_cusum import CusumDetector  # noqa: E402
from emgmt.detect.filters import apply_persistence_by_load  # noqa: E402
from emgmt.detect.iforest import ClassIsolationForestDetector  # noqa: E402
from emgmt.detect.pipeline import DetectorBundle  # noqa: E402
from emgmt.detect.reasons import save_reason_templates  # noqa: E402
from emgmt.detect.threshold import ThresholdDetector  # noqa: E402
from emgmt.models.baselines import TempRegressionModel, predict_seasonal_mean_4w  # noqa: E402
from emgmt.models.forecaster import ClassForecasterBundle  # noqa: E402

PROC_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"


def _attach_expected_power(
    df: pd.DataFrame,
    class_map: dict[str, str],
    selected_source: dict[str, str],
    seed: int,
) -> pd.DataFrame:
    """Compute M3 expected_w per row using the saved per-class models & baselines."""
    work = df.copy()
    work["load_class"] = work["load_id"].astype(str).map(class_map).astype("category")

    # Compute baselines
    seas = predict_seasonal_mean_4w(work, warmup_weeks=4)
    baselines_art = joblib.load(MODELS_DIR / "baselines.joblib")
    temp_reg: TempRegressionModel = baselines_art["temp_regression"]
    temp_pred = temp_reg.predict(work)

    # Per-class LightGBM predictions for val & test 'ok' rows
    pred_model = pd.Series(np.nan, index=work.index, dtype="float64")
    for cls_name in work["load_class"].cat.categories:
        mpath = MODELS_DIR / f"cubems_class_{cls_name}.joblib"
        if not mpath.exists():
            continue
        bundle: ClassForecasterBundle = joblib.load(mpath)
        mask = (
            (work["load_class"].astype(str) == str(cls_name))
            & (work["quality_flag"].astype(str) == FLAG_OK)
            & (work["split"].isin(["val", "test"]))
        )
        if mask.any():
            pred_model.loc[mask] = bundle.predict(work.loc[mask])

    src = work["load_id"].astype(str).map(selected_source).fillna("seasonal_mean_4w")
    expected_w = np.where(
        src == "model",
        pred_model,
        np.where(src == "temp_regression", temp_pred, seas),
    )
    # Fall back to temp_pred if seasonal warm-up NaN on any edge row
    expected_w = np.where(np.isfinite(expected_w), expected_w, temp_pred)
    work["expected_w"] = np.clip(expected_w, 0.0, None).astype("float32")
    work["selected_pred_w"] = work["expected_w"]
    return work


def _evaluate_injected_events(
    scored_df: pd.DataFrame,
    events_df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Compute per-event detection status and delay, then aggregate per group."""
    alerts_only = scored_df[scored_df["alert_fired"]][
        ["load_id", "bin_end", "rule_fired", "alert_type"]
    ].copy()
    alerts_by_load: dict[str, pd.DatetimeIndex] = {
        str(lid): pd.DatetimeIndex(grp["bin_end"]).sort_values()
        for lid, grp in alerts_only.groupby("load_id", observed=True)
    }

    ev_rows: list[dict[str, Any]] = []
    for _, ev in events_df.iterrows():
        lid = str(ev["load_id"])
        start_ts = pd.Timestamp(ev["start_bin"])
        end_ts = pd.Timestamp(ev["end_bin"])
        window_end = end_ts + pd.Timedelta(minutes=30)  # allow up to 2 bins lag for CUSUM
        ts_idx = alerts_by_load.get(lid)
        if ts_idx is not None:
            hits = ts_idx[(ts_idx >= start_ts) & (ts_idx <= window_end)]
        else:
            hits = pd.DatetimeIndex([])

        detected = len(hits) > 0
        delay_bins = int((hits[0] - start_ts).total_seconds() // 900) if detected else np.nan
        delay_min = float(delay_bins * 15) if detected else np.nan
        ev_rows.append(
            {
                **ev.to_dict(),
                "detected": detected,
                "delay_bins": delay_bins,
                "delay_minutes": delay_min,
            }
        )

    ev_res_df = pd.DataFrame(ev_rows)
    group_summaries: list[dict[str, Any]] = []
    for grp_name, g in ev_res_df.groupby("fault_group"):
        rec = float(g["detected"].mean())
        det_delays = g["delay_bins"].dropna()
        group_summaries.append(
            {
                "scope": f"cubems_injected_{grp_name}",
                "n_events": int(len(g)),
                "detected_events": int(g["detected"].sum()),
                "recall": round(rec, 4),
                "precision": np.nan,
                "false_alarms_per_day": np.nan,
                "mean_delay_bins": (
                    round(float(det_delays.mean()), 2) if len(det_delays) else np.nan
                ),
                "mean_delay_minutes": round(float(det_delays.mean() * 15.0), 1)
                if len(det_delays)
                else np.nan,
                "notes": f"fault types: {sorted(g['fault_type'].unique().tolist())}",
            }
        )

    # Combined injected summary
    all_delays = ev_res_df["delay_bins"].dropna()
    group_summaries.append(
        {
            "scope": "cubems_injected_all",
            "n_events": int(len(ev_res_df)),
            "detected_events": int(ev_res_df["detected"].sum()),
            "recall": round(float(ev_res_df["detected"].mean()), 4),
            "precision": np.nan,
            "false_alarms_per_day": np.nan,
            "mean_delay_bins": round(float(all_delays.mean()), 2) if len(all_delays) else np.nan,
            "mean_delay_minutes": round(float(all_delays.mean() * 15.0), 1)
            if len(all_delays)
            else np.nan,
            "notes": "All synthetic faults combined (Group A + Group B)",
        }
    )
    return ev_res_df, group_summaries


def evaluate_lead1_hourly(seed: int = 42) -> dict[str, Any]:
    """Run threshold + persistence + CUSUM + IForest adapted to LEAD1.0 hourly meters."""
    lead = pd.read_parquet(PROC_DIR / "lead1_hourly_anomalies.parquet")
    lead = lead.sort_values(["building_id", "timestamp"]).copy()
    lead["load_id"] = lead["building_id"].astype(str)
    lead["load_class"] = "lead1_building_hourly"
    lead["bin_end"] = pd.to_datetime(lead["timestamp"])
    lead["quality_flag"] = np.where(lead["mean_power_w"].notna(), FLAG_OK, "missing")
    lead["is_outage"] = False
    lead["outside_temp_c"] = np.nan
    lead["is_weekend"] = lead["bin_end"].dt.day_of_week >= 5
    lead["is_working_hour"] = (~lead["is_weekend"]) & (lead["bin_end"].dt.hour >= 8) & (
        lead["bin_end"].dt.hour < 18
    )

    # Chronological 60/20/20 split across 2016
    ts_min, ts_max = lead["bin_end"].min(), lead["bin_end"].max()
    span = ts_max - ts_min
    tr_end = ts_min + 0.60 * span
    va_end = ts_min + 0.80 * span

    # Seasonal 4-week same-(weekday, hour) baseline (hourly resolution)
    lead["expected_w"] = predict_seasonal_mean_4w(lead, warmup_weeks=4)
    # Fill initial warm-up hours with per-building median on training rows
    tr_medians = (
        lead[(lead["bin_end"] <= tr_end) & (lead["quality_flag"] == FLAG_OK)]
        .groupby("load_id")["mean_power_w"]
        .median()
    )
    lead["expected_w"] = lead["expected_w"].fillna(lead["load_id"].map(tr_medians)).fillna(0.0)

    # Fit threshold detector on clean validation normal rows (anomaly == 0)
    va_clean = lead[
        (lead["bin_end"] > tr_end)
        & (lead["bin_end"] <= va_end)
        & (lead["quality_flag"] == FLAG_OK)
        & (lead["anomaly"] == 0)
    ]
    rated_map = (
        lead[lead["bin_end"] <= tr_end]
        .groupby("load_id")["mean_power_w"]
        .quantile(0.995)
        .fillna(1000.0)
        .to_dict()
    )
    th_det = ThresholdDetector.fit(
        va_clean,
        rated_power_map=rated_map,
        target_fa_per_day=1.5,
        min_samples=20,
        quantile=0.995,
        min_excess_w=250.0,
        min_persistence_bins=2,
    )

    tr_clean = lead[
        (lead["bin_end"] <= tr_end)
        & (lead["quality_flag"] == FLAG_OK)
        & (lead["anomaly"] == 0)
    ]
    ifo_det = ClassIsolationForestDetector.fit(
        tr_clean, va_clean, rated_power_map=rated_map, seed=seed, max_train_per_class=40000
    )
    if not va_clean.empty:
        x_va = ifo_det.imputers_by_class["lead1_building_hourly"].transform(
            ifo_det._extract_matrix(va_clean)
        )
        sc_va = ifo_det.models_by_class["lead1_building_hourly"].decision_function(x_va)
        ifo_det.score_thresholds_by_class["lead1_building_hourly"] = float(
            np.quantile(sc_va, 0.003)
        )

    cusum_det = CusumDetector.fit(
        va_clean, rated_power_map=rated_map, slack_sigma_mult=2.0, limit_slack_mult=8.0
    )

    test_df = lead[(lead["bin_end"] > va_end) & (lead["quality_flag"] == FLAG_OK)].copy()
    th_res = th_det.detect_raw(test_df)
    ifo_res = ifo_det.detect_raw(test_df)
    cus_res = cusum_det.detect(test_df)

    # Also detect sharp downward anomalies (negative spikes/dropouts in LEAD1.0!)
    neg_excess = test_df["expected_w"].to_numpy() - test_df["mean_power_w"].to_numpy()
    downward_flag = neg_excess > th_res["threshold_w"].to_numpy()

    raw_comb = (
        th_res["threshold_flag"]
        | pd.Series(downward_flag, index=test_df.index)
        | ifo_res["iforest_flag"]
        | cus_res["cusum_flag"]
    )
    test_df["_raw"] = raw_comb
    pers_2 = apply_persistence_by_load(test_df, "_raw", min_bins=2).to_numpy()

    y_true = test_df["anomaly"].to_numpy(dtype=int)

    def _prf(pred_bool: np.ndarray) -> tuple[float, float, float]:
        tp = int(((pred_bool) & (y_true == 1)).sum())
        fp = int(((pred_bool) & (y_true == 0)).sum())
        fn = int(((~pred_bool) & (y_true == 1)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        return round(prec, 4), round(rec, 4), round(f1, 4)

    p1, r1, f1_1 = _prf(raw_comb.to_numpy())
    p2, r2, f1_2 = _prf(pers_2)
    return {
        "n_test_hours": int(len(test_df)),
        "n_positive_hours": int((y_true == 1).sum()),
        "precision_1h": p1,
        "recall_1h": r1,
        "f1_1h": f1_1,
        "precision_2h_pers": p2,
        "recall_2h_pers": r2,
        "f1_2h_pers": f1_2,
    }


def main() -> int:
    t0 = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    settings = load_settings(ROOT_DIR / "config" / "settings.yaml")
    reg = load_registry(ROOT_DIR / "config" / "registry.yaml")
    split_bounds = load_split_config(ROOT_DIR / "config" / "split.json")["cu_bems"]
    days_df = pd.read_csv(REPORTS_DIR / "val_test_days.csv")

    class_map = {e.load: e.load_class for e in reg.loads}
    rated_map = {e.load: float(e.rated_power_w) for e in reg.loads}
    selected_source = json.loads((MODELS_DIR / "load_selection.json").read_text(encoding="utf-8"))

    print("=== 1. Loading CU-BEMS features & attaching M3 expected_w ===")
    cb_df = pd.read_parquet(PROC_DIR / "cubems_15min_features.parquet")
    cb_df["split"] = apply_split_from_bounds(cb_df["bin_end"], split_bounds)
    cb_df = _attach_expected_power(cb_df, class_map, selected_source, settings.random_seed)

    val_clean_dates = set(
        days_df[(days_df["split"] == "val") & (days_df["is_clean"])]["date"].astype(str)
    )
    test_clean_dates = set(
        days_df[(days_df["split"] == "test") & (days_df["is_clean"])]["date"].astype(str)
    )

    train_ok = cb_df[(cb_df["split"] == "train") & (cb_df["quality_flag"] == FLAG_OK)].copy()
    val_df = cb_df[cb_df["split"] == "val"].copy()
    val_clean_ok = val_df[
        (val_df["quality_flag"] == FLAG_OK)
        & (val_df["bin_end"].dt.date.astype(str).isin(val_clean_dates))
    ].copy()
    test_df = cb_df[cb_df["split"] == "test"].copy()
    test_df.to_parquet(PROC_DIR / "cubems_test_eval_cache.parquet", engine="pyarrow", index=False)

    print("=== 2. Fitting Threshold, CUSUM, and IsolationForest detectors ===")
    th_det = ThresholdDetector.fit(
        val_clean_ok,
        rated_power_map=rated_map,
        target_fa_per_day=1.5,
        min_samples=30,
        quantile=0.999,
        min_excess_w=250.0,
        min_persistence_bins=2,
    )
    cusum_det = CusumDetector.fit(
        val_clean_ok,
        rated_power_map=rated_map,
        slack_sigma_mult=1.5,
        limit_slack_mult=12.0,
        min_slack_w=150.0,
    )
    ifo_det = ClassIsolationForestDetector.fit(
        train_ok,
        val_clean_ok,
        rated_power_map=rated_map,
        include_occupancy=False,
        seed=settings.random_seed,
    )
    bundle = DetectorBundle(
        threshold_detector=th_det,
        cusum_detector=cusum_det,
        iforest_detector=ifo_det,
        rated_power_map=rated_map,
        has_recorded_occupancy=False,
        min_persistence_bins=2,
        recovery_bins=4,
    )
    joblib.dump(bundle, MODELS_DIR / "detector_bundle.joblib")
    save_reason_templates(MODELS_DIR / "reason_templates.json")
    print(
        f"  Calibrated global_multiplier={th_det.global_multiplier}, "
        f"val_fa_per_day={th_det.val_false_alarms_per_day}"
    )

    print("=== 3. Scoring natural test days (clean vs all test) ===")
    scored_nat, eps_nat = bundle.score_and_classify(test_df)
    eps_nat.to_parquet(REPORTS_DIR / "natural_alerts_test.parquet", engine="pyarrow", index=False)
    eps_nat.to_csv(REPORTS_DIR / "natural_alerts_test.csv", index=False)

    # False alarms per day on clean test days (after-hours / clean check)
    clean_test_df = test_df[test_df["bin_end"].dt.date.astype(str).isin(test_clean_dates)]
    scored_clean, eps_clean = bundle.score_and_classify(clean_test_df)
    n_clean_test_days = max(1, len(test_clean_dates))
    clean_fa_per_day = len(eps_clean) / n_clean_test_days
    clean_threshold_fa_day = (
        len(eps_clean[eps_clean["rule_fired"] == "threshold_exceeded"]) / n_clean_test_days
        if not eps_clean.empty
        else 0.0
    )
    print(
        f"  Clean test days ({n_clean_test_days}): {len(eps_clean)} total episodes "
        f"({clean_fa_per_day:.2f}/day across 120 loads; "
        f"threshold-only={clean_threshold_fa_day:.2f}/day)"
    )

    print("=== 4. Injecting synthetic faults on clean test days & evaluating recall ===")
    th_vals, _ = th_det.lookup_thresholds(test_df)
    th_by_load = (
        pd.DataFrame({"load_id": test_df["load_id"].astype(str), "th": th_vals})
        .groupby("load_id")["th"]
        .median()
        .to_dict()
    )
    inj_df, events_df = generate_injected_faults(
        test_df,
        clean_test_dates=sorted(test_clean_dates),
        rated_power_map=rated_map,
        threshold_by_load=th_by_load,
        seed=settings.random_seed,
    )
    inj_df.to_parquet(PROC_DIR / "cubems_injected_faults.parquet", engine="pyarrow", index=False)
    events_df.to_parquet(PROC_DIR / "cubems_injected_events.parquet", engine="pyarrow", index=False)
    events_df.to_csv(REPORTS_DIR / "injected_events.csv", index=False)

    scored_inj, _eps_inj = bundle.score_and_classify(inj_df)
    ev_res_df, inj_summaries = _evaluate_injected_events(scored_inj, events_df)
    ev_res_df.to_csv(REPORTS_DIR / "injected_event_results.csv", index=False)

    print("=== 5. Evaluating on LEAD1.0 hourly anomalies ===")
    lead_res = evaluate_lead1_hourly(seed=settings.random_seed)

    # Build detection_metrics.csv
    metric_rows: list[dict[str, Any]] = [
        {
            "scope": "cubems_clean_val_days",
            "n_events": int(len(val_clean_dates)),
            "detected_events": int(round(th_det.val_false_alarms_per_day * len(val_clean_dates))),
            "recall": np.nan,
            "precision": np.nan,
            "false_alarms_per_day": th_det.val_false_alarms_per_day,
            "mean_delay_bins": np.nan,
            "mean_delay_minutes": np.nan,
            "notes": (
                f"Calibrated threshold FA/day across 120 loads "
                f"on {len(val_clean_dates)} clean val days"
            ),
        },
        {
            "scope": "cubems_clean_test_days",
            "n_events": n_clean_test_days,
            "detected_events": int(len(eps_clean)),
            "recall": np.nan,
            "precision": np.nan,
            "false_alarms_per_day": round(clean_fa_per_day, 4),
            "mean_delay_bins": np.nan,
            "mean_delay_minutes": np.nan,
            "notes": (
                f"All detector alerts on {n_clean_test_days} clean test days "
                f"(note: includes genuine natural waste/after-hours episodes; "
                f"threshold-only={clean_threshold_fa_day:.2f}/day)"
            ),
        },
    ]
    n_nat_waste = int((eps_nat["waste_label"] == "waste").sum()) if not eps_nat.empty else 0
    n_nat_plaus = (
        int((eps_nat["waste_label"] == "unusual_but_plausible").sum())
        if not eps_nat.empty
        else 0
    )
    n_test_days_all = max(1, int(test_df["bin_end"].dt.date.nunique()))
    metric_rows.extend(
        [
            {
                "scope": "cubems_natural_test_alerts",
                "n_events": int(len(eps_nat)),
                "detected_events": n_nat_waste,
                "recall": np.nan,
                "precision": np.nan,
                "false_alarms_per_day": round(len(eps_nat) / n_test_days_all, 4),
                "mean_delay_bins": np.nan,
                "mean_delay_minutes": np.nan,
                "notes": (
                    f"Natural episodes: total={len(eps_nat)}, "
                    f"waste={n_nat_waste}, "
                    f"unusual_but_plausible={n_nat_plaus}"
                ),
            }
        ]
    )
    metric_rows.extend(inj_summaries)
    metric_rows.extend(
        [
            {
                "scope": "lead1_hourly_2h_persistence",
                "n_events": lead_res["n_positive_hours"],
                "detected_events": int(
                    round(lead_res["recall_2h_pers"] * lead_res["n_positive_hours"])
                ),
                "recall": lead_res["recall_2h_pers"],
                "precision": lead_res["precision_2h_pers"],
                "false_alarms_per_day": np.nan,
                "mean_delay_bins": np.nan,
                "mean_delay_minutes": np.nan,
                "notes": (
                    f"200 buildings hourly test split (2h persistence), "
                    f"F1={lead_res['f1_2h_pers']}"
                ),
            },
            {
                "scope": "lead1_hourly_1h_point",
                "n_events": lead_res["n_positive_hours"],
                "detected_events": int(
                    round(lead_res["recall_1h"] * lead_res["n_positive_hours"])
                ),
                "recall": lead_res["recall_1h"],
                "precision": lead_res["precision_1h"],
                "false_alarms_per_day": np.nan,
                "mean_delay_bins": np.nan,
                "mean_delay_minutes": np.nan,
                "notes": (
                    f"200 buildings hourly test split (1h point + IForest + CUSUM), "
                    f"F1={lead_res['f1_1h']}"
                ),
            },
        ]
    )

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(REPORTS_DIR / "detection_metrics.csv", index=False)

    # Summarize natural alerts & top waste episodes for detection_summary.md
    nat_waste = eps_nat[eps_nat["waste_label"] == "waste"] if not eps_nat.empty else eps_nat
    nat_plaus = (
        eps_nat[eps_nat["waste_label"] == "unusual_but_plausible"]
        if not eps_nat.empty
        else eps_nat
    )
    all_have_reason = (
        bool((eps_nat["reason"].astype(str).str.len() > 0).all())
        if not eps_nat.empty
        else True
    )

    rec_a = float(ev_res_df[ev_res_df["fault_group"] == "group_a_rule_targeted"]["detected"].mean())
    rec_b = float(ev_res_df[ev_res_df["fault_group"] == "group_b_non_rule"]["detected"].mean())
    rec_all = float(ev_res_df["detected"].mean())

    lines = [
        "# M4 Anomaly Detection & Waste Classification Summary",
        "",
        f"- **Target — Clean-Day False Alarms (<= 2.0 / day across 120 loads)**: "
        f"Validation clean-day calibrated rate = **{th_det.val_false_alarms_per_day:.2f}/day**; "
        f"Test clean-day total episode rate = **{clean_fa_per_day:.2f}/day** "
        f"(threshold-only = {clean_threshold_fa_day:.2f}/day).",
        f"- **Target — Injected Fault Recall (>= 80% including Group B non-rule)**: "
        f"Group A (rule-targeted) = **{100.0 * rec_a:.1f}%**, "
        f"Group B (non-rule: stuck-on, slow drift, odd-hours) = **{100.0 * rec_b:.1f}%**, "
        f"Overall = **{100.0 * rec_all:.1f}%**.",
        f"- **Natural Test-Split Alerts (Reported Separately)**: **{len(eps_nat)}** episodes "
        f"(`waste` = **{len(nat_waste)}** actionable, "
        f"`unusual_but_plausible` = **{len(nat_plaus)}** `check this` notices). "
        f"All fired alerts have non-empty templated reasons: **{all_have_reason}**.",
        f"- **LEAD1.0 Hourly Benchmark (200 buildings)**: "
        f"2h-persistence precision=**{lead_res['precision_2h_pers']:.4f}**, "
        f"recall=**{lead_res['recall_2h_pers']:.4f}**; "
        f"1h-point precision=**{lead_res['precision_1h']:.4f}**, "
        f"recall=**{lead_res['recall_1h']:.4f}**.",
        "",
        "## Detection Metrics Table",
        "",
        "| Scope | Events / Days | Detected | Recall | Precision | FA / Day | "
        "Mean Delay (bins / min) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in metrics_df.iterrows():
        rec_s = f"{r['recall']:.3f}" if pd.notna(r["recall"]) else "—"
        prec_s = f"{r['precision']:.3f}" if pd.notna(r["precision"]) else "—"
        fa_s = f"{r['false_alarms_per_day']:.2f}" if pd.notna(r["false_alarms_per_day"]) else "—"
        del_s = (
            f"{r['mean_delay_bins']:.2f} ({r['mean_delay_minutes']:.0f}m)"
            if pd.notna(r["mean_delay_bins"])
            else "—"
        )
        lines.append(
            f"| `{r['scope']}` | {int(r['n_events'])} | {int(r['detected_events'])} | "
            f"{rec_s} | {prec_s} | {fa_s} | {del_s} |"
        )

    if not nat_waste.empty:
        top_waste = nat_waste.sort_values("excess_wh", ascending=False).head(5)
        lines.extend(
            [
                "",
                "## Top Natural Waste Episodes on Test Split (Candidate Hero Cases)",
                "",
                "| Load | Start | Duration (bins) | Excess (Wh) | Rule | Reason |",
                "|---|---|---:|---:|---|---|",
            ]
        )
        for _, w in top_waste.iterrows():
            lines.append(
                f"| `{w['load_id']}` | {w['start_bin']} | {int(w['duration_bins'])} | "
                f"{w['excess_wh']:.0f} | `{w['rule_fired']}` | {w['reason']} |"
            )

    (REPORTS_DIR / "detection_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nCompleted M4 detection evaluation in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
