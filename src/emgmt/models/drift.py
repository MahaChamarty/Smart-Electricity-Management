"""Model drift monitoring: rolling 7-day WAPE, feature PSI, and retrain triggers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from emgmt.models.metrics import wape


@dataclass(frozen=True)
class DriftReport:
    """Drift assessment summary for one load or model."""

    load_id: str
    val_wape: float
    latest_7d_wape: float
    sustained_high_error_days: int
    max_psi: float
    psi_by_feature: dict[str, float]
    alert_rate_ratio: float
    repeated_expected_count: int
    triggers: list[str]
    needs_retrain: bool


def compute_psi(
    expected: np.ndarray | pd.Series,
    actual: np.ndarray | pd.Series,
    n_bins: int = 10,
) -> float:
    """Compute Population Stability Index between expected (train) and actual distributions."""
    exp = np.asarray(expected, dtype="float64")
    act = np.asarray(actual, dtype="float64")
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) < 20 or len(act) < 20:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    eps = 1e-6
    exp_pct = np.maximum(exp_counts / max(len(exp), 1), eps)
    act_pct = np.maximum(act_counts / max(len(act), 1), eps)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return max(0.0, psi)


def compute_rolling_daily_7d_wape(
    df: pd.DataFrame,
    time_col: str = "bin_end",
    actual_col: str = "mean_power_w",
    pred_col: str = "pred_w",
) -> pd.DataFrame:
    """Compute daily-indexed rolling 7-day WAPE over completed predictions."""
    work = df[[time_col, actual_col, pred_col]].dropna().copy()
    if work.empty:
        return pd.DataFrame(columns=["date", "rolling_7d_wape"])
    work["date"] = pd.to_datetime(work[time_col]).dt.date
    work["abs_err"] = np.abs(work[actual_col] - work[pred_col])
    work["abs_y"] = np.abs(work[actual_col])

    daily = (
        work.groupby("date", as_index=False)[["abs_err", "abs_y"]]
        .sum()
        .sort_values("date")
    )
    roll_err = daily["abs_err"].rolling(7, min_periods=1).sum()
    roll_y = daily["abs_y"].rolling(7, min_periods=1).sum()
    daily["rolling_7d_wape"] = np.where(roll_y > 1e-9, roll_err / roll_y, 0.0)
    return daily[["date", "rolling_7d_wape"]]


def evaluate_drift(
    load_id: str,
    val_wape: float,
    recent_df: pd.DataFrame,
    expected_features_df: pd.DataFrame,
    actual_features_df: pd.DataFrame,
    feature_cols: list[str],
    baseline_alert_rate: float = 0.02,
    current_alert_rate: float = 0.02,
    repeated_expected_count: int = 0,
    wape_ratio_threshold: float = 1.5,
    sustained_days_required: int = 7,
    min_repeated_expected: int = 3,
) -> DriftReport:
    """Evaluate drift conditions and determine whether retraining is triggered."""
    daily_wape = compute_rolling_daily_7d_wape(recent_df)
    if daily_wape.empty:
        latest_wape = float("nan")
        sustained_days = 0
    else:
        latest_wape = float(daily_wape["rolling_7d_wape"].iloc[-1])
        threshold = max(val_wape, 1e-4) * wape_ratio_threshold
        above = (daily_wape["rolling_7d_wape"] > threshold).to_numpy()
        # Count trailing consecutive days where rolling 7-day WAPE exceeds 1.5x val WAPE
        sustained_days = 0
        for flag in reversed(above):
            if flag:
                sustained_days += 1
            else:
                break

    psi_by_feat: dict[str, float] = {}
    for col in feature_cols:
        if col in expected_features_df.columns and col in actual_features_df.columns:
            psi_by_feat[col] = round(
                compute_psi(expected_features_df[col], actual_features_df[col]), 4
            )
    max_psi = max(psi_by_feat.values(), default=0.0)

    alert_ratio = (
        current_alert_rate / baseline_alert_rate if baseline_alert_rate > 1e-9 else 1.0
    )

    triggers: list[str] = []
    if sustained_days >= sustained_days_required:
        triggers.append(
            f"rolling_7d_wape>{wape_ratio_threshold}x_val_for_{sustained_days}_days"
        )
    if alert_ratio >= 2.0:
        triggers.append(f"alert_rate_doubled ({alert_ratio:.2f}x)")
    if repeated_expected_count >= min_repeated_expected:
        triggers.append(f"repeated_expected_alert ({repeated_expected_count})")

    return DriftReport(
        load_id=load_id,
        val_wape=float(val_wape),
        latest_7d_wape=latest_wape,
        sustained_high_error_days=sustained_days,
        max_psi=float(max_psi),
        psi_by_feature=psi_by_feat,
        alert_rate_ratio=float(alert_ratio),
        repeated_expected_count=int(repeated_expected_count),
        triggers=triggers,
        needs_retrain=len(triggers) > 0,
    )


def build_drift_summary_table(
    test_df: pd.DataFrame,
    val_wape_by_load: dict[str, float],
    train_df: pd.DataFrame,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Compute drift metrics across all loads on the test window."""
    records: list[dict[str, Any]] = []
    for lid, grp in test_df.groupby("load_id", observed=True):
        key = str(lid)
        tr_grp = train_df[train_df["load_id"].astype(str) == key]
        rep = evaluate_drift(
            load_id=key,
            val_wape=val_wape_by_load.get(key, wape(grp["mean_power_w"], grp["pred_w"])),
            recent_df=grp,
            expected_features_df=tr_grp,
            actual_features_df=grp,
            feature_cols=feature_cols,
        )
        records.append(
            {
                "load_id": rep.load_id,
                "val_wape": round(rep.val_wape, 4),
                "latest_7d_wape": round(rep.latest_7d_wape, 4),
                "sustained_high_error_days": rep.sustained_high_error_days,
                "max_psi": round(rep.max_psi, 4),
                "needs_retrain": rep.needs_retrain,
                "triggers": "; ".join(rep.triggers),
            }
        )
    return pd.DataFrame(records)
