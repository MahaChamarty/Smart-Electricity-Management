"""Persistence filtering and alert episode grouping (M4 Item 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def apply_persistence_mask(flag_series: pd.Series, min_bins: int = 2) -> pd.Series:
    """Keep True only in consecutive runs of length >= min_bins."""
    if min_bins <= 1:
        return flag_series.astype(bool)
    flags = flag_series.fillna(False).astype(bool)
    if not flags.any():
        return flags
    # Group consecutive identical boolean segments
    run_id = (flags != flags.shift(1, fill_value=False)).cumsum()
    run_len = flags.groupby(run_id).transform("sum")
    return flags & (run_len >= min_bins)


def apply_persistence_by_load(
    df: pd.DataFrame,
    flag_col: str,
    group_col: str = "load_id",
    time_col: str = "bin_end",
    min_bins: int = 2,
) -> pd.Series:
    """Apply consecutive-bin persistence per load without crossing load boundaries."""
    if min_bins <= 1:
        return df[flag_col].fillna(False).astype(bool)
    ordered = df.sort_values([group_col, time_col])
    filtered = ordered.groupby(group_col, observed=True)[flag_col].transform(
        lambda s: apply_persistence_mask(s, min_bins=min_bins)
    )
    return filtered.reindex(df.index).fillna(False).astype(bool)


def group_alert_episodes(
    df: pd.DataFrame,
    alert_col: str = "alert_fired",
    group_col: str = "load_id",
    time_col: str = "bin_end",
    bin_minutes: int = 15,
) -> pd.DataFrame:
    """Collapse consecutive alert bins per load into summarized alert episodes."""
    ordered = df.sort_values([group_col, time_col]).copy()
    active = ordered[alert_col].fillna(False).astype(bool)
    if not active.any():
        return pd.DataFrame(
            columns=[
                "episode_id",
                "load_id",
                "building",
                "floor",
                "zone",
                "load_class",
                "start_bin",
                "end_bin",
                "duration_bins",
                "peak_actual_w",
                "expected_at_peak_w",
                "peak_excess_w",
                "excess_wh",
                "alert_type",
                "rule_fired",
                "waste_label",
                "notice_type",
                "action_eligible",
                "counts_toward_savings",
                "is_demo_only",
                "low_confidence",
                "reason",
            ]
        )

    # New episode starts whenever load changes or active transitions False -> True or time gap > bin
    time_diff = ordered.groupby(group_col, observed=True)[time_col].diff()
    expected_step = pd.Timedelta(minutes=bin_minutes)
    is_contiguous = time_diff == expected_step
    new_ep = (~active.shift(1, fill_value=False)) | (~is_contiguous)
    ordered["_ep_num"] = (active & new_ep).cumsum()

    act_df = ordered[active].copy()
    act_df["_excess_w"] = np.maximum(
        0.0, act_df["mean_power_w"].to_numpy() - act_df["expected_w"].to_numpy()
    )
    hours_per_bin = bin_minutes / 60.0

    rows = []
    for ep_id, grp in act_df.groupby("_ep_num", sort=True):
        peak_idx = grp["_excess_w"].idxmax()
        peak_row = grp.loc[peak_idx]
        rows.append(
            {
                "episode_id": f"EP_{int(ep_id):06d}",
                "load_id": str(peak_row["load_id"]),
                "building": str(peak_row.get("building", "")),
                "floor": str(peak_row.get("floor", "")),
                "zone": str(peak_row.get("zone", "")),
                "load_class": str(peak_row.get("load_class", "")),
                "start_bin": grp[time_col].min(),
                "end_bin": grp[time_col].max(),
                "duration_bins": int(len(grp)),
                "peak_actual_w": round(float(peak_row["mean_power_w"]), 2),
                "expected_at_peak_w": round(float(peak_row["expected_w"]), 2),
                "peak_excess_w": round(float(peak_row["_excess_w"]), 2),
                "excess_wh": round(float(grp["_excess_w"].sum() * hours_per_bin), 2),
                "alert_type": str(peak_row.get("alert_type", "residual_anomaly")),
                "rule_fired": str(peak_row.get("rule_fired", "threshold")),
                "waste_label": str(peak_row.get("waste_label", "unusual_but_plausible")),
                "notice_type": str(peak_row.get("notice_type", "check this")),
                "action_eligible": bool(peak_row.get("action_eligible", False)),
                "counts_toward_savings": bool(peak_row.get("counts_toward_savings", False)),
                "is_demo_only": bool(peak_row.get("is_demo_only", False)),
                "low_confidence": bool(peak_row.get("low_confidence", False)),
                "reason": str(peak_row.get("reason", "")),
            }
        )
    return pd.DataFrame(rows)
