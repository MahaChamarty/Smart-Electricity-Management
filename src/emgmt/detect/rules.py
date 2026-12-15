"""Rule-based anomaly detector (M4 Item 7)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from emgmt.detect.filters import apply_persistence_mask


def evaluate_rule_detector(
    df: pd.DataFrame,
    rated_power_map: dict[str, float],
    threshold_w: np.ndarray | None = None,
    has_recorded_occupancy: bool = False,
    stuck_on_min_bins: int = 8,
) -> pd.DataFrame:
    """Evaluate operational rules per bin (persistence applied afterwards).

    Rules respect each load's calibrated excess threshold when provided so normal
    evening ramp-down or scheduled weekend zones do not trigger spurious rule alerts.
    """
    rated = (
        df["load_id"]
        .astype(str)
        .map(lambda k: float(rated_power_map.get(k, 1000.0)))
        .to_numpy(dtype="float64")
    )
    actual = df["mean_power_w"].to_numpy(dtype="float64")
    expected = df["expected_w"].to_numpy(dtype="float64")
    excess = np.maximum(0.0, actual - expected)
    lcls = df["load_class"].astype(str).to_numpy()

    is_work = df["is_working_hour"].fillna(False).to_numpy(dtype=bool)
    is_weekend = df["is_weekend"].fillna(False).to_numpy(dtype=bool)
    is_holiday = df["is_holiday"].fillna(False).to_numpy(dtype=bool)
    hour = df["bin_end"].dt.hour.to_numpy(dtype="int16")
    not_always_on = lcls != "always_on"

    floor_w = np.maximum(0.18 * rated, 400.0)
    base_excess_req = np.maximum(0.15 * rated, 350.0)
    excess_req = (
        np.maximum(base_excess_req, threshold_w) if threshold_w is not None else base_excess_req
    )

    after_hours = (
        not_always_on
        & (~is_work)
        & (~is_weekend)
        & (actual > floor_w)
        & (excess > excess_req)
    )
    weekend_or_holiday = (
        not_always_on
        & (is_weekend | is_holiday)
        & (actual > floor_w)
        & (excess > excess_req)
    )
    overnight_standby = (
        not_always_on
        & (hour < 5)
        & (actual > np.maximum(0.22 * rated, 450.0))
        & (excess > excess_req)
    )

    # Stuck-on load: sustained high unscheduled excess for >= stuck_on_min_bins (e.g. 2h+)
    high_unsched = (
        not_always_on
        & (~is_work)
        & (actual > np.maximum(0.35 * rated, 500.0))
        & (excess > np.maximum(0.20 * rated, excess_req))
    )
    work_tmp = pd.DataFrame(
        {"load_id": df["load_id"], "bin_end": df["bin_end"], "high": high_unsched},
        index=df.index,
    ).sort_values(["load_id", "bin_end"])
    sustained = work_tmp.groupby("load_id", observed=True)["high"].transform(
        lambda s: apply_persistence_mask(s, min_bins=stuck_on_min_bins)
    )
    stuck_on = sustained.reindex(df.index).fillna(False).to_numpy(dtype=bool)

    # Zone co-occurrence: AC and lighting both abnormally active in same (zone, bin_end)
    is_ac = np.isin(lcls, ["ac_cyclic", "ac_inverter"])
    is_light = lcls == "lighting"
    active_for_combo = (
        (actual > np.maximum(0.15 * rated, 300.0))
        & (excess > excess_req * 0.85)
        & (~is_work)
    )
    combo_df = pd.DataFrame(
        {
            "zone": df["zone"].astype(str),
            "bin_end": df["bin_end"],
            "ac_on": is_ac & active_for_combo,
            "light_on": is_light & active_for_combo,
        },
        index=df.index,
    )
    zone_bin = combo_df.groupby(["zone", "bin_end"], as_index=False)[["ac_on", "light_on"]].max()
    zone_bin["combo_on"] = zone_bin["ac_on"] & zone_bin["light_on"]
    combo_merged = combo_df[["zone", "bin_end"]].merge(
        zone_bin[["zone", "bin_end", "combo_on"]], on=["zone", "bin_end"], how="left"
    )
    ac_light_combo = (
        combo_merged["combo_on"].fillna(False).to_numpy(dtype=bool)
        & (is_ac | is_light)
        & active_for_combo
    )

    # Occupancy-count rule (recorded counts on I-BLEND; schedule + demo-only tag on CU-BEMS)
    if has_recorded_occupancy and "occupancy_count" in df.columns:
        occ_vals = pd.to_numeric(df["occupancy_count"], errors="coerce")
        occ_zero = (occ_vals == 0).fillna(False).to_numpy(dtype=bool)
        occ_rule = not_always_on & occ_zero & (actual > floor_w) & (excess > excess_req)
        is_demo_only = np.zeros(len(df), dtype=bool)
    else:
        occ_rule = np.zeros(len(df), dtype=bool)
        is_demo_only = np.zeros(len(df), dtype=bool)

    rule_any = (
        after_hours | weekend_or_holiday | overnight_standby | stuck_on | ac_light_combo | occ_rule
    )
    rule_name = np.where(
        ac_light_combo,
        "ac_and_lighting_unscheduled",
        np.where(
            stuck_on,
            "stuck_on_load",
            np.where(
                overnight_standby,
                "overnight_standby",
                np.where(
                    weekend_or_holiday,
                    "weekend_load",
                    np.where(
                        after_hours,
                        "after_hours_load",
                        np.where(occ_rule, "occupancy_unoccupied_load", "none"),
                    ),
                ),
            ),
        ),
    )

    return pd.DataFrame(
        {
            "rule_flag": rule_any,
            "rule_name": rule_name,
            "is_demo_only_rule": is_demo_only,
        },
        index=df.index,
    )
