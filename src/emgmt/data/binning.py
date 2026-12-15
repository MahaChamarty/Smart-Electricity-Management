"""Completed 15-minute bin aggregation and unmetered residual calculation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from emgmt.data.quality import (
    FLAG_MISSING,
    FLAG_OK,
    FLAG_SUSPECT,
    fill_short_gaps_for_display,
)
from emgmt.io.ingest import LoadMeta
from emgmt.units import power_w_to_energy_wh


def aggregate_wide_1min_to_15min(
    clean_w: pd.DataFrame,
    flags_1min: pd.DataFrame,
    is_outage_1min: pd.Series,
    loads_meta: list[LoadMeta],
    min_ok_minutes: int = 12,
    bin_minutes: int = 15,
    max_display_fill_bins: int = 2,
) -> pd.DataFrame:
    """Aggregate 1-minute quality-flagged power (W) into completed 15-minute bins.

    A 15-minute bin ending at `bin_end` covers [bin_end - 15min, bin_end).
    Only completed bins (all 15 minute slots present on the grid) are returned.
    Energy (Wh) = mean_power_w * (bin_minutes / 60).
    """
    if bin_minutes != 15:
        raise ValueError("Only 15-minute bins are supported by Hard Rule 2")

    freq = "15min"
    meta_by_load = {m.load: m for m in loads_meta}

    # Count slots in each 15-min window to drop incomplete partial boundary bins
    slot_counts = (
        pd.Series(1, index=clean_w.index)
        .resample(freq, closed="left", label="right")
        .sum()
    )
    complete_bins = slot_counts[slot_counts == bin_minutes].index

    ok_mask = flags_1min == FLAG_OK
    suspect_mask = flags_1min == FLAG_SUSPECT
    missing_mask = flags_1min == FLAG_MISSING

    mean_w_wide = (
        clean_w.resample(freq, closed="left", label="right").mean().reindex(complete_bins)
    )
    peak_w_wide = (
        clean_w.resample(freq, closed="left", label="right").max().reindex(complete_bins)
    )
    ok_counts = (
        ok_mask.astype("int16")
        .resample(freq, closed="left", label="right")
        .sum()
        .reindex(complete_bins)
    )
    suspect_counts = (
        suspect_mask.astype("int16")
        .resample(freq, closed="left", label="right")
        .sum()
        .reindex(complete_bins)
    )
    missing_counts = (
        missing_mask.astype("int16")
        .resample(freq, closed="left", label="right")
        .sum()
        .reindex(complete_bins)
    )
    outage_15 = (
        is_outage_1min.astype("int16")
        .resample(freq, closed="left", label="right")
        .sum()
        .reindex(complete_bins)
        >= min_ok_minutes
    )

    records: list[pd.DataFrame] = []
    for col in clean_w.columns:
        meta = meta_by_load[col]
        ok_c = ok_counts[col]
        sus_c = suspect_counts[col]
        mis_c = missing_counts[col]

        is_ok_bin = ok_c >= min_ok_minutes
        is_suspect_bin = (~is_ok_bin) & (sus_c > mis_c)
        qflag = pd.Series(
            np.where(is_ok_bin, FLAG_OK, np.where(is_suspect_bin, FLAG_SUSPECT, FLAG_MISSING)),
            index=complete_bins,
            dtype="object",
        )
        mean_w = mean_w_wide[col].where(qflag == FLAG_OK, np.nan)
        peak_w = peak_w_wide[col].where(qflag == FLAG_OK, np.nan)
        energy_wh = power_w_to_energy_wh(mean_w, bin_minutes=bin_minutes)

        disp_w, disp_flag = fill_short_gaps_for_display(
            mean_w, qflag, max_gap_bins=max_display_fill_bins
        )
        disp_wh = power_w_to_energy_wh(disp_w, bin_minutes=bin_minutes)

        part = pd.DataFrame(
            {
                "bin_end": complete_bins,
                "building": meta.building,
                "floor": meta.floor,
                "zone": meta.zone,
                "load_id": meta.load,
                "load_class": meta.load_class,
                "mean_power_w": mean_w.astype("float32").to_numpy(),
                "peak_power_w": peak_w.astype("float32").to_numpy(),
                "energy_wh": energy_wh.astype("float32").to_numpy(),
                "mean_power_w_display": disp_w.astype("float32").to_numpy(),
                "energy_wh_display": disp_wh.astype("float32").to_numpy(),
                "ok_minutes": ok_c.astype("int8").to_numpy(),
                "suspect_minutes": sus_c.astype("int8").to_numpy(),
                "missing_minutes": mis_c.astype("int8").to_numpy(),
                "quality_flag": qflag.to_numpy(),
                "display_flag": disp_flag.to_numpy(),
                "is_outage": outage_15.to_numpy(),
            }
        )
        records.append(part)

    out = pd.concat(records, ignore_index=True)
    cat_cols = (
        "building",
        "floor",
        "zone",
        "load_id",
        "load_class",
        "quality_flag",
        "display_flag",
    )
    for cat_col in cat_cols:
        out[cat_col] = out[cat_col].astype("category")
    return out


def compute_unmetered_residual(
    building_total_w: pd.Series,
    metered_sum_w: pd.Series,
    bin_minutes: int = 15,
) -> pd.DataFrame:
    """Compute unmetered residual power (W) and energy (Wh) when a main meter exists."""
    aligned = pd.DataFrame(
        {
            "main_meter_w": building_total_w,
            "metered_sum_w": metered_sum_w,
        }
    )
    aligned["unmetered_residual_w"] = aligned["main_meter_w"] - aligned["metered_sum_w"]
    aligned["unmetered_residual_wh"] = power_w_to_energy_wh(
        aligned["unmetered_residual_w"], bin_minutes=bin_minutes
    )
    return aligned
