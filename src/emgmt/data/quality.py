"""Data quality flagging, outage separation, and display-only short-gap filling.

Hard Rule 4:
- Every reading carries a quality flag: ok, filled, suspect, missing.
- Duplicates removed; short gaps (up to 2 bins) filled for display only.
- Outages (whole building zero or missing) separated from meter dropouts.
- Training, thresholds, and detection use only 'ok' readings.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FLAG_OK = "ok"
FLAG_FILLED = "filled"
FLAG_SUSPECT = "suspect"
FLAG_MISSING = "missing"


@dataclass(frozen=True)
class LoadQualityThreshold:
    """Training-fitted thresholds for one load (no val/test leakage)."""

    load_id: str
    rated_power_w: float
    suspect_upper_w: float


def fit_load_quality_thresholds(
    train_power_w: pd.DataFrame,
    upper_multiplier: float = 2.5,
    min_ceiling_w: float = 5000.0,
) -> dict[str, LoadQualityThreshold]:
    """Fit rated power and suspect upper ceiling using ONLY training-split data."""
    thresholds: dict[str, LoadQualityThreshold] = {}
    for col in train_power_w.columns:
        s = pd.to_numeric(train_power_w[col], errors="coerce")
        nonneg = s[(s >= 0.0) & np.isfinite(s)]
        if nonneg.empty:
            thresholds[col] = LoadQualityThreshold(
                load_id=col, rated_power_w=0.0, suspect_upper_w=min_ceiling_w
            )
            continue
        p999 = float(nonneg.quantile(0.999))
        ceiling = max(upper_multiplier * p999, min_ceiling_w)
        ok_train = nonneg[nonneg <= ceiling]
        rated = float(ok_train.max()) if not ok_train.empty else float(nonneg.max())
        thresholds[col] = LoadQualityThreshold(
            load_id=col,
            rated_power_w=round(rated, 2),
            suspect_upper_w=round(ceiling, 2),
        )
    return thresholds


def detect_flatline_mask(
    series: pd.Series,
    min_run_length: int = 120,
    min_nonzero_w: float = 10.0,
) -> pd.Series:
    """Flag long exact flat-lines (stuck non-zero sensor) as suspect."""
    if min_run_length <= 1:
        raise ValueError("min_run_length must be > 1")
    finite_mask = series.notna() & (series > min_nonzero_w)
    # Identify runs of consecutive identical values where value > min_nonzero_w
    changed = (
        (series != series.shift(1))
        | (~finite_mask)
        | (~finite_mask.shift(1, fill_value=False))
    )
    run_id = changed.cumsum()
    run_lengths = run_id.groupby(run_id).transform("size")
    return finite_mask & (run_lengths >= min_run_length)


def detect_whole_building_outages(
    power_w_df: pd.DataFrame,
    zero_or_missing_fraction: float = 0.99,
) -> pd.Series:
    """Identify timestamps where the entire building is zero or missing (outage)."""
    zero_or_na = power_w_df.isna() | (power_w_df == 0.0)
    frac = zero_or_na.mean(axis=1)
    return (frac >= zero_or_missing_fraction).rename("is_outage")


def flag_and_clean_wide_series(
    power_w_df: pd.DataFrame,
    thresholds: dict[str, LoadQualityThreshold],
    freq: str = "1min",
    flatline_min_bins: int = 120,
    max_display_fill_bins: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    """Flag quality and build clean + display-only DataFrames for a regular time grid.

    Returns:
        clean_w: DataFrame with NaN wherever quality_flag != 'ok' (used for training/binning)
        flags: DataFrame of primary quality flags ('ok', 'suspect', 'missing')
        display_w: DataFrame with short gaps (<= max_display_fill_bins) linearly filled
        display_flags: DataFrame with 'filled' marked for display-filled gaps
        is_outage: Boolean Series marking whole-building outages
    """
    df = power_w_df[~power_w_df.index.duplicated(keep="first")].sort_index()
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq=freq, tz=df.index.tz)
    df = df.reindex(full_idx)
    df.index.name = "timestamp"

    is_outage = detect_whole_building_outages(df)

    clean_cols: dict[str, pd.Series] = {}
    flag_cols: dict[str, pd.Series] = {}
    disp_cols: dict[str, pd.Series] = {}
    disp_flag_cols: dict[str, pd.Series] = {}

    for col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce").astype("float64")
        thresh = thresholds[col]

        is_missing = s.isna()
        is_neg = s < 0.0
        is_over = s > thresh.suspect_upper_w
        is_flat = detect_flatline_mask(s, min_run_length=flatline_min_bins)
        is_suspect = (~is_missing) & (is_neg | is_over | is_flat)

        qflag = np.where(is_missing, FLAG_MISSING, np.where(is_suspect, FLAG_SUSPECT, FLAG_OK))
        qflag_s = pd.Series(qflag, index=full_idx, dtype="object")

        clean_s = s.where(qflag_s == FLAG_OK, np.nan)

        # Display-only fill for short missing gaps (<= max_display_fill_bins consecutive NaNs)
        disp_s = clean_s.copy()
        disp_flag_s = qflag_s.copy()
        if max_display_fill_bins > 0 and is_missing.any():
            # Find missing-gap run lengths strictly bounded by valid 'ok' readings
            miss_group = (~is_missing).cumsum()
            gap_len = is_missing.groupby(miss_group).transform("sum")
            interp = clean_s.interpolate(
                method="linear", limit=max_display_fill_bins, limit_area="inside"
            )
            short_gap_filled = is_missing & (gap_len <= max_display_fill_bins) & interp.notna()
            disp_s = disp_s.where(~short_gap_filled, interp)
            disp_flag_s = disp_flag_s.where(~short_gap_filled, FLAG_FILLED)

        clean_cols[col] = clean_s
        flag_cols[col] = qflag_s
        disp_cols[col] = disp_s
        disp_flag_cols[col] = disp_flag_s

    return (
        pd.DataFrame(clean_cols, index=full_idx),
        pd.DataFrame(flag_cols, index=full_idx),
        pd.DataFrame(disp_cols, index=full_idx),
        pd.DataFrame(disp_flag_cols, index=full_idx),
        is_outage,
    )


def fill_short_gaps_for_display(
    values: pd.Series,
    quality_flags: pd.Series,
    max_gap_bins: int = 2,
) -> tuple[pd.Series, pd.Series]:
    """Fill missing gaps of at most `max_gap_bins` consecutive bins for display only."""
    is_missing = quality_flags == FLAG_MISSING
    if max_gap_bins <= 0 or not is_missing.any():
        return values.copy(), quality_flags.copy()

    miss_group = (~is_missing).cumsum()
    gap_len = is_missing.groupby(miss_group).transform("sum")
    ok_only = values.where(quality_flags == FLAG_OK, np.nan)
    interp = ok_only.interpolate(method="linear", limit=max_gap_bins, limit_area="inside")
    filled_mask = is_missing & (gap_len <= max_gap_bins) & interp.notna()

    disp_vals = values.where(~filled_mask, interp)
    disp_flags = quality_flags.where(~filled_mask, FLAG_FILLED)
    return disp_vals, disp_flags
