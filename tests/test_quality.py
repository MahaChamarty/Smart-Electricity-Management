"""Tests for data quality flagging, outage separation, and display-only gap filling."""

import numpy as np
import pandas as pd

from emgmt.data.quality import (
    FLAG_FILLED,
    FLAG_MISSING,
    FLAG_OK,
    FLAG_SUSPECT,
    fit_load_quality_thresholds,
    flag_and_clean_wide_series,
)


def test_quality_flags_suspect_missing_outage_and_display_fill() -> None:
    idx = pd.date_range("2026-01-01 00:00", periods=10, freq="1min", tz="Asia/Bangkok")
    df = pd.DataFrame(
        {
            "load_a": [100.0, 200.0, np.nan, 400.0, -50.0, 99999.0, 300.0, np.nan, np.nan, np.nan],
            "load_b": [500.0, 510.0, 520.0, 530.0, 540.0, 550.0, 560.0, 570.0, 580.0, 590.0],
        },
        index=idx,
    )
    thresholds = fit_load_quality_thresholds(
        df.iloc[:4], upper_multiplier=2.5, min_ceiling_w=5000.0
    )
    clean_w, flags, disp_w, disp_flags, is_outage = flag_and_clean_wide_series(
        df, thresholds, freq="1min", flatline_min_bins=120, max_display_fill_bins=2
    )

    assert flags.loc[idx[0], "load_a"] == FLAG_OK
    assert flags.loc[idx[2], "load_a"] == FLAG_MISSING
    assert flags.loc[idx[4], "load_a"] == FLAG_SUSPECT  # negative
    assert flags.loc[idx[5], "load_a"] == FLAG_SUSPECT  # over ceiling
    assert flags.loc[idx[7], "load_a"] == FLAG_MISSING  # 3-bin gap

    # Short 1-bin gap at idx[2] is filled ONLY in display_w / display_flags, NOT in clean_w / flags
    assert np.isnan(clean_w.loc[idx[2], "load_a"])
    assert disp_flags.loc[idx[2], "load_a"] == FLAG_FILLED
    assert disp_w.loc[idx[2], "load_a"] == 300.0

    # Long 3-bin gap at idx[7..9] stays missing even in display
    assert disp_flags.loc[idx[7], "load_a"] == FLAG_MISSING
    assert np.isnan(disp_w.loc[idx[7], "load_a"])

    # load_b is active, so load_a dropouts are NOT building outages
    assert not is_outage.any()


def test_long_exact_flatline_flagged_suspect_and_outage_separated() -> None:
    idx = pd.date_range("2026-01-01 00:00", periods=15, freq="1min", tz="Asia/Bangkok")
    df = pd.DataFrame(
        {
            "load_a": [250.0] * 10 + [0.0] * 5,
            "load_b": [300.0, 310.0, 320.0, 330.0, 340.0, 350.0, 360.0, 370.0, 380.0, 390.0]
            + [0.0] * 5,
        },
        index=idx,
    )
    thresholds = fit_load_quality_thresholds(df)
    clean_w, flags, _disp_w, _disp_flags, is_outage = flag_and_clean_wide_series(
        df, thresholds, freq="1min", flatline_min_bins=6, max_display_fill_bins=2
    )
    assert (flags.iloc[:10]["load_a"] == FLAG_SUSPECT).all()
    assert clean_w.iloc[:10]["load_a"].isna().all()
    # Last 5 minutes have both loads at 0 -> whole-building outage
    assert not is_outage.iloc[:10].any()
    assert is_outage.iloc[10:].all()
