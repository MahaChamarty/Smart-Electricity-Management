"""Tests for completed 15-minute bin aggregation and unmetered residual."""

import numpy as np
import pandas as pd
import pytest

from emgmt.data.binning import aggregate_wide_1min_to_15min, compute_unmetered_residual
from emgmt.data.quality import FLAG_MISSING, FLAG_OK, FLAG_SUSPECT
from emgmt.io.ingest import LoadMeta


def test_completed_15min_binning_drops_partial_and_computes_wh() -> None:
    # 20 minutes: 00:00..00:14 (1 complete bin -> bin_end 00:15) + 00:15..00:19 (partial, dropped)
    idx = pd.date_range("2026-01-01 00:00", periods=20, freq="1min", tz="Asia/Bangkok")
    clean_w = pd.DataFrame({"L1": [400.0] * 15 + [800.0] * 5}, index=idx)
    flags = pd.DataFrame({"L1": [FLAG_OK] * 20}, index=idx)
    is_outage = pd.Series(False, index=idx)
    meta = [LoadMeta("B1", "Floor1", "Floor1_z1", "L1", "ac", "z1_AC1(kW)")]

    res = aggregate_wide_1min_to_15min(clean_w, flags, is_outage, meta, min_ok_minutes=12)
    assert len(res) == 1
    row = res.iloc[0]
    assert row["bin_end"] == pd.Timestamp("2026-01-01 00:15", tz="Asia/Bangkok")
    assert row["mean_power_w"] == pytest.approx(400.0)
    assert row["peak_power_w"] == pytest.approx(400.0)
    assert row["energy_wh"] == pytest.approx(100.0)
    assert row["quality_flag"] == FLAG_OK


def test_1min_spike_filtered_out_when_sufficient_ok_minutes() -> None:
    idx = pd.date_range("2026-01-01 00:00", periods=15, freq="1min", tz="Asia/Bangkok")
    vals = [400.0] * 14 + [np.nan]
    flgs = [FLAG_OK] * 14 + [FLAG_SUSPECT]
    clean_w = pd.DataFrame({"L1": vals}, index=idx)
    flags = pd.DataFrame({"L1": flgs}, index=idx)
    is_outage = pd.Series(False, index=idx)
    meta = [LoadMeta("B1", "Floor1", "Floor1_z1", "L1", "lighting", "z1_Light(kW)")]

    res = aggregate_wide_1min_to_15min(clean_w, flags, is_outage, meta, min_ok_minutes=12)
    assert res.iloc[0]["quality_flag"] == FLAG_OK
    assert res.iloc[0]["mean_power_w"] == pytest.approx(400.0)
    assert res.iloc[0]["suspect_minutes"] == 1


def test_too_many_missing_minutes_flags_bin_missing() -> None:
    idx = pd.date_range("2026-01-01 00:00", periods=15, freq="1min", tz="Asia/Bangkok")
    vals = [400.0] * 5 + [np.nan] * 10
    flgs = [FLAG_OK] * 5 + [FLAG_MISSING] * 10
    clean_w = pd.DataFrame({"L1": vals}, index=idx)
    flags = pd.DataFrame({"L1": flgs}, index=idx)
    is_outage = pd.Series(False, index=idx)
    meta = [LoadMeta("B1", "Floor1", "Floor1_z1", "L1", "plug", "z1_Plug(kW)")]

    res = aggregate_wide_1min_to_15min(clean_w, flags, is_outage, meta, min_ok_minutes=12)
    assert res.iloc[0]["quality_flag"] == FLAG_MISSING
    assert np.isnan(res.iloc[0]["mean_power_w"])


def test_unmetered_residual_w_and_wh() -> None:
    idx = pd.date_range("2026-01-01 00:15", periods=2, freq="15min", tz="Asia/Kolkata")
    main_w = pd.Series([1000.0, 1200.0], index=idx)
    metered_w = pd.Series([600.0, 800.0], index=idx)
    res = compute_unmetered_residual(main_w, metered_w, bin_minutes=15)
    assert res["unmetered_residual_w"].tolist() == pytest.approx([400.0, 400.0])
    assert res["unmetered_residual_wh"].tolist() == pytest.approx([100.0, 100.0])
