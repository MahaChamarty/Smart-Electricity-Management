"""Unit tests for power and energy unit conversions (Hard Rule 1)."""

import numpy as np
import pandas as pd
import pytest

from emgmt.units import (
    energy_wh_to_avg_power_w,
    kw_to_w,
    kwh_to_wh,
    power_w_to_energy_wh,
    w_to_kw,
    wh_to_kwh,
)


def test_400w_15min_bin_is_100wh() -> None:
    assert power_w_to_energy_wh(400.0, bin_minutes=15) == pytest.approx(100.0)


def test_power_to_energy_other_bins() -> None:
    assert power_w_to_energy_wh(1000.0, bin_minutes=60) == pytest.approx(1000.0)
    assert power_w_to_energy_wh(1200.0, bin_minutes=1) == pytest.approx(20.0)
    assert power_w_to_energy_wh(0.0, bin_minutes=15) == pytest.approx(0.0)


def test_energy_to_avg_power_roundtrip() -> None:
    energy = power_w_to_energy_wh(650.0, bin_minutes=15)
    assert energy_wh_to_avg_power_w(energy, bin_minutes=15) == pytest.approx(650.0)


def test_w_kw_and_wh_kwh_conversions() -> None:
    assert w_to_kw(2500.0) == pytest.approx(2.5)
    assert kw_to_w(2.5) == pytest.approx(2500.0)
    assert wh_to_kwh(1500.0) == pytest.approx(1.5)
    assert kwh_to_wh(1.5) == pytest.approx(1500.0)


def test_vectorized_series_and_array_conversions() -> None:
    series = pd.Series([0.0, 400.0, 800.0])
    result_series = power_w_to_energy_wh(series, bin_minutes=15)
    pd.testing.assert_series_equal(result_series, pd.Series([0.0, 100.0, 200.0]))

    arr = np.array([400.0, 1200.0])
    np.testing.assert_allclose(power_w_to_energy_wh(arr, bin_minutes=15), [100.0, 300.0])


@pytest.mark.parametrize("bad_minutes", [0, -15, float("nan"), float("inf")])
def test_invalid_bin_minutes_raises(bad_minutes: float) -> None:
    with pytest.raises(ValueError):
        power_w_to_energy_wh(400.0, bin_minutes=bad_minutes)
    with pytest.raises(ValueError):
        energy_wh_to_avg_power_w(100.0, bin_minutes=bad_minutes)


def test_dataset_ingest_unit_normalizations() -> None:
    # CU-BEMS reports 1-min kW -> stored as W; 15-min mean W -> Wh
    cubems_kw = pd.Series([1.5, 2.0])
    cubems_w = kw_to_w(cubems_kw)
    pd.testing.assert_series_equal(cubems_w, pd.Series([1500.0, 2000.0]))
    assert power_w_to_energy_wh(float(cubems_w.mean()), bin_minutes=15) == pytest.approx(437.5)

    # BDG2 / LEAD1.0 report hourly kWh -> stored as Wh and hourly average W
    hourly_kwh = 12.5
    energy_wh = kwh_to_wh(hourly_kwh)
    assert energy_wh == pytest.approx(12500.0)
    assert energy_wh_to_avg_power_w(energy_wh, bin_minutes=60) == pytest.approx(12500.0)
