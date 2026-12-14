"""Unit conversion helpers for power (W, kW) and energy (Wh, kWh).

Hard Rule 1:
- Store power in W and energy in Wh.
- Energy (Wh) = average power (W) * bin length (hours).
- Use kW and kWh only for charts and billing.
"""

from __future__ import annotations

import math
from typing import TypeVar

import numpy as np
import pandas as pd

NumericOrSeries = TypeVar("NumericOrSeries", float, int, np.ndarray, pd.Series)

WATTS_PER_KW = 1000.0
WH_PER_KWH = 1000.0
MINUTES_PER_HOUR = 60.0


def _validate_bin_minutes(bin_minutes: float) -> float:
    """Validate that bin length in minutes is finite and strictly positive."""
    if isinstance(bin_minutes, bool) or not isinstance(bin_minutes, (int, float)):
        raise TypeError(f"bin_minutes must be a number, got {type(bin_minutes).__name__}")
    minutes = float(bin_minutes)
    if not math.isfinite(minutes) or minutes <= 0.0:
        raise ValueError(f"bin_minutes must be finite and > 0, got {bin_minutes}")
    return minutes


def w_to_kw(power_w: NumericOrSeries) -> NumericOrSeries:
    """Convert power from Watts (W) to kilowatts (kW)."""
    return power_w / WATTS_PER_KW  # type: ignore[return-value]


def kw_to_w(power_kw: NumericOrSeries) -> NumericOrSeries:
    """Convert power from kilowatts (kW) to Watts (W)."""
    return power_kw * WATTS_PER_KW  # type: ignore[return-value]


def wh_to_kwh(energy_wh: NumericOrSeries) -> NumericOrSeries:
    """Convert energy from Watt-hours (Wh) to kilowatt-hours (kWh)."""
    return energy_wh / WH_PER_KWH  # type: ignore[return-value]


def kwh_to_wh(energy_kwh: NumericOrSeries) -> NumericOrSeries:
    """Convert energy from kilowatt-hours (kWh) to Watt-hours (Wh)."""
    return energy_kwh * WH_PER_KWH  # type: ignore[return-value]


def power_w_to_energy_wh(
    avg_power_w: NumericOrSeries,
    bin_minutes: float = 15.0,
) -> NumericOrSeries:
    """Convert average power in Watts over a bin into energy in Watt-hours (Wh).

    Energy (Wh) = average power (W) * (bin_minutes / 60.0).
    """
    minutes = _validate_bin_minutes(bin_minutes)
    hours = minutes / MINUTES_PER_HOUR
    return avg_power_w * hours  # type: ignore[return-value]


def energy_wh_to_avg_power_w(
    energy_wh: NumericOrSeries,
    bin_minutes: float = 15.0,
) -> NumericOrSeries:
    """Convert energy in Watt-hours (Wh) over a bin into average power in Watts (W)."""
    minutes = _validate_bin_minutes(bin_minutes)
    hours = minutes / MINUTES_PER_HOUR
    return energy_wh / hours  # type: ignore[return-value]
