"""Supply outage, meter dropout, single-load-off, UPS changeover, and recovery suppression."""

from __future__ import annotations

import numpy as np
import pandas as pd

from emgmt.data.quality import FLAG_MISSING, FLAG_OK


def classify_supply_state_and_recovery(
    df: pd.DataFrame,
    recovery_bins: int = 4,
    time_col: str = "bin_end",
) -> pd.DataFrame:
    """Label outage, meter dropout, single-load off, and post-outage recovery suppression."""
    work = df.sort_values(["load_id", time_col]).copy()
    is_outage = work["is_outage"].fillna(False).to_numpy(dtype=bool)
    qflag = work["quality_flag"].astype(str).to_numpy()
    actual = work["mean_power_w"].to_numpy(dtype="float64")

    # Building-level active count per bin_end to distinguish whole outage vs single load off
    bin_ok_active = (
        work.assign(_act=(qflag == FLAG_OK) & (actual > 10.0))
        .groupby(time_col)["_act"]
        .transform("sum")
        .to_numpy()
    )

    supply_state = np.where(
        is_outage,
        "outage",
        np.where(
            qflag == FLAG_MISSING,
            "meter_dropout",
            np.where(
                (qflag == FLAG_OK) & (actual <= 5.0) & (bin_ok_active >= 1),
                "load_off_or_tripped",
                "normal",
            ),
        ),
    )

    # Recovery window: `recovery_bins` bins immediately following any outage bin
    outage_timeline = (
        work.groupby(time_col, as_index=True)["is_outage"].max().sort_index().astype(bool)
    )
    recovery_timeline = pd.Series(False, index=outage_timeline.index)
    for lag in range(1, recovery_bins + 1):
        recovery_timeline = recovery_timeline | outage_timeline.shift(lag, fill_value=False)
    # Outage bins themselves are already suppressed as outages
    recovery_timeline = recovery_timeline & (~outage_timeline)
    in_recovery = work[time_col].map(recovery_timeline).fillna(False).to_numpy(dtype=bool)

    suppress_alerts = is_outage | in_recovery | (qflag != FLAG_OK)

    res = pd.DataFrame(
        {
            "supply_state": supply_state,
            "in_recovery_window": in_recovery,
            "suppress_alerts": suppress_alerts,
        },
        index=work.index,
    )
    return res.reindex(df.index)


def detect_ups_changeover(
    mains_w: pd.Series,
    ups_w: pd.Series,
    mains_drop_thresh_w: float = 500.0,
    ups_active_thresh_w: float = 500.0,
) -> pd.Series:
    """Detect generator/UPS changeover when mains drops near zero while UPS carries load."""
    mains = pd.to_numeric(mains_w, errors="coerce")
    ups = pd.to_numeric(ups_w, errors="coerce")
    return ((mains <= mains_drop_thresh_w) & (ups >= ups_active_thresh_w)).fillna(False)
