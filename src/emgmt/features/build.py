"""Chronological 60/20/20 splitting and strictly leak-free feature engineering.

Hard Rules 2, 3, and 8:
- Split chronologically (approx 60/20/20); never random.
- Lags come strictly from earlier bins; rolling windows exclude the current bin.
- Flagged or not-ok intervals are excluded from lag/rolling features.
- Other loads' same-time states are never predictors.
- Indoor temperature is used only as an earlier-bin (lagged) value.
- Recorded occupancy counts are included only where real recorded counts exist.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from emgmt.data.quality import FLAG_OK


def assign_chronological_split(
    bin_ends: pd.Series,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    test_frac: float = 0.20,
) -> tuple[pd.Series, dict[str, pd.Timestamp]]:
    """Assign chronological 'train' / 'val' / 'test' split labels based on bin_end."""
    if not np.isclose(train_frac + val_frac + test_frac, 1.0, atol=1e-6):
        raise ValueError("Split fractions must sum to 1.0")
    unique_ts = pd.Index(sorted(pd.unique(bin_ends)))
    n = len(unique_ts)
    if n < 3:
        raise ValueError("Need at least 3 distinct timestamps for train/val/test split")
    train_end_idx = max(0, int(n * train_frac) - 1)
    val_end_idx = max(train_end_idx + 1, int(n * (train_frac + val_frac)) - 1)
    val_end_idx = min(val_end_idx, n - 2)

    train_cutoff = pd.Timestamp(unique_ts[train_end_idx])
    val_cutoff = pd.Timestamp(unique_ts[val_end_idx])

    split = np.where(
        bin_ends <= train_cutoff,
        "train",
        np.where(bin_ends <= val_cutoff, "val", "test"),
    )
    cutoffs = {
        "train_start": pd.Timestamp(unique_ts[0]),
        "train_end": train_cutoff,
        "val_end": val_cutoff,
        "test_end": pd.Timestamp(unique_ts[-1]),
    }
    return pd.Series(split, index=bin_ends.index, dtype="object"), cutoffs


def build_lag_and_rolling_features(
    df: pd.DataFrame,
    group_col: str = "load_id",
    time_col: str = "bin_end",
    value_col: str = "mean_power_w",
    flag_col: str = "quality_flag",
) -> pd.DataFrame:
    """Add leak-free lag and rolling features using ONLY earlier 'ok' intervals."""
    out = df.sort_values([group_col, time_col]).copy()
    ok_vals = out[value_col].where(out[flag_col].astype(str) == FLAG_OK, np.nan).astype("float32")
    out["_ok_w_tmp"] = ok_vals

    grp = out.groupby(group_col, observed=True)["_ok_w_tmp"]
    out["lag_1_w"] = grp.shift(1).astype("float32")
    out["lag_4_w"] = grp.shift(4).astype("float32")
    out["lag_96_w"] = grp.shift(96).astype("float32")
    out["lag_672_w"] = grp.shift(672).astype("float32")

    out["roll_mean_4_w"] = (
        grp.transform(lambda s: s.shift(1).rolling(4, min_periods=2).mean()).astype("float32")
    )
    out["roll_mean_96_w"] = (
        grp.transform(lambda s: s.shift(1).rolling(96, min_periods=24).mean()).astype("float32")
    )
    out = out.drop(columns=["_ok_w_tmp"])
    return out


def prepare_lagged_zone_indoor_temp(sensors_1min_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 1-min indoor zone temperature to 15-min bins and shift by 1 bin (lagged)."""
    temp_cols = [c for c in sensors_1min_df.columns if c.endswith("_temp_c")]
    if not temp_cols:
        return pd.DataFrame(columns=["zone", "bin_end", "indoor_temp_lag1_c"])

    temp_15 = (
        sensors_1min_df[temp_cols]
        .resample("15min", closed="left", label="right")
        .mean()
    )
    records: list[pd.DataFrame] = []
    for col in temp_cols:
        zone = col.replace("_temp_c", "")
        lagged = temp_15[col].shift(1).astype("float32")
        records.append(
            pd.DataFrame(
                {
                    "zone": zone,
                    "bin_end": temp_15.index,
                    "indoor_temp_lag1_c": lagged.to_numpy(),
                }
            )
        )
    return pd.concat(records, ignore_index=True)


def build_cubems_feature_table(
    bins_15m: pd.DataFrame,
    weather_hourly: pd.DataFrame,
    indoor_temp_lagged: pd.DataFrame,
    schedule_df: pd.DataFrame,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    test_frac: float = 0.20,
) -> tuple[pd.DataFrame, dict[str, pd.Timestamp]]:
    """Assemble the leak-free CU-BEMS 15-minute feature table."""
    df = bins_15m.copy()
    split_s, cutoffs = assign_chronological_split(
        df["bin_end"], train_frac=train_frac, val_frac=val_frac, test_frac=test_frac
    )
    df["split"] = split_s.astype("category")

    # Calendar features from bin_end (Asia/Bangkok)
    df["hour"] = df["bin_end"].dt.hour.astype("int8")
    df["minute_of_day"] = (df["bin_end"].dt.hour * 60 + df["bin_end"].dt.minute).astype("int16")
    df["day_of_week"] = df["bin_end"].dt.day_of_week.astype("int8")
    df["date"] = df["bin_end"].dt.date
    df["hour_floor"] = df["bin_end"].dt.floor("h")

    # Join schedule table on (zone, date)
    sched_cols = [
        "zone",
        "date",
        "is_weekend",
        "is_holiday",
        "is_working_day",
        "expected_start_hour",
        "expected_end_hour",
    ]
    df = df.merge(
        schedule_df[sched_cols].drop_duplicates(["zone", "date"]),
        on=["zone", "date"],
        how="left",
    )
    in_hours = (
        df["is_working_day"].fillna(False)
        & (df["hour"] >= df["expected_start_hour"].fillna(99))
        & (df["hour"] < df["expected_end_hour"].fillna(-1))
    )
    df["is_working_hour"] = in_hours.astype("bool")
    df = df.drop(columns=["date", "expected_start_hour", "expected_end_hour"])

    # Join historical outside weather by completed bin hour
    w = weather_hourly[["timestamp", "outside_temp_c", "outside_rh_pct"]].rename(
        columns={"timestamp": "hour_floor"}
    )
    w["outside_temp_c"] = w["outside_temp_c"].astype("float32")
    w["outside_rh_pct"] = w["outside_rh_pct"].astype("float32")
    df = df.merge(w, on="hour_floor", how="left").drop(columns=["hour_floor"])

    # Join lagged indoor temperature (t - 15min) by (zone, bin_end)
    if not indoor_temp_lagged.empty:
        df = df.merge(indoor_temp_lagged, on=["zone", "bin_end"], how="left")
    else:
        df["indoor_temp_lag1_c"] = np.float32(np.nan)

    # Known building area (Chamchuri 5 ~ 11,700 m2); per-zone area is unknown -> NaN
    df["building_area_sqm"] = np.float32(11700.0)
    df["zone_area_sqm"] = np.float32(np.nan)

    # Leak-free lag & rolling features (strictly from earlier 'ok' bins of the same load)
    df = build_lag_and_rolling_features(df)

    # Note: CU-BEMS has no recorded occupancy; do not invent or guess occupancy counts
    return df, cutoffs
