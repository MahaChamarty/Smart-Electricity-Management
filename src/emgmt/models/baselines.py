"""Forecasting baselines: 4-week same-slot mean and outside-temperature regression."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from emgmt.data.quality import FLAG_OK


def predict_seasonal_mean_4w(
    df: pd.DataFrame,
    group_col: str = "load_id",
    time_col: str = "bin_end",
    value_col: str = "mean_power_w",
    flag_col: str = "quality_flag",
    warmup_weeks: int = 4,
) -> pd.Series:
    """Mean of the last 4 'ok' readings for the same weekday and time slot.

    Strictly causal: excludes current and future readings, excludes non-ok intervals,
    and returns NaN during the warm-up weeks where no prior slot history exists.
    """
    ordered = df.sort_values([group_col, time_col]).copy()
    slot_min = (
        ordered[time_col].dt.hour * 60 + ordered[time_col].dt.minute
    ).astype("int16")
    slot_dow = ordered[time_col].dt.day_of_week.astype("int8")

    ok_vals = ordered[value_col].where(ordered[flag_col].astype(str) == FLAG_OK, np.nan)
    ordered["_ok_val"] = ok_vals.astype("float64")
    ordered["_dow"] = slot_dow
    ordered["_slot"] = slot_min

    # Shift(1) inside (load_id, day_of_week, minute_of_day) guarantees strict causality
    slot_pred = (
        ordered.groupby([group_col, "_dow", "_slot"], observed=True)["_ok_val"]
        .transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    )

    if warmup_weeks > 0:
        min_ts = ordered[time_col].min()
        warmup_end = min_ts + pd.Timedelta(weeks=warmup_weeks)
        slot_pred = slot_pred.where(ordered[time_col] >= warmup_end, np.nan)

    slot_pred.index = ordered.index
    return slot_pred.reindex(df.index).astype("float64")


@dataclass
class TempRegressionModel:
    """Per-load OLS linear regression on outside temperature fitted on training 'ok' rows."""

    params_by_load: dict[str, tuple[float, float]]

    @classmethod
    def fit(
        cls,
        train_ok_df: pd.DataFrame,
        group_col: str = "load_id",
        temp_col: str = "outside_temp_c",
        target_col: str = "mean_power_w",
    ) -> TempRegressionModel:
        params: dict[str, tuple[float, float]] = {}
        for lid, grp in train_ok_df.groupby(group_col, observed=True):
            valid = grp[[temp_col, target_col]].dropna()
            if len(valid) < 10 or valid[temp_col].std() < 1e-6:
                mean_y = float(valid[target_col].mean()) if len(valid) > 0 else 0.0
                params[str(lid)] = (0.0, max(0.0, mean_y))
                continue
            x = valid[temp_col].to_numpy(dtype="float64")
            y = valid[target_col].to_numpy(dtype="float64")
            slope, intercept = np.polyfit(x, y, deg=1)
            params[str(lid)] = (float(slope), float(intercept))
        return cls(params_by_load=params)

    def predict(
        self,
        df: pd.DataFrame,
        group_col: str = "load_id",
        temp_col: str = "outside_temp_c",
    ) -> pd.Series:
        slopes = df[group_col].astype(str).map(
            lambda k: self.params_by_load.get(k, (0.0, 0.0))[0]
        )
        intercepts = df[group_col].astype(str).map(
            lambda k: self.params_by_load.get(k, (0.0, 0.0))[1]
        )
        temp = pd.to_numeric(df[temp_col], errors="coerce").astype("float64")
        preds = (slopes * temp + intercepts).clip(lower=0.0)
        return preds
