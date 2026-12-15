"""Leak-free forecasting feature builder with train-only scalers and encoders."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

BASE_FEATURE_COLS = [
    "hour",
    "minute_of_day",
    "day_of_week",
    "is_weekend",
    "is_holiday",
    "is_working_hour",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "outside_temp_c",
    "outside_rh_pct",
    "indoor_temp_lag1_c",
    "building_area_sqm",
    "lag_1_w",
    "lag_4_w",
    "lag_96_w",
    "lag_672_w",
    "roll_mean_4_w",
    "roll_mean_96_w",
    "lag_1_norm",
    "lag_4_norm",
    "lag_96_norm",
    "lag_672_norm",
    "roll_mean_4_norm",
    "roll_mean_96_norm",
    "train_load_mean_w",
    "train_load_std_w",
    "rated_power_w",
    "load_idx",
]

SEASONAL_FEATURE_COLS = ["month", "month_sin", "month_cos", "season"]


def add_temporal_and_seasonal_features(
    df: pd.DataFrame,
    time_col: str = "bin_end",
    include_seasonal: bool | None = None,
) -> tuple[pd.DataFrame, bool]:
    """Add cyclical time features and month/season features only if span >= 365 days."""
    out = df.copy()
    ts = pd.to_datetime(out[time_col])

    if "hour" not in out.columns:
        out["hour"] = ts.dt.hour.astype("int8")
    if "minute_of_day" not in out.columns:
        out["minute_of_day"] = (ts.dt.hour * 60 + ts.dt.minute).astype("int16")
    if "day_of_week" not in out.columns:
        out["day_of_week"] = ts.dt.day_of_week.astype("int8")
    if "is_weekend" not in out.columns:
        out["is_weekend"] = (out["day_of_week"] >= 5).astype("bool")
    if "is_holiday" not in out.columns:
        out["is_holiday"] = False
    if "is_working_hour" not in out.columns:
        out["is_working_hour"] = (
            (~out["is_weekend"]) & (out["hour"] >= 8) & (out["hour"] < 18)
        ).astype("bool")

    tod_angle = 2.0 * np.pi * (out["minute_of_day"].astype("float32") / 1440.0)
    dow_angle = 2.0 * np.pi * (out["day_of_week"].astype("float32") / 7.0)
    out["hour_sin"] = np.sin(tod_angle).astype("float32")
    out["hour_cos"] = np.cos(tod_angle).astype("float32")
    out["dow_sin"] = np.sin(dow_angle).astype("float32")
    out["dow_cos"] = np.cos(dow_angle).astype("float32")

    if include_seasonal is None:
        span_days = int((ts.max() - ts.min()).days)
        use_seasonal = span_days >= 365
    else:
        use_seasonal = bool(include_seasonal)

    if use_seasonal:
        month = ts.dt.month.astype("int8")
        m_angle = 2.0 * np.pi * ((month.astype("float32") - 1.0) / 12.0)
        out["month"] = month
        out["month_sin"] = np.sin(m_angle).astype("float32")
        out["month_cos"] = np.cos(m_angle).astype("float32")
        # Meteorological/tropical season bucket (0..3)
        out["season"] = ((month % 12) // 3).astype("int8")

    return out, use_seasonal


@dataclass
class LeakFreeFeaturePreprocessor:
    """Fits load statistics, OrdinalEncoder, Imputer, and StandardScaler on training rows only."""

    feature_cols: list[str]
    group_col: str = "load_id"
    target_col: str = "mean_power_w"
    include_seasonal: bool = False
    rated_power_map: dict[str, float] = field(default_factory=dict)
    load_mean_map: dict[str, float] = field(default_factory=dict)
    load_std_map: dict[str, float] = field(default_factory=dict)
    scale_map: dict[str, float] = field(default_factory=dict)
    encoder: OrdinalEncoder = field(
        default_factory=lambda: OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        )
    )
    imputer: SimpleImputer = field(default_factory=lambda: SimpleImputer(strategy="median"))
    scaler: StandardScaler = field(default_factory=StandardScaler)
    active_cols: list[str] = field(default_factory=list)

    @classmethod
    def fit(
        cls,
        train_ok_df: pd.DataFrame,
        rated_power_map: dict[str, float] | None = None,
        group_col: str = "load_id",
        target_col: str = "mean_power_w",
        include_occupancy: bool = False,
        include_seasonal: bool | None = None,
    ) -> LeakFreeFeaturePreprocessor:
        df_aug, use_seasonal = add_temporal_and_seasonal_features(
            train_ok_df, include_seasonal=include_seasonal
        )
        load_mean_map: dict[str, float] = {}
        load_std_map: dict[str, float] = {}
        scale_map: dict[str, float] = {}
        resolved_rated: dict[str, float] = dict(rated_power_map or {})

        for lid, grp in df_aug.groupby(group_col, observed=True):
            key = str(lid)
            vals = grp[target_col].dropna().to_numpy(dtype="float64")
            m = float(np.mean(vals)) if len(vals) > 0 else 0.0
            sd = float(np.std(vals)) if len(vals) > 0 else 0.0
            load_mean_map[key] = m
            load_std_map[key] = sd
            scale_map[key] = max(m, 50.0)
            if key not in resolved_rated:
                resolved_rated[key] = float(np.max(vals)) if len(vals) > 0 else 0.0

        cols = list(BASE_FEATURE_COLS)
        if use_seasonal:
            cols.extend(SEASONAL_FEATURE_COLS)
        if include_occupancy and "occupancy_count" in df_aug.columns:
            cols.append("occupancy_count")
        if include_occupancy and "occupancy_lag1_count" in df_aug.columns:
            cols.append("occupancy_lag1_count")

        prep = cls(
            feature_cols=cols,
            group_col=group_col,
            target_col=target_col,
            include_seasonal=use_seasonal,
            rated_power_map=resolved_rated,
            load_mean_map=load_mean_map,
            load_std_map=load_std_map,
            scale_map=scale_map,
        )
        prep.encoder.fit(df_aug[[group_col]].astype(str))
        x_raw = prep._build_raw_matrix(df_aug, fit_mode=True)
        x_imp = prep.imputer.fit_transform(x_raw)
        prep.scaler.fit(x_imp)
        return prep

    def _build_raw_matrix(self, df_aug: pd.DataFrame, fit_mode: bool = False) -> np.ndarray:
        keys = df_aug[self.group_col].astype(str)
        scales = keys.map(lambda k: self.scale_map.get(k, 50.0)).to_numpy(dtype="float32")
        work = df_aug.copy()
        work["train_load_mean_w"] = keys.map(
            lambda k: self.load_mean_map.get(k, 0.0)
        ).astype("float32")
        work["train_load_std_w"] = keys.map(
            lambda k: self.load_std_map.get(k, 0.0)
        ).astype("float32")
        work["rated_power_w"] = keys.map(
            lambda k: self.rated_power_map.get(k, 0.0)
        ).astype("float32")
        work["load_idx"] = self.encoder.transform(work[[self.group_col]].astype(str)).ravel()

        for base_col, norm_col in (
            ("lag_1_w", "lag_1_norm"),
            ("lag_4_w", "lag_4_norm"),
            ("lag_96_w", "lag_96_norm"),
            ("lag_672_w", "lag_672_norm"),
            ("roll_mean_4_w", "roll_mean_4_norm"),
            ("roll_mean_96_w", "roll_mean_96_norm"),
        ):
            if base_col in work.columns:
                work[norm_col] = (
                    pd.to_numeric(work[base_col], errors="coerce").to_numpy(dtype="float32")
                    / scales
                )
            else:
                work[norm_col] = np.nan

        if fit_mode:
            # Drop columns that are completely NaN in training (e.g. indoor_temp on Floor 1)
            keep = []
            for c in self.feature_cols:
                if c in work.columns and work[c].notna().any():
                    keep.append(c)
            self.active_cols = keep

        for c in self.active_cols:
            if c not in work.columns:
                work[c] = np.nan
            elif work[c].dtype == bool:
                work[c] = work[c].astype("float32")

        return work[self.active_cols].to_numpy(dtype="float32")

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Transform a split into scaled feature matrix X and per-row scale_w vector."""
        df_aug, _ = add_temporal_and_seasonal_features(
            df, include_seasonal=self.include_seasonal
        )
        keys = df_aug[self.group_col].astype(str)
        scales = keys.map(lambda k: self.scale_map.get(k, 50.0)).to_numpy(dtype="float64")
        x_raw = self._build_raw_matrix(df_aug, fit_mode=False)
        x_imp = self.imputer.transform(x_raw)
        x_scaled = self.scaler.transform(x_imp).astype("float32")
        return x_scaled, scales
