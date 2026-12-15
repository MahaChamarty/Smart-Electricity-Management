"""Isolation Forest anomaly detector per load class (M4 Item 6)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer

IFOREST_FEATURES_BASE = [
    "norm_power",
    "norm_excess",
    "outside_temp_c",
    "hour_sin",
    "hour_cos",
    "is_weekend",
    "is_working_hour",
]


@dataclass
class ClassIsolationForestDetector:
    """Fits one IsolationForest per load class on clean usage, temperature & schedule features."""

    models_by_class: dict[str, IsolationForest] = field(default_factory=dict)
    imputers_by_class: dict[str, SimpleImputer] = field(default_factory=dict)
    score_thresholds_by_class: dict[str, float] = field(default_factory=dict)
    scale_map: dict[str, float] = field(default_factory=dict)
    include_occupancy: bool = False
    feature_cols: list[str] = field(default_factory=lambda: list(IFOREST_FEATURES_BASE))

    @classmethod
    def fit(
        cls,
        train_ok_df: pd.DataFrame,
        clean_val_ok_df: pd.DataFrame,
        rated_power_map: dict[str, float],
        include_occupancy: bool = False,
        seed: int = 42,
        max_train_per_class: int = 40000,
    ) -> ClassIsolationForestDetector:
        scale_map = {str(k): max(float(v), 100.0) for k, v in rated_power_map.items()}
        feat_cols = list(IFOREST_FEATURES_BASE)
        if include_occupancy and "occupancy_count" in train_ok_df.columns:
            feat_cols.append("occupancy_count")

        det = cls(
            scale_map=scale_map,
            include_occupancy=include_occupancy,
            feature_cols=feat_cols,
        )

        for lcls, tr_grp in train_ok_df.groupby("load_class", observed=True):
            cls_name = str(lcls)
            sample_tr = (
                tr_grp.sample(n=max_train_per_class, random_state=seed)
                if len(tr_grp) > max_train_per_class
                else tr_grp
            )
            x_tr = det._extract_matrix(sample_tr)
            # Replace completely missing columns (e.g. if outside_temp_c unavailable) with 0.0
            all_nan_cols = np.all(np.isnan(x_tr), axis=0)
            if all_nan_cols.any():
                x_tr[:, all_nan_cols] = 0.0
            imp = SimpleImputer(strategy="median")
            x_tr_imp = imp.fit_transform(x_tr)

            iso = IsolationForest(
                n_estimators=100,
                contamination=0.005,
                random_state=seed,
                n_jobs=-1,
            )
            iso.fit(x_tr_imp)
            det.models_by_class[cls_name] = iso
            det.imputers_by_class[cls_name] = imp

            # Calibrate extreme score threshold on clean validation data (0.1% tail)
            va_grp = clean_val_ok_df[clean_val_ok_df["load_class"].astype(str) == cls_name]
            if not va_grp.empty:
                x_va_raw = det._extract_matrix(va_grp)
                if all_nan_cols.any():
                    x_va_raw[:, all_nan_cols] = 0.0
                x_va = imp.transform(x_va_raw)
                va_scores = iso.decision_function(x_va)
                det.score_thresholds_by_class[cls_name] = float(np.quantile(va_scores, 0.001))
            else:
                det.score_thresholds_by_class[cls_name] = -0.15

        return det

    def _extract_matrix(self, df: pd.DataFrame) -> np.ndarray:
        scales = (
            df["load_id"]
            .astype(str)
            .map(lambda k: self.scale_map.get(k, 1000.0))
            .to_numpy(dtype="float64")
        )
        actual = df["mean_power_w"].to_numpy(dtype="float64")
        if "expected_w" in df.columns:
            expected = df["expected_w"].to_numpy(dtype="float64")
        elif "lag_96_w" in df.columns:
            expected = df["lag_96_w"].fillna(df["mean_power_w"]).to_numpy(dtype="float64")
        else:
            expected = actual

        work = pd.DataFrame(index=df.index)
        work["norm_power"] = actual / scales
        work["norm_excess"] = np.maximum(0.0, actual - expected) / scales
        work["outside_temp_c"] = pd.to_numeric(df["outside_temp_c"], errors="coerce")

        ts = pd.to_datetime(df["bin_end"])
        mod = (ts.dt.hour * 60 + ts.dt.minute).to_numpy(dtype="float64")
        angle = 2.0 * np.pi * mod / 1440.0
        work["hour_sin"] = np.sin(angle)
        work["hour_cos"] = np.cos(angle)
        work["is_weekend"] = df["is_weekend"].astype("float64")
        work["is_working_hour"] = df["is_working_hour"].astype("float64")
        if self.include_occupancy and "occupancy_count" in df.columns:
            work["occupancy_count"] = pd.to_numeric(df["occupancy_count"], errors="coerce")
        return work[self.feature_cols].to_numpy(dtype="float32")

    def detect_raw(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute IsolationForest scores and flag upward-excess anomalies."""
        scores = np.zeros(len(df), dtype="float64")
        flags = np.zeros(len(df), dtype=bool)
        if df.empty:
            return pd.DataFrame({"iforest_score": scores, "iforest_flag": flags}, index=df.index)

        x_all = self._extract_matrix(df)
        classes = df["load_class"].astype(str).to_numpy()
        actual = df["mean_power_w"].to_numpy(dtype="float64")
        expected = df["expected_w"].to_numpy(dtype="float64")
        scales = (
            df["load_id"]
            .astype(str)
            .map(lambda k: self.scale_map.get(k, 1000.0))
            .to_numpy(dtype="float64")
        )

        for cls_name, iso in self.models_by_class.items():
            mask = classes == cls_name
            if not mask.any():
                continue
            x_sub = x_all[mask].copy()
            all_nan_cols = np.all(np.isnan(x_sub), axis=0)
            if all_nan_cols.any():
                x_sub[:, all_nan_cols] = 0.0
            x_imp = self.imputers_by_class[cls_name].transform(x_sub)
            sc = iso.decision_function(x_imp)
            thresh = self.score_thresholds_by_class.get(cls_name, -0.15)
            # Flag only meaningful upward consumption anomalies relative to load rating
            min_up = np.maximum(0.15 * scales[mask], 500.0)
            upward = (actual[mask] - expected[mask]) > min_up
            scores[mask] = sc
            flags[mask] = (sc < thresh) & upward

        return pd.DataFrame({"iforest_score": scores, "iforest_flag": flags}, index=df.index)
