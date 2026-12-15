"""Calibrated residual threshold detector with 5-tier fallback (M4 Item 3)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from emgmt.detect.filters import apply_persistence_by_load, group_alert_episodes


def _hour_block(hour: pd.Series) -> pd.Series:
    return (hour.astype("int16") // 4).astype("int8")


def _day_type(is_weekend: pd.Series) -> pd.Series:
    return np.where(is_weekend.astype(bool), "weekend", "weekday")


@dataclass
class ThresholdDetector:
    """Block-pooled residual detector calibrated on clean validation days."""

    block_thresholds: dict[tuple[str, str, int], float] = field(default_factory=dict)
    wider_block_thresholds: dict[tuple[str, str], float] = field(default_factory=dict)
    load_thresholds: dict[str, float] = field(default_factory=dict)
    class_block_thresholds: dict[tuple[str, str, int], float] = field(default_factory=dict)
    class_thresholds: dict[str, float] = field(default_factory=dict)
    rated_power_map: dict[str, float] = field(default_factory=dict)
    load_multiplier: dict[str, float] = field(default_factory=dict)
    global_multiplier: float = 1.0
    min_samples: int = 30
    quantile: float = 0.999
    min_excess_w: float = 200.0
    val_false_alarms_per_day: float = 0.0

    @classmethod
    def fit(
        cls,
        clean_val_ok_df: pd.DataFrame,
        rated_power_map: dict[str, float],
        target_fa_per_day: float = 1.5,
        min_samples: int = 30,
        quantile: float = 0.999,
        min_excess_w: float = 200.0,
        min_persistence_bins: int = 2,
    ) -> ThresholdDetector:
        """Fit 99.9th-percentile block thresholds and calibrate multiplier on clean val days."""
        work = clean_val_ok_df.copy()
        work["excess_w"] = np.maximum(
            0.0,
            work["mean_power_w"].to_numpy(dtype="float64")
            - work["expected_w"].to_numpy(dtype="float64"),
        )
        work["hour_block"] = _hour_block(work["bin_end"].dt.hour)
        work["day_type"] = _day_type(work["bin_end"].dt.day_of_week >= 5)

        block_t: dict[tuple[str, str, int], float] = {}
        wider_t: dict[tuple[str, str], float] = {}
        load_t: dict[str, float] = {}
        cls_block_t: dict[tuple[str, str, int], float] = {}
        cls_t: dict[str, float] = {}

        for (lid, dt_name, hb), grp in work.groupby(
            ["load_id", "day_type", "hour_block"], observed=True
        ):
            if len(grp) >= min_samples:
                block_t[(str(lid), str(dt_name), int(hb))] = float(
                    np.quantile(grp["excess_w"], quantile)
                )

        for (lid, dt_name), grp in work.groupby(["load_id", "day_type"], observed=True):
            if len(grp) >= min_samples:
                wider_t[(str(lid), str(dt_name))] = float(
                    np.quantile(grp["excess_w"], quantile)
                )

        for lid, grp in work.groupby("load_id", observed=True):
            if len(grp) >= min_samples:
                load_t[str(lid)] = float(np.quantile(grp["excess_w"], quantile))

        for (lcls, dt_name, hb), grp in work.groupby(
            ["load_class", "day_type", "hour_block"], observed=True
        ):
            if len(grp) >= min_samples:
                cls_block_t[(str(lcls), str(dt_name), int(hb))] = float(
                    np.quantile(grp["excess_w"], quantile)
                )

        for lcls, grp in work.groupby("load_class", observed=True):
            if len(grp) >= min_samples:
                cls_t[str(lcls)] = float(np.quantile(grp["excess_w"], quantile))

        detector = cls(
            block_thresholds=block_t,
            wider_block_thresholds=wider_t,
            load_thresholds=load_t,
            class_block_thresholds=cls_block_t,
            class_thresholds=cls_t,
            rated_power_map={str(k): float(v) for k, v in rated_power_map.items()},
            min_samples=min_samples,
            quantile=quantile,
            min_excess_w=min_excess_w,
        )

        # Calibrate global and per-load multiplier after persistence filter on clean val days
        n_clean_days = max(1, int(work["bin_end"].dt.date.nunique()))
        base_thresh, _ = detector._raw_threshold_series(work)
        excess = work["excess_w"].to_numpy(dtype="float64")

        # First calibrate per-load multiplier for any load exceeding fair share of daily FAs
        per_load_cap_fa = max(0.05, target_fa_per_day / max(work["load_id"].nunique(), 1) * 3.0)
        for mult in (1.0, 1.15, 1.35, 1.6, 2.0, 2.5, 3.0, 4.0):
            work["_raw_flag"] = excess > (base_thresh * mult)
            pers = apply_persistence_by_load(work, "_raw_flag", min_bins=min_persistence_bins)
            work["_pers"] = pers
            eps = group_alert_episodes(work, alert_col="_pers")
            total_fa_day = len(eps) / n_clean_days
            detector.global_multiplier = mult
            detector.val_false_alarms_per_day = round(total_fa_day, 4)
            if total_fa_day <= target_fa_per_day:
                break

        # Fine-tune any individual noisy load above per_load_cap_fa
        if detector.val_false_alarms_per_day > target_fa_per_day and not eps.empty:
            fa_by_load = eps["load_id"].value_counts() / n_clean_days
            for lid, fa_rate in fa_by_load.items():
                if fa_rate > per_load_cap_fa:
                    detector.load_multiplier[str(lid)] = 1.5
            thresh_fin, _ = detector.lookup_thresholds(work)
            work["_raw_flag"] = excess > thresh_fin
            work["_pers"] = apply_persistence_by_load(
                work, "_raw_flag", min_bins=min_persistence_bins
            )
            eps2 = group_alert_episodes(work, alert_col="_pers")
            detector.val_false_alarms_per_day = round(len(eps2) / n_clean_days, 4)

        return detector

    def _raw_threshold_series(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Resolve 5-tier fallback thresholds and low_confidence flags for every row."""
        hour_blocks = _hour_block(df["bin_end"].dt.hour).to_numpy()
        day_types = _day_type(df["bin_end"].dt.day_of_week >= 5)
        load_ids = df["load_id"].astype(str).to_numpy()
        load_classes = df["load_class"].astype(str).to_numpy()

        thresholds = np.empty(len(df), dtype="float64")
        low_conf = np.zeros(len(df), dtype=bool)
        cache: dict[tuple[str, str, str, int], tuple[float, bool]] = {}

        for i in range(len(df)):
            lid = load_ids[i]
            lcls = load_classes[i]
            dt_name = str(day_types[i])
            hb = int(hour_blocks[i])
            key = (lid, lcls, dt_name, hb)
            cached = cache.get(key)
            if cached is not None:
                thresholds[i], low_conf[i] = cached
                continue

            if (lid, dt_name, hb) in self.block_thresholds:
                val, lc = self.block_thresholds[(lid, dt_name, hb)], False
            elif (lid, dt_name) in self.wider_block_thresholds:
                val, lc = self.wider_block_thresholds[(lid, dt_name)], False
            elif lid in self.load_thresholds:
                val, lc = self.load_thresholds[lid], False
            elif (lcls, dt_name, hb) in self.class_block_thresholds:
                val, lc = self.class_block_thresholds[(lcls, dt_name, hb)], False
            elif lcls in self.class_thresholds:
                val, lc = self.class_thresholds[lcls], False
            else:
                rated = self.rated_power_map.get(lid, 0.0)
                val, lc = max(0.25 * rated, 500.0), True

            floor_val = max(val, self.min_excess_w)
            cache[key] = (floor_val, lc)
            thresholds[i] = floor_val
            low_conf[i] = lc

        return thresholds, low_conf

    def lookup_thresholds(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return calibrated thresholds (W) and low_confidence boolean mask."""
        raw_t, low_conf = self._raw_threshold_series(df)
        load_ids = df["load_id"].astype(str).to_numpy()
        mults = np.array(
            [self.global_multiplier * self.load_multiplier.get(lid, 1.0) for lid in load_ids],
            dtype="float64",
        )
        return raw_t * mults, low_conf

    def detect_raw(self, df: pd.DataFrame) -> pd.DataFrame:
        """Flag bins where positive excess exceeds calibrated threshold."""
        thresholds, low_conf = self.lookup_thresholds(df)
        excess = np.maximum(
            0.0,
            df["mean_power_w"].to_numpy(dtype="float64")
            - df["expected_w"].to_numpy(dtype="float64"),
        )
        return pd.DataFrame(
            {
                "threshold_w": thresholds,
                "excess_w": excess,
                "threshold_flag": excess > thresholds,
                "low_confidence": low_conf,
            },
            index=df.index,
        )
