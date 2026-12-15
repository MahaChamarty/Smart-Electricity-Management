"""New load/zone/building onboarding ladder (M3 Item 9).

Four-tier fallback order when an item is added to config/registry.yaml:
1. 'own_history': >= 21 days of own 'ok' readings -> train/use load-specific forecaster.
2. 'scaled_class_model': < 21 days, matches an existing CU-BEMS class model -> scale by
   rated power or floor area.
3. 'bdg2_pretrained': new building with metadata (primaryspaceusage, sqm) -> pretrained
   BDG2 cross-building model predicting W/m^2 scaled by floor area.
4. 'rules_only': no history or compatible metadata -> rated-power ceiling & after-hours floor,
   explicitly tagged 'learning'.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.preprocessing import OrdinalEncoder

from emgmt.data.quality import FLAG_OK
from emgmt.features.forecast_features import add_temporal_and_seasonal_features
from emgmt.models.baselines import TempRegressionModel
from emgmt.models.forecaster import ClassForecasterBundle


@dataclass
class OnboardingResult:
    """Output of onboarding a new load, zone, or building."""

    entity_id: str
    strategy: str
    status_tag: str
    predictions_w: np.ndarray
    notes: str


@dataclass
class BDG2PretrainedModel:
    """Cross-building W/m^2 forecaster pretrained on BDG2 hourly electricity & weather."""

    model: LGBMRegressor
    usage_encoder: OrdinalEncoder
    feature_cols: list[str]
    train_buildings_count: int

    @classmethod
    def fit(
        cls,
        bdg2_elec: pd.DataFrame,
        bdg2_meta: pd.DataFrame,
        bdg2_weather: pd.DataFrame,
        exclude_building_id: str | None = None,
        seed: int = 42,
        max_buildings: int = 150,
    ) -> BDG2PretrainedModel:
        """Train a W/m^2 LightGBM model across BDG2 buildings."""
        meta = bdg2_meta[bdg2_meta["sqm"].notna() & (bdg2_meta["sqm"] > 0)].copy()
        if exclude_building_id is not None:
            meta = meta[meta["building_id"] != exclude_building_id]
        keep_ids = sorted(meta["building_id"].unique())[:max_buildings]
        meta = meta[meta["building_id"].isin(keep_ids)]

        df = bdg2_elec[bdg2_elec["building_id"].isin(keep_ids)].dropna(
            subset=["mean_power_w"]
        ).copy()
        df = df.merge(
            meta[["building_id", "site_id", "primaryspaceusage", "sqm"]],
            on="building_id",
            how="inner",
        )
        w = bdg2_weather[["timestamp", "site_id", "airTemperature"]].copy()
        w["timestamp"] = pd.to_datetime(w["timestamp"])
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.merge(w, on=["timestamp", "site_id"], how="left")
        df = df.rename(columns={"airTemperature": "outside_temp_c"})

        df["hour"] = df["timestamp"].dt.hour.astype("int8")
        df["day_of_week"] = df["timestamp"].dt.day_of_week.astype("int8")
        df["month"] = df["timestamp"].dt.month.astype("int8")
        df["is_weekend"] = (df["day_of_week"] >= 5).astype("float32")
        df["hour_sin"] = np.sin(2.0 * np.pi * df["hour"] / 24.0).astype("float32")
        df["hour_cos"] = np.cos(2.0 * np.pi * df["hour"] / 24.0).astype("float32")
        df["log_sqm"] = np.log1p(df["sqm"]).astype("float32")

        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        df["usage_idx"] = enc.fit_transform(
            df[["primaryspaceusage"]].fillna("Other").astype(str)
        ).ravel()

        feature_cols = [
            "hour",
            "day_of_week",
            "month",
            "is_weekend",
            "hour_sin",
            "hour_cos",
            "outside_temp_c",
            "log_sqm",
            "usage_idx",
        ]
        target_w_per_sqm = (df["mean_power_w"] / df["sqm"]).clip(lower=0.0)

        model = LGBMRegressor(
            n_estimators=200,
            learning_rate=0.08,
            num_leaves=48,
            n_jobs=-1,
            random_state=seed,
            verbose=-1,
        )
        model.fit(df[feature_cols].to_numpy(dtype="float32"), target_w_per_sqm.to_numpy())
        return cls(
            model=model,
            usage_encoder=enc,
            feature_cols=feature_cols,
            train_buildings_count=len(keep_ids),
        )

    def predict_building(
        self,
        df: pd.DataFrame,
        primary_space_usage: str,
        sqm: float,
    ) -> np.ndarray:
        work = df.copy()
        ts = pd.to_datetime(work["timestamp"])
        work["hour"] = ts.dt.hour.astype("int8")
        work["day_of_week"] = ts.dt.day_of_week.astype("int8")
        work["month"] = ts.dt.month.astype("int8")
        work["is_weekend"] = (work["day_of_week"] >= 5).astype("float32")
        work["hour_sin"] = np.sin(2.0 * np.pi * work["hour"] / 24.0).astype("float32")
        work["hour_cos"] = np.cos(2.0 * np.pi * work["hour"] / 24.0).astype("float32")
        work["log_sqm"] = np.float32(np.log1p(max(sqm, 1.0)))
        usage_code = float(
            self.usage_encoder.transform([[primary_space_usage or "Other"]])[0, 0]
        )
        work["usage_idx"] = np.float32(usage_code)
        if "outside_temp_c" not in work.columns:
            work["outside_temp_c"] = np.nan
        w_per_sqm = np.clip(
            self.model.predict(work[self.feature_cols].to_numpy(dtype="float32")),
            0.0,
            None,
        )
        return (w_per_sqm * float(sqm)).astype("float64")


def onboard_entity(
    entity_id: str,
    target_df: pd.DataFrame,
    load_class: str | None = None,
    rated_power_w: float | None = None,
    floor_area_sqm: float | None = None,
    primary_space_usage: str | None = None,
    history_df: pd.DataFrame | None = None,
    class_bundles: dict[str, ClassForecasterBundle] | None = None,
    bdg2_model: BDG2PretrainedModel | None = None,
    min_history_days: int = 21,
) -> OnboardingResult:
    """Apply the 4-tier onboarding ladder for a newly registered load, zone, or building."""
    # Tier 1: Own history (>= 21 days of valid 'ok' readings)
    if history_df is not None and not history_df.empty:
        ok_hist = history_df[history_df["quality_flag"].astype(str) == FLAG_OK]
        if not ok_hist.empty:
            time_col = "bin_end" if "bin_end" in ok_hist.columns else "timestamp"
            span_days = (ok_hist[time_col].max() - ok_hist[time_col].min()).days
            if span_days >= min_history_days and len(ok_hist) >= 96 * 7:
                temp_reg = TempRegressionModel.fit(ok_hist, group_col="load_id")
                preds = temp_reg.predict(target_df, group_col="load_id").to_numpy()
                return OnboardingResult(
                    entity_id=entity_id,
                    strategy="own_history",
                    status_tag="active",
                    predictions_w=preds,
                    notes=f"Fitted own model from {span_days} days ({len(ok_hist)} ok bins).",
                )

    # Tier 2: Class model scaled to rated power or floor area
    if (
        load_class is not None
        and class_bundles is not None
        and load_class in class_bundles
        and ((rated_power_w is not None and rated_power_w > 0) or (floor_area_sqm is not None))
    ):
        bundle = class_bundles[load_class]
        prep = bundle.preprocessor
        # Pick the median-rated training load in that class as reference template
        ref_loads = sorted(prep.rated_power_map.keys())
        ref_id = ref_loads[len(ref_loads) // 2]
        ref_rated = max(prep.rated_power_map.get(ref_id, 1000.0), 1.0)
        scale_factor = (
            float(rated_power_w) / ref_rated
            if rated_power_w and rated_power_w > 0
            else float(floor_area_sqm or 350.0) / 350.0
        )
        proxy_df = target_df.copy()
        proxy_df["load_id"] = ref_id
        lag_cols = (
            "lag_1_w",
            "lag_4_w",
            "lag_96_w",
            "lag_672_w",
            "roll_mean_4_w",
            "roll_mean_96_w",
        )
        for col in lag_cols:
            if col not in proxy_df.columns:
                proxy_df[col] = np.nan
        raw_preds = bundle.predict(proxy_df)
        scaled_preds = np.clip(raw_preds * scale_factor, 0.0, rated_power_w or None)
        return OnboardingResult(
            entity_id=entity_id,
            strategy="scaled_class_model",
            status_tag="learning",
            predictions_w=scaled_preds,
            notes=(
                f"Scaled '{load_class}' class model (ref={ref_id}, factor={scale_factor:.3f})."
            ),
        )

    # Tier 3: Pretrained BDG2 cross-building model
    if bdg2_model is not None and floor_area_sqm is not None and floor_area_sqm > 0:
        preds = bdg2_model.predict_building(
            target_df,
            primary_space_usage=primary_space_usage or "Office",
            sqm=float(floor_area_sqm),
        )
        return OnboardingResult(
            entity_id=entity_id,
            strategy="bdg2_pretrained",
            status_tag="learning",
            predictions_w=preds,
            notes=(
                f"Used BDG2 pretrained W/m2 model ({primary_space_usage}, "
                f"sqm={floor_area_sqm:.1f})."
            ),
        )

    # Tier 4: Rules-only fallback (rated-power ceiling & after-hours floor) with 'learning' tag
    ceiling = float(rated_power_w) if rated_power_w and rated_power_w > 0 else 1000.0
    floor_w = 0.15 * ceiling
    time_col = "bin_end" if "bin_end" in target_df.columns else "timestamp"
    aug, _ = add_temporal_and_seasonal_features(target_df, time_col=time_col)
    is_work = aug["is_working_hour"].to_numpy(dtype=bool)
    preds = np.where(is_work, 0.70 * ceiling, floor_w).astype("float64")
    return OnboardingResult(
        entity_id=entity_id,
        strategy="rules_only",
        status_tag="learning",
        predictions_w=preds,
        notes=f"Rules-only ceiling={ceiling:.1f}W, after-hours floor={floor_w:.1f}W [learning].",
    )


def summarize_onboarding(result: OnboardingResult) -> dict[str, Any]:
    """Return serializable metadata summary for an onboarding result."""
    return {
        "entity_id": result.entity_id,
        "strategy": result.strategy,
        "status_tag": result.status_tag,
        "mean_pred_w": round(float(np.mean(result.predictions_w)), 2),
        "max_pred_w": round(float(np.max(result.predictions_w)), 2),
        "notes": result.notes,
    }
