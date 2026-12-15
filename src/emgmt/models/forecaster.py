"""Per-class LightGBM forecaster with Optuna tuning on validation weeks."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMRegressor

from emgmt.features.forecast_features import LeakFreeFeaturePreprocessor
from emgmt.models.metrics import wape

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class ClassForecasterBundle:
    """Trained LightGBM forecaster plus train-fitted preprocessor and metadata."""

    model_name: str
    model: LGBMRegressor
    preprocessor: LeakFreeFeaturePreprocessor
    feature_columns: list[str]
    best_params: dict[str, Any]
    val_wape: float
    train_rows: int
    trained_at_utc: str

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict power in Watts (W), clipped at >= 0."""
        x_scaled, scales = self.preprocessor.transform(df)
        y_norm = self.model.predict(x_scaled)
        preds_w = np.clip(y_norm * scales, 0.0, None)
        return preds_w.astype("float64")


def tune_and_train_lgbm(
    model_name: str,
    train_ok_df: pd.DataFrame,
    val_ok_df: pd.DataFrame,
    rated_power_map: dict[str, float] | None = None,
    group_col: str = "load_id",
    target_col: str = "mean_power_w",
    include_occupancy: bool = False,
    include_seasonal: bool | None = None,
    seed: int = 42,
    n_trials: int = 10,
    timeout_sec: int = 45,
) -> ClassForecasterBundle:
    """Tune LightGBM on validation weeks (time-capped Optuna) and return fitted bundle."""
    prep = LeakFreeFeaturePreprocessor.fit(
        train_ok_df,
        rated_power_map=rated_power_map,
        group_col=group_col,
        target_col=target_col,
        include_occupancy=include_occupancy,
        include_seasonal=include_seasonal,
    )
    x_tr, s_tr = prep.transform(train_ok_df)
    y_tr_w = train_ok_df[target_col].to_numpy(dtype="float64")
    y_tr_norm = y_tr_w / s_tr

    x_va, s_va = prep.transform(val_ok_df)
    y_va_w = val_ok_df[target_col].to_numpy(dtype="float64")

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": trial.suggest_categorical(
                "objective", ["regression_l1", "regression"]
            ),
            "n_estimators": trial.suggest_int("n_estimators", 120, 420, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 20, 96),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 120),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
        }
        reg = LGBMRegressor(
            n_jobs=-1,
            random_state=seed,
            verbose=-1,
            subsample_freq=1,
            **params,
        )
        reg.fit(x_tr, y_tr_norm)
        pred_va_w = np.clip(reg.predict(x_va) * s_va, 0.0, None)
        return wape(y_va_w, pred_va_w)

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials, timeout=timeout_sec)

    best_params = dict(study.best_params)
    final_model = LGBMRegressor(
        n_jobs=-1,
        random_state=seed,
        verbose=-1,
        subsample_freq=1,
        **best_params,
    )
    final_model.fit(x_tr, y_tr_norm)
    val_preds = np.clip(final_model.predict(x_va) * s_va, 0.0, None)
    best_val_wape = wape(y_va_w, val_preds)

    return ClassForecasterBundle(
        model_name=model_name,
        model=final_model,
        preprocessor=prep,
        feature_columns=list(prep.active_cols),
        best_params=best_params,
        val_wape=float(best_val_wape),
        train_rows=int(len(train_ok_df)),
        trained_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
    )
