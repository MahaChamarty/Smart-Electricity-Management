"""Tests for M3 metrics, baselines, drift detection, retraining gate, and onboarding."""

import numpy as np
import pandas as pd
import pytest

from emgmt.data.quality import FLAG_OK, FLAG_SUSPECT
from emgmt.data.splits import apply_split_from_bounds, compute_weekly_split
from emgmt.models.baselines import TempRegressionModel, predict_seasonal_mean_4w
from emgmt.models.drift import compute_psi, evaluate_drift
from emgmt.models.metrics import compute_all_metrics, relative_bias, smape, wape
from emgmt.models.onboarding import onboard_entity


def test_metrics_wape_smape_bias() -> None:
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([110.0, 190.0, 330.0])
    # |e| = [10, 10, 30] -> sum 50 / 600
    assert wape(y_true, y_pred) == pytest.approx(50.0 / 600.0)
    # signed sum(pred - true) = +10 - 10 + 30 = +30 / 600
    assert relative_bias(y_true, y_pred) == pytest.approx(30.0 / 600.0)
    assert smape(y_true, y_pred) > 0.0
    summary = compute_all_metrics(y_true, y_pred)
    assert summary["n_samples"] == 3


def test_weekly_splits_are_chronological() -> None:
    idx = pd.date_range("2026-01-01", periods=10 * 7 * 96, freq="15min", tz="Asia/Bangkok")
    bounds = compute_weekly_split(pd.Series(idx), 0.60, 0.20, 0.20)
    assert bounds["train_weeks"] == 6
    assert bounds["val_weeks"] == 2
    assert bounds["test_weeks"] == 2
    labels = apply_split_from_bounds(pd.Series(idx), bounds)
    assert idx[labels == "train"].max() < idx[labels == "val"].min()
    assert idx[labels == "val"].max() < idx[labels == "test"].min()


def test_seasonal_baseline_skips_warmup_and_excludes_suspect() -> None:
    # 6 weeks of one slot per week (every Monday 09:00)
    idx = pd.date_range("2026-01-05 09:00", periods=6, freq="7D", tz="Asia/Bangkok")
    df = pd.DataFrame(
        {
            "bin_end": idx,
            "load_id": "synthetic_L1",
            "mean_power_w": [100.0, 200.0, 99999.0, 400.0, 500.0, 600.0],
            "quality_flag": [FLAG_OK, FLAG_OK, FLAG_SUSPECT, FLAG_OK, FLAG_OK, FLAG_OK],
        }
    )
    preds = predict_seasonal_mean_4w(df, warmup_weeks=4)
    # First 4 weeks are inside warm-up -> NaN
    assert preds.iloc[:4].isna().all()
    # Week 4 (index 4): prior ok readings in last 4 weeks are [100, 200, 400] (week 2 suspect)
    assert preds.iloc[4] == pytest.approx((100.0 + 200.0 + 400.0) / 3.0)
    # Week 5 (index 5): prior ok readings in last 4 slots are [200, 400, 500]
    assert preds.iloc[5] == pytest.approx((200.0 + 400.0 + 500.0) / 3.0)


def test_temp_regression_baseline_recovers_slope() -> None:
    df = pd.DataFrame(
        {
            "load_id": ["synthetic_AC"] * 20,
            "outside_temp_c": np.linspace(20.0, 39.0, 20),
            "mean_power_w": 100.0 * np.linspace(20.0, 39.0, 20) - 1000.0,
        }
    )
    reg = TempRegressionModel.fit(df)
    preds = reg.predict(pd.DataFrame({"load_id": ["synthetic_AC"], "outside_temp_c": [30.0]}))
    assert preds.iloc[0] == pytest.approx(2000.0, abs=1e-3)


def test_drift_detection_on_simulated_pattern_shift() -> None:
    # Synthetic pattern shift test (explicitly synthetic)
    rng = np.random.default_rng(42)
    idx = pd.date_range("2026-03-01", periods=10 * 96, freq="15min", tz="Asia/Bangkok")
    recent_df = pd.DataFrame(
        {
            "bin_end": idx,
            "mean_power_w": 1000.0,
            "pred_w": 500.0,  # 50% WAPE vs 15% val WAPE -> > 1.5x for 10 days
        }
    )
    expected_feat = pd.DataFrame({"outside_temp_c": rng.normal(28.0, 2.0, size=500)})
    shifted_feat = pd.DataFrame({"outside_temp_c": rng.normal(35.0, 2.0, size=500)})

    psi = compute_psi(expected_feat["outside_temp_c"], shifted_feat["outside_temp_c"])
    assert psi > 0.25

    report = evaluate_drift(
        load_id="synthetic_AC_shift",
        val_wape=0.15,
        recent_df=recent_df,
        expected_features_df=expected_feat,
        actual_features_df=shifted_feat,
        feature_cols=["outside_temp_c"],
        baseline_alert_rate=0.02,
        current_alert_rate=0.05,  # > 2x
        repeated_expected_count=4,  # >= 3
    )
    assert report.needs_retrain is True
    assert report.sustained_high_error_days >= 7
    assert report.max_psi > 0.25
    assert len(report.triggers) == 3


def test_onboarding_fallback_rules_only_and_own_history() -> None:
    # Tier 4: rules-only fallback with 'learning' tag
    idx = pd.date_range("2026-01-01 00:00", periods=96, freq="15min", tz="Asia/Bangkok")
    target = pd.DataFrame({"bin_end": idx})
    res_rules = onboard_entity(
        entity_id="synthetic_new_zone_load",
        target_df=target,
        rated_power_w=2000.0,
    )
    assert res_rules.strategy == "rules_only"
    assert res_rules.status_tag == "learning"
    assert res_rules.predictions_w.max() <= 2000.0
    assert res_rules.predictions_w.min() == pytest.approx(300.0)  # 0.15 * 2000

    # Tier 1: own history (>= 21 days)
    hist_idx = pd.date_range("2026-01-01", periods=25 * 96, freq="15min", tz="Asia/Bangkok")
    hist = pd.DataFrame(
        {
            "bin_end": hist_idx,
            "load_id": "synthetic_new_zone_load",
            "mean_power_w": 800.0,
            "outside_temp_c": np.linspace(25.0, 35.0, len(hist_idx)),
            "quality_flag": FLAG_OK,
        }
    )
    target_with_temp = target.assign(load_id="synthetic_new_zone_load", outside_temp_c=30.0)
    res_own = onboard_entity(
        entity_id="synthetic_new_zone_load",
        target_df=target_with_temp,
        history_df=hist,
        rated_power_w=2000.0,
    )
    assert res_own.strategy == "own_history"
    assert res_own.status_tag == "active"
    assert res_own.predictions_w[0] == pytest.approx(800.0, abs=1.0)


def test_retrain_promotion_gate_writes_version(tmp_path) -> None:
    import joblib
    from scripts.retrain import retrain_and_maybe_promote

    from emgmt.models.forecaster import tune_and_train_lgbm

    # Synthetic 16-week dataset for retraining gate verification (explicitly synthetic)
    rng = np.random.default_rng(42)
    n_bins = 96 * 7 * 16
    idx = pd.date_range("2026-01-01 00:15", periods=n_bins, freq="15min", tz="Asia/Bangkok")
    df = pd.DataFrame(
        {
            "bin_end": idx,
            "load_id": "synthetic_retrain_load",
            "load_class": "always_on",
            "mean_power_w": 500.0 + 50.0 * np.sin(np.arange(n_bins) * 2 * np.pi / 96)
            + rng.normal(0.0, 5.0, size=n_bins),
            "quality_flag": FLAG_OK,
            "is_outage": False,
            "outside_temp_c": 29.0,
            "outside_rh_pct": 60.0,
            "indoor_temp_lag1_c": 24.0,
            "building_area_sqm": 11700.0,
            "lag_1_w": 500.0,
            "lag_4_w": 500.0,
            "lag_96_w": 500.0,
            "lag_672_w": 500.0,
            "roll_mean_4_w": 500.0,
            "roll_mean_96_w": 500.0,
        }
    )
    tr = df.iloc[: int(n_bins * 0.6)]
    va = df.iloc[int(n_bins * 0.6) : int(n_bins * 0.8)]
    bundle = tune_and_train_lgbm(
        "cubems_class_always_on", tr, va, seed=42, n_trials=2, timeout_sec=10
    )
    bundle_path = tmp_path / "cubems_class_always_on.joblib"
    joblib.dump(bundle, bundle_path)

    ver_dir = tmp_path / "versions"
    meta = retrain_and_maybe_promote(
        load_class="always_on",
        df_features=df,
        current_bundle_path=bundle_path,
        versions_dir=ver_dir,
        lookback_weeks=12,
        seed=42,
        n_trials=2,
        timeout_sec=10,
    )
    assert "promoted" in meta
    assert any(ver_dir.rglob("model.joblib"))
