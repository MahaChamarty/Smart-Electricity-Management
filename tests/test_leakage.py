"""Mandatory leakage tests (Hard Rule 3): no future, current-bin, not-ok, or cross-load leakage."""

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor

from emgmt.data.quality import FLAG_MISSING, FLAG_OK, FLAG_SUSPECT, fit_load_quality_thresholds
from emgmt.features.build import (
    assign_chronological_split,
    build_lag_and_rolling_features,
    prepare_lagged_zone_indoor_temp,
)
from emgmt.features.forecast_features import (
    LeakFreeFeaturePreprocessor,
    add_temporal_and_seasonal_features,
)
from emgmt.models.baselines import predict_seasonal_mean_4w


def test_chronological_split_is_strictly_ordered() -> None:
    ts = pd.Series(pd.date_range("2026-01-01", periods=100, freq="15min", tz="Asia/Bangkok"))
    splits, cutoffs = assign_chronological_split(ts, 0.60, 0.20, 0.20)
    assert (splits == "train").sum() == 60
    assert (splits == "val").sum() == 20
    assert (splits == "test").sum() == 20
    assert ts[splits == "train"].max() < ts[splits == "val"].min()
    assert ts[splits == "val"].max() < ts[splits == "test"].min()
    assert cutoffs["train_end"] < cutoffs["val_end"]


def test_thresholds_fitted_on_train_only_ignore_test_spikes() -> None:
    idx = pd.date_range("2026-01-01", periods=10, freq="1min", tz="Asia/Bangkok")
    df = pd.DataFrame({"load_a": [100.0] * 6 + [50000.0] * 4}, index=idx)
    thresh = fit_load_quality_thresholds(df.iloc[:6])
    assert thresh["load_a"].rated_power_w == pytest.approx(100.0)


def test_no_future_current_not_ok_or_cross_load_leakage() -> None:
    idx = pd.date_range("2026-01-01 00:15", periods=10, freq="15min", tz="Asia/Bangkok")
    base = pd.DataFrame(
        {
            "bin_end": list(idx) + list(idx),
            "load_id": ["A"] * 10 + ["B"] * 10,
            "mean_power_w": [100.0 * (i + 1) for i in range(10)] + [50.0] * 10,
            "quality_flag": [FLAG_OK] * 20,
        }
    )
    # Mark t=3 of load A as suspect and t=5 of load A as missing
    base.loc[3, "quality_flag"] = FLAG_SUSPECT
    base.loc[5, "quality_flag"] = FLAG_MISSING

    feat_orig = build_lag_and_rolling_features(base)

    # Perturb future at t=8, current at t=7, not-ok at t=3 & t=5, and load B at t=7
    perturbed = base.copy()
    perturbed.loc[8, "mean_power_w"] = 999999.0  # future relative to t=7
    perturbed.loc[7, "mean_power_w"] = 888888.0  # current bin at t=7
    perturbed.loc[3, "mean_power_w"] = 777777.0  # suspect bin at t=3
    perturbed.loc[5, "mean_power_w"] = 666666.0  # missing bin at t=5
    perturbed.loc[17, "mean_power_w"] = 555555.0  # other load B at t=7

    feat_pert = build_lag_and_rolling_features(perturbed)

    mask_a7_orig = (feat_orig["load_id"] == "A") & (feat_orig["bin_end"] == idx[7])
    mask_a7_pert = (feat_pert["load_id"] == "A") & (feat_pert["bin_end"] == idx[7])
    row_a7_orig = feat_orig[mask_a7_orig].iloc[0]
    row_a7_pert = feat_pert[mask_a7_pert].iloc[0]

    for col in ("lag_1_w", "lag_4_w", "roll_mean_4_w"):
        assert row_a7_orig[col] == pytest.approx(row_a7_pert[col], nan_ok=True)

    assert np.isnan(row_a7_orig["lag_4_w"])  # t=3 is suspect -> excluded
    assert row_a7_orig["roll_mean_4_w"] == pytest.approx(600.0)  # mean of t=4 (500) and t=6 (700)

    # Because t=3 was suspect and t=5 was missing, lag_1_w at t=4 and t=6 must be NaN
    row_a4 = feat_orig[(feat_orig["load_id"] == "A") & (feat_orig["bin_end"] == idx[4])].iloc[0]
    row_a6 = feat_orig[(feat_orig["load_id"] == "A") & (feat_orig["bin_end"] == idx[6])].iloc[0]
    assert np.isnan(row_a4["lag_1_w"])
    assert np.isnan(row_a6["lag_1_w"])


def test_indoor_temperature_is_strictly_lagged() -> None:
    idx = pd.date_range("2026-01-01 00:00", periods=30, freq="1min", tz="Asia/Bangkok")
    sensors = pd.DataFrame({"Floor2_z1_temp_c": [24.0] * 15 + [28.0] * 15}, index=idx)
    res = prepare_lagged_zone_indoor_temp(sensors).set_index("bin_end")
    t1 = pd.Timestamp("2026-01-01 00:15", tz="Asia/Bangkok")
    t2 = pd.Timestamp("2026-01-01 00:30", tz="Asia/Bangkok")
    # At bin_end 00:15 (covers 00:00..00:14), lag1 must be NaN (cannot see 24.0!)
    assert np.isnan(res.loc[t1, "indoor_temp_lag1_c"])
    # At bin_end 00:30 (covers 00:15..00:29 where temp was 28.0), lag1 must be 24.0!
    assert res.loc[t2, "indoor_temp_lag1_c"] == pytest.approx(24.0)


def test_month_season_added_only_for_full_year_span() -> None:
    short_idx = pd.date_range("2026-01-01", periods=30 * 96, freq="15min", tz="Asia/Bangkok")
    short_df = pd.DataFrame({"bin_end": short_idx, "mean_power_w": 100.0})
    out_short, used_short = add_temporal_and_seasonal_features(short_df)
    assert used_short is False
    assert "month" not in out_short.columns
    assert "season" not in out_short.columns

    long_idx = pd.date_range("2025-01-01", periods=370, freq="1D", tz="Asia/Bangkok")
    long_df = pd.DataFrame({"bin_end": long_idx, "mean_power_w": 100.0})
    out_long, used_long = add_temporal_and_seasonal_features(long_df)
    assert used_long is True
    assert "month" in out_long.columns
    assert "season" in out_long.columns


def test_removing_or_shuffling_future_readings_does_not_change_predictions() -> None:
    # Synthetic time series for leakage verification (explicitly synthetic)
    rng = np.random.default_rng(42)
    n_bins = 96 * 35  # 5 weeks of 15-min bins
    idx = pd.date_range("2026-01-01 00:15", periods=n_bins, freq="15min", tz="Asia/Bangkok")
    raw_df = pd.DataFrame(
        {
            "bin_end": idx,
            "load_id": "synthetic_load_1",
            "mean_power_w": 500.0 + 200.0 * np.sin(np.arange(n_bins) * 2 * np.pi / 96)
            + rng.normal(0.0, 20.0, size=n_bins),
            "quality_flag": FLAG_OK,
            "outside_temp_c": 30.0 + 4.0 * np.sin(np.arange(n_bins) * 2 * np.pi / 96),
            "outside_rh_pct": 65.0,
            "indoor_temp_lag1_c": 24.0,
            "building_area_sqm": 11700.0,
        }
    )

    cutoff_ts = idx[96 * 30 - 1]
    train_end_ts = idx[96 * 25 - 1]

    # Fit preprocessor & LightGBM strictly on training portion (first 25 days)
    full_feat = build_lag_and_rolling_features(raw_df)
    train_part = full_feat[full_feat["bin_end"] <= train_end_ts]
    prep = LeakFreeFeaturePreprocessor.fit(train_part, include_seasonal=False)
    x_tr, s_tr = prep.transform(train_part)
    model = LGBMRegressor(n_estimators=30, random_state=42, verbose=-1)
    model.fit(x_tr, train_part["mean_power_w"].to_numpy() / s_tr)

    # 1. Baseline + model predictions on full timeline, evaluated on [train_end, cutoff_ts]
    eval_mask_full = (full_feat["bin_end"] > train_end_ts) & (full_feat["bin_end"] <= cutoff_ts)
    x_eval_full, s_eval_full = prep.transform(full_feat.loc[eval_mask_full])
    pred_full = np.clip(model.predict(x_eval_full) * s_eval_full, 0.0, None)
    seas_full = predict_seasonal_mean_4w(full_feat, warmup_weeks=4).loc[eval_mask_full].to_numpy()

    # 2. Remove all future rows (> cutoff_ts)
    trunc_raw = raw_df[raw_df["bin_end"] <= cutoff_ts].copy()
    trunc_feat = build_lag_and_rolling_features(trunc_raw)
    eval_mask_trunc = (trunc_feat["bin_end"] > train_end_ts) & (trunc_feat["bin_end"] <= cutoff_ts)
    x_eval_trunc, s_eval_trunc = prep.transform(trunc_feat.loc[eval_mask_trunc])
    pred_trunc = np.clip(model.predict(x_eval_trunc) * s_eval_trunc, 0.0, None)
    seas_trunc = (
        predict_seasonal_mean_4w(trunc_feat, warmup_weeks=4).loc[eval_mask_trunc].to_numpy()
    )

    np.testing.assert_allclose(pred_full, pred_trunc, rtol=0, atol=1e-6)
    np.testing.assert_allclose(seas_full, seas_trunc, rtol=0, atol=1e-6, equal_nan=True)

    # 3. Shuffle all future values (> cutoff_ts)
    shuf_raw = raw_df.copy()
    fut_mask = shuf_raw["bin_end"] > cutoff_ts
    shuf_vals = shuf_raw.loc[fut_mask, "mean_power_w"].to_numpy().copy()
    rng.shuffle(shuf_vals)
    shuf_raw.loc[fut_mask, "mean_power_w"] = shuf_vals * 10.0 + 5000.0
    shuf_feat = build_lag_and_rolling_features(shuf_raw)
    eval_mask_shuf = (shuf_feat["bin_end"] > train_end_ts) & (shuf_feat["bin_end"] <= cutoff_ts)
    x_eval_shuf, s_eval_shuf = prep.transform(shuf_feat.loc[eval_mask_shuf])
    pred_shuf = np.clip(model.predict(x_eval_shuf) * s_eval_shuf, 0.0, None)
    seas_shuf = (
        predict_seasonal_mean_4w(shuf_feat, warmup_weeks=4).loc[eval_mask_shuf].to_numpy()
    )

    np.testing.assert_allclose(pred_full, pred_shuf, rtol=0, atol=1e-6)
    np.testing.assert_allclose(seas_full, seas_shuf, rtol=0, atol=1e-6, equal_nan=True)
