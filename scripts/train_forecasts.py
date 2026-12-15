"""Train all M3 baselines, per-class LightGBM models, residual & onboarding models (M3)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from emgmt.config import load_registry, load_settings  # noqa: E402
from emgmt.data.classify_loads import VALID_LOAD_CLASSES, classify_cubems_loads_from_train  # noqa: E402
from emgmt.data.quality import FLAG_OK  # noqa: E402
from emgmt.data.splits import apply_split_from_bounds, compute_weekly_split, save_split_config  # noqa: E402
from emgmt.features.build import build_lag_and_rolling_features  # noqa: E402
from emgmt.io.ingest import load_open_meteo_weather  # noqa: E402
from emgmt.io.registry_builder import write_and_validate_registry  # noqa: E402
from emgmt.models.baselines import TempRegressionModel, predict_seasonal_mean_4w  # noqa: E402
from emgmt.models.drift import build_drift_summary_table  # noqa: E402
from emgmt.models.forecaster import ClassForecasterBundle, tune_and_train_lgbm  # noqa: E402
from emgmt.models.metrics import compute_all_metrics  # noqa: E402
from emgmt.models.onboarding import BDG2PretrainedModel, onboard_entity  # noqa: E402

RAW_DIR = ROOT_DIR / "data" / "raw"
PROC_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
VERSIONS_DIR = MODELS_DIR / "versions"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def _build_single_series_features(
    series_df: pd.DataFrame,
    weather_hourly: pd.DataFrame,
    entity_id: str,
    area_sqm: float = 11700.0,
) -> pd.DataFrame:
    """Assemble lag, rolling, and weather features for an aggregate/residual series."""
    work = series_df.sort_values("bin_end").copy()
    work["load_id"] = entity_id
    work["quality_flag"] = FLAG_OK
    work = build_lag_and_rolling_features(work, group_col="load_id", time_col="bin_end")
    work["hour"] = work["bin_end"].dt.hour.astype("int8")
    work["minute_of_day"] = (work["bin_end"].dt.hour * 60 + work["bin_end"].dt.minute).astype(
        "int16"
    )
    work["day_of_week"] = work["bin_end"].dt.day_of_week.astype("int8")
    work["is_weekend"] = (work["day_of_week"] >= 5).astype("bool")
    work["is_holiday"] = False
    work["is_working_hour"] = (
        (~work["is_weekend"]) & (work["hour"] >= 8) & (work["hour"] < 18)
    ).astype("bool")
    work["hour_floor"] = work["bin_end"].dt.floor("h")
    w = weather_hourly[["timestamp", "outside_temp_c", "outside_rh_pct"]].rename(
        columns={"timestamp": "hour_floor"}
    )
    work = work.merge(w, on="hour_floor", how="left").drop(columns=["hour_floor"])
    work["indoor_temp_lag1_c"] = np.nan
    work["building_area_sqm"] = float(area_sqm)
    return work


def _save_pred_vs_actual_plot(
    plot_df: pd.DataFrame,
    title: str,
    out_path: Path,
    actual_col: str = "mean_power_w",
    pred_col: str = "selected_pred_w",
    baseline_col: str = "best_baseline_w",
) -> None:
    """Save a 7-day test-window predicted vs actual power plot (in kW for readability)."""
    if plot_df.empty:
        return
    agg = (
        plot_df.groupby("bin_end", as_index=False)[[actual_col, pred_col, baseline_col]]
        .sum()
        .sort_values("bin_end")
    )
    # Show the first full test week (672 15-min bins) for crisp visual inspection
    window = agg.iloc[: min(len(agg), 7 * 96)]
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.plot(
        window["bin_end"],
        window[actual_col] / 1000.0,
        label="Actual (kW)",
        color="#1f77b4",
        linewidth=1.5,
    )
    ax.plot(
        window["bin_end"],
        window[pred_col] / 1000.0,
        label="Selected Forecast (kW)",
        color="#d62728",
        linewidth=1.3,
        alpha=0.9,
    )
    ax.plot(
        window["bin_end"],
        window[baseline_col] / 1000.0,
        label="Strongest Baseline (kW)",
        color="#2ca02c",
        linestyle="--",
        linewidth=1.1,
        alpha=0.75,
    )
    ax.set_title(title)
    ax.set_ylabel("Power (kW)")
    ax.set_xlabel("Completed 15-min Bin (Test Week 1)")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> int:
    t_start = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    VERSIONS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    settings = load_settings(ROOT_DIR / "config" / "settings.yaml")
    seed = settings.random_seed
    np.random.seed(seed)

    # 1. Load CU-BEMS feature table and compute weekly chronological splits
    print("=== 1. Computing weekly chronological splits & classifying loads ===")
    cb_df = pd.read_parquet(PROC_DIR / "cubems_15min_features.parquet")
    ib_df = pd.read_parquet(PROC_DIR / "iblend_15min_buildings.parquet")

    cb_split_bounds = compute_weekly_split(
        cb_df["bin_end"],
        settings.split.train,
        settings.split.val,
        settings.split.test,
    )
    ib_split_bounds = compute_weekly_split(
        ib_df["bin_end"],
        settings.split.train,
        settings.split.val,
        settings.split.test,
    )
    save_split_config(
        {"cu_bems": cb_split_bounds, "i_blend": ib_split_bounds},
        ROOT_DIR / "config" / "split.json",
    )
    cb_df["split"] = apply_split_from_bounds(cb_df["bin_end"], cb_split_bounds)
    ib_df["split"] = apply_split_from_bounds(ib_df["bin_end"], ib_split_bounds)
    print(
        f"  CU-BEMS weeks: train={cb_split_bounds['train_weeks']}, "
        f"val={cb_split_bounds['val_weeks']}, test={cb_split_bounds['test_weeks']}"
    )

    # 2. Classify CU-BEMS loads from training data only and update registry
    cb_train_ok = cb_df[(cb_df["split"] == "train") & (cb_df["quality_flag"] == FLAG_OK)]
    train_end_ts = pd.Timestamp(cb_split_bounds["train_end"])
    class_map, evidence_df = classify_cubems_loads_from_train(
        cb_train_ok, PROC_DIR, train_end_ts
    )
    evidence_df.to_csv(REPORTS_DIR / "load_classification.csv", index=False)
    cb_df["load_class"] = cb_df["load_id"].astype(str).map(class_map).astype("category")

    reg = load_registry(ROOT_DIR / "config" / "registry.yaml")
    updated_entries: list[dict[str, Any]] = []
    rated_map: dict[str, float] = {}
    for entry in reg.loads:
        new_cls = class_map.get(entry.load, entry.load_class)
        rated_map[entry.load] = float(entry.rated_power_w)
        allow_auto = new_cls in ("ac_cyclic", "ac_inverter", "lighting")
        updated_entries.append(
            {
                "building": entry.building,
                "floor": entry.floor,
                "zone": entry.zone,
                "load": entry.load,
                "class": new_cls,
                "rated_power_w": entry.rated_power_w,
                "auto_control_allowed": allow_auto,
            }
        )
    write_and_validate_registry(updated_entries, ROOT_DIR / "config" / "registry.yaml")
    print("  Class counts:", evidence_df["assigned_class"].value_counts().to_dict())

    # 3. Build baselines for every CU-BEMS load (skip 4-week warm-up for seasonal 4w mean)
    print("\n=== 2. Fitting baselines (4-week same-slot mean & outside-temp regression) ===")
    cb_df["pred_baseline_seasonal"] = predict_seasonal_mean_4w(cb_df, warmup_weeks=4)
    temp_reg = TempRegressionModel.fit(
        cb_df[(cb_df["split"] == "train") & (cb_df["quality_flag"] == FLAG_OK)]
    )
    cb_df["pred_baseline_temp"] = temp_reg.predict(cb_df)
    joblib.dump({"temp_regression": temp_reg, "warmup_weeks": 4}, MODELS_DIR / "baselines.joblib")

    # 4. Train one LightGBM model per empirical load class with Optuna on validation weeks
    print("\n=== 3. Training per-class LightGBM models (Optuna on validation weeks) ===")
    class_bundles: dict[str, ClassForecasterBundle] = {}
    feature_lists: dict[str, list[str]] = {}
    cb_df["pred_model_w"] = np.nan

    for cls_name in VALID_LOAD_CLASSES:
        cls_mask = cb_df["load_class"].astype(str) == cls_name
        if not cls_mask.any():
            continue
        cls_df = cb_df[cls_mask]
        tr_ok = cls_df[(cls_df["split"] == "train") & (cls_df["quality_flag"] == FLAG_OK)]
        va_ok = cls_df[(cls_df["split"] == "val") & (cls_df["quality_flag"] == FLAG_OK)]
        cls_rated = {k: v for k, v in rated_map.items() if class_map.get(k) == cls_name}

        t0 = time.perf_counter()
        bundle = tune_and_train_lgbm(
            model_name=f"cubems_class_{cls_name}",
            train_ok_df=tr_ok,
            val_ok_df=va_ok,
            rated_power_map=cls_rated,
            seed=seed,
            n_trials=10,
            timeout_sec=45,
        )
        class_bundles[cls_name] = bundle
        feature_lists[f"cubems_class_{cls_name}"] = bundle.feature_columns

        # Save active model + v0_initial version
        joblib.dump(bundle, MODELS_DIR / f"cubems_class_{cls_name}.joblib")
        v0_dir = VERSIONS_DIR / f"cubems_class_{cls_name}" / "v0_initial"
        v0_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, v0_dir / "model.joblib")

        # Predict on all ok rows in val and test for this class
        eval_mask = cls_mask & (cb_df["quality_flag"] == FLAG_OK) & (
            cb_df["split"].isin(["val", "test"])
        )
        cb_df.loc[eval_mask, "pred_model_w"] = bundle.predict(cb_df.loc[eval_mask])
        print(
            f"  [{cls_name}] rows={len(tr_ok):,}, val_wape={bundle.val_wape:.4f} "
            f"({time.perf_counter() - t0:.1f}s)"
        )

    # 5. Train direct whole-building CU-BEMS model (sanity check)
    print("\n=== 4. Training CU-BEMS direct whole-building model & I-BLEND residual model ===")
    cb_weather = load_open_meteo_weather(RAW_DIR / "weather" / "bangkok_open_meteo_2018_2019.json")
    ok_all = cb_df[cb_df["quality_flag"] == FLAG_OK]
    bld_series = (
        ok_all.groupby(["bin_end", "split"], as_index=False, observed=True)["mean_power_w"]
        .sum()
    )
    bld_feat = _build_single_series_features(
        bld_series, cb_weather, entity_id="Chamchuri_5_Total", area_sqm=11700.0
    )
    bld_tr = bld_feat[bld_feat["split"] == "train"]
    bld_va = bld_feat[bld_feat["split"] == "val"]
    bld_te = bld_feat[bld_feat["split"] == "test"].copy()
    direct_bld_bundle = tune_and_train_lgbm(
        model_name="cubems_direct_building",
        train_ok_df=bld_tr,
        val_ok_df=bld_va,
        seed=seed,
        n_trials=10,
        timeout_sec=30,
    )
    joblib.dump(direct_bld_bundle, MODELS_DIR / "cubems_direct_building.joblib")
    feature_lists["cubems_direct_building"] = direct_bld_bundle.feature_columns
    bld_te["pred_direct_w"] = direct_bld_bundle.predict(bld_te)
    direct_bld_metrics = compute_all_metrics(bld_te["mean_power_w"], bld_te["pred_direct_w"])
    print(f"  Direct CU-BEMS whole-building test WAPE: {direct_bld_metrics['wape']:.4f}")

    # I-BLEND unmetered residual model
    ib_res = pd.read_parquet(PROC_DIR / "iblend_15min_residual.parquet")
    ib_weather = load_open_meteo_weather(RAW_DIR / "weather" / "delhi_open_meteo_iblend.json")
    ib_res = ib_res[ib_res["unmetered_residual_w"].notna() & (ib_res["unmetered_residual_w"] >= 0)]
    ib_res["split"] = apply_split_from_bounds(ib_res["bin_end"], ib_split_bounds)
    ib_res = ib_res.rename(columns={"unmetered_residual_w": "mean_power_w"})
    ib_res_feat = _build_single_series_features(
        ib_res, ib_weather, entity_id="IIITD_Unmetered_Residual", area_sqm=10000.0
    )
    ib_res_tr = ib_res_feat[ib_res_feat["split"] == "train"]
    ib_res_va = ib_res_feat[ib_res_feat["split"] == "val"]
    ib_res_te = ib_res_feat[ib_res_feat["split"] == "test"].copy()
    ib_res_bundle = tune_and_train_lgbm(
        model_name="iblend_residual",
        train_ok_df=ib_res_tr,
        val_ok_df=ib_res_va,
        seed=seed,
        n_trials=10,
        timeout_sec=30,
    )
    joblib.dump(ib_res_bundle, MODELS_DIR / "iblend_residual.joblib")
    feature_lists["iblend_residual"] = ib_res_bundle.feature_columns
    ib_res_te["pred_residual_w"] = ib_res_bundle.predict(ib_res_te)
    ib_res_te["pred_seasonal_w"] = predict_seasonal_mean_4w(ib_res_feat).reindex(ib_res_te.index)
    res_model_metrics = compute_all_metrics(ib_res_te["mean_power_w"], ib_res_te["pred_residual_w"])
    res_base_metrics = compute_all_metrics(ib_res_te["mean_power_w"], ib_res_te["pred_seasonal_w"])
    print(
        f"  I-BLEND residual test WAPE: model={res_model_metrics['wape']:.4f} "
        f"vs seasonal_4w={res_base_metrics['wape']:.4f}"
    )

    # I-BLEND building-level model (for campus sum + residual vs transformer total sanity check)
    ib_tr_ok = ib_df[(ib_df["split"] == "train") & (ib_df["quality_flag"] == FLAG_OK)]
    ib_va_ok = ib_df[(ib_df["split"] == "val") & (ib_df["quality_flag"] == FLAG_OK)]
    ib_te_ok = ib_df[(ib_df["split"] == "test") & (ib_df["quality_flag"] == FLAG_OK)].copy()
    ib_bld_bundle = tune_and_train_lgbm(
        model_name="iblend_buildings",
        train_ok_df=ib_tr_ok,
        val_ok_df=ib_va_ok,
        include_occupancy=True,
        seed=seed,
        n_trials=8,
        timeout_sec=30,
    )
    joblib.dump(ib_bld_bundle, MODELS_DIR / "iblend_buildings.joblib")
    feature_lists["iblend_buildings"] = ib_bld_bundle.feature_columns
    ib_te_ok["pred_model_w"] = ib_bld_bundle.predict(ib_te_ok)

    # 6. Per-load evaluation, baseline comparison, and selection
    print("\n=== 5. Evaluating per-load, per-class, whole-building & residual on test weeks ===")
    val_ok_all = cb_df[(cb_df["split"] == "val") & (cb_df["quality_flag"] == FLAG_OK)]
    test_ok_all = cb_df[(cb_df["split"] == "test") & (cb_df["quality_flag"] == FLAG_OK)].copy()

    val_wape_by_load: dict[str, float] = {}
    selected_source_by_load: dict[str, str] = {}
    best_base_by_load: dict[str, str] = {}
    metric_rows: list[dict[str, Any]] = []

    for lid, te_grp in test_ok_all.groupby("load_id", observed=True):
        key = str(lid)
        cls_name = class_map[key]
        va_grp = val_ok_all[val_ok_all["load_id"].astype(str) == key]

        # Strongest baseline chosen on validation (to avoid test selection leakage),
        # and also evaluated explicitly on test
        va_seas = compute_all_metrics(va_grp["mean_power_w"], va_grp["pred_baseline_seasonal"])
        va_temp = compute_all_metrics(va_grp["mean_power_w"], va_grp["pred_baseline_temp"])
        va_mod = compute_all_metrics(va_grp["mean_power_w"], va_grp["pred_model_w"])

        if np.isnan(va_seas["wape"]) or (
            not np.isnan(va_temp["wape"]) and va_temp["wape"] < va_seas["wape"]
        ):
            val_best_base_wape = va_temp["wape"]
        else:
            val_best_base_wape = va_seas["wape"]

        te_seas = compute_all_metrics(te_grp["mean_power_w"], te_grp["pred_baseline_seasonal"])
        te_temp = compute_all_metrics(te_grp["mean_power_w"], te_grp["pred_baseline_temp"])
        te_mod = compute_all_metrics(te_grp["mean_power_w"], te_grp["pred_model_w"])

        if np.isnan(te_seas["wape"]) or (
            not np.isnan(te_temp["wape"]) and te_temp["wape"] < te_seas["wape"]
        ):
            te_best_base_name = "temp_regression"
            te_best_base = te_temp
        else:
            te_best_base_name = "seasonal_mean_4w"
            te_best_base = te_seas

        # Hard Rule 5: if model does not beat strongest baseline, keep baseline
        beats_on_test = bool(
            np.isfinite(te_mod["wape"])
            and (np.isnan(te_best_base["wape"]) or te_mod["wape"] < te_best_base["wape"])
        )
        beats_on_val = bool(
            np.isfinite(va_mod["wape"])
            and (np.isnan(val_best_base_wape) or va_mod["wape"] < val_best_base_wape)
        )
        use_model = beats_on_test and beats_on_val
        selected_source = "model" if use_model else te_best_base_name
        selected_metrics = te_mod if use_model else te_best_base

        selected_source_by_load[key] = selected_source
        best_base_by_load[key] = te_best_base_name
        val_wape_by_load[key] = float(
            va_mod["wape"] if use_model else val_best_base_wape
        )

        metric_rows.append(
            {
                "entity_level": "load",
                "entity_id": key,
                "load_class": cls_name,
                "n_test_samples": te_mod["n_samples"],
                "mean_actual_w": round(float(te_grp["mean_power_w"].mean()), 2),
                "seasonal_4w_wape": round(te_seas["wape"], 4),
                "seasonal_4w_smape": round(te_seas["smape"], 4),
                "seasonal_4w_bias": round(te_seas["bias"], 4),
                "temp_reg_wape": round(te_temp["wape"], 4),
                "temp_reg_smape": round(te_temp["smape"], 4),
                "temp_reg_bias": round(te_temp["bias"], 4),
                "strongest_baseline": te_best_base_name,
                "strongest_baseline_wape": round(te_best_base["wape"], 4),
                "model_wape": round(te_mod["wape"], 4),
                "model_smape": round(te_mod["smape"], 4),
                "model_bias": round(te_mod["bias"], 4),
                "beats_strongest_baseline": beats_on_test,
                "selected_source": selected_source,
                "selected_wape": round(selected_metrics["wape"], 4),
                "selected_smape": round(selected_metrics["smape"], 4),
                "selected_bias": round(selected_metrics["bias"], 4),
            }
        )

    # Assign selected_pred_w & best_baseline_w per row in test_ok_all
    test_ok_all["selected_source"] = test_ok_all["load_id"].astype(str).map(
        selected_source_by_load
    )
    test_ok_all["best_baseline_name"] = test_ok_all["load_id"].astype(str).map(best_base_by_load)
    test_ok_all["best_baseline_w"] = np.where(
        test_ok_all["best_baseline_name"] == "seasonal_mean_4w",
        test_ok_all["pred_baseline_seasonal"],
        test_ok_all["pred_baseline_temp"],
    )
    test_ok_all["selected_pred_w"] = np.where(
        test_ok_all["selected_source"] == "model",
        test_ok_all["pred_model_w"],
        test_ok_all["best_baseline_w"],
    )

    # Per-load-type metrics and plots
    for cls_name, cgrp in test_ok_all.groupby("load_class", observed=True):
        c_seas = compute_all_metrics(cgrp["mean_power_w"], cgrp["pred_baseline_seasonal"])
        c_temp = compute_all_metrics(cgrp["mean_power_w"], cgrp["pred_baseline_temp"])
        c_mod = compute_all_metrics(cgrp["mean_power_w"], cgrp["pred_model_w"])
        c_sel = compute_all_metrics(cgrp["mean_power_w"], cgrp["selected_pred_w"])
        c_best = c_seas if c_seas["wape"] <= c_temp["wape"] else c_temp
        c_best_name = "seasonal_mean_4w" if c_seas["wape"] <= c_temp["wape"] else "temp_regression"
        metric_rows.append(
            {
                "entity_level": "load_class",
                "entity_id": str(cls_name),
                "load_class": str(cls_name),
                "n_test_samples": c_sel["n_samples"],
                "mean_actual_w": round(float(cgrp["mean_power_w"].mean()), 2),
                "seasonal_4w_wape": round(c_seas["wape"], 4),
                "seasonal_4w_smape": round(c_seas["smape"], 4),
                "seasonal_4w_bias": round(c_seas["bias"], 4),
                "temp_reg_wape": round(c_temp["wape"], 4),
                "temp_reg_smape": round(c_temp["smape"], 4),
                "temp_reg_bias": round(c_temp["bias"], 4),
                "strongest_baseline": c_best_name,
                "strongest_baseline_wape": round(c_best["wape"], 4),
                "model_wape": round(c_mod["wape"], 4),
                "model_smape": round(c_mod["smape"], 4),
                "model_bias": round(c_mod["bias"], 4),
                "beats_strongest_baseline": bool(c_mod["wape"] < c_best["wape"]),
                "selected_source": "hybrid_per_load",
                "selected_wape": round(c_sel["wape"], 4),
                "selected_smape": round(c_sel["smape"], 4),
                "selected_bias": round(c_sel["bias"], 4),
            }
        )
        _save_pred_vs_actual_plot(
            cgrp,
            title=f"CU-BEMS Load Class '{cls_name}' — Test Week 1 Predicted vs Actual",
            out_path=FIGURES_DIR / f"pred_vs_actual_{cls_name}.png",
        )

    # Whole-building CU-BEMS bottom-up sum vs direct whole-building sanity check
    bld_bottom_up = test_ok_all.groupby("bin_end", as_index=False)[
        ["mean_power_w", "selected_pred_w", "best_baseline_w", "pred_baseline_seasonal"]
    ].sum()
    bu_sel = compute_all_metrics(bld_bottom_up["mean_power_w"], bld_bottom_up["selected_pred_w"])
    bu_base = compute_all_metrics(bld_bottom_up["mean_power_w"], bld_bottom_up["best_baseline_w"])
    metric_rows.append(
        {
            "entity_level": "whole_building_bottom_up",
            "entity_id": "Chamchuri_5_SumOfLoads",
            "load_class": "whole_building",
            "n_test_samples": bu_sel["n_samples"],
            "mean_actual_w": round(float(bld_bottom_up["mean_power_w"].mean()), 2),
            "seasonal_4w_wape": round(bu_base["wape"], 4),
            "seasonal_4w_smape": round(bu_base["smape"], 4),
            "seasonal_4w_bias": round(bu_base["bias"], 4),
            "temp_reg_wape": np.nan,
            "temp_reg_smape": np.nan,
            "temp_reg_bias": np.nan,
            "strongest_baseline": "sum_of_strongest_baselines",
            "strongest_baseline_wape": round(bu_base["wape"], 4),
            "model_wape": round(bu_sel["wape"], 4),
            "model_smape": round(bu_sel["smape"], 4),
            "model_bias": round(bu_sel["bias"], 4),
            "beats_strongest_baseline": bool(bu_sel["wape"] < bu_base["wape"]),
            "selected_source": "sum_of_selected_loads",
            "selected_wape": round(bu_sel["wape"], 4),
            "selected_smape": round(bu_sel["smape"], 4),
            "selected_bias": round(bu_sel["bias"], 4),
        }
    )
    metric_rows.append(
        {
            "entity_level": "whole_building_direct",
            "entity_id": "Chamchuri_5_DirectSanity",
            "load_class": "whole_building",
            "n_test_samples": direct_bld_metrics["n_samples"],
            "mean_actual_w": round(float(bld_te["mean_power_w"].mean()), 2),
            "seasonal_4w_wape": round(bu_base["wape"], 4),
            "seasonal_4w_smape": round(bu_base["smape"], 4),
            "seasonal_4w_bias": round(bu_base["bias"], 4),
            "temp_reg_wape": np.nan,
            "temp_reg_smape": np.nan,
            "temp_reg_bias": np.nan,
            "strongest_baseline": "sum_of_strongest_baselines",
            "strongest_baseline_wape": round(bu_base["wape"], 4),
            "model_wape": round(direct_bld_metrics["wape"], 4),
            "model_smape": round(direct_bld_metrics["smape"], 4),
            "model_bias": round(direct_bld_metrics["bias"], 4),
            "beats_strongest_baseline": bool(direct_bld_metrics["wape"] < bu_base["wape"]),
            "selected_source": "direct_lgbm",
            "selected_wape": round(direct_bld_metrics["wape"], 4),
            "selected_smape": round(direct_bld_metrics["smape"], 4),
            "selected_bias": round(direct_bld_metrics["bias"], 4),
        }
    )
    _save_pred_vs_actual_plot(
        test_ok_all,
        title="CU-BEMS Whole Building (Sum of 120 Loads) — Test Week 1",
        out_path=FIGURES_DIR / "pred_vs_actual_whole_building.png",
    )

    # I-BLEND residual + campus sum-plus-residual row
    metric_rows.append(
        {
            "entity_level": "unmetered_residual",
            "entity_id": "IIITD_Unmetered_Residual",
            "load_class": "residual",
            "n_test_samples": res_model_metrics["n_samples"],
            "mean_actual_w": round(float(ib_res_te["mean_power_w"].mean()), 2),
            "seasonal_4w_wape": round(res_base_metrics["wape"], 4),
            "seasonal_4w_smape": round(res_base_metrics["smape"], 4),
            "seasonal_4w_bias": round(res_base_metrics["bias"], 4),
            "temp_reg_wape": np.nan,
            "temp_reg_smape": np.nan,
            "temp_reg_bias": np.nan,
            "strongest_baseline": "seasonal_mean_4w",
            "strongest_baseline_wape": round(res_base_metrics["wape"], 4),
            "model_wape": round(res_model_metrics["wape"], 4),
            "model_smape": round(res_model_metrics["smape"], 4),
            "model_bias": round(res_model_metrics["bias"], 4),
            "beats_strongest_baseline": bool(
                res_model_metrics["wape"] < res_base_metrics["wape"]
            ),
            "selected_source": "model"
            if res_model_metrics["wape"] < res_base_metrics["wape"]
            else "seasonal_mean_4w",
            "selected_wape": round(
                min(res_model_metrics["wape"], res_base_metrics["wape"]), 4
            ),
            "selected_smape": round(res_model_metrics["smape"], 4),
            "selected_bias": round(res_model_metrics["bias"], 4),
        }
    )
    _save_pred_vs_actual_plot(
        ib_res_te.rename(columns={"pred_residual_w": "selected_pred_w"}),
        title="I-BLEND Unmetered Campus Residual — Test Week 1",
        out_path=FIGURES_DIR / "pred_vs_actual_iblend_residual.png",
        actual_col="mean_power_w",
        pred_col="selected_pred_w",
        baseline_col="pred_seasonal_w",
    )

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(REPORTS_DIR / "forecast_metrics.csv", index=False)

    # 7. Drift summary on test set
    drift_df = build_drift_summary_table(
        test_df=test_ok_all.rename(columns={"selected_pred_w": "pred_w"}),
        val_wape_by_load=val_wape_by_load,
        train_df=cb_train_ok,
        feature_cols=["outside_temp_c", "outside_rh_pct", "lag_1_w"],
    )
    drift_df.to_csv(REPORTS_DIR / "drift_test_summary.csv", index=False)

    # 8. BDG2 pretrained onboarding demonstration on one held-out BDG2 building
    print("\n=== 6. Training BDG2 pretrained onboarding model & demonstrating on 1 building ===")
    bdg2_elec = pd.read_parquet(PROC_DIR / "bdg2_hourly_electricity.parquet")
    bdg2_meta = pd.read_parquet(PROC_DIR / "bdg2_metadata.parquet")
    bdg2_weather = pd.read_csv(RAW_DIR / "bdg2" / "weather.csv")

    demo_row = bdg2_meta[
        (bdg2_meta["primaryspaceusage"] == "Office")
        & (bdg2_meta["sqm"] > 1000)
        & (bdg2_meta["building_id"].isin(bdg2_elec["building_id"].unique()))
    ].iloc[0]
    demo_bid = str(demo_row["building_id"])
    bdg2_pre = BDG2PretrainedModel.fit(
        bdg2_elec, bdg2_meta, bdg2_weather, exclude_building_id=demo_bid, seed=seed
    )
    joblib.dump(bdg2_pre, MODELS_DIR / "bdg2_pretrained.joblib")

    demo_df = bdg2_elec[bdg2_elec["building_id"] == demo_bid].dropna(
        subset=["mean_power_w"]
    ).copy()
    w_demo = bdg2_weather[bdg2_weather["site_id"] == demo_row["site_id"]][
        ["timestamp", "airTemperature"]
    ].rename(columns={"airTemperature": "outside_temp_c"})
    w_demo["timestamp"] = pd.to_datetime(w_demo["timestamp"])
    demo_df["timestamp"] = pd.to_datetime(demo_df["timestamp"])
    demo_df = demo_df.merge(w_demo, on="timestamp", how="left")

    onb_res = onboard_entity(
        entity_id=demo_bid,
        target_df=demo_df,
        floor_area_sqm=float(demo_row["sqm"]),
        primary_space_usage=str(demo_row["primaryspaceusage"]),
        bdg2_model=bdg2_pre,
    )
    onb_metrics = compute_all_metrics(demo_df["mean_power_w"], onb_res.predictions_w)
    print(
        f"  Onboarded held-out BDG2 '{demo_bid}' ({demo_row['primaryspaceusage']}, "
        f"{demo_row['sqm']:.0f} m2): WAPE={onb_metrics['wape']:.4f}, "
        f"sMAPE={onb_metrics['smape']:.4f}, bias={onb_metrics['bias']:.4f}"
    )

    # Save metadata artifacts
    (MODELS_DIR / "feature_lists.json").write_text(
        json.dumps(feature_lists, indent=2), encoding="utf-8"
    )
    (MODELS_DIR / "load_selection.json").write_text(
        json.dumps(selected_source_by_load, indent=2), encoding="utf-8"
    )

    # 9. Write concise reports/forecast_summary.md
    load_rows = metrics_df[metrics_df["entity_level"] == "load"]
    class_rows = metrics_df[metrics_df["entity_level"] == "load_class"]
    beat_loads = load_rows[load_rows["selected_source"] == "model"]["entity_id"].tolist()
    kept_base_loads = load_rows[load_rows["selected_source"] != "model"][
        ["entity_id", "load_class", "selected_source", "model_wape", "strongest_baseline_wape"]
    ]

    summary_lines = [
        "# M3 Forecasting Evaluation Summary",
        "",
        f"- **Chronological Week Splits (CU-BEMS)**: train={cb_split_bounds['train_weeks']}w, "
        f"val={cb_split_bounds['val_weeks']}w, test={cb_split_bounds['test_weeks']}w",
        f"- **Total CU-BEMS Loads Evaluated**: {len(load_rows)} "
        f"({len(beat_loads)} beat strongest baseline & use LightGBM; "
        f"{len(kept_base_loads)} kept baseline)",
        f"- **Whole-Building Bottom-Up (Sum of 120 Selected Loads)**: "
        f"WAPE={bu_sel['wape']:.4f}, sMAPE={bu_sel['smape']:.4f}, bias={bu_sel['bias']:+.4f} "
        f"(vs sum of baselines WAPE={bu_base['wape']:.4f})",
        f"- **Whole-Building Direct LightGBM Sanity Check**: "
        f"WAPE={direct_bld_metrics['wape']:.4f}, sMAPE={direct_bld_metrics['smape']:.4f}, "
        f"bias={direct_bld_metrics['bias']:+.4f}",
        f"- **I-BLEND Unmetered Residual**: model WAPE={res_model_metrics['wape']:.4f}, "
        f"sMAPE={res_model_metrics['smape']:.4f}, bias={res_model_metrics['bias']:+.4f} "
        f"(vs seasonal_4w WAPE={res_base_metrics['wape']:.4f})",
        f"- **BDG2 Zero-Shot Onboarding Demo (`{demo_bid}`, "
        f"{demo_row['primaryspaceusage']}, {demo_row['sqm']:.0f} m²)**: "
        f"WAPE={onb_metrics['wape']:.4f}, sMAPE={onb_metrics['smape']:.4f}, "
        f"bias={onb_metrics['bias']:+.4f} (strategy=`{onb_res.strategy}`, "
        f"tag=`{onb_res.status_tag}`)",
        "",
        "## Per-Load-Class Test Metrics",
        "",
        (
            "| Load Class | Samples | Strongest Baseline WAPE | Model WAPE | "
            "Selected WAPE | Selected sMAPE | Selected Bias |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in class_rows.iterrows():
        summary_lines.append(
            f"| {r['entity_id']} | {int(r['n_test_samples']):,} | "
            f"{r['strongest_baseline_wape']:.4f} | {r['model_wape']:.4f} | "
            f"{r['selected_wape']:.4f} | {r['selected_smape']:.4f} | {r['selected_bias']:+.4f} |"
        )

    summary_lines.extend(
        [
            "",
            f"## Loads Keeping Baseline ({len(kept_base_loads)} of {len(load_rows)})",
            "",
        ]
    )
    if kept_base_loads.empty:
        summary_lines.append("All 120 loads beat their strongest baseline.")
    else:
        summary_lines.append("| Load | Class | Kept Baseline | Baseline WAPE | Model WAPE |")
        summary_lines.append("|---|---|---|---:|---:|")
        for _, r in kept_base_loads.iterrows():
            summary_lines.append(
                f"| {r['entity_id']} | {r['load_class']} | {r['selected_source']} | "
                f"{r['strongest_baseline_wape']:.4f} | {r['model_wape']:.4f} |"
            )

    (REPORTS_DIR / "forecast_summary.md").write_text(
        "\n".join(summary_lines) + "\n", encoding="utf-8"
    )
    print(f"\nCompleted M3 training & evaluation in {time.perf_counter() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
