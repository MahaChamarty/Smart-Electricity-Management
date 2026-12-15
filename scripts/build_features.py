"""Build clean 15-min Parquet tables, schedules, leak-free features, and load registry (M2)."""

from __future__ import annotations

import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from emgmt.config import load_settings  # noqa: E402
from emgmt.data.binning import aggregate_wide_1min_to_15min, compute_unmetered_residual  # noqa: E402
from emgmt.data.quality import (  # noqa: E402
    FLAG_OK,
    LoadQualityThreshold,
    fit_load_quality_thresholds,
    flag_and_clean_wide_series,
)
from emgmt.data.schedules import build_cubems_schedule_table, build_iblend_schedule_table  # noqa: E402
from emgmt.features.build import (  # noqa: E402
    assign_chronological_split,
    build_cubems_feature_table,
    build_lag_and_rolling_features,
    prepare_lagged_zone_indoor_temp,
)
from emgmt.io.ingest import (  # noqa: E402
    LoadMeta,
    load_bdg2_electricity_long,
    load_cubems_floor,
    load_iblend_buildings_and_transformers,
    load_iblend_calendar,
    load_iblend_occupancy,
    load_lead1_hourly,
    load_open_meteo_weather,
)
from emgmt.io.registry_builder import (  # noqa: E402
    build_registry_entries,
    write_and_validate_registry,
)

RAW_DIR = ROOT_DIR / "data" / "raw"
PROC_DIR = ROOT_DIR / "data" / "processed"
REPORTS_DIR = ROOT_DIR / "reports"


def build_cubems_pipeline(
    train_frac: float, val_frac: float, test_frac: float
) -> dict[str, object]:
    print("\n=== Building CU-BEMS 1-min display, 15-min bins, schedules & features ===")
    cb_raw = RAW_DIR / "cu_bems"
    weather_df = load_open_meteo_weather(RAW_DIR / "weather" / "bangkok_open_meteo_2018_2019.json")

    all_15m_bins: list[pd.DataFrame] = []
    all_indoor_temps: list[pd.DataFrame] = []
    all_loads_meta: list[LoadMeta] = []
    all_thresholds: dict[str, LoadQualityThreshold] = {}
    quality_counts = {"ok": 0, "suspect": 0, "missing": 0}
    outage_minutes_total = 0

    for floor_num in range(1, 8):
        t0 = time.perf_counter()
        power_w, sensors_df, loads_meta = load_cubems_floor(cb_raw, floor_num)
        all_loads_meta.extend(loads_meta)

        # Chronological training cutoff on 1-min timestamps (no leakage into threshold fitting!)
        n_ts = len(power_w.index)
        train_cutoff = power_w.index[max(0, int(n_ts * train_frac) - 1)]
        train_power_w = power_w.loc[power_w.index <= train_cutoff]
        floor_thresholds = fit_load_quality_thresholds(train_power_w)
        all_thresholds.update(floor_thresholds)

        clean_w, flags_1m, disp_w, _disp_flags_1m, is_outage_1m = flag_and_clean_wide_series(
            power_w, floor_thresholds, freq="1min", flatline_min_bins=120, max_display_fill_bins=2
        )

        # Accumulate quality counts
        for flag_val in ("ok", "suspect", "missing"):
            quality_counts[flag_val] += int((flags_1m == flag_val).sum().sum())
        outage_minutes_total += int(is_outage_1m.sum())

        # Save 1-min display-only Parquet per floor (compact float32)
        disp_out = disp_w.astype("float32").copy()
        disp_out["is_outage"] = is_outage_1m.to_numpy()
        disp_out.reset_index().to_parquet(
            PROC_DIR / f"cubems_1min_display_floor{floor_num}.parquet",
            engine="pyarrow",
            index=False,
        )

        # Aggregate to completed 15-minute bins
        bins_15m = aggregate_wide_1min_to_15min(
            clean_w, flags_1m, is_outage_1m, loads_meta, min_ok_minutes=12, bin_minutes=15
        )
        all_15m_bins.append(bins_15m)

        # Lagged indoor temperature per zone on this floor
        indoor_lag = prepare_lagged_zone_indoor_temp(sensors_df)
        if not indoor_lag.empty:
            all_indoor_temps.append(indoor_lag)

        print(
            f"  Floor {floor_num}: {len(loads_meta)} loads, {len(bins_15m):,} 15m rows "
            f"({time.perf_counter() - t0:.1f}s)"
        )

    bins_df = pd.concat(all_15m_bins, ignore_index=True)
    for c in ("building", "floor", "zone", "load_id", "load_class", "quality_flag", "display_flag"):
        bins_df[c] = bins_df[c].astype("category")

    indoor_df = (
        pd.concat(all_indoor_temps, ignore_index=True)
        if all_indoor_temps
        else pd.DataFrame(columns=["zone", "bin_end", "indoor_temp_lag1_c"])
    )

    zones = sorted({m.zone for m in all_loads_meta})
    sched_df = build_cubems_schedule_table(
        start_date=dt.date(2018, 7, 1),
        end_date=dt.date(2019, 12, 31),
        zones=zones,
    )
    sched_df.to_parquet(PROC_DIR / "cubems_schedules.parquet", engine="pyarrow", index=False)

    features_df, cutoffs = build_cubems_feature_table(
        bins_15m=bins_df,
        weather_hourly=weather_df,
        indoor_temp_lagged=indoor_df,
        schedule_df=sched_df,
        train_frac=train_frac,
        val_frac=val_frac,
        test_frac=test_frac,
    )

    bins_df["split"] = features_df["split"].to_numpy()
    bins_df.to_parquet(PROC_DIR / "cubems_15min_loads.parquet", engine="pyarrow", index=False)
    features_df.to_parquet(
        PROC_DIR / "cubems_15min_features.parquet", engine="pyarrow", index=False
    )

    # Aggregate 15-min building & load_class totals for fast dashboard/eval
    ok_only = features_df[features_df["quality_flag"] == FLAG_OK]
    by_class = (
        ok_only.groupby(["bin_end", "load_class", "split"], observed=True)
        .agg(mean_power_w=("mean_power_w", "sum"), energy_wh=("energy_wh", "sum"))
        .reset_index()
    )
    by_class.to_parquet(
        PROC_DIR / "cubems_15min_aggregates.parquet", engine="pyarrow", index=False
    )

    # Populate and validate config/registry.yaml
    entries = build_registry_entries(all_loads_meta, all_thresholds)
    reg_cfg = write_and_validate_registry(entries, ROOT_DIR / "config" / "registry.yaml")
    auto_count = sum(1 for item in reg_cfg.loads if item.auto_control_allowed)
    print(
        f"  Populated config/registry.yaml: {len(reg_cfg.loads)} loads "
        f"({auto_count} auto_control_allowed=True for AC/lighting)"
    )

    return {
        "rows_15m": int(len(features_df)),
        "loads_count": len(all_loads_meta),
        "zones_count": len(zones),
        "quality_1min_counts": quality_counts,
        "outage_1min_rows_sum_across_floors": outage_minutes_total,
        "cutoffs": {k: str(v) for k, v in cutoffs.items()},
    }


def build_iblend_pipeline(
    train_frac: float, val_frac: float, test_frac: float
) -> dict[str, object]:
    print("\n=== Building I-BLEND 15-min bins, residual, occupancy & schedules ===")
    ib_dir = RAW_DIR / "i_blend"
    bld_w, tx_w = load_iblend_buildings_and_transformers(ib_dir)
    occ_df = load_iblend_occupancy(ib_dir)
    cal_df = load_iblend_calendar(ib_dir)
    weather_df = load_open_meteo_weather(RAW_DIR / "weather" / "delhi_open_meteo_iblend.json")

    sched_df = build_iblend_schedule_table(cal_df)
    sched_df.to_parquet(PROC_DIR / "iblend_schedules.parquet", engine="pyarrow", index=False)

    # Fit quality thresholds strictly on training portion of buildings
    n_ts = len(bld_w.index)
    train_cutoff = bld_w.index[max(0, int(n_ts * train_frac) - 1)]
    bld_thresh = fit_load_quality_thresholds(bld_w.loc[bld_w.index <= train_cutoff])
    clean_bld, flags_bld, _disp_bld, _dflags, is_outage_bld = flag_and_clean_wide_series(
        bld_w, bld_thresh, freq="1min", flatline_min_bins=120, max_display_fill_bins=2
    )

    col_to_building = {
        "Academic": "Academic",
        "Boys_main": "Boys_hostel",
        "Boys_backup": "Boys_hostel",
        "Facilities": "Facilities",
        "Girls_main": "Girls_hostel",
        "Girls_backup": "Girls_hostel",
        "Lecture": "Lecture",
        "Library": "Library",
        "Mess": "Mess",
    }
    ib_meta = [
        LoadMeta(
            building=col_to_building[c],
            floor="Campus",
            zone=col_to_building[c],
            load=c,
            load_class="ups_backup" if "backup" in c.lower() else "building_mains",
            raw_column=c,
        )
        for c in bld_w.columns
    ]
    bins_15m = aggregate_wide_1min_to_15min(
        clean_bld, flags_bld, is_outage_bld, ib_meta, min_ok_minutes=12, bin_minutes=15
    )

    split_s, cutoffs = assign_chronological_split(
        bins_15m["bin_end"], train_frac=train_frac, val_frac=val_frac, test_frac=test_frac
    )
    bins_15m["split"] = split_s.astype("category")
    bins_15m["hour"] = bins_15m["bin_end"].dt.hour.astype("int8")
    bins_15m["day_of_week"] = bins_15m["bin_end"].dt.day_of_week.astype("int8")
    bins_15m["hour_floor"] = bins_15m["bin_end"].dt.floor("h")

    # Join Open-Meteo Delhi weather
    w = weather_df[["timestamp", "outside_temp_c", "outside_rh_pct"]].rename(
        columns={"timestamp": "hour_floor"}
    )
    w["outside_temp_c"] = w["outside_temp_c"].astype("float32")
    w["outside_rh_pct"] = w["outside_rh_pct"].astype("float32")
    bins_15m = bins_15m.merge(w, on="hour_floor", how="left").drop(columns=["hour_floor"])

    # Join recorded 10-min occupancy aggregated to completed 15-min bin per building
    if not occ_df.empty:
        occ_15 = (
            occ_df.set_index("timestamp")
            .groupby("building")["occupancy_count"]
            .resample("15min", closed="left", label="right")
            .mean()
            .reset_index()
            .rename(columns={"timestamp": "bin_end"})
        )
        occ_15["occupancy_count"] = occ_15["occupancy_count"].astype("float32")
        occ_15 = occ_15.sort_values(["building", "bin_end"])
        occ_15["occupancy_lag1_count"] = (
            occ_15.groupby("building")["occupancy_count"].shift(1).astype("float32")
        )
        bins_15m = bins_15m.merge(occ_15, on=["building", "bin_end"], how="left")

    bins_15m = build_lag_and_rolling_features(bins_15m)
    bins_15m.to_parquet(PROC_DIR / "iblend_15min_buildings.parquet", engine="pyarrow", index=False)

    # Compute 15-minute unmetered campus residual (transformers minus sum of 9 metered feeds)
    tx_15 = tx_w.resample("15min", closed="left", label="right").mean().sum(axis=1, min_count=3)
    bld_15_sum = (
        clean_bld.resample("15min", closed="left", label="right").mean().sum(axis=1, min_count=1)
    )
    common = tx_15.index.intersection(bld_15_sum.index)
    res_df = compute_unmetered_residual(tx_15.loc[common], bld_15_sum.loc[common], bin_minutes=15)
    res_df = res_df.reset_index().rename(columns={"timestamp": "bin_end"})
    res_df.to_parquet(PROC_DIR / "iblend_15min_residual.parquet", engine="pyarrow", index=False)

    print(
        f"  I-BLEND: {len(bins_15m):,} 15m rows | {len(res_df):,} residual rows | "
        f"mean unmetered residual: {res_df['unmetered_residual_w'].mean():.1f} W"
    )
    return {
        "rows_15m": int(len(bins_15m)),
        "residual_rows": int(len(res_df)),
        "mean_unmetered_residual_w": round(float(res_df["unmetered_residual_w"].mean()), 2),
        "cutoffs": {k: str(v) for k, v in cutoffs.items()},
    }


def build_support_hourly_tables() -> dict[str, object]:
    print("\n=== Building BDG2 & LEAD1.0 normalized hourly Parquet tables ===")
    lead_df = load_lead1_hourly(RAW_DIR / "lead1")
    lead_df["mean_power_w"] = lead_df["mean_power_w"].astype("float32")
    lead_df["energy_wh"] = lead_df["energy_wh"].astype("float32")
    lead_df.to_parquet(
        PROC_DIR / "lead1_hourly_anomalies.parquet", engine="pyarrow", index=False
    )

    bdg2_df, bdg2_meta = load_bdg2_electricity_long(RAW_DIR / "bdg2")
    bdg2_df["building_id"] = bdg2_df["building_id"].astype("category")
    bdg2_df["mean_power_w"] = bdg2_df["mean_power_w"].astype("float32")
    bdg2_df["energy_wh"] = bdg2_df["energy_wh"].astype("float32")
    bdg2_df.to_parquet(
        PROC_DIR / "bdg2_hourly_electricity.parquet", engine="pyarrow", index=False
    )
    bdg2_meta.to_parquet(PROC_DIR / "bdg2_metadata.parquet", engine="pyarrow", index=False)

    print(f"  LEAD1.0: {len(lead_df):,} hourly rows | BDG2: {len(bdg2_df):,} hourly rows")
    return {
        "lead1_rows": int(len(lead_df)),
        "bdg2_rows": int(len(bdg2_df)),
    }


def benchmark_parquet_loads() -> dict[str, float]:
    print("\n=== Benchmarking processed Parquet load times ===")
    timings: dict[str, float] = {}
    for p in sorted(PROC_DIR.glob("*.parquet")):
        t0 = time.perf_counter()
        df = pd.read_parquet(p, engine="pyarrow")
        elapsed = round(time.perf_counter() - t0, 3)
        timings[p.name] = elapsed
        print(f"  {p.name}: {len(df):,} rows loaded in {elapsed:.3f}s")
    return timings


def main() -> int:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    settings = load_settings(ROOT_DIR / "config" / "settings.yaml")
    np.random.seed(settings.random_seed)

    cb_info = build_cubems_pipeline(
        settings.split.train, settings.split.val, settings.split.test
    )
    ib_info = build_iblend_pipeline(
        settings.split.train, settings.split.val, settings.split.test
    )
    sup_info = build_support_hourly_tables()
    load_timings = benchmark_parquet_loads()

    summary = {
        "cu_bems": cb_info,
        "i_blend": ib_info,
        "support": sup_info,
        "parquet_load_seconds": load_timings,
    }
    out_path = REPORTS_DIR / "m2_build_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved M2 build summary to {out_path.relative_to(ROOT_DIR)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
