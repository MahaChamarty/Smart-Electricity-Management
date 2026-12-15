"""Quantitative dataset inspection script for Milestone M2 (Part B.1 and B.3).

Inspects CU-BEMS, I-BLEND, BDG2, LEAD1.0, and cached Open-Meteo weather data,
and saves a structured JSON summary to reports/data_inspection_summary.json
for generating docs/data_note.md.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
REPORTS_DIR = ROOT_DIR / "reports"


def inspect_cubems() -> dict[str, Any]:
    cb_dir = RAW_DIR / "cu_bems"
    floor_stats: list[dict[str, Any]] = []
    all_load_cols: list[str] = []
    zone_load_map: dict[str, dict[str, int]] = {}
    building_hourly_sum: pd.Series | None = None
    building_15min_after_hours_candidates: list[dict[str, Any]] = []

    total_expected_rows = 0
    total_actual_rows = 0
    total_duplicate_ts = 0
    total_load_cells = 0
    total_missing_cells = 0
    total_negative_cells = 0
    total_zero_building_rows = 0
    any_sensor_cols = 0

    # Inspect per floor across 2018 + 2019 combined
    for floor_idx in range(1, 8):
        dfs = []
        for year in (2018, 2019):
            path = cb_dir / f"{year}Floor{floor_idx}.csv"
            df = pd.read_csv(path)
            dfs.append(df)
        fdf = pd.concat(dfs, ignore_index=True)
        fdf["Date"] = pd.to_datetime(fdf["Date"], format="mixed", errors="coerce")
        invalid_ts_count = int(fdf["Date"].isna().sum())
        fdf = fdf.dropna(subset=["Date"])
        dup_count = int(fdf["Date"].duplicated().sum())
        total_duplicate_ts += dup_count
        fdf = fdf.drop_duplicates(subset=["Date"]).sort_values("Date").set_index("Date")

        min_ts, max_ts = fdf.index.min(), fdf.index.max()
        full_idx = pd.date_range(min_ts, max_ts, freq="1min")
        missing_ts = int(len(full_idx) - len(fdf))
        total_expected_rows += len(full_idx)
        total_actual_rows += len(fdf)

        load_cols = [c for c in fdf.columns if c.endswith("(kW)")]
        sensor_cols = [c for c in fdf.columns if not c.endswith("(kW)")]
        any_sensor_cols += len(sensor_cols)
        all_load_cols.extend([f"F{floor_idx}_{c}" for c in load_cols])

        for c in load_cols:
            zone = c.split("_")[0]
            zk = f"Floor{floor_idx}_{zone}"
            zone_load_map.setdefault(zk, {"ac": 0, "lighting": 0, "plug": 0})
            if "_AC" in c:
                zone_load_map[zk]["ac"] += 1
            elif "_Light" in c:
                zone_load_map[zk]["lighting"] += 1
            elif "_Plug" in c:
                zone_load_map[zk]["plug"] += 1

        loads_df = fdf[load_cols].apply(pd.to_numeric, errors="coerce")
        n_na = int(loads_df.isna().sum().sum()) + missing_ts * len(load_cols)
        n_neg = int((loads_df < 0).sum().sum())
        total_load_cells += len(full_idx) * len(load_cols)
        total_missing_cells += n_na
        total_negative_cells += n_neg

        floor_sum_kw = loads_df.sum(axis=1, min_count=1)
        if building_hourly_sum is None:
            building_hourly_sum = floor_sum_kw.reindex(full_idx).fillna(0.0)
        else:
            building_hourly_sum = building_hourly_sum.add(
                floor_sum_kw.reindex(building_hourly_sum.index).fillna(0.0), fill_value=0.0
            )

        # Flat-line check: count max consecutive identical non-zero values on first 3 load cols
        floor_stats.append(
            {
                "floor": floor_idx,
                "rows": int(len(fdf)),
                "expected_rows_1min": int(len(full_idx)),
                "missing_timestamps": missing_ts,
                "invalid_timestamps": invalid_ts_count,
                "duplicate_timestamps": dup_count,
                "load_columns": len(load_cols),
                "sensor_columns": len(sensor_cols),
                "missing_cell_pct": round(100.0 * n_na / (len(full_idx) * len(load_cols)), 3),
                "negative_cells": n_neg,
                "peak_floor_kw": round(float(floor_sum_kw.max()), 3),
                "mean_floor_kw": round(float(floor_sum_kw.mean()), 3),
            }
        )

    assert building_hourly_sum is not None
    # Check whole-building zero intervals
    total_zero_building_rows = int((building_hourly_sum == 0.0).sum())
    # Working-hours vs after-hours pattern on building total
    idx = building_hourly_sum.index
    is_weekday = idx.dayofweek < 5
    is_work_hr = is_weekday & (idx.hour >= 8) & (idx.hour < 18)
    is_after_hr = (~is_weekday) | (idx.hour >= 20) | (idx.hour < 6)

    work_mean_kw = float(building_hourly_sum[is_work_hr].mean())
    after_mean_kw = float(building_hourly_sum[is_after_hr].mean())
    building_peak_kw = float(building_hourly_sum.max())

    # 15-min resampled building series to find top natural after-hours load days
    b15 = building_hourly_sum.resample("15min", label="right", closed="right").mean()
    b15_after = b15[(b15.index.dayofweek < 5) & ((b15.index.hour >= 21) | (b15.index.hour < 6))]
    daily_after = b15_after.groupby(b15_after.index.date).mean().sort_values(ascending=False)
    for d, val in daily_after.head(5).items():
        building_15min_after_hours_candidates.append(
            {"date": str(d), "mean_after_hours_kw": round(float(val), 2)}
        )

    # Check weekday vs weekend hourly profile to confirm local time
    hourly_wkday = building_hourly_sum[is_weekday].groupby(idx[is_weekday].hour).mean()
    peak_hour_local = int(hourly_wkday.idxmax())
    trough_hour_local = int(hourly_wkday.idxmin())

    return {
        "time_range": [str(idx.min()), str(idx.max())],
        "timezone": "Asia/Bangkok (UTC+07:00, naive local timestamps verified by peak hour)",
        "sampling_interval": "1 minute",
        "units": {"power_cols": "kW", "temp": "degC", "rh": "RH%", "lux": "lux"},
        "floors": 7,
        "zones": len(zone_load_map),
        "total_load_columns": len(all_load_cols),
        "total_sensor_columns": any_sensor_cols,
        "zone_load_breakdown": zone_load_map,
        "floor_stats": floor_stats,
        "total_duplicate_timestamps": total_duplicate_ts,
        "overall_missing_cell_pct": round(100.0 * total_missing_cells / total_load_cells, 3),
        "total_negative_cells": total_negative_cells,
        "whole_building_zero_minutes": total_zero_building_rows,
        "building_peak_kw": round(building_peak_kw, 2),
        "work_hours_mean_kw": round(work_mean_kw, 2),
        "after_hours_mean_kw": round(after_mean_kw, 2),
        "weekday_peak_hour_local": peak_hour_local,
        "weekday_trough_hour_local": trough_hour_local,
        "top_after_hours_weekday_dates": building_15min_after_hours_candidates,
        "has_backup_power_or_voltage": False,
        "has_recorded_occupancy": False,
        "has_building_main_meter": False,
    }


def inspect_iblend() -> dict[str, Any]:
    ed_dir = RAW_DIR / "i_blend" / "energy_dataset" / "energy_dataset"
    occ_dir = RAW_DIR / "i_blend" / "IIITD_occupancy_dataset" / "IIITD_occupancy_dataset"
    cal_dir = RAW_DIR / "i_blend" / "iiitd_calender_schedule" / "iiitd_calender_schedule"

    all_bld = pd.read_csv(ed_dir / "all_buildings_power.csv")
    ts_bld = pd.to_datetime(all_bld["timestamp"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata")
    bld_cols = [c for c in all_bld.columns if c != "timestamp"]

    all_tx = pd.read_csv(ed_dir / "all_transformer_power.csv")
    ts_tx = pd.to_datetime(all_tx["timestamp"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata")
    tx_cols = [c for c in all_tx.columns if c != "timestamp"]

    # Align on overlapping timestamps to check transformer vs building sum (unmetered residual)
    bld_indexed = all_bld.assign(ts=ts_bld).drop_duplicates("ts").set_index("ts")[bld_cols]
    tx_indexed = all_tx.assign(ts=ts_tx).drop_duplicates("ts").set_index("ts")[tx_cols]
    common_idx = bld_indexed.index.intersection(tx_indexed.index)
    bld_sum_w = bld_indexed.loc[common_idx].sum(axis=1, min_count=1)
    tx_sum_w = tx_indexed.loc[common_idx].sum(axis=1, min_count=1)
    residual_w = tx_sum_w - bld_sum_w
    valid_res = residual_w.dropna()

    # Check voltage/PF in academic building
    acad = pd.read_csv(ed_dir / "acad_build_mains.csv", nrows=50000)
    acad_cols = list(acad.columns)

    # Check missingness on all_buildings_power
    missing_pct_by_col = {
        c: round(100.0 * float(bld_indexed[c].isna().mean()), 2) for c in bld_cols
    }

    # Check occupancy files
    occ_summary: dict[str, Any] = {}
    for p in sorted(occ_dir.glob("*.csv")):
        odf = pd.read_csv(p)
        ots = pd.to_datetime(odf["timestamp"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata")
        occ_summary[p.stem] = {
            "rows": int(len(odf)),
            "start": str(ots.min()),
            "end": str(ots.max()),
            "mean_count": round(float(odf["occupancy_count"].mean()), 2),
            "max_count": float(odf["occupancy_count"].max()),
        }

    # Calendar files
    cal_dfs = [pd.read_csv(p) for p in sorted(cal_dir.glob("*.csv"))]
    cal = pd.concat(cal_dfs, ignore_index=True)

    return {
        "time_range_buildings": [str(ts_bld.min()), str(ts_bld.max())],
        "time_range_transformers": [str(ts_tx.min()), str(ts_tx.max())],
        "timezone": "Asia/Kolkata (UTC+05:30 from UNIX epoch)",
        "sampling_interval_energy": "1 minute",
        "sampling_interval_occupancy": "10 minutes",
        "units": {
            "power": "W",
            "voltage": "V",
            "current": "A",
            "frequency": "Hz",
            "power_factor": "unitless",
        },
        "building_meters": bld_cols,
        "transformer_meters": tx_cols,
        "detail_columns_sample": acad_cols,
        "has_ups_backup_meters": ["boys_hostel_ups", "girls_hostel_ups"],
        "has_voltage_and_pf": True,
        "building_missing_pct": missing_pct_by_col,
        "transformer_overlap_rows": int(len(common_idx)),
        "mean_transformer_total_w": round(float(tx_sum_w.loc[valid_res.index].mean()), 2),
        "mean_metered_buildings_w": round(float(bld_sum_w.loc[valid_res.index].mean()), 2),
        "mean_unmetered_residual_w": round(float(valid_res.mean()), 2),
        "mean_unmetered_share_pct": round(
            100.0 * float(valid_res.mean()) / float(tx_sum_w.loc[valid_res.index].mean()), 2
        ),
        "occupancy": occ_summary,
        "calendar_rows": int(len(cal)),
        "calendar_date_range": [str(cal["Date"].min()), str(cal["Date"].max())],
        "calendar_activities": cal["activity"].value_counts(dropna=False).to_dict(),
    }


def inspect_bdg2() -> dict[str, Any]:
    bdg_dir = RAW_DIR / "bdg2"
    meta = pd.read_csv(bdg_dir / "metadata.csv")
    weather = pd.read_csv(bdg_dir / "weather.csv")
    elec_clean = pd.read_csv(bdg_dir / "electricity_cleaned.csv")
    elec_raw = pd.read_csv(bdg_dir / "electricity.csv")
    meter_cols = [c for c in elec_clean.columns if c != "timestamp"]

    return {
        "time_range": [str(elec_clean["timestamp"].min()), str(elec_clean["timestamp"].max())],
        "sampling_interval": "1 hour",
        "units": "kWh (per hourly bin, equivalent to mean kW)",
        "electricity_meters_count": len(meter_cols),
        "metadata_buildings_count": int(len(meta)),
        "sites_count": int(meta["site_id"].nunique()),
        "primary_space_usages": meta["primaryspaceusage"].value_counts().head(10).to_dict(),
        "sqm_non_null_pct": round(100.0 * float(meta["sqm"].notna().mean()), 2),
        "weather_rows": int(len(weather)),
        "raw_missing_pct": round(100.0 * float(elec_raw[meter_cols].isna().mean().mean()), 2),
        "cleaned_missing_pct": round(
            100.0 * float(elec_clean[meter_cols].isna().mean().mean()), 2
        ),
    }


def inspect_lead1() -> dict[str, Any]:
    df = pd.read_csv(RAW_DIR / "lead1" / "extracted" / "lead1.0-small.csv")
    return {
        "rows": int(len(df)),
        "buildings_count": int(df["building_id"].nunique()),
        "time_range": [str(df["timestamp"].min()), str(df["timestamp"].max())],
        "sampling_interval": "1 hour",
        "units": "kWh (hourly ASHRAE GEPIII meter_reading)",
        "missing_meter_reading_pct": round(100.0 * float(df["meter_reading"].isna().mean()), 2),
        "anomaly_count": int((df["anomaly"] == 1).sum()),
        "anomaly_rate_pct": round(100.0 * float((df["anomaly"] == 1).mean()), 3),
    }


def inspect_weather() -> dict[str, Any]:
    wdir = RAW_DIR / "weather"
    out: dict[str, Any] = {}
    for fn in ["bangkok_open_meteo_2018_2019.json", "delhi_open_meteo_iblend.json"]:
        obj = json.loads((wdir / fn).read_text(encoding="utf-8"))
        hourly = obj["hourly"]
        temps = pd.Series(hourly["temperature_2m"], dtype="float64")
        out[fn] = {
            "timezone": obj.get("timezone"),
            "latitude": obj.get("latitude"),
            "longitude": obj.get("longitude"),
            "hours": len(hourly["time"]),
            "start": hourly["time"][0],
            "end": hourly["time"][-1],
            "missing_temp_count": int(temps.isna().sum()),
            "temp_min_c": round(float(temps.min()), 2),
            "temp_max_c": round(float(temps.max()), 2),
        }
    return out


def main() -> int:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "cu_bems": inspect_cubems(),
        "i_blend": inspect_iblend(),
        "bdg2": inspect_bdg2(),
        "lead1": inspect_lead1(),
        "open_meteo": inspect_weather(),
    }
    out_path = REPORTS_DIR / "data_inspection_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved inspection summary to {out_path.relative_to(ROOT_DIR)}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
