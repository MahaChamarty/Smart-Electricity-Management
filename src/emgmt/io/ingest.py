"""Dataset ingestion with one-time canonical unit conversion to W / Wh and timezone fixing."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from emgmt.units import energy_wh_to_avg_power_w, kw_to_w, kwh_to_wh

CUBEMS_COL_RE = re.compile(r"^(z\d+)_(AC\d*|Light|Plug)\(kW\)$")
CUBEMS_SENSOR_RE = re.compile(r"^(z\d+)_S\d+\((degC|RH%|lux)\)$")


@dataclass(frozen=True)
class LoadMeta:
    """Metadata parsed from a raw load column."""

    building: str
    floor: str
    zone: str
    load: str
    load_class: str
    raw_column: str


def parse_cubems_load_column(floor_num: int, col_name: str) -> LoadMeta | None:
    """Parse a CU-BEMS kW column name into structured load metadata."""
    match = CUBEMS_COL_RE.match(col_name)
    if not match:
        return None
    zone_token, load_token = match.groups()
    if load_token.startswith("AC"):
        load_class = "ac"
    elif load_token == "Light":
        load_class = "lighting"
    else:
        load_class = "plug"
    floor_name = f"Floor{floor_num}"
    return LoadMeta(
        building="Chamchuri_5",
        floor=floor_name,
        zone=f"{floor_name}_{zone_token}",
        load=f"{floor_name}_{zone_token}_{load_token}",
        load_class=load_class,
        raw_column=col_name,
    )


def load_cubems_floor(
    raw_dir: Path,
    floor_num: int,
    years: tuple[int, ...] = (2018, 2019),
) -> tuple[pd.DataFrame, pd.DataFrame, list[LoadMeta]]:
    """Load one CU-BEMS floor, fixing timestamps/timezone and converting kW -> W once.

    Returns:
        power_w_df: Wide 1-min DataFrame indexed by Asia/Bangkok Timestamp, columns = load names (W)
        sensors_df: Wide 1-min DataFrame indexed by Asia/Bangkok Timestamp for indoor sensors
        loads_meta: List of LoadMeta for all load columns on this floor
    """
    frames: list[pd.DataFrame] = []
    for year in years:
        csv_path = raw_dir / f"{year}Floor{floor_num}.csv"
        if csv_path.exists():
            frames.append(pd.read_csv(csv_path))
    if not frames:
        raise FileNotFoundError(f"No CU-BEMS CSV files found for floor {floor_num} in {raw_dir}")

    df = pd.concat(frames, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"], format="mixed", errors="coerce")
    df = df.dropna(subset=["Date"])
    df = df.drop_duplicates(subset=["Date"], keep="first").sort_values("Date")
    df["Date"] = df["Date"].dt.tz_localize("Asia/Bangkok")
    df = df.set_index("Date")
    df.index.name = "timestamp"

    loads_meta: list[LoadMeta] = []
    power_cols_data: dict[str, pd.Series] = {}
    sensor_cols_data: dict[str, pd.Series] = {}

    for col in df.columns:
        meta = parse_cubems_load_column(floor_num, col)
        if meta is not None:
            loads_meta.append(meta)
            series_kw = pd.to_numeric(df[col], errors="coerce")
            power_cols_data[meta.load] = kw_to_w(series_kw).astype("float64")
            continue
        smatch = CUBEMS_SENSOR_RE.match(col)
        if smatch:
            zone_token, unit_token = smatch.groups()
            clean_unit = {"degC": "temp_c", "RH%": "rh_pct", "lux": "lux"}[unit_token]
            sensor_key = f"Floor{floor_num}_{zone_token}_{clean_unit}"
            sensor_cols_data[sensor_key] = pd.to_numeric(df[col], errors="coerce").astype(
                "float64"
            )

    power_w_df = pd.DataFrame(power_cols_data, index=df.index)
    sensors_df = pd.DataFrame(sensor_cols_data, index=df.index)
    return power_w_df, sensors_df, loads_meta


def load_open_meteo_weather(json_path: Path) -> pd.DataFrame:
    """Load cached Open-Meteo hourly JSON into a tz-aware DataFrame."""
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    tz_name = payload["timezone"]
    hourly = payload["hourly"]
    ts = pd.to_datetime(hourly["time"]).tz_localize(tz_name)
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "outside_temp_c": pd.to_numeric(hourly["temperature_2m"], errors="coerce"),
            "outside_rh_pct": pd.to_numeric(hourly["relative_humidity_2m"], errors="coerce"),
            "apparent_temp_c": pd.to_numeric(hourly["apparent_temperature"], errors="coerce"),
            "shortwave_radiation_wm2": pd.to_numeric(
                hourly["shortwave_radiation"], errors="coerce"
            ),
            "precip_mm": pd.to_numeric(hourly["precipitation"], errors="coerce"),
        }
    )
    return df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)


def load_iblend_buildings_and_transformers(
    iblend_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load I-BLEND 1-min building and transformer power tables (already in Watts)."""
    ed_dir = iblend_dir / "energy_dataset" / "energy_dataset"
    bld_raw = pd.read_csv(ed_dir / "all_buildings_power.csv")
    bld_ts = pd.to_datetime(bld_raw["timestamp"], unit="s", utc=True).dt.tz_convert(
        "Asia/Kolkata"
    )
    bld_cols = [c for c in bld_raw.columns if c != "timestamp"]
    bld_df = bld_raw[bld_cols].apply(pd.to_numeric, errors="coerce")
    bld_df.index = bld_ts
    bld_df.index.name = "timestamp"
    bld_df = bld_df[~bld_df.index.duplicated(keep="first")].sort_index()

    tx_raw = pd.read_csv(ed_dir / "all_transformer_power.csv")
    tx_ts = pd.to_datetime(tx_raw["timestamp"], unit="s", utc=True).dt.tz_convert(
        "Asia/Kolkata"
    )
    tx_cols = [c for c in tx_raw.columns if c != "timestamp"]
    tx_df = tx_raw[tx_cols].apply(pd.to_numeric, errors="coerce")
    tx_df.index = tx_ts
    tx_df.index.name = "timestamp"
    tx_df = tx_df[~tx_df.index.duplicated(keep="first")].sort_index()
    return bld_df, tx_df


def load_iblend_occupancy(iblend_dir: Path) -> pd.DataFrame:
    """Load I-BLEND 10-minute building occupancy counts in Asia/Kolkata timezone."""
    occ_dir = iblend_dir / "IIITD_occupancy_dataset" / "IIITD_occupancy_dataset"
    code_to_building = {
        "ACB": "Academic",
        "BH": "Boys_hostel",
        "DB": "Mess",
        "GH": "Girls_hostel",
        "LB": "Library",
        "LCB": "Lecture",
        "SRB": "Facilities",
    }
    frames: list[pd.DataFrame] = []
    for code, bld_name in code_to_building.items():
        path = occ_dir / f"{code}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        ts = pd.to_datetime(df["timestamp"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata")
        part = pd.DataFrame(
            {
                "timestamp": ts,
                "building": bld_name,
                "occupancy_count": pd.to_numeric(df["occupancy_count"], errors="coerce"),
            }
        )
        part = part.drop_duplicates(subset=["timestamp", "building"], keep="first")
        frames.append(part)
    if not frames:
        return pd.DataFrame(columns=["timestamp", "building", "occupancy_count"])
    return pd.concat(frames, ignore_index=True).sort_values(["building", "timestamp"])


def load_iblend_calendar(iblend_dir: Path) -> pd.DataFrame:
    """Load I-BLEND institute semester calendar."""
    cal_dir = iblend_dir / "iiitd_calender_schedule" / "iiitd_calender_schedule"
    frames = [pd.read_csv(p) for p in sorted(cal_dir.glob("*.csv"))]
    cal = pd.concat(frames, ignore_index=True)
    cal["date"] = pd.to_datetime(cal["Date"]).dt.date
    cal["working_day"] = pd.to_numeric(cal["working_day"], errors="coerce").fillna(0).astype(int)
    cal["activity"] = cal["activity"].astype(str).str.strip()
    return cal[["date", "working_day", "activity"]].drop_duplicates("date").sort_values("date")


def load_lead1_hourly(lead_dir: Path) -> pd.DataFrame:
    """Load LEAD1.0 hourly electricity anomalies, normalizing kWh -> Wh and mean W."""
    csv_path = lead_dir / "extracted" / "lead1.0-small.csv"
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    reading_kwh = pd.to_numeric(df["meter_reading"], errors="coerce")
    df["energy_wh"] = kwh_to_wh(reading_kwh)
    df["mean_power_w"] = energy_wh_to_avg_power_w(df["energy_wh"], bin_minutes=60.0)
    df["anomaly"] = pd.to_numeric(df["anomaly"], errors="coerce").fillna(0).astype("int8")
    return df[["building_id", "timestamp", "mean_power_w", "energy_wh", "anomaly"]]


def load_bdg2_electricity_long(
    bdg2_dir: Path,
    max_buildings: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load BDG2 cleaned hourly electricity meters normalized to W and Wh, plus metadata."""
    meta = pd.read_csv(bdg2_dir / "metadata.csv")
    elec = pd.read_csv(bdg2_dir / "electricity_cleaned.csv")
    meter_cols = [c for c in elec.columns if c != "timestamp"]
    if max_buildings is not None:
        meter_cols = meter_cols[:max_buildings]
    elec = elec[["timestamp", *meter_cols]]
    long_df = elec.melt(id_vars="timestamp", var_name="building_id", value_name="energy_kwh")
    long_df["timestamp"] = pd.to_datetime(long_df["timestamp"])
    long_df["energy_wh"] = kwh_to_wh(pd.to_numeric(long_df["energy_kwh"], errors="coerce"))
    long_df["mean_power_w"] = energy_wh_to_avg_power_w(long_df["energy_wh"], bin_minutes=60.0)
    long_df = long_df.drop(columns=["energy_kwh"])
    return long_df, meta
