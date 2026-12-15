"""BOPTEST data collection, unit conversion (W / Wh, K -> C), and registry schema helpers."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from client import BoptestClient
from emgmt.config import ControlConfig, LoadEntry
from emgmt.data.quality import FLAG_OK, LoadQualityThreshold, detect_whole_building_outages
from emgmt.features.build import assign_chronological_split, build_lag_and_rolling_features

BUILDING_ID = "BOPTEST_bestest_air"
BUILDING_AREA_SQM = 48.0
EPOCH_START = pd.Timestamp("2024-01-01 00:00:00")  # Monday 00:00:00 sim-time anchor
STEP_SEC = 900  # 15-minute completed bins per PROJECT_BRIEF.md
BIN_HOURS = 0.25

# Simulation window: 35 days starting day 165 (mid-June -> late-July cooling season in TMY3)
BASELINE_START_DAY = 165
BASELINE_WARMUP_DAYS = 3
BASELINE_DAYS = 35

# Explicit mapping from BOPTEST bestest_air submeters to our load-registry schema.
# Note: Only HVAC loads controllable via BOPTEST inputs have auto_control_allowed=True.
# Plug loads MUST stay False per Hard Rule 7; lighting has no BOPTEST override input here.
LOAD_SPECS: list[dict[str, Any]] = [
    {
        "load_id": "BOPTEST_bestest_air__Zone1__fcu_cool",
        "floor": "Floor1",
        "zone": "Zone1",
        "load": "fcu_cool",
        "load_class": "ac_inverter",
        "signal": "fcu_reaPCoo_y",
        "auto_control_allowed": True,
    },
    {
        "load_id": "BOPTEST_bestest_air__Zone1__fcu_fan",
        "floor": "Floor1",
        "zone": "Zone1",
        "load": "fcu_fan",
        "load_class": "ac_inverter",
        "signal": "fcu_reaPFan_y",
        "auto_control_allowed": True,
    },
    {
        "load_id": "BOPTEST_bestest_air__Zone1__lighting",
        "floor": "Floor1",
        "zone": "Zone1",
        "load": "lighting",
        "load_class": "lighting",
        "signal": "zon_reaPLig_y",
        "auto_control_allowed": False,
    },
    {
        "load_id": "BOPTEST_bestest_air__Zone1__plug",
        "floor": "Floor1",
        "zone": "Zone1",
        "load": "plug",
        "load_class": "plug",
        "signal": "zon_reaPPlu_y",
        "auto_control_allowed": False,
    },
]

SIGNALS_TO_FETCH = [
    "fcu_reaPCoo_y",
    "fcu_reaPFan_y",
    "zon_reaPLig_y",
    "zon_reaPPlu_y",
    "zon_reaTRooAir_y",
    "zon_weaSta_reaWeaTDryBul_y",
    "zon_weaSta_reaWeaRelHum_y",
    "con_oveTSetCoo_u",
    "con_oveTSetCoo_activate",
]


def sim_sec_to_ts(sim_sec: float) -> pd.Timestamp:
    """Convert BOPTEST simulation time in seconds to a deterministic Pandas Timestamp."""
    return EPOCH_START + pd.Timedelta(seconds=float(sim_sec))


def k_to_c(temp_k: float | np.ndarray | pd.Series) -> Any:
    """Convert Kelvin to degrees Celsius."""
    return temp_k - 273.15


def build_boptest_registry(rated_power_map: dict[str, float]) -> dict[str, LoadEntry]:
    """Build validated LoadEntry objects matching config/registry.yaml schema."""
    entries: dict[str, LoadEntry] = {}
    for spec in LOAD_SPECS:
        lid = spec["load_id"]
        entries[lid] = LoadEntry(
            building=BUILDING_ID,
            floor=spec["floor"],
            zone=spec["zone"],
            load=spec["load"],
            load_class=spec["load_class"],
            rated_power_w=float(rated_power_map.get(lid, 2000.0)),
            auto_control_allowed=bool(spec["auto_control_allowed"]),
        )
    return entries


def default_boptest_control_config() -> ControlConfig:
    """Control safety configuration aligned with PROJECT_BRIEF.md Hard Rule 7."""
    return ControlConfig(
        default_approval_mode="auto_after_hours",
        manual_override_pause_minutes=240,
        cooldown_minutes=30,
        command_expiry_minutes=30,
        command_ack_timeout_sec=2.0,
        command_max_retries=3,
        camera_zero_consecutive_bins=2,
        response_delay_bins=0,
        rebound_share=0.15,
    )


def _bin_mean_and_peak(
    times: np.ndarray,
    values: np.ndarray,
    t0: float,
    t1: float,
    fallback: float,
) -> tuple[float, float]:
    """Compute time-weighted average W and peak W over completed bin (t0, t1]."""
    mask = (times >= t0 - 1e-6) & (times <= t1 + 1e-6)
    sub_t = times[mask]
    sub_v = values[mask]
    if len(sub_t) < 2:
        val = max(0.0, float(fallback))
        return val, val
    duration = float(sub_t[-1] - sub_t[0])
    if duration <= 1e-6:
        val = max(0.0, float(np.mean(sub_v)))
        return val, max(0.0, float(np.max(sub_v)))
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    mean_v = float(trapz_fn(sub_v, sub_t) / duration)
    peak_v = float(np.max(sub_v))
    return max(0.0, mean_v), max(0.0, peak_v)


def run_boptest_episode(
    client: BoptestClient,
    testcase_id: str,
    start_sec: int,
    n_steps: int,
    warmup_sec: int = 3 * 86400,
    control_fn: Any = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run BOPTEST for n_steps (15-min bins), returning (wide_bins_df, long_loads_df, kpi).

    control_fn, if provided, has signature:
        control_fn(step_idx: int, t_start_s: int, t_end_s: int, prev_obs: dict | None, occ_now: float) -> dict[str, float]
    returning the control dict `u` for the upcoming step (t_start_s -> t_end_s).
    """
    testid = client.select_testcase(testcase_id)
    try:
        init_obs = client.initialize(testid, start_time=start_sec, warmup_period=warmup_sec)
        client.set_step(testid, STEP_SEC)

        total_sec = n_steps * STEP_SEC
        occ_by_bin_start: dict[int, tuple[float, float, float]] = {}
        prev_obs: dict[str, Any] = dict(init_obs)
        step_rows: list[dict[str, Any]] = []
        t_cur = start_sec

        # Query schedule chunk-by-chunk as simulation advances
        next_fc_refresh = t_cur

        for step_idx in range(n_steps):
            if t_cur >= next_fc_refresh:
                rem_sec = (n_steps - step_idx) * STEP_SEC
                h_sec = min(7 * 86400, max(STEP_SEC, rem_sec))
                fc = client.get_forecast(
                    testid,
                    point_names=["Occupancy[1]", "UpperSetp[1]", "LowerSetp[1]"],
                    horizon=h_sec,
                    interval=STEP_SEC,
                )
                fc_times = fc.get("time", [])
                fc_occ = fc.get("Occupancy[1]", [])
                fc_upper = fc.get("UpperSetp[1]", [])
                fc_lower = fc.get("LowerSetp[1]", [])
                for i, ft in enumerate(fc_times):
                    occ_by_bin_start[int(round(ft))] = (
                        float(fc_occ[i]),
                        float(fc_upper[i]),
                        float(fc_lower[i]),
                    )
                next_fc_refresh = t_cur + 6 * 86400

            occ_now, upper_k, lower_k = occ_by_bin_start.get(
                t_cur, (0.0, 303.15, 288.15)
            )
            u_cmd = (
                control_fn(step_idx, t_cur, t_cur + STEP_SEC, prev_obs, occ_now)
                if control_fn is not None
                else {}
            )
            obs = client.advance(testid, u_cmd)
            step_rows.append(
                {
                    "step_idx": step_idx,
                    "t_start_s": t_cur,
                    "t_end_s": t_cur + STEP_SEC,
                    "occ_schedule": occ_now,
                    "upper_setp_c": float(k_to_c(upper_k)),
                    "lower_setp_c": float(k_to_c(lower_k)),
                    "u_activate": int(u_cmd.get("con_oveTSetCoo_activate", 0)),
                    "u_tset_coo_k": float(u_cmd.get("con_oveTSetCoo_u", upper_k)),
                    "obs": obs,
                }
            )
            prev_obs = obs
            t_cur += STEP_SEC

        # Fetch sub-stepped /results across the whole run to compute true bin-average W -> Wh
        raw_res = client.get_results(
            testid,
            point_names=SIGNALS_TO_FETCH,
            start_time=start_sec,
            final_time=start_sec + total_sec,
        )
        kpi = client.get_kpi(testid)
    finally:
        client.stop(testid)

    res_times = np.asarray(raw_res.get("time", []), dtype="float64")
    res_arrays = {
        sig: np.asarray(raw_res.get(sig, []), dtype="float64")
        for sig in SIGNALS_TO_FETCH
        if sig in raw_res
    }

    wide_rows: list[dict[str, Any]] = []
    long_rows: list[dict[str, Any]] = []

    for row in step_rows:
        t0 = float(row["t_start_s"])
        t1 = float(row["t_end_s"])
        obs = row["obs"]
        bin_end = sim_sec_to_ts(t1)
        outside_c = float(k_to_c(obs["zon_weaSta_reaWeaTDryBul_y"]))
        outside_rh = float(obs["zon_weaSta_reaWeaRelHum_y"]) * 100.0
        indoor_c = float(k_to_c(obs["zon_reaTRooAir_y"]))
        occ_cnt = float(row["occ_schedule"])
        is_work = bool(occ_cnt > 0.0)
        dow = int(bin_end.day_of_week)
        # Note: bestest_air schedule repeats daily (Mon-Sun working 08:00-18:00),
        # so calendar weekday matches day_of_week, while is_working_hour follows Occupancy[1].
        is_wknd = bool(dow >= 5)

        mean_vals: dict[str, float] = {}
        peak_vals: dict[str, float] = {}
        for spec in LOAD_SPECS:
            sig = spec["signal"]
            fallback_w = float(obs.get(sig, 0.0))
            if sig in res_arrays and len(res_times) >= 2:
                mw, pw = _bin_mean_and_peak(res_times, res_arrays[sig], t0, t1, fallback_w)
            else:
                mw, pw = max(0.0, fallback_w), max(0.0, fallback_w)
            mean_vals[sig] = mw
            peak_vals[sig] = pw

            long_rows.append(
                {
                    "bin_end": bin_end,
                    "sim_time_s": int(t1),
                    "load_id": spec["load_id"],
                    "building": BUILDING_ID,
                    "floor": spec["floor"],
                    "zone": spec["zone"],
                    "load": spec["load"],
                    "load_class": spec["load_class"],
                    "mean_power_w": float(mw),
                    "peak_power_w": float(pw),
                    "energy_wh": float(mw * BIN_HOURS),
                    "quality_flag": FLAG_OK,
                    "outside_temp_c": outside_c,
                    "outside_rh_pct": outside_rh,
                    "indoor_temp_c": indoor_c,
                    "building_area_sqm": BUILDING_AREA_SQM,
                    "occupancy_count": occ_cnt,
                    "is_working_hour": is_work,
                    "is_weekend": is_wknd,
                    "is_holiday": False,
                    "upper_setp_c": row["upper_setp_c"],
                    "lower_setp_c": row["lower_setp_c"],
                    "tset_coo_u_c": float(k_to_c(obs.get("con_oveTSetCoo_u", row["u_tset_coo_k"]))),
                    "tset_coo_activate": int(round(float(obs.get("con_oveTSetCoo_activate", row["u_activate"])))),
                }
            )

        total_w = sum(mean_vals.values())
        wide_rows.append(
            {
                "bin_end": bin_end,
                "sim_time_s": int(t1),
                "fcu_cool_w": mean_vals["fcu_reaPCoo_y"],
                "fcu_fan_w": mean_vals["fcu_reaPFan_y"],
                "lighting_w": mean_vals["zon_reaPLig_y"],
                "plug_w": mean_vals["zon_reaPPlu_y"],
                "total_power_w": total_w,
                "total_energy_wh": total_w * BIN_HOURS,
                "indoor_temp_c": indoor_c,
                "outside_temp_c": outside_c,
                "occupancy_count": occ_cnt,
                "is_working_hour": is_work,
                "upper_setp_c": row["upper_setp_c"],
                "tset_coo_u_c": float(k_to_c(obs.get("con_oveTSetCoo_u", row["u_tset_coo_k"]))),
                "tset_coo_activate": int(round(float(obs.get("con_oveTSetCoo_activate", row["u_activate"])))),
            }
        )

    wide_df = pd.DataFrame(wide_rows).sort_values("bin_end").reset_index(drop=True)
    long_df = pd.DataFrame(long_rows).sort_values(["load_id", "bin_end"]).reset_index(drop=True)
    return wide_df, long_df, kpi


def prepare_feature_table(
    long_df: pd.DataFrame,
    include_split: bool = True,
) -> tuple[pd.DataFrame, dict[str, pd.Timestamp] | None]:
    """Attach strictly causal indoor_temp_lag1_c, occupancy lag, outage flag, and power lags."""
    work = long_df.sort_values(["load_id", "bin_end"]).copy()

    # Build per-bin zone indoor temp cleanly then shift by 1 bin (15 min)
    zone_temps = (
        work[["zone", "bin_end", "indoor_temp_c", "occupancy_count"]]
        .drop_duplicates(subset=["zone", "bin_end"])
        .sort_values(["zone", "bin_end"])
        .copy()
    )
    zone_temps["indoor_temp_lag1_c"] = (
        zone_temps.groupby("zone", observed=True)["indoor_temp_c"].shift(1).astype("float32")
    )
    zone_temps["occupancy_lag1_count"] = (
        zone_temps.groupby("zone", observed=True)["occupancy_count"].shift(1).astype("float32")
    )
    work = work.drop(columns=["indoor_temp_lag1_c"], errors="ignore").merge(
        zone_temps[["zone", "bin_end", "indoor_temp_lag1_c", "occupancy_lag1_count"]],
        on=["zone", "bin_end"],
        how="left",
    )

    # Whole-building outage detection (none expected on healthy BOPTEST, checked explicitly)
    wide_power = work.pivot(index="bin_end", columns="load_id", values="mean_power_w")
    outage_s = detect_whole_building_outages(wide_power)
    outage_df = outage_s.reset_index().rename(columns={outage_s.name: "is_outage"})
    work = work.merge(outage_df, on="bin_end", how="left")
    work["is_outage"] = work["is_outage"].fillna(False).astype(bool)

    work = build_lag_and_rolling_features(work)

    cutoffs = None
    if include_split:
        splits, cutoffs = assign_chronological_split(
            work["bin_end"], train_frac=0.60, val_frac=0.20, test_frac=0.20
        )
        work["split"] = splits

    return work.sort_values(["load_id", "bin_end"]).reset_index(drop=True), cutoffs
