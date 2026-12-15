"""Generate seeded synthetic faults on clean held-out test days only (M4 Item 11)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from emgmt.config import load_registry, load_settings  # noqa: E402
from emgmt.data.quality import FLAG_OK  # noqa: E402
from emgmt.detect.pipeline import DetectorBundle  # noqa: E402

PROC_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"


def generate_injected_faults(
    test_eval_df: pd.DataFrame,
    clean_test_dates: list[str],
    rated_power_map: dict[str, float],
    threshold_by_load: dict[str, float],
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inject Group A (rule-targeted) & Group B (non-rule) synthetic faults on clean test days."""
    rng = np.random.default_rng(seed)
    df = test_eval_df.copy()
    df["date_str"] = df["bin_end"].dt.date.astype(str)
    df["hour"] = df["bin_end"].dt.hour
    df["minute"] = df["bin_end"].dt.minute

    clean_dates = sorted(clean_test_dates)
    wkday_dates = [d for d in clean_dates if pd.Timestamp(d).day_of_week < 5]
    wknd_dates = [d for d in clean_dates if pd.Timestamp(d).day_of_week >= 5]

    # Pick representative loads per class with healthy rated power (>= 1,500 W)
    ok_counts = (
        df[df["quality_flag"].astype(str) == FLAG_OK]
        .groupby("load_id", observed=True)
        .size()
    )
    eligible = {
        str(lid)
        for lid, cnt in ok_counts.items()
        if cnt > 2000 and rated_power_map.get(str(lid), 0.0) >= 1500.0
    }

    ac_loads = sorted(
        str(lid)
        for lid in df[df["load_class"].astype(str).isin(["ac_cyclic", "ac_inverter"])][
            "load_id"
        ].unique()
        if str(lid) in eligible
    )
    light_loads = sorted(
        str(lid)
        for lid in df[df["load_class"].astype(str) == "lighting"]["load_id"].unique()
        if str(lid) in eligible
    )
    plug_loads = sorted(
        str(lid)
        for lid in df[df["load_class"].astype(str) == "plug"]["load_id"].unique()
        if str(lid) in eligible
    )

    # Pair AC + lighting loads in the same zone for combo faults
    zone_map = (
        df[["load_id", "zone", "load_class"]]
        .drop_duplicates()
        .assign(load_id=lambda x: x["load_id"].astype(str), zone=lambda x: x["zone"].astype(str))
    )
    combo_pairs: list[tuple[str, str, str]] = []
    for z, zgrp in zone_map.groupby("zone"):
        ac_col = zgrp[zgrp["load_class"].astype(str).str.startswith("ac")]["load_id"]
        lt_col = zgrp[zgrp["load_class"].astype(str) == "lighting"]["load_id"]
        z_ac = [lid for lid in ac_col if lid in eligible]
        z_lt = [lid for lid in lt_col if lid in eligible]
        if z_ac and z_lt:
            combo_pairs.append((z, z_ac[0], z_lt[0]))

    events: list[dict[str, Any]] = []
    used_load_dates: set[tuple[str, str]] = set()
    df["is_synthetic"] = False
    df["injected_event_id"] = ""
    df["fault_group"] = ""
    df["fault_type"] = ""

    def _inject_window(
        ev_id: str,
        fault_group: str,
        fault_type: str,
        load_id: str,
        date_str: str,
        start_hour: int,
        duration_bins: int,
        mode: str,
        magnitude_w: float,
    ) -> bool:
        if (load_id, date_str) in used_load_dates:
            return False
        start_ts = pd.Timestamp(f"{date_str} {start_hour:02d}:15:00", tz=df["bin_end"].dt.tz)
        end_ts = start_ts + pd.Timedelta(minutes=15 * (duration_bins - 1))
        mask = (
            (df["load_id"].astype(str) == load_id)
            & (df["bin_end"] >= start_ts)
            & (df["bin_end"] <= end_ts)
            & (df["quality_flag"].astype(str) == FLAG_OK)
        )
        n_hit = int(mask.sum())
        if n_hit < duration_bins:
            return False

        idx_hits = df.index[mask]
        base_vals = df.loc[idx_hits, "mean_power_w"].to_numpy(dtype="float64")
        if mode == "additive_step":
            new_vals = base_vals + magnitude_w
        elif mode == "floor_or_step":
            new_vals = np.maximum(base_vals, magnitude_w)
        elif mode == "linear_ramp":
            ramp = np.linspace(0.25 * magnitude_w, magnitude_w, n_hit)
            new_vals = base_vals + ramp
        else:
            new_vals = base_vals + magnitude_w

        df.loc[idx_hits, "mean_power_w"] = new_vals.astype("float32")
        df.loc[idx_hits, "energy_wh"] = (new_vals * 0.25).astype("float32")
        df.loc[idx_hits, "is_synthetic"] = True
        df.loc[idx_hits, "injected_event_id"] = ev_id
        df.loc[idx_hits, "fault_group"] = fault_group
        df.loc[idx_hits, "fault_type"] = fault_type
        used_load_dates.add((load_id, date_str))

        events.append(
            {
                "event_id": ev_id,
                "is_synthetic": True,
                "fault_group": fault_group,
                "fault_type": fault_type,
                "load_id": load_id,
                "date": date_str,
                "start_bin": start_ts,
                "end_bin": end_ts,
                "duration_bins": duration_bins,
                "injected_magnitude_w": round(float(magnitude_w), 2),
                "rated_power_w": round(float(rated_power_map.get(load_id, 0.0)), 2),
            }
        )
        return True

    ev_num = 1
    # === Group A: Rule-targeted faults ===
    # 1. after_hours_ac_on (4 events)
    for idx_i, (dur, frac) in enumerate([(2, 0.25), (4, 0.40), (6, 0.60), (8, 0.80)]):
        lid = ac_loads[(idx_i * 3) % len(ac_loads)]
        d_str = wkday_dates[(idx_i * 7 + 2) % len(wkday_dates)]
        mag = max(
            0.20 * rated_power_map[lid],
            1.5 * threshold_by_load.get(lid, 500.0),
            frac * rated_power_map[lid],
        )
        if _inject_window(
            f"INJ_A_{ev_num:02d}",
            "group_a_rule_targeted",
            "after_hours_ac_on",
            lid,
            d_str,
            21,
            dur,
            "floor_or_step",
            mag,
        ):
            ev_num += 1

    # 2. after_hours_lighting_on (3 events)
    for idx_i, (dur, frac) in enumerate([(2, 0.30), (4, 0.50), (6, 0.75)]):
        lid = light_loads[(idx_i * 4 + 1) % len(light_loads)]
        d_str = wkday_dates[(idx_i * 8 + 4) % len(wkday_dates)]
        mag = max(
            0.25 * rated_power_map[lid],
            1.5 * threshold_by_load.get(lid, 500.0),
            frac * rated_power_map[lid],
        )
        if _inject_window(
            f"INJ_A_{ev_num:02d}",
            "group_a_rule_targeted",
            "after_hours_lighting_on",
            lid,
            d_str,
            20,
            dur,
            "floor_or_step",
            mag,
        ):
            ev_num += 1

    # 3. weekend_zone_ac_light_combo (3 events -> AC + Light in same zone)
    for idx_i, (_z, ac_l, lt_l) in enumerate(combo_pairs[:3]):
        d_str = wknd_dates[(idx_i * 3 + 1) % len(wknd_dates)]
        mag_ac = max(0.35 * rated_power_map[ac_l], 1.6 * threshold_by_load.get(ac_l, 500.0))
        mag_lt = max(0.35 * rated_power_map[lt_l], 1.6 * threshold_by_load.get(lt_l, 500.0))
        if _inject_window(
            f"INJ_A_{ev_num:02d}_AC",
            "group_a_rule_targeted",
            "weekend_zone_ac_light_combo",
            ac_l,
            d_str,
            13,
            4,
            "floor_or_step",
            mag_ac,
        ):
            ev_num += 1
        if _inject_window(
            f"INJ_A_{ev_num:02d}_LT",
            "group_a_rule_targeted",
            "weekend_zone_ac_light_combo",
            lt_l,
            d_str,
            13,
            4,
            "floor_or_step",
            mag_lt,
        ):
            ev_num += 1

    # 4. overnight_standby_high (3 events)
    for idx_i, (dur, frac) in enumerate([(4, 0.35), (6, 0.50), (8, 0.65)]):
        lid = plug_loads[(idx_i * 5 + 2) % len(plug_loads)]
        d_str = wkday_dates[(idx_i * 9 + 5) % len(wkday_dates)]
        mag = max(
            0.30 * rated_power_map[lid],
            1.6 * threshold_by_load.get(lid, 500.0),
            frac * rated_power_map[lid],
        )
        if _inject_window(
            f"INJ_A_{ev_num:02d}",
            "group_a_rule_targeted",
            "overnight_standby_high",
            lid,
            d_str,
            1,
            dur,
            "floor_or_step",
            mag,
        ):
            ev_num += 1

    # === Group B: Non-rule / subtle & ML-targeted faults ===
    b_num = 1
    # 1. stuck_on_load_mid (4 events starting afternoon & crossing boundary into evening)
    for idx_i, dur in enumerate([8, 10, 12, 16]):
        pool = ac_loads if idx_i % 2 == 0 else light_loads
        lid = pool[(idx_i * 4 + 2) % len(pool)]
        d_str = wkday_dates[(idx_i * 6 + 15) % len(wkday_dates)]
        mag = max(0.38 * rated_power_map[lid], 1.4 * threshold_by_load.get(lid, 500.0))
        if _inject_window(
            f"INJ_B_{b_num:02d}",
            "group_b_non_rule",
            "stuck_on_load_mid",
            lid,
            d_str,
            17,
            dur,
            "floor_or_step",
            mag,
        ):
            b_num += 1

    # 2. slow_drift_creeping (4 events: gradual ramp over 16..24 bins)
    for idx_i, dur in enumerate([16, 20, 22, 24]):
        pool = ac_loads if idx_i % 2 == 0 else plug_loads
        lid = pool[(idx_i * 5 + 3) % len(pool)]
        d_str = wkday_dates[(idx_i * 6 + 22) % len(wkday_dates)]
        mag = max(0.30 * rated_power_map[lid], 1.4 * threshold_by_load.get(lid, 600.0))
        if _inject_window(
            f"INJ_B_{b_num:02d}",
            "group_b_non_rule",
            "slow_drift_creeping",
            lid,
            d_str,
            10,
            dur,
            "linear_ramp",
            mag,
        ):
            b_num += 1

    # 3. odd_hours_working_shift (working-hours surge where after-hours rules stay silent)
    for idx_i, (dur, mult) in enumerate([(2, 1.4), (3, 1.8), (4, 2.2), (6, 2.6)]):
        pool = plug_loads if idx_i % 2 == 0 else ac_loads
        lid = pool[(idx_i * 3 + 7) % len(pool)]
        d_str = wkday_dates[(idx_i * 5 + 35) % len(wkday_dates)]
        base_th = threshold_by_load.get(lid, 600.0)
        mag = max(base_th * mult, 0.25 * rated_power_map[lid])
        start_hr = int(rng.choice([10, 11, 13, 14]))
        if _inject_window(
            f"INJ_B_{b_num:02d}",
            "group_b_non_rule",
            "odd_hours_working_shift",
            lid,
            d_str,
            start_hr,
            dur,
            "additive_step",
            mag,
        ):
            b_num += 1

    events_df = pd.DataFrame(events)
    df = df.drop(columns=["date_str", "hour", "minute"])
    return df, events_df


def main() -> int:
    settings = load_settings(ROOT_DIR / "config" / "settings.yaml")
    reg = load_registry(ROOT_DIR / "config" / "registry.yaml")
    rated_map = {e.load: float(e.rated_power_w) for e in reg.loads}

    eval_path = PROC_DIR / "cubems_test_eval_cache.parquet"
    days_path = REPORTS_DIR / "val_test_days.csv"
    bundle_path = MODELS_DIR / "detector_bundle.joblib"
    if not eval_path.exists() or not days_path.exists() or not bundle_path.exists():
        raise FileNotFoundError(
            "Missing cubems_test_eval_cache.parquet, val_test_days.csv, or detector_bundle.joblib"
        )

    test_df = pd.read_parquet(eval_path)
    days_df = pd.read_csv(days_path)
    clean_test_dates = (
        days_df[(days_df["split"] == "test") & (days_df["is_clean"])]["date"]
        .astype(str)
        .tolist()
    )
    bundle: DetectorBundle = joblib.load(bundle_path)

    # Compute per-load median threshold for calibrated near-boundary fault magnitudes
    th_vals, _ = bundle.threshold_detector.lookup_thresholds(test_df)
    th_by_load = (
        pd.DataFrame({"load_id": test_df["load_id"].astype(str), "th": th_vals})
        .groupby("load_id")["th"]
        .median()
        .to_dict()
    )

    injected_df, events_df = generate_injected_faults(
        test_df,
        clean_test_dates=clean_test_dates,
        rated_power_map=rated_map,
        threshold_by_load=th_by_load,
        seed=settings.random_seed,
    )
    injected_df.to_parquet(
        PROC_DIR / "cubems_injected_faults.parquet", engine="pyarrow", index=False
    )
    events_df.to_parquet(
        PROC_DIR / "cubems_injected_events.parquet", engine="pyarrow", index=False
    )
    events_df.to_csv(REPORTS_DIR / "injected_events.csv", index=False)
    print(
        f"Injected {len(events_df)} synthetic fault events on clean test days: "
        f"{json.dumps(events_df['fault_group'].value_counts().to_dict())}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
