"""Empirical load behavior classification fitted on training-split data only."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

VALID_LOAD_CLASSES = (
    "ac_cyclic",
    "ac_inverter",
    "lighting",
    "plug",
    "always_on",
    "event_driven",
)


def classify_cubems_loads_from_train(
    train_15m_ok: pd.DataFrame,
    proc_dir: Path,
    train_end: pd.Timestamp,
) -> tuple[dict[str, str], pd.DataFrame]:
    """Classify every CU-BEMS load empirically using training data only.

    Classification rationale:
    - always_on: continuously active (zero_frac < 0.05) with low relative variance (CV < 0.45).
    - event_driven: sparse/occasional operation (active_frac < 0.05 on training bins).
    - AC units (among remaining *_AC* loads):
        - ac_inverter: 1-min active power frequently modulates in the intermediate band
          [20%, 75%] of p99.5 peak (active_mid_frac >= 0.25).
        - ac_cyclic: fixed-speed/staged compressor jumping between off and near-rated power
          (active_mid_frac < 0.25).
    - lighting / plug: remaining lighting and plug circuits.
    """
    # Compute 1-min active modulation metric for AC units from 1-min training data
    ac_mid_frac_map: dict[str, float] = {}
    ac_active_frac_map: dict[str, float] = {}
    for floor_num in range(1, 8):
        p = proc_dir / f"cubems_1min_display_floor{floor_num}.parquet"
        df1 = pd.read_parquet(p).set_index("timestamp")
        tr1 = df1.loc[df1.index <= train_end]
        for col in [c for c in tr1.columns if "_AC" in c]:
            s = tr1[col].dropna().to_numpy()
            if len(s) == 0:
                ac_mid_frac_map[col] = 0.0
                ac_active_frac_map[col] = 0.0
                continue
            mx = float(np.quantile(s, 0.995))
            if mx < 100.0:
                ac_mid_frac_map[col] = 0.0
                ac_active_frac_map[col] = 0.0
                continue
            active = s[s > 0.08 * mx]
            ac_active_frac_map[col] = float(len(active) / len(s))
            if len(active) == 0:
                ac_mid_frac_map[col] = 0.0
            else:
                ac_mid_frac_map[col] = float(
                    np.mean((active >= 0.20 * mx) & (active <= 0.75 * mx))
                )

    rows: list[dict[str, Any]] = []
    class_map: dict[str, str] = {}
    for lid, grp in train_15m_ok.groupby("load_id", observed=True):
        load_id = str(lid)
        s = grp["mean_power_w"].dropna().to_numpy(dtype="float64")
        if len(s) == 0:
            assigned = "event_driven"
            rows.append(
                {
                    "load_id": load_id,
                    "assigned_class": assigned,
                    "mean_w": 0.0,
                    "max_w": 0.0,
                    "cv": 0.0,
                    "zero_frac": 1.0,
                    "active_mid_frac_1min": 0.0,
                    "reason": "no valid training readings",
                }
            )
            class_map[load_id] = assigned
            continue

        mx = float(np.max(s))
        mean_w = float(np.mean(s))
        std_w = float(np.std(s))
        cv = std_w / mean_w if mean_w > 1e-6 else 0.0
        zero_thresh = max(50.0, 0.05 * mx)
        zero_frac = float(np.mean(s <= zero_thresh))
        active_frac = 1.0 - zero_frac
        mid_1m = ac_mid_frac_map.get(load_id, 0.0)

        if active_frac < 0.05 or mx < 50.0:
            assigned = "event_driven"
            reason = f"active_frac={active_frac:.3f} < 0.05 (sparse/dormant)"
        elif zero_frac < 0.05 and cv < 0.45:
            assigned = "always_on"
            reason = f"zero_frac={zero_frac:.3f} < 0.05 and cv={cv:.3f} < 0.45"
        elif "_AC" in load_id:
            if mid_1m >= 0.25:
                assigned = "ac_inverter"
                reason = f"1-min active_mid_frac={mid_1m:.3f} >= 0.25 (continuous modulation)"
            else:
                assigned = "ac_cyclic"
                reason = f"1-min active_mid_frac={mid_1m:.3f} < 0.25 (on/off cycling)"
        elif "_Light" in load_id:
            assigned = "lighting"
            reason = f"lighting circuit with weekday schedule (zero_frac={zero_frac:.3f})"
        else:
            assigned = "plug"
            reason = f"plug circuit with diurnal load (cv={cv:.3f})"

        class_map[load_id] = assigned
        rows.append(
            {
                "load_id": load_id,
                "assigned_class": assigned,
                "mean_w": round(mean_w, 2),
                "max_w": round(mx, 2),
                "cv": round(cv, 3),
                "zero_frac": round(zero_frac, 3),
                "active_mid_frac_1min": round(mid_1m, 3),
                "reason": reason,
            }
        )

    evidence_df = pd.DataFrame(rows).sort_values(["assigned_class", "load_id"])
    return class_map, evidence_df
