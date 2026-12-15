"""Export blind review CSV sheets for two human reviewers (no scores, no cross-labels)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from emgmt.config import load_settings  # noqa: E402
from emgmt.data.quality import FLAG_OK  # noqa: E402

PROC_DIR = ROOT_DIR / "data" / "processed"
REPORTS_DIR = ROOT_DIR / "reports"

BLIND_COLUMNS = [
    "sample_id",
    "bin_end",
    "building",
    "floor",
    "zone",
    "load_id",
    "load_class",
    "actual_power_w",
    "expected_power_w",
    "outside_temp_c",
    "is_working_hour",
    "is_weekend",
    "is_holiday",
    "human_label",
    "reviewer_notes",
]


def build_blind_review_sheets(
    natural_alerts_df: pd.DataFrame,
    unflagged_pool_df: pd.DataFrame,
    n_alerts: int = 40,
    n_unflagged: int = 40,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sample seeded natural alerts and unflagged intervals into two identical blind sheets."""
    rng = np.random.default_rng(seed)

    na_sample = (
        natural_alerts_df.sample(n=min(n_alerts, len(natural_alerts_df)), random_state=seed)
        if not natural_alerts_df.empty
        else natural_alerts_df.copy()
    )
    un_sample = (
        unflagged_pool_df.sample(n=min(n_unflagged, len(unflagged_pool_df)), random_state=seed + 1)
        if not unflagged_pool_df.empty
        else unflagged_pool_df.copy()
    )

    combined = pd.concat([na_sample, un_sample], ignore_index=True)
    # Shuffle order deterministically so reviewers cannot tell alerts from unflagged rows
    perm = rng.permutation(len(combined))
    combined = combined.iloc[perm].reset_index(drop=True)

    combined["sample_id"] = [f"REV_{i + 1:04d}" for i in range(len(combined))]
    combined["human_label"] = ""
    combined["reviewer_notes"] = ""

    # Strictly strip detector scores, rule names, waste labels, and any model metadata
    for col in BLIND_COLUMNS:
        if col not in combined.columns:
            combined[col] = ""

    blind = combined[BLIND_COLUMNS].copy()
    return blind.copy(), blind.copy()


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate two blind review CSV sheets")
    parser.add_argument("--n-alerts", type=int, default=40)
    parser.add_argument("--n-unflagged", type=int, default=40)
    args = parser.parse_args()

    settings = load_settings(ROOT_DIR / "config" / "settings.yaml")
    alerts_path = REPORTS_DIR / "natural_alerts_test.parquet"
    eval_path = PROC_DIR / "cubems_test_eval_cache.parquet"

    if not alerts_path.exists() or not eval_path.exists():
        raise FileNotFoundError(
            "Run scripts/run_detection_eval.py first so natural_alerts_test.parquet exists."
        )

    alerts_df = pd.read_parquet(alerts_path)
    eval_df = pd.read_parquet(eval_path)
    ok_eval = eval_df[eval_df["quality_flag"].astype(str) == FLAG_OK].copy()
    ok_eval = ok_eval.rename(
        columns={"mean_power_w": "actual_power_w", "selected_pred_w": "expected_power_w"}
    )

    # Normalize episode timestamp/power columns to match eval_df
    alerts_norm = alerts_df.rename(
        columns={
            "start_bin": "bin_end",
            "peak_actual_w": "actual_power_w",
            "expected_at_peak_w": "expected_power_w",
        }
    )

    # Exclude any (load_id, bin_end) that fired an alert from the unflagged pool
    alert_keys = set(zip(alerts_norm["load_id"].astype(str), alerts_norm["bin_end"]))
    is_unflagged = [
        (str(lid), ts) not in alert_keys
        for lid, ts in zip(ok_eval["load_id"], ok_eval["bin_end"])
    ]
    unflagged_pool = ok_eval[is_unflagged]

    sheet_a, sheet_b = build_blind_review_sheets(
        alerts_norm,
        unflagged_pool,
        n_alerts=args.n_alerts,
        n_unflagged=args.n_unflagged,
        seed=settings.random_seed,
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path_a = REPORTS_DIR / "review_sheet_reviewer_a.csv"
    path_b = REPORTS_DIR / "review_sheet_reviewer_b.csv"
    sheet_a.to_csv(path_a, index=False)
    sheet_b.to_csv(path_b, index=False)
    print(
        f"Wrote {len(sheet_a)} blind rows to {path_a.relative_to(ROOT_DIR)} "
        f"and {path_b.relative_to(ROOT_DIR)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
