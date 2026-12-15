"""Retraining script with version archive and held-out-week promotion gate (M3 Item 8)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from emgmt.config import load_registry, load_settings  # noqa: E402
from emgmt.data.quality import FLAG_OK  # noqa: E402
from emgmt.models.forecaster import ClassForecasterBundle, tune_and_train_lgbm  # noqa: E402
from emgmt.models.metrics import wape  # noqa: E402

PROC_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
VERSIONS_DIR = MODELS_DIR / "versions"


def retrain_and_maybe_promote(
    load_class: str,
    df_features: pd.DataFrame,
    current_bundle_path: Path,
    versions_dir: Path = VERSIONS_DIR,
    lookback_weeks: int = 24,
    seed: int = 42,
    n_trials: int = 6,
    timeout_sec: int = 20,
) -> dict[str, object]:
    """Retrain on latest clean weeks, evaluate on most recent held-out week, promote if better."""
    clean = df_features[
        (df_features["load_class"].astype(str) == load_class)
        & (df_features["quality_flag"].astype(str) == FLAG_OK)
        & (~df_features["is_outage"].astype(bool))
    ].copy()
    if clean.empty:
        raise ValueError(f"No clean rows available for load_class={load_class}")

    max_ts = clean["bin_end"].max()
    holdout_start = max_ts - pd.Timedelta(weeks=1)
    lookback_start = max_ts - pd.Timedelta(weeks=lookback_weeks)

    window = clean[clean["bin_end"] >= lookback_start].copy()
    holdout_df = window[window["bin_end"] >= holdout_start].copy()
    train_pool = window[window["bin_end"] < holdout_start].copy()

    # Split train_pool chronologically 80/20 for Optuna validation inside retrain
    pool_cutoff = train_pool["bin_end"].quantile(0.80)
    tr_df = train_pool[train_pool["bin_end"] <= pool_cutoff]
    va_df = train_pool[train_pool["bin_end"] > pool_cutoff]

    current_bundle: ClassForecasterBundle = joblib.load(current_bundle_path)
    y_hold = holdout_df["mean_power_w"].to_numpy(dtype="float64")
    current_wape = wape(y_hold, current_bundle.predict(holdout_df))

    candidate_bundle = tune_and_train_lgbm(
        model_name=f"cubems_class_{load_class}",
        train_ok_df=tr_df,
        val_ok_df=va_df,
        rated_power_map=current_bundle.preprocessor.rated_power_map,
        seed=seed,
        n_trials=n_trials,
        timeout_sec=timeout_sec,
    )
    candidate_wape = wape(y_hold, candidate_bundle.predict(holdout_df))
    promoted = bool(candidate_wape < current_wape)

    ver_tag = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    ver_dir = versions_dir / f"cubems_class_{load_class}" / ver_tag
    ver_dir.mkdir(parents=True, exist_ok=True)
    ver_model_path = ver_dir / "model.joblib"
    joblib.dump(candidate_bundle, ver_model_path)

    meta = {
        "load_class": load_class,
        "version_tag": ver_tag,
        "lookback_weeks": lookback_weeks,
        "holdout_rows": int(len(holdout_df)),
        "current_holdout_wape": round(float(current_wape), 5),
        "candidate_holdout_wape": round(float(candidate_wape), 5),
        "promoted": promoted,
    }
    (ver_dir / "retrain_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if promoted:
        joblib.dump(candidate_bundle, current_bundle_path)

    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Retrain a class model with promotion gate")
    parser.add_argument("--load-class", required=True, help="Load class name to retrain")
    parser.add_argument("--lookback-weeks", type=int, default=24)
    args = parser.parse_args()

    settings = load_settings(ROOT_DIR / "config" / "settings.yaml")
    registry = load_registry(ROOT_DIR / "config" / "registry.yaml")
    reg_class_map = {entry.load: entry.load_class for entry in registry.loads}
    df = pd.read_parquet(PROC_DIR / "cubems_15min_features.parquet")
    df["load_class"] = df["load_id"].astype(str).map(reg_class_map).fillna(
        df["load_class"].astype(str)
    )
    bundle_path = MODELS_DIR / f"cubems_class_{args.load_class}.joblib"
    meta = retrain_and_maybe_promote(
        load_class=args.load_class,
        df_features=df,
        current_bundle_path=bundle_path,
        lookback_weeks=args.lookback_weeks,
        seed=settings.random_seed,
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
