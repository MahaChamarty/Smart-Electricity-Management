"""Chronological week-based train/validation/test splitting (Hard Rule 2)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pandas as pd


def compute_weekly_split(
    timestamps: pd.Series,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    test_frac: float = 0.20,
) -> dict[str, Any]:
    """Compute whole-week chronological split boundaries from a timestamp series."""
    if abs((train_frac + val_frac + test_frac) - 1.0) > 1e-6:
        raise ValueError("Split fractions must sum to 1.0")

    ts_min = pd.Timestamp(timestamps.min())
    ts_max = pd.Timestamp(timestamps.max())
    # Align week blocks starting from the first date at 00:00 in the series timezone
    start_day = ts_min.normalize()
    total_days = (ts_max.normalize() - start_day).days + 1
    total_weeks = max(3, int(round(total_days / 7.0)))

    train_weeks = max(1, int(round(total_weeks * train_frac)))
    val_weeks = max(1, int(round(total_weeks * val_frac)))
    if train_weeks + val_weeks >= total_weeks:
        val_weeks = max(1, total_weeks - train_weeks - 1)
    test_weeks = total_weeks - train_weeks - val_weeks

    train_end = start_day + pd.Timedelta(weeks=train_weeks)
    val_end = train_end + pd.Timedelta(weeks=val_weeks)

    return {
        "total_weeks": total_weeks,
        "train_weeks": train_weeks,
        "val_weeks": val_weeks,
        "test_weeks": test_weeks,
        "train_start": ts_min.isoformat(),
        "train_end": train_end.isoformat(),
        "val_start": train_end.isoformat(),
        "val_end": val_end.isoformat(),
        "test_start": val_end.isoformat(),
        "test_end": ts_max.isoformat(),
    }


def apply_split_from_bounds(
    timestamps: pd.Series,
    bounds: dict[str, Any],
) -> pd.Series:
    """Assign 'train' / 'val' / 'test' labels strictly from saved chronological bounds."""
    train_end = pd.Timestamp(bounds["train_end"])
    val_end = pd.Timestamp(bounds["val_end"])
    ts = pd.to_datetime(timestamps)
    out = pd.Series("test", index=timestamps.index, dtype="object")
    out = out.where(ts > val_end, "val")
    out = out.where(ts > train_end, "train")
    return out


def save_split_config(splits: dict[str, Any], path: Path) -> None:
    """Write split boundaries to config/split.json."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits, indent=2), encoding="utf-8")


def load_split_config(path: Path) -> dict[str, Any]:
    """Load split boundaries from config/split.json."""
    return json.loads(path.read_text(encoding="utf-8"))


def get_split_bounds(
    split_path: str | Path = Path("config/split.json"),
    dataset: str = "cu_bems",
) -> dict[str, pd.Timestamp]:
    """Load parsed chronological split timestamps for a dataset from config/split.json."""
    raw = load_split_config(Path(split_path))
    if dataset not in raw:
        raise KeyError(f"Dataset '{dataset}' not found in {split_path}")
    section = raw[dataset]
    return {
        "train_start": pd.Timestamp(section["train_start"]),
        "train_end": pd.Timestamp(section["train_end"]),
        "val_start": pd.Timestamp(section["val_start"]),
        "val_end": pd.Timestamp(section["val_end"]),
        "test_start": pd.Timestamp(section["test_start"]),
        "test_end": pd.Timestamp(section["test_end"]),
    }


def validate_replay_in_test_period(
    replay_df: pd.DataFrame,
    split_path: str | Path = Path("config/split.json"),
    dataset: str = "cu_bems",
    time_col: str = "bin_end",
) -> None:
    """Fail loudly if any replayed timestamp falls in training or validation period."""
    if replay_df.empty:
        return
    bounds = get_split_bounds(split_path, dataset=dataset)
    val_end = bounds["val_end"]
    test_end = bounds["test_end"]

    col = (
        time_col
        if time_col in replay_df.columns
        else ("sim_timestamp" if "sim_timestamp" in replay_df.columns else "timestamp")
    )
    ts = pd.to_datetime(replay_df[col])
    if ts.dt.tz is None and val_end.tzinfo is not None:
        ts = ts.dt.tz_localize(val_end.tzinfo)

    # apply_split_from_bounds treats ts <= val_end as train/val and ts > val_end as test
    in_train_or_val = ts <= val_end
    after_test_end = ts > test_end
    if bool(in_train_or_val.any()) or bool(after_test_end.any()):
        bad_min = ts[in_train_or_val | after_test_end].min()
        raise ValueError(
            f"Replay rejected: timestamp {bad_min} falls outside the held-out test period "
            f"({val_end.isoformat()} < ts <= {test_end.isoformat()}) — training and validation "
            "dates cannot be replayed."
        )


def validate_day_in_test_period(
    day_str: str,
    split_path: str | Path = Path("config/split.json"),
    dataset: str = "cu_bems",
) -> None:
    """Reject any calendar date outside the held-out test period."""
    bounds = get_split_bounds(split_path, dataset=dataset)
    d = dt.date.fromisoformat(str(day_str))
    min_day = bounds["test_start"].date()
    # test_end is 2020-01-01 00:00 (closing bin of 2019-12-31), so full days < test_end.date()
    max_day_exclusive = bounds["test_end"].date()
    max_day_str = (max_day_exclusive - dt.timedelta(days=1)).isoformat()
    if d < min_day or d >= max_day_exclusive:
        raise ValueError(
            f"Date '{day_str}' is in training/validation or out of range; only held-out test "
            f"dates [{min_day.isoformat()} .. {max_day_str}] are allowed."
        )


def filter_held_out_test_days(
    days: list[str],
    split_path: str | Path = Path("config/split.json"),
    dataset: str = "cu_bems",
) -> list[str]:
    """Filter candidate calendar date strings to held-out test period days only."""
    bounds = get_split_bounds(split_path, dataset=dataset)
    min_day = bounds["test_start"].date()
    max_day_exclusive = bounds["test_end"].date()
    return sorted(
        d for d in days if min_day <= dt.date.fromisoformat(str(d)) < max_day_exclusive
    )
