"""Chronological week-based train/validation/test splitting (Hard Rule 2)."""

from __future__ import annotations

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
