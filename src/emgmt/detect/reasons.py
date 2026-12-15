"""Templated plain-language alert reasons (M4 Item 10)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REASON_TEMPLATES: dict[str, str] = {
    "ac_and_lighting_unscheduled": (
        "{load_id} ({zone}) is drawing {actual_kw:.2f} kW ({pct_str} above expected "
        "{expected_kw:.2f} kW) at {time_str} ({schedule_ctx}); AC and lighting are running "
        "together with no scheduled use [{occ_ctx}]."
    ),
    "stuck_on_load": (
        "{load_id} ({zone}) appears stuck on at {actual_kw:.2f} kW ({pct_str} above expected "
        "{expected_kw:.2f} kW) extending into {time_str} ({schedule_ctx}) [{occ_ctx}]."
    ),
    "overnight_standby": (
        "{load_id} ({zone}) shows elevated overnight standby draw of {actual_kw:.2f} kW "
        "({pct_str} above expected {expected_kw:.2f} kW) at {time_str} ({schedule_ctx}) "
        "[{occ_ctx}]."
    ),
    "weekend_load": (
        "{load_id} ({zone}) is running at {actual_kw:.2f} kW ({pct_str} above expected "
        "{expected_kw:.2f} kW) during {time_str} ({schedule_ctx}) [{occ_ctx}]."
    ),
    "after_hours_load": (
        "{load_id} ({zone}) is drawing {actual_kw:.2f} kW ({pct_str} above expected "
        "{expected_kw:.2f} kW) at {time_str} ({schedule_ctx}) [{occ_ctx}]."
    ),
    "occupancy_unoccupied_load": (
        "{load_id} ({zone}) is drawing {actual_kw:.2f} kW ({pct_str} above expected "
        "{expected_kw:.2f} kW) at {time_str} while unoccupied [{occ_ctx}]."
    ),
    "creeping_draw": (
        "{load_id} ({zone}) shows a creeping draw (possible maintenance issue): "
        "{actual_kw:.2f} kW vs expected {expected_kw:.2f} kW ({pct_str}) at {time_str} "
        "({schedule_ctx}) [{occ_ctx}]."
    ),
    "iforest_anomaly": (
        "{load_id} ({zone}) shows an unusual consumption pattern of {actual_kw:.2f} kW "
        "({pct_str} above expected {expected_kw:.2f} kW) at {time_str} ({schedule_ctx}) "
        "[{occ_ctx}]."
    ),
    "threshold_exceeded": (
        "{load_id} ({zone}) exceeded its expected profile at {actual_kw:.2f} kW "
        "({pct_str} above expected {expected_kw:.2f} kW) at {time_str} ({schedule_ctx}) "
        "[{occ_ctx}]."
    ),
}


def save_reason_templates(path: Path) -> None:
    """Persist reason templates JSON under models/."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(REASON_TEMPLATES, indent=2), encoding="utf-8")


def build_reason_for_row(
    load_id: str,
    zone: str,
    actual_w: float,
    expected_w: float,
    bin_end: pd.Timestamp,
    is_working_hour: bool,
    is_weekend: bool,
    is_holiday: bool,
    rule_fired: str,
    alert_type: str,
    has_recorded_occupancy: bool = False,
    occupancy_count: float | None = None,
    shap_note: str | None = None,
) -> str:
    """Format a plain-language reason string for a single alert row."""
    actual_kw = actual_w / 1000.0
    expected_kw = expected_w / 1000.0
    diff_kw = actual_kw - expected_kw
    if expected_w > 50.0:
        pct_str = f"+{100.0 * (actual_w - expected_w) / expected_w:.0f}%"
    else:
        pct_str = f"+{diff_kw:.2f} kW"

    time_str = pd.Timestamp(bin_end).strftime("%a %H:%M")
    if is_holiday:
        schedule_ctx = "public holiday / non-working schedule"
    elif is_weekend:
        schedule_ctx = "weekend / unscheduled hours"
    elif not is_working_hour:
        schedule_ctx = "after-hours / unscheduled"
    else:
        schedule_ctx = "scheduled working hours"

    if has_recorded_occupancy and occupancy_count is not None and np.isfinite(occupancy_count):
        occ_ctx = f"recorded occupancy={int(round(occupancy_count))}"
    else:
        occ_ctx = "schedule-based occupancy; count check demo-only"

    if alert_type == "creeping draw (possible maintenance issue)":
        tmpl_key = "creeping_draw"
    elif rule_fired in REASON_TEMPLATES:
        tmpl_key = rule_fired
    elif "iforest" in rule_fired:
        tmpl_key = "iforest_anomaly"
    else:
        tmpl_key = "threshold_exceeded"

    reason = REASON_TEMPLATES[tmpl_key].format(
        load_id=load_id,
        zone=zone,
        actual_kw=actual_kw,
        expected_kw=expected_kw,
        pct_str=pct_str,
        time_str=time_str,
        schedule_ctx=schedule_ctx,
        occ_ctx=occ_ctx,
    )
    if shap_note:
        reason = f"{reason} Driver: {shap_note}."
    return reason


def populate_alert_reasons(
    df: pd.DataFrame,
    alert_col: str = "alert_fired",
    has_recorded_occupancy: bool = False,
) -> pd.Series:
    """Populate templated plain-language reasons for every fired alert row."""
    alerts = df[alert_col].fillna(False).to_numpy(dtype=bool)
    reasons = np.full(len(df), "", dtype=object)
    if not alerts.any():
        return pd.Series(reasons, index=df.index, dtype="object")

    lids = df["load_id"].astype(str).to_numpy()
    zones = df["zone"].astype(str).to_numpy()
    actuals = df["mean_power_w"].to_numpy(dtype="float64")
    expecteds = df["expected_w"].to_numpy(dtype="float64")
    times = df["bin_end"].to_numpy()
    works = df["is_working_hour"].fillna(False).to_numpy(dtype=bool)
    wknds = df["is_weekend"].fillna(False).to_numpy(dtype=bool)
    hols = df["is_holiday"].fillna(False).to_numpy(dtype=bool)
    rules = df["rule_fired"].astype(str).to_numpy()
    atypes = df["alert_type"].astype(str).to_numpy()
    occs = (
        pd.to_numeric(df["occupancy_count"], errors="coerce").to_numpy(dtype="float64")
        if "occupancy_count" in df.columns
        else np.full(len(df), np.nan)
    )

    for idx in np.flatnonzero(alerts):
        reasons[idx] = build_reason_for_row(
            load_id=lids[idx],
            zone=zones[idx],
            actual_w=actuals[idx],
            expected_w=expecteds[idx],
            bin_end=pd.Timestamp(times[idx]),
            is_working_hour=bool(works[idx]),
            is_weekend=bool(wknds[idx]),
            is_holiday=bool(hols[idx]),
            rule_fired=rules[idx],
            alert_type=atypes[idx],
            has_recorded_occupancy=has_recorded_occupancy,
            occupancy_count=None if np.isnan(occs[idx]) else float(occs[idx]),
        )
    return pd.Series(reasons, index=df.index, dtype="object")
