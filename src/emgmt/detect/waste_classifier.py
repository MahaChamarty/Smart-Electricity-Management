"""Waste vs. unusual-but-plausible classifier and 'this was expected' feedback suppressor."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from emgmt.detect.drift_cusum import CREEPING_DRAW_ALERT_TYPE

AVOIDABLE_WASTE_RULES = frozenset(
    {
        "after_hours_load",
        "weekend_load",
        "overnight_standby",
        "stuck_on_load",
        "ac_and_lighting_unscheduled",
        "occupancy_unoccupied_load",
    }
)


@dataclass
class ExpectedFeedbackStore:
    """Stores 'this was expected' user feedback patterns to suppress repeat alerts."""

    suppressed_patterns: set[tuple[str, str, int, bool]] = field(default_factory=set)

    def add_feedback(
        self,
        load_id: str,
        rule_fired: str,
        hour_block: int,
        is_weekend: bool,
    ) -> None:
        self.suppressed_patterns.add(
            (str(load_id), str(rule_fired), int(hour_block), bool(is_weekend))
        )

    def is_suppressed(
        self,
        load_id: str,
        rule_fired: str,
        hour_block: int,
        is_weekend: bool,
    ) -> bool:
        return (
            str(load_id),
            str(rule_fired),
            int(hour_block),
            bool(is_weekend),
        ) in self.suppressed_patterns

    def save(self, path: Path) -> None:
        items = [
            {
                "load_id": lid,
                "rule_fired": rule,
                "hour_block": hb,
                "is_weekend": wknd,
            }
            for lid, rule, hb, wknd in sorted(self.suppressed_patterns)
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(items, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ExpectedFeedbackStore:
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        store = cls()
        for item in raw:
            store.add_feedback(
                load_id=item["load_id"],
                rule_fired=item["rule_fired"],
                hour_block=item["hour_block"],
                is_weekend=item["is_weekend"],
            )
        return store


def classify_waste_or_plausible(df: pd.DataFrame) -> pd.DataFrame:
    """Classify each alert bin as 'waste' (actionable) or 'unusual_but_plausible' ('check this')."""
    alert_type = df["alert_type"].astype(str).to_numpy()
    rule_fired = df["rule_fired"].astype(str).to_numpy()
    lcls = df["load_class"].astype(str).to_numpy()
    is_work = df["is_working_hour"].fillna(False).to_numpy(dtype=bool)
    is_weekend = df["is_weekend"].fillna(False).to_numpy(dtype=bool)
    is_holiday = df["is_holiday"].fillna(False).to_numpy(dtype=bool)
    low_conf = df["low_confidence"].fillna(False).to_numpy(dtype=bool)
    temp_c = pd.to_numeric(df["outside_temp_c"], errors="coerce").fillna(28.0).to_numpy()

    is_creeping = alert_type == CREEPING_DRAW_ALERT_TYPE
    is_rule_waste = np.isin(rule_fired, list(AVOIDABLE_WASTE_RULES))
    is_unscheduled = (~is_work) | is_weekend | is_holiday
    is_ac = np.isin(lcls, ["ac_cyclic", "ac_inverter"])
    is_heatwave_ac = is_ac & (temp_c >= 35.0) & is_work
    not_always_on = lcls != "always_on"

    # Waste = explicit avoidable operational rules OR unscheduled non-always_on excess
    # (never creeping maintenance draw, never heatwave daytime AC, never low-confidence)
    is_waste = (
        (~is_creeping)
        & (~low_conf)
        & (~is_heatwave_ac)
        & not_always_on
        & (is_rule_waste | is_unscheduled)
    )

    waste_label = np.where(is_waste, "waste", "unusual_but_plausible")
    notice_type = np.where(is_waste, "actionable_waste", "check this")

    return pd.DataFrame(
        {
            "waste_label": waste_label,
            "notice_type": notice_type,
            "action_eligible": is_waste,
            "counts_toward_savings": is_waste,
        },
        index=df.index,
    )


def apply_feedback_suppression(
    df: pd.DataFrame,
    feedback_store: ExpectedFeedbackStore | None,
    alert_col: str = "alert_fired",
) -> pd.DataFrame:
    """Suppress repeat alerts matching 'this was expected' feedback records."""
    out = df.copy()
    if feedback_store is None or not feedback_store.suppressed_patterns:
        out["suppressed_by_feedback"] = False
        return out

    hours = (out["bin_end"].dt.hour // 4).to_numpy(dtype="int8")
    weekends = out["is_weekend"].fillna(False).to_numpy(dtype=bool)
    lids = out["load_id"].astype(str).to_numpy()
    rules = out["rule_fired"].astype(str).to_numpy()
    alerts = out[alert_col].fillna(False).to_numpy(dtype=bool)

    suppressed = np.zeros(len(out), dtype=bool)
    for i in range(len(out)):
        if alerts[i] and feedback_store.is_suppressed(
            lids[i], rules[i], int(hours[i]), bool(weekends[i])
        ):
            suppressed[i] = True

    out["suppressed_by_feedback"] = suppressed
    out[alert_col] = alerts & (~suppressed)
    return out
