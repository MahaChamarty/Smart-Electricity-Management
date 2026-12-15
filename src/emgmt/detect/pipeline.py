"""Unified anomaly detection, outage suppression, waste classification, and reason pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from emgmt.detect.drift_cusum import CREEPING_DRAW_ALERT_TYPE, CusumDetector
from emgmt.detect.filters import apply_persistence_by_load, group_alert_episodes
from emgmt.detect.iforest import ClassIsolationForestDetector
from emgmt.detect.outage import classify_supply_state_and_recovery
from emgmt.detect.reasons import populate_alert_reasons
from emgmt.detect.rules import evaluate_rule_detector
from emgmt.detect.threshold import ThresholdDetector
from emgmt.detect.waste_classifier import (
    ExpectedFeedbackStore,
    apply_feedback_suppression,
    classify_waste_or_plausible,
)


@dataclass
class DetectorBundle:
    """Serializable container holding all fitted M4 detectors and thresholds."""

    threshold_detector: ThresholdDetector
    cusum_detector: CusumDetector
    iforest_detector: ClassIsolationForestDetector
    rated_power_map: dict[str, float] = field(default_factory=dict)
    has_recorded_occupancy: bool = False
    min_persistence_bins: int = 2
    recovery_bins: int = 4

    def score_and_classify(
        self,
        df: pd.DataFrame,
        feedback_store: ExpectedFeedbackStore | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Run all detectors, persistence, outage suppression, waste classifier, and reasons."""
        work = df.sort_values(["load_id", "bin_end"]).copy()
        if "expected_w" not in work.columns:
            raise ValueError("Input DataFrame must contain 'expected_w' column")

        # 1. Supply state & post-outage recovery suppression
        supply = classify_supply_state_and_recovery(work, recovery_bins=self.recovery_bins)
        for col in supply.columns:
            work[col] = supply[col]

        # 2. Raw detector outputs
        th_out = self.threshold_detector.detect_raw(work)
        rule_out = evaluate_rule_detector(
            work,
            self.rated_power_map,
            threshold_w=th_out["threshold_w"].to_numpy(dtype="float64"),
            has_recorded_occupancy=self.has_recorded_occupancy,
        )
        ifo_out = self.iforest_detector.detect_raw(work)
        cusum_out = self.cusum_detector.detect(work)

        for frame in (th_out, rule_out, ifo_out, cusum_out):
            for col in frame.columns:
                work[col] = frame[col]

        # 3. Persistence filter (>= min_persistence_bins) after outage/recovery/quality gate
        not_suppressed = ~work["suppress_alerts"].to_numpy(dtype=bool)
        work["_point_raw"] = (
            work["threshold_flag"] | work["rule_flag"] | work["iforest_flag"]
        ) & not_suppressed
        work["_cusum_raw"] = work["cusum_flag"] & not_suppressed

        point_pers = apply_persistence_by_load(
            work, "_point_raw", min_bins=self.min_persistence_bins
        )
        cusum_pers = apply_persistence_by_load(
            work, "_cusum_raw", min_bins=self.min_persistence_bins
        )
        work["alert_fired"] = point_pers | cusum_pers
        work = work.drop(columns=["_point_raw", "_cusum_raw"])

        # 4. Assign primary rule_fired & alert_type
        rule_name_arr = work["rule_name"].astype(str).to_numpy()
        rule_fired_arr = work["rule_flag"].to_numpy(dtype=bool)
        th_arr = work["threshold_flag"].to_numpy(dtype=bool)
        ifo_arr = work["iforest_flag"].to_numpy(dtype=bool)
        cusum_arr = cusum_pers.to_numpy(dtype=bool)

        final_rule = np.where(
            rule_fired_arr & (rule_name_arr != "none"),
            rule_name_arr,
            np.where(
                th_arr,
                "threshold_exceeded",
                np.where(
                    ifo_arr,
                    "iforest_anomaly",
                    np.where(cusum_arr, "creeping_draw", "none"),
                ),
            ),
        )
        final_type = np.where(
            cusum_arr & (~(rule_fired_arr | th_arr | ifo_arr)),
            CREEPING_DRAW_ALERT_TYPE,
            np.where(
                rule_fired_arr,
                "rule_alert",
                np.where(th_arr, "residual_spike", "iforest_anomaly"),
            ),
        )
        work["rule_fired"] = final_rule
        work["alert_type"] = np.where(work["alert_fired"], final_type, "none")

        # 5. Demo-only flag: count-based alerts on schedule-only buildings are demo-only
        work["is_demo_only"] = work["is_demo_only_rule"].to_numpy(dtype=bool)

        # 6. Waste vs unusual-but-plausible classifier + feedback suppression
        waste_df = classify_waste_or_plausible(work)
        for col in waste_df.columns:
            work[col] = waste_df[col]

        work = apply_feedback_suppression(work, feedback_store, alert_col="alert_fired")

        # 7. Templated plain-language reasons (for every fired alert)
        work["reason"] = populate_alert_reasons(
            work,
            alert_col="alert_fired",
            has_recorded_occupancy=self.has_recorded_occupancy,
        )

        # 8. Group consecutive alert bins into episodes
        episodes = group_alert_episodes(work, alert_col="alert_fired")
        return work, episodes

    def summary_metadata(self) -> dict[str, Any]:
        return {
            "global_multiplier": self.threshold_detector.global_multiplier,
            "val_false_alarms_per_day": self.threshold_detector.val_false_alarms_per_day,
            "min_persistence_bins": self.min_persistence_bins,
            "recovery_bins": self.recovery_bins,
            "has_recorded_occupancy": self.has_recorded_occupancy,
            "n_loads": len(self.rated_power_map),
        }
