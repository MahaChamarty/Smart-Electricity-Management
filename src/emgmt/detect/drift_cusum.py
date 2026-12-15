"""Slow-increase (creeping draw) detector using one-sided upward CUSUM (M4 Item 5)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

CREEPING_DRAW_ALERT_TYPE = "creeping draw (possible maintenance issue)"


@dataclass
class CusumDetector:
    """Per-load one-sided upward CUSUM calibrated on clean residuals."""

    slack_by_load: dict[str, float] = field(default_factory=dict)
    limit_by_load: dict[str, float] = field(default_factory=dict)

    @classmethod
    def fit(
        cls,
        clean_val_ok_df: pd.DataFrame,
        rated_power_map: dict[str, float],
        slack_sigma_mult: float = 1.5,
        limit_slack_mult: float = 12.0,
        min_slack_w: float = 150.0,
    ) -> CusumDetector:
        """Fit per-load slack k and decision limit h on clean validation residuals."""
        slack_map: dict[str, float] = {}
        limit_map: dict[str, float] = {}
        for lid, grp in clean_val_ok_df.groupby("load_id", observed=True):
            key = str(lid)
            resid = (
                grp["mean_power_w"].to_numpy(dtype="float64")
                - grp["expected_w"].to_numpy(dtype="float64")
            )
            resid = resid[np.isfinite(resid)]
            std_r = float(np.std(resid)) if len(resid) > 10 else 100.0
            rated = rated_power_map.get(key, 1000.0)
            k = max(min_slack_w, slack_sigma_mult * std_r, 0.04 * rated)
            h = max(limit_slack_mult * k, 2000.0)
            slack_map[key] = round(k, 2)
            limit_map[key] = round(h, 2)
        return cls(slack_by_load=slack_map, limit_by_load=limit_map)

    def detect(
        self,
        df: pd.DataFrame,
        group_col: str = "load_id",
        time_col: str = "bin_end",
    ) -> pd.DataFrame:
        """Run one-sided upward CUSUM per load and flag creeping draw episodes."""
        ordered = df.sort_values([group_col, time_col]).copy()
        cusum_scores = np.zeros(len(ordered), dtype="float64")
        cusum_flags = np.zeros(len(ordered), dtype=bool)

        pos = 0
        for lid, grp in ordered.groupby(group_col, observed=True, sort=False):
            key = str(lid)
            k = self.slack_by_load.get(key, 200.0)
            h = self.limit_by_load.get(key, 2400.0)
            actual = grp["mean_power_w"].to_numpy(dtype="float64")
            expected = grp["expected_w"].to_numpy(dtype="float64")
            qok = (grp["quality_flag"].astype(str) == "ok").to_numpy()
            outage = grp["is_outage"].fillna(False).to_numpy(dtype=bool)

            s = 0.0
            n = len(grp)
            scores = np.zeros(n, dtype="float64")
            flags = np.zeros(n, dtype=bool)
            for i in range(n):
                if (
                    not qok[i]
                    or outage[i]
                    or not np.isfinite(actual[i])
                    or not np.isfinite(expected[i])
                ):
                    # Decay gently across missing/outage gaps without accumulating false drift
                    s = max(0.0, s * 0.5)
                    scores[i] = s
                    continue
                resid = actual[i] - expected[i]
                s = max(0.0, s + resid - k)
                # Cap CUSUM runaway at 2.5 * h so recovery happens naturally once drift stops
                s = min(s, 2.5 * h)
                scores[i] = s
                flags[i] = s >= h
            cusum_scores[pos : pos + n] = scores
            cusum_flags[pos : pos + n] = flags
            pos += n

        res = pd.DataFrame(
            {"cusum_score": cusum_scores, "cusum_flag": cusum_flags},
            index=ordered.index,
        )
        return res.reindex(df.index)
