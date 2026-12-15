"""Tests for M4 persistence, fallback thresholds, outages, waste classifier, reasons, and review."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scripts.make_review_sheets import BLIND_COLUMNS, build_blind_review_sheets
from scripts.score_agreement import compute_agreement

from emgmt.data.quality import FLAG_MISSING, FLAG_OK
from emgmt.detect.drift_cusum import CREEPING_DRAW_ALERT_TYPE, CusumDetector
from emgmt.detect.filters import apply_persistence_by_load, group_alert_episodes
from emgmt.detect.outage import classify_supply_state_and_recovery, detect_ups_changeover
from emgmt.detect.reasons import REASON_TEMPLATES, build_reason_for_row, populate_alert_reasons
from emgmt.detect.rules import evaluate_rule_detector
from emgmt.detect.threshold import ThresholdDetector
from emgmt.detect.waste_classifier import (
    ExpectedFeedbackStore,
    apply_feedback_suppression,
    classify_waste_or_plausible,
)


def test_persistence_filter_drops_single_bin_spikes() -> None:
    idx = pd.date_range("2026-01-01 00:15", periods=8, freq="15min", tz="Asia/Bangkok")
    df = pd.DataFrame(
        {
            "load_id": ["L1"] * 8,
            "bin_end": idx,
            # Index 1 is isolated 1-bin spike; indices 3,4,5 are 3-bin persistent; index 7 isolated
            "raw_flag": [False, True, False, True, True, True, False, True],
        }
    )
    pers = apply_persistence_by_load(df, "raw_flag", min_bins=2)
    assert pers.tolist() == [False, False, False, True, True, True, False, False]


def test_threshold_5_tier_fallback_and_low_confidence() -> None:
    # Only load 'L_known' in class 'ac_cyclic' has >= 30 clean validation samples
    idx = pd.date_range("2026-01-01 08:15", periods=40, freq="15min", tz="Asia/Bangkok")
    val_df = pd.DataFrame(
        {
            "bin_end": idx,
            "load_id": ["L_known"] * 40,
            "load_class": ["ac_cyclic"] * 40,
            "mean_power_w": np.linspace(100.0, 200.0, 40),
            "expected_w": [100.0] * 40,
        }
    )
    det = ThresholdDetector.fit(
        val_df,
        rated_power_map={"L_known": 1000.0, "L_class_fallback": 1000.0, "L_rules_only": 2000.0},
        min_samples=30,
        min_excess_w=50.0,
    )
    # 1. Exact block hit for L_known at hour 8..11 weekday -> low_confidence False
    q_known = pd.DataFrame(
        {
            "bin_end": [pd.Timestamp("2026-02-02 09:00", tz="Asia/Bangkok")],
            "load_id": ["L_known"],
            "load_class": ["ac_cyclic"],
        }
    )
    t_k, lc_k = det.lookup_thresholds(q_known)
    assert bool(lc_k[0]) is False
    assert t_k[0] > 50.0

    # 2. Unseen load in seen class 'ac_cyclic' -> falls back to class threshold (low_conf False)
    q_cls = pd.DataFrame(
        {
            "bin_end": [pd.Timestamp("2026-02-02 09:00", tz="Asia/Bangkok")],
            "load_id": ["L_class_fallback"],
            "load_class": ["ac_cyclic"],
        }
    )
    t_c, lc_c = det.lookup_thresholds(q_cls)
    assert bool(lc_c[0]) is False
    assert t_c[0] > 50.0

    # 3. Unseen load in unseen class 'unseen_class' -> Tier 5 rules-only with low_confidence=True
    q_rules = pd.DataFrame(
        {
            "bin_end": [pd.Timestamp("2026-02-02 09:00", tz="Asia/Bangkok")],
            "load_id": ["L_rules_only"],
            "load_class": ["unseen_class"],
        }
    )
    t_r, lc_r = det.lookup_thresholds(q_rules)
    assert bool(lc_r[0]) is True
    assert t_r[0] >= 500.0


def test_outage_dropout_single_load_off_and_recovery_suppression() -> None:
    idx = pd.date_range("2026-01-01 00:15", periods=8, freq="15min", tz="Asia/Bangkok")
    # Bins 0-1 outage; bins 2-5 recovery (4 bins); bins 6-7 normal
    df = pd.DataFrame(
        {
            "bin_end": list(idx) + list(idx),
            "load_id": ["L1"] * 8 + ["L2"] * 8,
            "mean_power_w": [0.0, 0.0, 800.0, 800.0, 800.0, 800.0, 0.0, 500.0]
            + [0.0, 0.0, 400.0, 400.0, 400.0, np.nan, 400.0, 400.0],
            "quality_flag": [FLAG_OK] * 13 + [FLAG_MISSING, FLAG_OK, FLAG_OK],
            "is_outage": [True, True, False, False, False, False, False, False] * 2,
        }
    )
    sup = classify_supply_state_and_recovery(df, recovery_bins=4)
    l1 = sup[df["load_id"] == "L1"].reset_index(drop=True)
    l2 = sup[df["load_id"] == "L2"].reset_index(drop=True)

    assert l1.loc[0, "supply_state"] == "outage"
    assert bool(l1.loc[0, "suppress_alerts"]) is True
    # Recovery window covers bins 2..5
    assert l1.loc[2:5, "in_recovery_window"].all()
    assert l1.loc[2:5, "suppress_alerts"].all()
    # Bin 6: L1 is 0 W while L2 runs -> load_off_or_tripped, NOT outage
    assert l1.loc[6, "supply_state"] == "load_off_or_tripped"
    assert bool(l1.loc[6, "suppress_alerts"]) is False
    # Bin 5 on L2 is missing -> meter_dropout
    assert l2.loc[5, "supply_state"] == "meter_dropout"

    # UPS changeover helper
    ups_switch = detect_ups_changeover(pd.Series([10000.0, 50.0]), pd.Series([0.0, 4000.0]))
    assert ups_switch.tolist() == [False, True]


def test_waste_classifier_and_expected_feedback_suppression() -> None:
    idx = pd.date_range("2026-01-05 22:15", periods=3, freq="15min", tz="Asia/Bangkok")
    df = pd.DataFrame(
        {
            "bin_end": idx,
            "load_id": ["AC1", "AC2", "PLUG1"],
            "load_class": ["ac_inverter", "ac_inverter", "plug"],
            "alert_type": ["rule_alert", CREEPING_DRAW_ALERT_TYPE, "residual_spike"],
            "rule_fired": ["after_hours_load", "creeping_draw", "threshold_exceeded"],
            "is_working_hour": [False, True, True],
            "is_weekend": [False, False, False],
            "is_holiday": [False, False, False],
            "low_confidence": [False, False, False],
            "outside_temp_c": [27.0, 31.0, 30.0],
            "alert_fired": [True, True, True],
        }
    )
    wc = classify_waste_or_plausible(df)
    assert wc.loc[0, "waste_label"] == "waste"
    assert bool(wc.loc[0, "action_eligible"]) is True
    assert bool(wc.loc[0, "counts_toward_savings"]) is True

    # Creeping draw and working-hour plug spike -> unusual_but_plausible ('check this')
    assert wc.loc[1, "waste_label"] == "unusual_but_plausible"
    assert wc.loc[1, "notice_type"] == "check this"
    assert bool(wc.loc[1, "action_eligible"]) is False
    assert wc.loc[2, "waste_label"] == "unusual_but_plausible"
    assert bool(wc.loc[2, "counts_toward_savings"]) is False

    # Feedback suppression suppresses exact matching pattern on AC1
    store = ExpectedFeedbackStore()
    store.add_feedback("AC1", "after_hours_load", hour_block=22 // 4, is_weekend=False)
    sup_df = apply_feedback_suppression(df, store, alert_col="alert_fired")
    assert bool(sup_df.loc[0, "alert_fired"]) is False
    assert bool(sup_df.loc[0, "suppressed_by_feedback"]) is True
    assert bool(sup_df.loc[1, "alert_fired"]) is True


def test_reason_templates_and_cusum_creeping_draw() -> None:
    assert "creeping_draw" in REASON_TEMPLATES
    r_str = build_reason_for_row(
        load_id="Floor2_z1_AC1",
        zone="Floor2_z1",
        actual_w=8500.0,
        expected_w=500.0,
        bin_end=pd.Timestamp("2026-01-05 22:15", tz="Asia/Bangkok"),
        is_working_hour=False,
        is_weekend=False,
        is_holiday=False,
        rule_fired="after_hours_load",
        alert_type="rule_alert",
    )
    assert "Floor2_z1_AC1" in r_str
    assert "8.50 kW" in r_str
    assert "demo-only" in r_str

    # CUSUM detects slow ramp
    idx = pd.date_range("2026-01-01 00:15", periods=40, freq="15min", tz="Asia/Bangkok")
    df_c = pd.DataFrame(
        {
            "bin_end": idx,
            "load_id": ["AC1"] * 40,
            "zone": ["Floor2_z1"] * 40,
            "mean_power_w": [1000.0] * 10 + [1800.0] * 30,
            "expected_w": [1000.0] * 40,
            "quality_flag": [FLAG_OK] * 40,
            "is_outage": [False] * 40,
            "is_working_hour": [True] * 40,
            "is_weekend": [False] * 40,
            "is_holiday": [False] * 40,
            "rule_fired": ["creeping_draw"] * 40,
            "alert_type": [CREEPING_DRAW_ALERT_TYPE] * 40,
        }
    )
    cus = CusumDetector(slack_by_load={"AC1": 150.0}, limit_by_load={"AC1": 2400.0})
    out = cus.detect(df_c)
    assert out["cusum_flag"].any()
    df_c["alert_fired"] = out["cusum_flag"]
    reasons = populate_alert_reasons(df_c)
    assert all(len(s) > 0 for s in reasons[df_c["alert_fired"]])


def test_zone_ac_lighting_combo_rule_and_episode_grouping() -> None:
    idx = pd.date_range("2026-01-03 14:15", periods=3, freq="15min", tz="Asia/Bangkok")  # Saturday
    df = pd.DataFrame(
        {
            "bin_end": list(idx) + list(idx),
            "load_id": ["Z1_AC", "Z1_AC", "Z1_AC", "Z1_Light", "Z1_Light", "Z1_Light"],
            "building": ["B1"] * 6,
            "floor": ["F1"] * 6,
            "zone": ["F1_z1"] * 6,
            "load_class": ["ac_cyclic"] * 3 + ["lighting"] * 3,
            "mean_power_w": [3000.0, 3000.0, 3000.0, 1500.0, 1500.0, 1500.0],
            "expected_w": [0.0] * 6,
            "is_working_hour": [False] * 6,
            "is_weekend": [True] * 6,
            "is_holiday": [False] * 6,
        }
    )
    res = evaluate_rule_detector(df, {"Z1_AC": 5000.0, "Z1_Light": 2000.0})
    assert res["rule_flag"].all()
    assert (res["rule_name"] == "ac_and_lighting_unscheduled").all()

    df["alert_fired"] = res["rule_flag"]
    eps = group_alert_episodes(df)
    assert len(eps) == 2  # 1 episode for AC, 1 for Light, each 3 bins
    assert (eps["duration_bins"] == 3).all()


def test_blind_review_sheets_and_cohens_kappa(tmp_path: Path) -> None:
    nat = pd.DataFrame(
        {
            "bin_end": pd.date_range("2026-01-01", periods=5, freq="15min"),
            "load_id": [f"L{i}" for i in range(5)],
            "actual_power_w": [1000.0] * 5,
            "expected_power_w": [100.0] * 5,
            "detector_score_secret": [0.99] * 5,
        }
    )
    unfl = pd.DataFrame(
        {
            "bin_end": pd.date_range("2026-01-02", periods=5, freq="15min"),
            "load_id": [f"U{i}" for i in range(5)],
            "actual_power_w": [100.0] * 5,
            "expected_power_w": [100.0] * 5,
            "detector_score_secret": [0.01] * 5,
        }
    )
    s_a, s_b = build_blind_review_sheets(nat, unfl, n_alerts=4, n_unflagged=4, seed=42)
    assert list(s_a.columns) == BLIND_COLUMNS
    assert "detector_score_secret" not in s_a.columns

    s_a["human_label"] = ["clean", "waste", "waste", "unusual_but_plausible"] * 2
    s_b["human_label"] = ["clean", "waste", "waste", "unusual_but_plausible"] * 2
    p_a = tmp_path / "a.csv"
    p_b = tmp_path / "b.csv"
    s_a.to_csv(p_a, index=False)
    s_b.to_csv(p_b, index=False)
    agr = compute_agreement(p_a, p_b)
    assert agr["cohen_kappa"] == pytest.approx(1.0)
