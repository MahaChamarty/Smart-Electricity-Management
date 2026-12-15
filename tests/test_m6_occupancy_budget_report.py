"""Milestone M6 unit & integration tests: occupancy trust/debounce, budget, weather, report & UI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from emgmt.config import OccupancyConfig, load_app_config
from emgmt.dashboard.data_provider import (
    HELD_OUT_BADGE,
    DummyScenarioSession,
    build_dummy_snapshot,
    load_static_reference_tables,
)
from emgmt.data.splits import get_split_bounds
from emgmt.io.live_weather import fetch_live_outside_temperature
from emgmt.occupancy.camera_counter import CameraZoneCounter, generate_synthetic_silhouette_frame
from emgmt.occupancy.resolver import OccupancyResolver, is_sensitive_zone
from emgmt.savings.budget import compute_training_baseline, evaluate_test_budget_and_peak
from emgmt.savings.report import (
    build_weekly_waste_report_data,
    export_weekly_report_html,
    export_weekly_report_pdf,
)


def test_occupancy_sensitive_areas_excluded_by_default() -> None:
    for z in ("Floor2_Washroom", "Changing_Room_A", "Private_Office_4", "Medical_Clinic"):
        assert is_sensitive_zone(z)
    with pytest.raises(ValueError, match="Sensitive zone"):
        OccupancyConfig(opted_in_camera_zones=["Floor2_Washroom"])

    cfg = OccupancyConfig(camera_enabled=True, opted_in_camera_zones=["Floor6_z1"])
    res = OccupancyResolver(cfg)
    t0 = pd.Timestamp("2019-09-20T19:00:00+07:00")
    assert res.ingest_camera_reading("Floor2_Washroom", 2, t0) is False
    assert res.ingest_camera_reading("Floor3_z2", 2, t0) is False  # not opted in
    assert res.ingest_camera_reading("Floor6_z1", 2, t0) is True


def test_occupancy_trust_order_debounce_expiry_and_disagreement_fallback() -> None:
    cfg = OccupancyConfig(
        camera_enabled=True,
        opted_in_camera_zones=["Floor6_z1"],
        camera_confidence_threshold=0.45,
        camera_ttl_seconds=120.0,
        camera_debounce_bins=2,
    )
    res = OccupancyResolver(cfg)
    t0 = pd.Timestamp("2019-09-20T19:00:00+07:00")

    # 1. Single camera reading must NOT flip / act on its own (holds schedule fallback)
    res.ingest_camera_reading("Floor6_z1", 3, t0, confidence=0.9)
    st1 = res.resolve("Floor6_z1", t0, schedule_occupied=False)
    assert st1.single_reading_blocked is True
    assert st1.active_source == "schedule"
    assert st1.live_override is False

    # 2. Second consecutive camera reading outside working hours triggers camera LIVE OVERRIDE
    t1 = t0 + pd.Timedelta(seconds=15)
    res.ingest_camera_reading("Floor6_z1", 3, t1, confidence=0.92)
    st2 = res.resolve("Floor6_z1", t1, schedule_occupied=False)
    assert st2.active_source == "camera"
    assert st2.occupied is True
    assert st2.live_override is True
    assert st2.can_auto_control is False  # occupied -> never auto turn off

    # 3. Disagreement (camera=0 vs aggregate=2) falls back to aggregate & refuses auto-off
    t2 = t1 + pd.Timedelta(seconds=15)
    res.ingest_aggregate_reading("Floor6_z1", 2, t1)
    res.ingest_aggregate_reading("Floor6_z1", 2, t2)
    res.ingest_camera_reading("Floor6_z1", 0, t2, confidence=0.88)
    t3 = t2 + pd.Timedelta(seconds=15)
    res.ingest_camera_reading("Floor6_z1", 0, t3, confidence=0.88)
    st3 = res.resolve("Floor6_z1", t3, schedule_occupied=False)
    assert st3.disagreement is True
    assert st3.active_source == "aggregate"
    assert st3.fallback_from == "camera"
    assert st3.occupied is True

    # 4. Expiry beyond TTL falls back to next source (aggregate -> schedule)
    t_expired = t3 + pd.Timedelta(seconds=1800)
    st4 = res.resolve("Floor6_z1", t_expired, schedule_occupied=False)
    assert st4.active_source == "schedule"
    assert st4.fallback_used is True


def test_camera_counter_demo_silhouette_counts_and_discards_frames() -> None:
    cfg = OccupancyConfig(
        camera_enabled=True,
        opted_in_camera_zones=["Floor6_z1"],
        camera_smoothing_frames=3,
    )
    counter = CameraZoneCounter(zone="Floor6_z1", occupancy_cfg=cfg, allow_demo_silhouette=True)
    for idx in range(3):
        frame = generate_synthetic_silhouette_frame(n_people=2, frame_idx=idx)
        smoothed, conf, raw = counter.process_frame(frame, preview=False)
        assert raw == 2
        assert smoothed == 2
        assert conf >= cfg.camera_confidence_threshold

    msg = counter.build_occupancy_message(
        scenario_id="SCEN_TEST",
        sim_ts="2019-09-20T19:00:00+07:00",
        count=smoothed,
        confidence=conf,
        is_demo_only=True,
    )
    assert msg["count"] == 2
    assert msg["zone"] == "Floor6_z1"
    assert msg["is_demo_only"] is True
    assert "image" not in msg and "frame" not in msg


def test_budget_uses_strictly_earlier_training_period() -> None:
    cfg = load_app_config(Path("config"))
    tr_idx = pd.date_range("2019-01-01 00:00:00+07:00", periods=96 * 3, freq="15min")
    train_df = pd.DataFrame(
        {"bin_end": tr_idx, "split": "train", "mean_power_w": np.full(len(tr_idx), 100000.0)}
    )
    base = compute_training_baseline(train_df, cfg.tariff, bin_minutes=15)
    assert base["mean_daily_kwh"] == pytest.approx(2400.0, rel=1e-4)
    assert base["peak_kw"] == pytest.approx(100.0, rel=1e-4)

    # Reject non-train rows in baseline calculation
    bad_df = train_df.copy()
    bad_df.loc[0, "split"] = "test"
    with pytest.raises(ValueError, match="split == train"):
        compute_training_baseline(bad_df, cfg.tariff)

    # Disjoint test evaluation succeeds; overlapping dates raise ValueError
    te_idx = pd.date_range("2019-09-20 00:00:00+07:00", periods=96, freq="15min")
    test_df = pd.DataFrame({"bin_end": te_idx, "mean_power_w": np.full(96, 120000.0)})
    res = evaluate_test_budget_and_peak(test_df, base, cfg.tariff, bin_minutes=15)
    assert res["test_mean_daily_kwh"] == pytest.approx(2880.0, rel=1e-4)
    assert res["daily_kwh_vs_baseline_pct"] == pytest.approx(20.0, rel=1e-3)

    overlap_df = pd.DataFrame({"bin_end": tr_idx[:10], "mean_power_w": np.full(10, 100000.0)})
    with pytest.raises(ValueError, match="overlaps"):
        evaluate_test_budget_and_peak(overlap_df, base, cfg.tariff)


def test_weekly_report_html_and_pdf_export(tmp_path: Path) -> None:
    cfg = load_app_config(Path("config"))
    snap = build_dummy_snapshot(
        cfg,
        DummyScenarioSession(
            day_str="2019-09-20",
            alert_decisions={"DUMMY_ALT_001": "approved", "DUMMY_ALT_002": "rejected"},
            approved_loads={"Floor6_z1_AC1"},
        ),
    )
    rep_data = build_weekly_waste_report_data(
        snap["telemetry"],
        snap["alerts"],
        cfg.tariff,
        feedback_records=[
            {"alert_id": "DUMMY_ALT_001", "decision": "approved"},
            {"alert_id": "DUMMY_ALT_002", "decision": "rejected"},
        ],
        scenario_id="DUMMY_2019-09-20",
        window_label="Test Weekly Report",
    )
    assert rep_data["decision_counts"]["approved"] == 1
    assert rep_data["decision_counts"]["rejected"] == 1
    assert not rep_data["top_loads"].empty

    html_file = export_weekly_report_html(rep_data, tmp_path / "weekly.html")
    pdf_file = export_weekly_report_pdf(rep_data, tmp_path / "weekly.pdf")
    html_txt = html_file.read_text(encoding="utf-8")
    assert "Top Wasted Loads" in html_txt
    assert "100% Acceptance" in html_txt
    assert pdf_file.exists() and pdf_file.read_bytes().startswith(b"%PDF-")


def test_live_weather_offline_cache_fallback() -> None:
    cache_path = Path("data/raw/weather/bangkok_open_meteo_2018_2019.json")
    if not cache_path.exists():
        pytest.skip("Weather cache file missing")
    w = fetch_live_outside_temperature(
        lat=13.7384,
        lon=100.5320,
        cache_path=cache_path,
        force_offline=True,
    )
    assert w["is_cached"] is True
    assert "CACHED" in w["status_badge"]
    assert w["temperature_c"] is not None
    assert w["separate_from_model"] is True


def test_dashboard_held_out_test_only_monthly_error_and_drift_panel() -> None:
    cfg = load_app_config(Path("config"))
    split_path = Path("config/split.json")
    bounds = get_split_bounds(split_path, dataset="cu_bems")
    min_test_day = bounds["test_start"].date()
    max_test_day_excl = bounds["test_end"].date()

    # Demo mode must reject training and validation dates
    with pytest.raises(ValueError, match="held-out test dates"):
        build_dummy_snapshot(cfg, DummyScenarioSession(day_str="2019-01-15"), split_path=split_path)
    with pytest.raises(ValueError, match="held-out test dates"):
        build_dummy_snapshot(cfg, DummyScenarioSession(day_str="2019-07-10"), split_path=split_path)

    snap = build_dummy_snapshot(
        cfg, DummyScenarioSession(day_str="2019-09-20"), split_path=split_path
    )
    assert snap["held_out_badge"] == HELD_OUT_BADGE
    assert "2018-07-01" in snap["original_recording_dates"]
    assert not snap["monthly_forecast_error"].empty
    assert "retraining_rule" in snap["drift_panel"]
    assert not snap["drift_panel"]["table"].empty
    for day_str in snap["available_days"]:
        d = pd.Timestamp(day_str).date()
        assert min_test_day <= d < max_test_day_excl

    # Live reference tables must also expose only held-out test dates + real monthly error & drift
    ref = load_static_reference_tables(Path("."), cfg)
    for day_str in ref["available_days"]:
        d = pd.Timestamp(day_str).date()
        assert min_test_day <= d < max_test_day_excl
    if Path("data/processed/cubems_test_eval_cache.parquet").exists():
        assert not ref["monthly_forecast_error"].empty
        assert set(ref["monthly_forecast_error"]["Month"]).issubset(
            {"2019-09", "2019-10", "2019-11", "2019-12"}
        )
    if Path("reports/drift_test_summary.csv").exists():
        assert ref["drift_panel"]["n_loads_monitored"] > 0
        assert not ref["drift_panel"]["table"].empty

    # Verify Streamlit dashboard renders badge, recording dates, monthly panel & drift panel cleanly
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(Path("dashboard/app.py").resolve(), default_timeout=25)
    at.run()
    assert len(at.exception) == 0
    success_text = " ".join(s.value for s in at.success)
    caption_text = " ".join(c.value for c in at.caption)
    subheader_text = " ".join(sh.value for sh in at.subheader)
    info_text = " ".join(i.value for i in at.info)
    assert HELD_OUT_BADGE in success_text
    assert "2018-07-01" in caption_text
    assert "Forecast Error per Month (Held-Out Test Period)" in subheader_text
    assert "Model Drift Panel" in subheader_text
    assert "Retraining Rule:" in info_text
