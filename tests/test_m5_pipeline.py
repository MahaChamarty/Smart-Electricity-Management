"""Unit and live MQTT integration tests for M5 streaming, control safety, and savings."""

from __future__ import annotations

import socket
import uuid
from pathlib import Path

import joblib
import pandas as pd
import pytest

from emgmt.config import ControlConfig, LoadEntry, TariffConfig, TimeOfDayRate, load_app_config
from emgmt.control.engine import ActionEngine
from emgmt.detect.pipeline import DetectorBundle
from emgmt.savings.calculator import compute_savings_report
from emgmt.stream.reorder_buffer import ReorderBuffer
from emgmt.stream.replayer import ScenarioReplayer, slice_scenario_and_preload
from emgmt.stream.service import ModelService
from emgmt.stream.storage import EventStore
from emgmt.stream.virtual_loads import VirtualLoadManager


def _sample_loads() -> list[LoadEntry]:
    return [
        LoadEntry(
            building="B1",
            floor="F1",
            zone="Z1",
            load="Z1_AC1",
            **{"class": "ac_inverter"},
            rated_power_w=10000.0,
            auto_control_allowed=True,
        ),
        LoadEntry(
            building="B1",
            floor="F1",
            zone="server_room",
            load="Server_AC",
            **{"class": "ac_cyclic"},
            rated_power_w=15000.0,
            auto_control_allowed=False,
        ),
    ]


def test_reorder_buffer_orders_dedups_drops_late_and_resets() -> None:
    buf = ReorderBuffer(active_scenario_id="SCEN_1", buffer_bins=2, bin_minutes=15)
    t0 = pd.Timestamp("2026-01-01 00:15", tz="Asia/Bangkok")
    t1 = pd.Timestamp("2026-01-01 00:30", tz="Asia/Bangkok")
    t2 = pd.Timestamp("2026-01-01 00:45", tz="Asia/Bangkok")
    t3 = pd.Timestamp("2026-01-01 01:00", tz="Asia/Bangkok")

    # Push out-of-order timestamps + duplicate + old scenario
    def _msg(scen: str, lid: str, ts: pd.Timestamp, seq: int) -> dict[str, object]:
        return {"scenario_id": scen, "load_id": lid, "timestamp": ts.isoformat(), "seq": seq}

    assert buf.push(_msg("OLD", "L1", t0, 1)) == "ignored_old_scenario"
    assert buf.push(_msg("SCEN_1", "L1", t2, 3)) == "buffered"
    assert buf.push(_msg("SCEN_1", "L1", t0, 1)) == "buffered"
    assert buf.push(_msg("SCEN_1", "L1", t0, 1)) == "duplicate"
    assert buf.push(_msg("SCEN_1", "L1", t1, 2)) == "buffered"

    # Watermark is t2 - 30m = t0 -> t0 flushes now; t1 & t2 remain buffered
    ready = buf.flush_ready()
    assert [m["seq"] for m in ready] == [1]

    # Advance max_seen to t3 -> watermark becomes t1; push late msg at t0 -> dropped!
    assert buf.push(_msg("SCEN_1", "L1", t3, 4)) == "buffered"
    assert buf.push(_msg("SCEN_1", "L2", t0, 5)) == "late_dropped"
    assert len(buf.late_messages) == 1

    ready2 = buf.flush_ready(force_all=True)
    assert [m["seq"] for m in ready2] == [2, 3, 4]

    # Reset clears everything and updates active_scenario_id
    buf.reset("SCEN_2")
    assert buf.active_scenario_id == "SCEN_2"
    assert buf.push(_msg("SCEN_1", "L1", t0, 1)) == "ignored_old_scenario"


def test_action_engine_conflicts_expiry_duplicates_override_kill_switch_retries() -> None:
    loads = _sample_loads()
    reg_map = {e.load: e for e in loads}
    cfg = ControlConfig(
        default_approval_mode="auto_allow_listed",
        manual_override_pause_minutes=120,
        cooldown_minutes=0,
        command_expiry_minutes=30,
        command_ack_timeout_sec=1.0,
        command_max_retries=3,
        camera_zero_consecutive_bins=2,
    )
    vloads = VirtualLoadManager.from_registry(loads, scenario_id="S1")
    engine = ActionEngine(reg_map, cfg, scenario_id="S1", approval_mode="auto_allow_listed")
    t0 = pd.Timestamp("2026-01-01 22:00", tz="Asia/Bangkok")

    # 1. Conflict priority & duplicates
    r1 = engine.issue_command("Z1_AC1", "setback_2c", t0, wall_now=0.0)
    assert r1["decision"] == "command_issued"
    # Duplicate pending ignored
    r_dup = engine.issue_command("Z1_AC1", "setback_2c", t0, wall_now=0.0)
    assert r_dup["decision"] == "ignored_duplicate_pending"
    # Higher-priority 'off' supersedes pending 'setback_2c'
    r_off = engine.issue_command("Z1_AC1", "off", t0 + pd.Timedelta(minutes=1), wall_now=0.1)
    assert r_off["decision"] == "command_issued"
    # Lower-priority 'setback_2c' dropped when 'off' is pending
    r_low = engine.issue_command("Z1_AC1", "setback_2c", t0 + pd.Timedelta(minutes=2), wall_now=0.2)
    assert r_low["decision"] == "dropped_lower_priority_conflict"

    # 2. Timeout & 3 retries -> failed
    for step in range(3):
        evs = engine.check_timeouts_and_retries(
            t0 + pd.Timedelta(minutes=5), wall_now=2.0 + step * 2.0
        )
        assert evs[0]["event"] == "retry"
    evs_fail = engine.check_timeouts_and_retries(t0 + pd.Timedelta(minutes=6), wall_now=10.0)
    assert evs_fail[0]["event"] == "failed"
    assert len(engine.failed_commands) == 1

    # 3. Expiry & stale command checks on VirtualLoadManager
    vloads.apply_recorded_bin("S1", "Z1_AC1", t0, 8000.0, "ok", False, False)
    expired_cmd = {
        "scenario_id": "S1",
        "command_id": "CMD_EXP",
        "load_id": "Z1_AC1",
        "target_state": "off",
        "is_automatic": True,
        "created_ts": t0.isoformat(),
        "expiry_ts": (t0 + pd.Timedelta(minutes=10)).isoformat(),
    }
    ack_exp = vloads.handle_command(expired_cmd, t0 + pd.Timedelta(minutes=20))
    assert ack_exp["status"] == "dropped_expired"

    # Apply newer valid command via ActionEngine, verify recorded_w stays untouched
    r_valid = engine.issue_command("Z1_AC1", "off", t0 + pd.Timedelta(minutes=15), wall_now=10.5)
    assert r_valid["decision"] == "command_issued"
    ack_ok = vloads.handle_command(r_valid["payload"], t0 + pd.Timedelta(minutes=15))
    engine.process_ack(ack_ok)
    assert ack_ok["status"] == "acked_applied"
    assert vloads.loads["Z1_AC1"].recorded_w == 8000.0
    assert vloads.loads["Z1_AC1"].with_action_w == 0.0

    # Undo restores recorded_w
    cmd_ok_id = r_valid["command"].command_id
    undo_res = engine.undo_command(cmd_ok_id, t0 + pd.Timedelta(minutes=16), wall_now=11.0)
    ack_undo = vloads.handle_command(undo_res["payload"], t0 + pd.Timedelta(minutes=16))
    engine.process_ack(ack_undo)
    assert ack_undo["status"] == "acked_undone"
    assert vloads.loads["Z1_AC1"].with_action_w == 8000.0

    # 4. Manual override pauses automation & kill switch converts auto -> suggestion
    waste_alert = {
        "scenario_id": "S1",
        "load_id": "Z1_AC1",
        "zone": "Z1",
        "waste_label": "waste",
        "action_eligible": True,
        "is_working_hour": False,
        "is_weekend": False,
        "is_holiday": False,
        "reason": "After hours AC waste",
    }
    engine.trigger_manual_override("Z1_AC1", t0 + pd.Timedelta(minutes=20))
    dec_ov = engine.evaluate_alert(waste_alert, "on", t0 + pd.Timedelta(minutes=25), wall_now=12.0)
    assert dec_ov["decision"] == "paused_manual_override"

    # Past override expiry, kill switch turns alert into suggestion
    engine.set_kill_switch(True)
    dec_ks = engine.evaluate_alert(waste_alert, "on", t0 + pd.Timedelta(minutes=150), wall_now=13.0)
    assert dec_ks["decision"] == "suggestion"
    assert dec_ks["gate_reason"] == "kill_switch_active"

    # 5. Restricted server load never receives auto command
    server_alert = dict(waste_alert, load_id="Server_AC", zone="server_room")
    engine.set_kill_switch(False)
    dec_srv = engine.evaluate_alert(
        server_alert, "on", t0 + pd.Timedelta(minutes=150), wall_now=14.0
    )
    assert dec_srv["decision"] == "suggestion"

    # 6. Camera gate & room booking check
    engine.set_zone_booking("Z1", t0 + pd.Timedelta(minutes=150))
    dec_bk = engine.evaluate_alert(waste_alert, "on", t0 + pd.Timedelta(minutes=150), wall_now=15.0)
    assert dec_bk["gate_reason"] == "zone_has_active_booking"

    engine.update_camera_count("Z1", 0)  # only 1 of 2 zero bins
    dec_cam = engine.evaluate_alert(
        waste_alert, "on", t0 + pd.Timedelta(minutes=165), wall_now=16.0
    )
    assert "camera_occupancy_gate_waiting" in dec_cam["gate_reason"]


def test_savings_calculator_toy_known_answer() -> None:
    # 4 bins of 15m (1h total) at 4000 W -> 4.0 kWh recorded
    # Waste alert on bin 0 (and overlapping waste alert on bin 1 on same load).
    # response_delay_bins=1 -> bin 0 excluded; bins 1,2,3 have 4000 W -> 0 W (3.0 kWh raw).
    # rebound_share=0.20 -> net 100% saved = 3.0 * 0.80 = 2.400 kWh; 50% = 1.200; 25% = 0.600.
    ts = pd.date_range("2026-01-01 20:15", periods=4, freq="15min", tz="Asia/Bangkok")
    tel = pd.DataFrame(
        {
            "sim_timestamp": [t.isoformat() for t in ts],
            "load_id": ["Z1_AC1"] * 4,
            "recorded_w": [4000.0, 4000.0, 4000.0, 4000.0],
            "simulated_with_action_w": [0.0, 0.0, 0.0, 0.0],
        }
    )
    alerts = pd.DataFrame(
        {
            "sim_timestamp": [ts[0].isoformat(), ts[1].isoformat(), ts[2].isoformat()],
            "load_id": ["Z1_AC1", "Z1_AC1", "INJ_L1"],
            "waste_label": ["waste", "waste", "waste"],
            "action_eligible": [True, True, True],
            "is_synthetic": [False, False, True],  # synthetic row must never count!
        }
    )
    tariff = TariffConfig(
        region="Toy Region",
        consumer_category="Toy Commercial",
        energy_rate=10.0,
        time_of_day_rates=[
            TimeOfDayRate(name="PEAK", start_hour=18, end_hour=22, rate_per_kwh=10.0)
        ],
        fixed_charge=100.0,
        demand_charge_per_kva=0.0,
        power_factor_assumption=0.90,
    )
    rep = compute_savings_report(
        tel, alerts, tariff, bin_minutes=15, response_delay_bins=1, rebound_share=0.20
    )
    assert rep["recorded_kwh"] == pytest.approx(4.0)
    assert rep["recorded_peak_kw"] == pytest.approx(4.0)
    assert rep["scenarios"]["100%"]["saved_kwh"] == pytest.approx(2.4)
    assert rep["scenarios"]["50%"]["saved_kwh"] == pytest.approx(1.2)
    assert rep["scenarios"]["25%"]["saved_kwh"] == pytest.approx(0.6)
    assert rep["scenarios"]["100%"]["estimated_bill_savings"] == pytest.approx(24.0)


def test_end_to_end_mqtt_broker_scenario_day_and_reset(tmp_path: Path) -> None:
    cfg = load_app_config(Path("config"))
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if sock.connect_ex((cfg.settings.mqtt.host, cfg.settings.mqtt.port)) != 0:
            pytest.skip("Mosquitto broker not reachable from current sandbox")

    eval_path = Path("data/processed/cubems_test_eval_cache.parquet")
    bundle_path = Path("models/detector_bundle.joblib")
    if not eval_path.exists() or not bundle_path.exists():
        pytest.skip("M4 processed data/detector bundle not present")

    detector_bundle: DetectorBundle = joblib.load(bundle_path)
    eval_df = pd.read_parquet(eval_path)
    # Use hero day evening slice (18:00..23:45 = 24 bins across 120 loads) for fast live MQTT test
    preload_df, day_df = slice_scenario_and_preload(eval_df, day_str="2019-09-20", preload_days=2)
    evening_df = day_df[day_df["bin_end"].dt.hour >= 18].copy()

    scen_id = f"TEST_MQTT_{uuid.uuid4().hex[:8]}"
    db_path = tmp_path / "test_events.db"
    store = EventStore(db_path)
    reg_map = {e.load: e for e in cfg.registry.loads}
    vloads = VirtualLoadManager.from_registry(cfg.registry.loads, scenario_id=scen_id)
    engine = ActionEngine(
        reg_map, cfg.settings.control, scenario_id=scen_id, approval_mode="auto_after_hours"
    )
    service = ModelService(cfg, detector_bundle, store, vloads, engine, enable_mqtt=True)
    service.start_mqtt()
    service.preload_history_silently(preload_df)

    replayer = ScenarioReplayer(cfg.settings.mqtt.host, cfg.settings.mqtt.port, seed=42)
    replayer.connect()
    try:
        replayer.replay_dataframe(
            evening_df,
            scenario_id=scen_id,
            mode="scenario",
            bin_interval_sec=0.02,
            emit_reset=False,
        )
        assert service.wait_for_scenario_end(timeout_sec=30.0)

        tel_df = pd.DataFrame(store.read_table("telemetry_streams", scen_id))
        al_df = pd.DataFrame(store.read_table("alerts", scen_id))
        cmd_df = pd.DataFrame(store.read_table("commands", scen_id))

        assert not tel_df.empty
        assert not al_df.empty
        assert not cmd_df.empty
        assert store.count_rows("mqtt_messages", scen_id) > 0

        savings = compute_savings_report(tel_df, al_df, cfg.tariff)
        assert savings["scenarios"]["100%"]["saved_kwh"] > 0.0

        # Scenario jump / reset clears buffers and ignores old scenario_id
        new_scen = f"TEST_RESET_{uuid.uuid4().hex[:8]}"
        replayer.publish_control_reset(
            new_scen, pd.Timestamp("2019-09-21 00:15", tz="Asia/Bangkok")
        )
        import time

        time.sleep(0.3)
        assert service.scenario_id == new_scen
        assert len(service.action_engine.command_history) == 0
        assert service.reorder_buffer.push(
            {
                "scenario_id": scen_id,
                "load_id": "Floor6_z1_AC1",
                "timestamp": "2019-09-21T00:15:00+07:00",
                "seq": 999,
            }
        ) == "ignored_old_scenario"
    finally:
        replayer.disconnect()
        service.stop_mqtt()
        store.close()


def test_replay_rejects_training_and_validation_timestamps() -> None:
    """Fail loudly if any replayed timestamp falls inside training or validation periods."""
    from emgmt.data.splits import get_split_bounds, validate_replay_in_test_period

    split_path = Path("config/split.json")
    bounds = get_split_bounds(split_path, dataset="cu_bems")

    def _make_df(ts_list: list[pd.Timestamp]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "bin_end": ts_list,
                "load_id": ["Floor6_z1_AC1"] * len(ts_list),
                "building": ["Chamchuri_5"] * len(ts_list),
                "floor": ["Floor6"] * len(ts_list),
                "zone": ["Floor6_z1"] * len(ts_list),
                "load_class": ["ac_cyclic"] * len(ts_list),
                "mean_power_w": [5000.0] * len(ts_list),
                "expected_w": [5000.0] * len(ts_list),
                "quality_flag": ["ok"] * len(ts_list),
                "is_outage": [False] * len(ts_list),
            }
        )

    # Training timestamp -> must raise ValueError
    train_df = _make_df([bounds["train_start"] + pd.Timedelta(days=10)])
    with pytest.raises(ValueError, match="training and validation"):
        validate_replay_in_test_period(train_df, split_path=split_path)

    # Validation timestamp (and exact val_end boundary) -> must raise ValueError
    val_df = _make_df([bounds["val_start"] + pd.Timedelta(days=15)])
    with pytest.raises(ValueError, match="training and validation"):
        validate_replay_in_test_period(val_df, split_path=split_path)
    boundary_val_df = _make_df([bounds["val_end"]])
    with pytest.raises(ValueError, match="training and validation"):
        validate_replay_in_test_period(boundary_val_df, split_path=split_path)

    # ScenarioReplayer.replay_dataframe itself must block mixed test + validation replay
    mixed_df = _make_df(
        [
            bounds["val_end"] - pd.Timedelta(hours=1),
            pd.Timestamp("2019-09-20T18:15:00+07:00"),
        ]
    )
    replayer = ScenarioReplayer()
    with pytest.raises(ValueError, match="training and validation"):
        replayer.replay_dataframe(mixed_df, scenario_id="BAD_SCEN", split_path=split_path)

    # slice_scenario_and_preload must reject training/validation day strings
    with pytest.raises(ValueError, match="held-out test dates"):
        slice_scenario_and_preload(train_df, day_str="2019-01-15", split_path=split_path)
    with pytest.raises(ValueError, match="held-out test dates"):
        slice_scenario_and_preload(val_df, day_str="2019-07-01", split_path=split_path)

    # Valid held-out test timestamps pass cleanly
    valid_df = _make_df([pd.Timestamp("2019-09-20T18:15:00+07:00")])
    validate_replay_in_test_period(valid_df, split_path=split_path)
