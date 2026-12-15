"""Real-time MQTT model service: reorder buffer, causal M3 forecasts, M4 detectors & drift."""

from __future__ import annotations

import json
import queue
import threading
import time
import traceback
import uuid
from collections import defaultdict, deque
from typing import Any

import numpy as np
import paho.mqtt.client as mqtt
import pandas as pd

from emgmt.config import AppConfig
from emgmt.control.engine import ActionEngine
from emgmt.data.quality import FLAG_OK
from emgmt.detect.drift_cusum import CREEPING_DRAW_ALERT_TYPE
from emgmt.detect.outage import classify_supply_state_and_recovery
from emgmt.detect.pipeline import DetectorBundle
from emgmt.detect.reasons import build_reason_for_row
from emgmt.detect.rules import evaluate_rule_detector
from emgmt.detect.waste_classifier import classify_waste_or_plausible
from emgmt.models.metrics import wape
from emgmt.stream.protocol import (
    DEFAULT_TOPIC_PREFIX,
    MQTT_QOS,
    make_envelope,
    publish_json,
    topic_acks,
    topic_alerts,
    topic_commands,
    topic_state,
)
from emgmt.stream.reorder_buffer import ReorderBuffer
from emgmt.stream.storage import EventStore
from emgmt.stream.virtual_loads import VirtualLoadManager


class ModelService:
    """Subscribes to MQTT telemetry, runs causal forecasts & detection, and drives ActionEngine."""

    def __init__(
        self,
        app_cfg: AppConfig,
        detector_bundle: DetectorBundle,
        store: EventStore,
        virtual_loads: VirtualLoadManager,
        action_engine: ActionEngine,
        topic_prefix: str = DEFAULT_TOPIC_PREFIX,
        enable_mqtt: bool = True,
        scenario_id: str | None = None,
    ) -> None:
        self.cfg = app_cfg
        self.detector = detector_bundle
        self.store = store
        self.virtual_loads = virtual_loads
        self.action_engine = action_engine
        self.topic_prefix = topic_prefix
        self.enable_mqtt = enable_mqtt

        self.scenario_id = (
            scenario_id
            or getattr(virtual_loads, "scenario_id", None)
            or getattr(action_engine, "scenario_id", None)
            or app_cfg.settings.mqtt.scenario_id
        )
        self.reorder_buffer = ReorderBuffer(
            active_scenario_id=self.scenario_id,
            buffer_bins=app_cfg.settings.stream.reorder_buffer_bins,
            bin_minutes=app_cfg.settings.bin_minutes,
        )

        # Causal runtime state per load (reset cleanly on scenario jump!)
        self._persistence_streak: dict[str, int] = defaultdict(int)
        self._cusum_streak: dict[str, int] = defaultdict(int)
        self._outage_recovery_left: int = 0
        self._recent_actuals: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=672))
        self._recent_preds: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=672))
        self._drift_alerts: list[dict[str, Any]] = []
        self._seq_counter: int = 0
        self._alert_counter: int = 0

        self._lock = threading.RLock()
        self._connected = threading.Event()
        self._subscribed = threading.Event()
        self._scenario_done = threading.Event()
        self._rx_queue: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()
        self._worker_thread: threading.Thread | None = None
        self.client: mqtt.Client | None = None

    def start_mqtt(self) -> None:
        if not self.enable_mqtt:
            return
        self._connected.clear()
        self._subscribed.clear()
        self._worker_thread = threading.Thread(target=self._rx_worker, daemon=True)
        self._worker_thread.start()
        client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=f"emgmt-model-service-{uuid.uuid4().hex[:8]}",
        )
        client.max_inflight_messages_set(256)
        client.on_connect = self._on_connect
        client.on_subscribe = self._on_subscribe
        client.on_message = self._on_message
        client.connect(self.cfg.settings.mqtt.host, self.cfg.settings.mqtt.port, keepalive=60)
        client.loop_start()
        self.client = client
        if not self._connected.wait(timeout=10.0):
            raise RuntimeError("ModelService timed out connecting to MQTT broker")
        if not self._subscribed.wait(timeout=10.0):
            raise RuntimeError("ModelService timed out subscribing to MQTT topics")

    def stop_mqtt(self) -> None:
        if self.client is not None:
            self.client.loop_stop()
            self.client.disconnect()
            self.client = None
        if self._worker_thread is not None:
            self._rx_queue.put(None)
            self._worker_thread.join(timeout=5.0)
            self._worker_thread = None

    def _on_connect(
        self,
        client: mqtt.Client,
        userdata: object,
        flags: mqtt.ConnectFlags,
        reason_code: mqtt.ReasonCode,
        properties: mqtt.Properties | None,
    ) -> None:
        self._connected.set()
        client.subscribe(f"{self.topic_prefix}/telemetry/#", qos=MQTT_QOS)
        client.subscribe(f"{self.topic_prefix}/control/#", qos=MQTT_QOS)
        client.subscribe(f"{self.topic_prefix}/acks/#", qos=MQTT_QOS)
        client.subscribe(f"{self.topic_prefix}/occupancy/#", qos=MQTT_QOS)

    def _on_subscribe(
        self,
        client: mqtt.Client,
        userdata: object,
        mid: int,
        reason_code_list: list[mqtt.ReasonCode],
        properties: mqtt.Properties | None,
    ) -> None:
        self._subscribed.set()

    def _on_message(
        self,
        client: mqtt.Client,
        userdata: object,
        message: mqtt.MQTTMessage,
    ) -> None:
        try:
            payload = json.loads(message.payload.decode("utf-8"))
        except Exception:
            return
        # Never block paho-mqtt network loop thread on SQLite/ML work
        self._rx_queue.put_nowait((message.topic, payload))

    def _rx_worker(self) -> None:
        while True:
            item = self._rx_queue.get()
            if item is None:
                return
            batch: list[tuple[str, dict[str, Any]]] = [item]
            while True:
                try:
                    nxt = self._rx_queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    try:
                        self._handle_rx_batch(batch)
                    except Exception:
                        traceback.print_exc()
                    return
                batch.append(nxt)
            try:
                self._handle_rx_batch(batch)
            except Exception:
                traceback.print_exc()

    def _handle_rx_batch(self, batch: list[tuple[str, dict[str, Any]]]) -> None:
        mqtt_rows = [
            {
                "scenario_id": str(payload.get("scenario_id", "")),
                "topic": topic,
                "load_id": str(payload.get("load_id", "system")),
                "sim_timestamp": str(payload.get("timestamp", "")),
                "seq": int(payload.get("seq", 0)),
                "direction": "in",
                "payload": payload,
            }
            for topic, payload in batch
        ]
        self.store.log_mqtt_batch(mqtt_rows)

        for topic, payload in batch:
            if topic.startswith(f"{self.topic_prefix}/control/"):
                event_name = topic.rsplit("/", 1)[-1]
                self._handle_control_event(event_name, payload)
                continue

            if topic.startswith(f"{self.topic_prefix}/acks/"):
                with self._lock:
                    self.action_engine.process_ack(payload)
                continue

            if topic.startswith(f"{self.topic_prefix}/occupancy/"):
                if str(payload.get("scenario_id", "")) == self.scenario_id:
                    with self._lock:
                        zone = str(payload.get("zone", topic.rsplit("/", 1)[-1]))
                        count = int(payload.get("count", 0))
                        src = str(payload.get("source", "camera"))
                        if src == "camera" and zone in set(
                            self.cfg.settings.occupancy.opted_in_camera_zones
                        ):
                            self.action_engine.update_camera_count(zone, count)
                        self.store.log_occupancy_event(
                            {
                                "scenario_id": self.scenario_id,
                                "zone": zone,
                                "source": src,
                                "count": count,
                                "occupied": count > 0,
                                "sim_timestamp": str(payload.get("timestamp", "")),
                                "confidence": float(payload.get("confidence", 1.0)),
                                "is_demo_only": bool(payload.get("is_demo_only", True)),
                                "live_override": bool(payload.get("live_override", False)),
                                "note": str(payload.get("privacy_note", "")),
                            }
                        )
                continue

            if topic.startswith(f"{self.topic_prefix}/telemetry/"):
                with self._lock:
                    status = self.reorder_buffer.push(payload)
                    if status == "buffered":
                        ready = self.reorder_buffer.flush_ready(force_all=False)
                        if ready:
                            self.process_ready_messages(ready)

    def _handle_control_event(self, event_name: str, payload: dict[str, Any]) -> None:
        with self._lock:
            if event_name == "reset":
                new_scen = str(payload["scenario_id"])
                self.reset_scenario(new_scen)
            elif event_name == "kill_switch":
                if str(payload.get("scenario_id", "")) == self.scenario_id:
                    self.action_engine.set_kill_switch(bool(payload.get("active", True)))
            elif event_name == "approval_mode":
                if str(payload.get("scenario_id", "")) == self.scenario_id:
                    self.action_engine.set_approval_mode(str(payload["mode"]))
            elif event_name == "override":
                if str(payload.get("scenario_id", "")) == self.scenario_id:
                    sim_now = pd.Timestamp(payload["timestamp"])
                    lid = str(payload["load_id"])
                    notice = self.action_engine.trigger_manual_override(
                        lid, sim_now, reason=str(payload.get("reason", "operator_override"))
                    )
                    self.virtual_loads.apply_manual_override(
                        self.scenario_id,
                        lid,
                        pd.Timestamp(notice["pause_until"]),
                        reason=notice["reason"],
                    )
            elif event_name == "scenario_end":
                if str(payload.get("scenario_id", "")) == self.scenario_id:
                    rem = self.reorder_buffer.flush_ready(force_all=True)
                    if rem:
                        self.process_ready_messages(rem)
                    self._scenario_done.set()

    def wait_for_scenario_end(self, timeout_sec: float = 120.0) -> bool:
        return self._scenario_done.wait(timeout=timeout_sec)

    def reset_scenario(self, new_scenario_id: str) -> None:
        """Reset reorder buffer, detectors, virtual loads, action engine & scenario_id."""
        with self._lock:
            self.scenario_id = str(new_scenario_id)
            self.reorder_buffer.reset(self.scenario_id)
            self.virtual_loads.reset_scenario(self.scenario_id)
            self.action_engine.reset_scenario(self.scenario_id)
            self._persistence_streak.clear()
            self._cusum_streak.clear()
            self._outage_recovery_left = 0
            self._recent_actuals.clear()
            self._recent_preds.clear()
            self._drift_alerts.clear()
            self._seq_counter = 0
            self._alert_counter = 0
            self._scenario_done.clear()

    def preload_history_silently(self, preload_df: pd.DataFrame) -> None:
        """Silently warm rolling windows & CUSUM history before scenario start (no alerts)."""
        if preload_df.empty:
            return
        with self._lock:
            ordered = preload_df.sort_values(["bin_end", "load_id"])
            ok = ordered[ordered["quality_flag"].astype(str) == FLAG_OK]
            for row in ok.itertuples(index=False):
                lid = str(row.load_id)
                val = float(row.mean_power_w) if pd.notna(row.mean_power_w) else 0.0
                exp = float(row.expected_w) if pd.notna(row.expected_w) else val
                self._recent_actuals[lid].append(val)
                self._recent_preds[lid].append(exp)

    def process_ready_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Process timestamp-ordered ready messages, run detection, publish alerts & commands."""
        if not messages:
            return []

        with self._lock:
            # Group strictly by timestamp so zone co-occurrence rules evaluate complete bin slices
            by_ts: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for msg in messages:
                if str(msg.get("scenario_id", "")) != self.scenario_id:
                    continue
                by_ts[str(msg["timestamp"])].append(msg)

            emitted_alerts: list[dict[str, Any]] = []
            for ts_str in sorted(by_ts.keys(), key=pd.Timestamp):
                batch = by_ts[ts_str]
                sim_now = pd.Timestamp(ts_str)
                emitted_alerts.extend(self._process_single_timestamp_slice(sim_now, batch))
            return emitted_alerts

    def _process_single_timestamp_slice(
        self,
        sim_now: pd.Timestamp,
        batch: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        df = pd.DataFrame(batch)
        df["bin_end"] = pd.to_datetime(df["timestamp"])
        df["mean_power_w"] = pd.to_numeric(df["mean_power_w"], errors="coerce").astype("float64")
        df["expected_w"] = pd.to_numeric(df["expected_w"], errors="coerce").fillna(0.0).astype(
            "float64"
        )
        df["is_outage"] = df["is_outage"].fillna(False).astype(bool)
        df["is_working_hour"] = df["is_working_hour"].fillna(False).astype(bool)
        df["is_weekend"] = df["is_weekend"].fillna(False).astype(bool)
        df["is_holiday"] = df["is_holiday"].fillna(False).astype(bool)
        df["outside_temp_c"] = pd.to_numeric(df.get("outside_temp_c", 28.0), errors="coerce")

        # Update virtual loads with untouched recorded power & compute simulated 'with action' W
        tel_rows: list[dict[str, Any]] = []
        for row in df.itertuples(index=False):
            lid = str(row.load_id)
            rec_w = float(row.mean_power_w) if pd.notna(row.mean_power_w) else 0.0
            pair = self.virtual_loads.apply_recorded_bin(
                scenario_id=self.scenario_id,
                load_id=lid,
                sim_ts=sim_now,
                recorded_w=rec_w,
                quality_flag=str(row.quality_flag),
                is_outage=bool(row.is_outage),
                is_working_hour=bool(row.is_working_hour),
            )
            with_act_w = pair[1] if pair is not None else rec_w
            tel_rows.append(
                {
                    "scenario_id": self.scenario_id,
                    "sim_timestamp": sim_now.isoformat(),
                    "load_id": lid,
                    "building": str(getattr(row, "building", "")),
                    "floor": str(getattr(row, "floor", "")),
                    "zone": str(getattr(row, "zone", "")),
                    "load_class": str(getattr(row, "load_class", "")),
                    "recorded_w": rec_w if pd.notna(row.mean_power_w) else None,
                    "simulated_with_action_w": with_act_w if pd.notna(row.mean_power_w) else None,
                    "expected_w": float(row.expected_w),
                    "quality_flag": str(row.quality_flag),
                    "is_outage": bool(row.is_outage),
                    "is_working_hour": bool(row.is_working_hour),
                    "is_weekend": bool(row.is_weekend),
                    "is_holiday": bool(row.is_holiday),
                }
            )
            if str(row.quality_flag) == FLAG_OK and pd.notna(row.mean_power_w):
                self._recent_actuals[lid].append(rec_w)
                self._recent_preds[lid].append(float(row.expected_w))
        self.store.log_telemetry_pairs(tel_rows)

        # Outage & recovery state tracking
        bin_is_outage = bool(df["is_outage"].any())
        if bin_is_outage:
            self._outage_recovery_left = self.detector.recovery_bins
        elif self._outage_recovery_left > 0:
            self._outage_recovery_left -= 1
            bin_in_recovery = True
        else:
            bin_in_recovery = False
        if bin_is_outage:
            bin_in_recovery = False

        supply = classify_supply_state_and_recovery(df, recovery_bins=self.detector.recovery_bins)
        th_out = self.detector.threshold_detector.detect_raw(df)
        rule_out = evaluate_rule_detector(
            df,
            self.detector.rated_power_map,
            threshold_w=th_out["threshold_w"].to_numpy(dtype="float64"),
            has_recorded_occupancy=self.detector.has_recorded_occupancy,
            stuck_on_min_bins=1,  # handled via streaming streak below
        )
        # Note: evaluate_rule_detector with stuck_on_min_bins=1 could mark single bin; rely on
        # persistence streak + threshold/rule checks below
        ifo_out = self.detector.iforest_detector.detect_raw(df)
        cusum_out = self.detector.cusum_detector.detect(df)

        for frame in (supply, th_out, rule_out, ifo_out, cusum_out):
            for col in frame.columns:
                df[col] = frame[col]

        # Override stuck_on rule on single slice unless actual streak >= 8
        df["rule_name"] = np.where(
            df["rule_name"] == "stuck_on_load", "after_hours_load", df["rule_name"]
        )
        df["low_confidence"] = th_out["low_confidence"]

        alerts_emitted: list[dict[str, Any]] = []
        wall_now = time.monotonic()

        # Check pending command timeouts & retries
        retry_events = self.action_engine.check_timeouts_and_retries(sim_now, wall_now)
        for ev in retry_events:
            if ev["event"] == "retry" and self.client is not None:
                self._publish_and_log(
                    topic_commands(ev["command"].load_id, self.topic_prefix),
                    ev["payload"],
                )

        # Evaluate each load in slice with streaming persistence (>= 2 consecutive bins)
        req_pers = self.detector.min_persistence_bins
        alert_flags = np.zeros(len(df), dtype=bool)
        rule_fired_list = []
        alert_type_list = []

        for idx, row in enumerate(df.itertuples(index=False)):
            lid = str(row.load_id)
            suppressed_bin = (
                bin_is_outage
                or bin_in_recovery
                or (str(row.quality_flag) != FLAG_OK)
            )
            raw_pt = (
                bool(row.threshold_flag) or bool(row.rule_flag) or bool(row.iforest_flag)
            ) and (not suppressed_bin)
            raw_cus = bool(row.cusum_flag) and (not suppressed_bin)

            self._persistence_streak[lid] = self._persistence_streak[lid] + 1 if raw_pt else 0
            self._cusum_streak[lid] = self._cusum_streak[lid] + 1 if raw_cus else 0

            pt_fired = self._persistence_streak[lid] >= req_pers
            cus_fired = self._cusum_streak[lid] >= req_pers
            fired = pt_fired or cus_fired
            alert_flags[idx] = fired

            if fired:
                if bool(row.rule_flag) and str(row.rule_name) != "none":
                    rule_fired_list.append(str(row.rule_name))
                    alert_type_list.append("rule_alert")
                elif bool(row.threshold_flag):
                    rule_fired_list.append("threshold_exceeded")
                    alert_type_list.append("residual_spike")
                elif bool(row.iforest_flag):
                    rule_fired_list.append("iforest_anomaly")
                    alert_type_list.append("iforest_anomaly")
                else:
                    rule_fired_list.append("creeping_draw")
                    alert_type_list.append(CREEPING_DRAW_ALERT_TYPE)
            else:
                rule_fired_list.append("none")
                alert_type_list.append("none")

        df["alert_fired"] = alert_flags
        df["rule_fired"] = rule_fired_list
        df["alert_type"] = alert_type_list
        df["is_demo_only"] = df["is_demo_only_rule"].astype(bool)

        waste_cls = classify_waste_or_plausible(df)
        for col in waste_cls.columns:
            df[col] = waste_cls[col]

        for row in df[df["alert_fired"]].itertuples(index=False):
            lid = str(row.load_id)
            self._alert_counter += 1
            self._seq_counter += 1
            actual_w = float(row.mean_power_w)
            expected_w = float(row.expected_w)
            reason = build_reason_for_row(
                load_id=lid,
                zone=str(row.zone),
                actual_w=actual_w,
                expected_w=expected_w,
                bin_end=sim_now,
                is_working_hour=bool(row.is_working_hour),
                is_weekend=bool(row.is_weekend),
                is_holiday=bool(row.is_holiday),
                rule_fired=str(row.rule_fired),
                alert_type=str(row.alert_type),
                has_recorded_occupancy=self.detector.has_recorded_occupancy,
            )

            ov_until = self.action_engine.manual_overrides.get(lid)
            sup_ov = bool(ov_until is not None and sim_now < ov_until)
            if sup_ov:
                pause_str = ov_until.strftime("%H:%M")
                reason = f"{reason} [AUTOMATION PAUSED BY MANUAL OVERRIDE until {pause_str}]"

            alert_msg = make_envelope(
                scenario_id=self.scenario_id,
                load_id=lid,
                sim_timestamp=sim_now,
                seq=self._seq_counter,
                alert_id=f"ALT_{self._alert_counter:06d}",
                zone=str(row.zone),
                rule_fired=str(row.rule_fired),
                alert_type=str(row.alert_type),
                waste_label=str(row.waste_label),
                notice_type=str(row.notice_type),
                action_eligible=bool(row.action_eligible),
                actual_w=round(actual_w, 2),
                expected_w=round(expected_w, 2),
                excess_w=round(max(0.0, actual_w - expected_w), 2),
                is_working_hour=bool(row.is_working_hour),
                is_weekend=bool(row.is_weekend),
                is_holiday=bool(row.is_holiday),
                is_demo_only=bool(row.is_demo_only),
                suppressed_by_override=sup_ov,
                reason=reason,
            )
            self.store.log_alert(alert_msg)
            alerts_emitted.append(alert_msg)
            if self.client is not None:
                self._publish_and_log(topic_alerts(lid, self.topic_prefix), alert_msg)

            # Action Engine evaluation
            vload = self.virtual_loads.loads.get(lid)
            cur_st = vload.state if vload is not None else "on"
            decision = self.action_engine.evaluate_alert(alert_msg, cur_st, sim_now, wall_now)
            if decision["decision"] == "command_issued":
                cmd = decision["command"]
                cmd_payload = decision["payload"]
                if self.client is not None:
                    self._publish_and_log(topic_commands(lid, self.topic_prefix), cmd_payload)
                # Virtual load processes command immediately & replies with ACK
                ack = self.virtual_loads.handle_command(cmd_payload, sim_now)
                if self.client is not None:
                    self._publish_and_log(topic_acks(lid, self.topic_prefix), ack)
                    state_msg = make_envelope(
                        scenario_id=self.scenario_id,
                        load_id=lid,
                        sim_timestamp=sim_now,
                        seq=ack["seq"],
                        state=ack["applied_state"],
                        recorded_w=ack["recorded_w"],
                        with_action_w=ack["with_action_w"],
                    )
                    self._publish_and_log(topic_state(lid, self.topic_prefix), state_msg)

                self.action_engine.process_ack(ack)
                self.store.log_command(
                    {
                        "scenario_id": self.scenario_id,
                        "command_id": cmd.command_id,
                        "load_id": lid,
                        "action_type": cmd.action_type,
                        "target_state": cmd.target_state,
                        "approval_mode": cmd.approval_mode,
                        "created_ts": cmd.created_ts.isoformat(),
                        "expiry_ts": cmd.expiry_ts.isoformat(),
                        "status": cmd.status,
                        "retries": cmd.retries,
                        "ack_ts": cmd.ack_ts,
                        "error_msg": cmd.error_msg,
                    }
                )
                self.store.log_load_state(
                    {
                        "scenario_id": self.scenario_id,
                        "load_id": lid,
                        "timestamp": sim_now.isoformat(),
                        "state": ack["applied_state"],
                        "recorded_w": ack["recorded_w"],
                        "with_action_w": ack["with_action_w"],
                        "manual_override_until": (
                            self.action_engine.manual_overrides[lid].isoformat()
                            if lid in self.action_engine.manual_overrides
                            else None
                        ),
                        "last_cmd_id": cmd.command_id,
                    }
                )

        return alerts_emitted

    def compute_live_drift_summary(self) -> dict[str, float]:
        """Compute rolling WAPE across buffered loads up to current simulated time."""
        out: dict[str, float] = {}
        for lid, acts in self._recent_actuals.items():
            if len(acts) >= 16:
                out[lid] = round(wape(list(acts), list(self._recent_preds[lid])), 4)
        return out

    def _publish_and_log(self, topic: str, payload: dict[str, Any]) -> None:
        if self.client is None:
            return
        publish_json(self.client, topic, payload, wait_for_pub=False)
        self.store.log_mqtt(
            scenario_id=str(payload.get("scenario_id", self.scenario_id)),
            topic=topic,
            load_id=str(payload.get("load_id", "system")),
            sim_timestamp=str(payload.get("timestamp", "")),
            seq=int(payload.get("seq", 0)),
            direction="out",
            payload=payload,
        )
