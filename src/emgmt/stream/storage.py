"""SQLite event & stream logger (data/processed/events.db) for repeatable demos."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

import pandas as pd

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS mqtt_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scenario_id TEXT NOT NULL,
    topic TEXT NOT NULL,
    load_id TEXT NOT NULL,
    sim_timestamp TEXT NOT NULL,
    seq INTEGER NOT NULL,
    direction TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    logged_at_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mqtt_scenario_ts ON mqtt_messages(scenario_id, sim_timestamp);

CREATE TABLE IF NOT EXISTS telemetry_streams (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scenario_id TEXT NOT NULL,
    sim_timestamp TEXT NOT NULL,
    load_id TEXT NOT NULL,
    building TEXT NOT NULL,
    floor TEXT NOT NULL,
    zone TEXT NOT NULL,
    load_class TEXT NOT NULL,
    recorded_w REAL,
    simulated_with_action_w REAL,
    expected_w REAL,
    quality_flag TEXT NOT NULL,
    is_outage INTEGER NOT NULL,
    is_working_hour INTEGER NOT NULL,
    is_weekend INTEGER NOT NULL,
    is_holiday INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tel_scenario_ts
ON telemetry_streams(scenario_id, sim_timestamp, load_id);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scenario_id TEXT NOT NULL,
    alert_id TEXT NOT NULL,
    sim_timestamp TEXT NOT NULL,
    load_id TEXT NOT NULL,
    zone TEXT NOT NULL,
    rule_fired TEXT NOT NULL,
    alert_type TEXT NOT NULL,
    waste_label TEXT NOT NULL,
    notice_type TEXT NOT NULL,
    action_eligible INTEGER NOT NULL,
    actual_w REAL NOT NULL,
    expected_w REAL NOT NULL,
    excess_w REAL NOT NULL,
    is_demo_only INTEGER NOT NULL,
    suppressed_by_override INTEGER NOT NULL,
    reason TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_alerts_scenario_ts ON alerts(scenario_id, sim_timestamp);

CREATE TABLE IF NOT EXISTS commands (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scenario_id TEXT NOT NULL,
    command_id TEXT NOT NULL,
    load_id TEXT NOT NULL,
    action_type TEXT NOT NULL,
    target_state TEXT NOT NULL,
    approval_mode TEXT NOT NULL,
    created_ts TEXT NOT NULL,
    expiry_ts TEXT NOT NULL,
    status TEXT NOT NULL,
    retries INTEGER NOT NULL,
    ack_ts TEXT,
    error_msg TEXT
);
CREATE INDEX IF NOT EXISTS idx_cmd_scenario ON commands(scenario_id, command_id);

CREATE TABLE IF NOT EXISTS load_states (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scenario_id TEXT NOT NULL,
    load_id TEXT NOT NULL,
    sim_timestamp TEXT NOT NULL,
    state TEXT NOT NULL,
    recorded_w REAL NOT NULL,
    with_action_w REAL NOT NULL,
    manual_override_until TEXT,
    last_cmd_id TEXT
);

CREATE TABLE IF NOT EXISTS savings_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scenario_id TEXT NOT NULL,
    computed_at_utc TEXT NOT NULL,
    summary_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS alert_feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scenario_id TEXT NOT NULL,
    alert_id TEXT NOT NULL,
    load_id TEXT NOT NULL,
    decision TEXT NOT NULL,
    decided_at_utc TEXT NOT NULL,
    note TEXT
);
CREATE INDEX IF NOT EXISTS idx_feedback_scenario ON alert_feedback(scenario_id, alert_id);

CREATE TABLE IF NOT EXISTS occupancy_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scenario_id TEXT NOT NULL,
    zone TEXT NOT NULL,
    source TEXT NOT NULL,
    count INTEGER,
    occupied INTEGER NOT NULL,
    sim_timestamp TEXT NOT NULL,
    confidence REAL,
    is_demo_only INTEGER NOT NULL,
    live_override INTEGER NOT NULL,
    note TEXT
);
CREATE INDEX IF NOT EXISTS idx_occ_scenario_zone ON occupancy_events(scenario_id, zone);

CREATE TABLE IF NOT EXISTS ui_control_commands (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    command_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    processed INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS runtime_state (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);
"""


class EventStore:
    """Thread-safe SQLite persistence for MQTT messages, streams, alerts, commands & savings."""

    def __init__(self, db_path: str | Path = Path("data/processed/events.db")) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.executescript(SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def clear_scenario(self, scenario_id: str) -> None:
        with self._lock:
            for tbl in (
                "mqtt_messages",
                "telemetry_streams",
                "alerts",
                "commands",
                "load_states",
                "savings_snapshots",
                "alert_feedback",
                "occupancy_events",
            ):
                self._conn.execute(f"DELETE FROM {tbl} WHERE scenario_id = ?", (scenario_id,))
            self._conn.commit()

    def log_mqtt(
        self,
        scenario_id: str,
        topic: str,
        load_id: str,
        sim_timestamp: str,
        seq: int,
        direction: str,
        payload: dict[str, Any],
    ) -> None:
        self.log_mqtt_batch(
            [
                {
                    "scenario_id": scenario_id,
                    "topic": topic,
                    "load_id": load_id,
                    "sim_timestamp": sim_timestamp,
                    "seq": seq,
                    "direction": direction,
                    "payload": payload,
                }
            ]
        )

    def log_mqtt_batch(self, items: list[dict[str, Any]]) -> None:
        if not items:
            return
        now_utc = dt.datetime.now(dt.timezone.utc).isoformat()
        params = [
            (
                str(it["scenario_id"]),
                str(it["topic"]),
                str(it["load_id"]),
                str(it["sim_timestamp"]),
                int(it["seq"]),
                str(it["direction"]),
                json.dumps(it["payload"], default=str),
                now_utc,
            )
            for it in items
        ]
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO mqtt_messages
                (scenario_id, topic, load_id, sim_timestamp, seq,
                 direction, payload_json, logged_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                params,
            )
            self._conn.commit()

    def log_telemetry_pair(self, row: dict[str, Any]) -> None:
        self.log_telemetry_pairs([row])

    def log_telemetry_pairs(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        params = [
            (
                str(r["scenario_id"]),
                str(r["sim_timestamp"]),
                str(r["load_id"]),
                str(r.get("building", "")),
                str(r.get("floor", "")),
                str(r.get("zone", "")),
                str(r.get("load_class", "")),
                r.get("recorded_w"),
                r.get("simulated_with_action_w"),
                r.get("expected_w"),
                str(r.get("quality_flag", "ok")),
                int(bool(r.get("is_outage", False))),
                int(bool(r.get("is_working_hour", False))),
                int(bool(r.get("is_weekend", False))),
                int(bool(r.get("is_holiday", False))),
            )
            for r in rows
        ]
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO telemetry_streams
                (scenario_id, sim_timestamp, load_id, building, floor, zone, load_class,
                 recorded_w, simulated_with_action_w, expected_w, quality_flag, is_outage,
                 is_working_hour, is_weekend, is_holiday)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                params,
            )
            self._conn.commit()

    def log_alert(self, alert: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO alerts
                (scenario_id, alert_id, sim_timestamp, load_id, zone, rule_fired, alert_type,
                 waste_label, notice_type, action_eligible, actual_w, expected_w, excess_w,
                 is_demo_only, suppressed_by_override, reason)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(alert["scenario_id"]),
                    str(alert["alert_id"]),
                    str(alert["timestamp"]),
                    str(alert["load_id"]),
                    str(alert.get("zone", "")),
                    str(alert.get("rule_fired", "")),
                    str(alert.get("alert_type", "")),
                    str(alert.get("waste_label", "")),
                    str(alert.get("notice_type", "")),
                    int(bool(alert.get("action_eligible", False))),
                    float(alert.get("actual_w", 0.0)),
                    float(alert.get("expected_w", 0.0)),
                    float(alert.get("excess_w", 0.0)),
                    int(bool(alert.get("is_demo_only", False))),
                    int(bool(alert.get("suppressed_by_override", False))),
                    str(alert.get("reason", "")),
                ),
            )
            self._conn.commit()

    def log_command(self, cmd: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO commands
                (scenario_id, command_id, load_id, action_type, target_state, approval_mode,
                 created_ts, expiry_ts, status, retries, ack_ts, error_msg)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(cmd["scenario_id"]),
                    str(cmd["command_id"]),
                    str(cmd["load_id"]),
                    str(cmd.get("action_type", "")),
                    str(cmd.get("target_state", "")),
                    str(cmd.get("approval_mode", "")),
                    str(cmd.get("created_ts", "")),
                    str(cmd.get("expiry_ts", "")),
                    str(cmd.get("status", "")),
                    int(cmd.get("retries", 0)),
                    cmd.get("ack_ts"),
                    cmd.get("error_msg"),
                ),
            )
            self._conn.commit()

    def log_load_state(self, state: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO load_states
                (scenario_id, load_id, sim_timestamp, state, recorded_w, with_action_w,
                 manual_override_until, last_cmd_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(state["scenario_id"]),
                    str(state["load_id"]),
                    str(state["timestamp"]),
                    str(state.get("state", "on")),
                    float(state.get("recorded_w", 0.0)),
                    float(state.get("with_action_w", 0.0)),
                    state.get("manual_override_until"),
                    state.get("last_cmd_id"),
                ),
            )
            self._conn.commit()

    def log_savings(self, scenario_id: str, summary: dict[str, Any]) -> None:
        now_utc = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                "INSERT INTO savings_snapshots (scenario_id, computed_at_utc, summary_json) "
                "VALUES (?, ?, ?)",
                (str(scenario_id), now_utc, json.dumps(summary, default=str)),
            )
            self._conn.commit()

    ALLOWED_SCENARIO_TABLES = {
        "mqtt_messages",
        "telemetry_streams",
        "alerts",
        "commands",
        "load_states",
        "savings_snapshots",
        "alert_feedback",
        "occupancy_events",
    }

    def count_rows(self, table: str, scenario_id: str | None = None) -> int:
        if table not in self.ALLOWED_SCENARIO_TABLES:
            raise ValueError(f"Invalid table: {table}")
        with self._lock:
            if scenario_id is None:
                cur = self._conn.execute(f"SELECT COUNT(*) FROM {table}")
            else:
                cur = self._conn.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE scenario_id = ?", (scenario_id,)
                )
            return int(cur.fetchone()[0])

    def read_table(self, table: str, scenario_id: str | None = None) -> list[dict[str, Any]]:
        if table not in self.ALLOWED_SCENARIO_TABLES:
            raise ValueError(f"Invalid table: {table}")
        with self._lock:
            self._conn.row_factory = sqlite3.Row
            if scenario_id is None:
                cur = self._conn.execute(f"SELECT * FROM {table}")
            else:
                cur = self._conn.execute(
                    f"SELECT * FROM {table} WHERE scenario_id = ?", (scenario_id,)
                )
            rows = [dict(r) for r in cur.fetchall()]
            self._conn.row_factory = None
            return rows

    def log_alert_feedback(
        self,
        scenario_id: str,
        alert_id: str,
        load_id: str,
        decision: str,
        note: str = "",
    ) -> None:
        now_utc = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO alert_feedback
                (scenario_id, alert_id, load_id, decision, decided_at_utc, note)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (str(scenario_id), str(alert_id), str(load_id), str(decision), now_utc, str(note)),
            )
            self._conn.commit()

    def get_alert_feedback_map(self, scenario_id: str) -> dict[str, str]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT alert_id, decision FROM alert_feedback "
                "WHERE scenario_id = ? ORDER BY id ASC",
                (str(scenario_id),),
            )
            return {str(aid): str(dec) for aid, dec in cur.fetchall()}

    def log_occupancy_event(self, ev: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO occupancy_events
                (scenario_id, zone, source, count, occupied, sim_timestamp,
                 confidence, is_demo_only, live_override, note)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(ev["scenario_id"]),
                    str(ev["zone"]),
                    str(ev["source"]),
                    ev.get("count"),
                    int(bool(ev.get("occupied", False))),
                    str(ev["sim_timestamp"]),
                    ev.get("confidence", 1.0),
                    int(bool(ev.get("is_demo_only", False))),
                    int(bool(ev.get("live_override", False))),
                    str(ev.get("note", "")),
                ),
            )
            self._conn.commit()

    def enqueue_ui_command(self, command_type: str, payload: dict[str, Any]) -> int:
        now_utc = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO ui_control_commands
                (command_type, payload_json, created_at_utc, processed)
                VALUES (?, ?, ?, 0)
                """,
                (str(command_type), json.dumps(payload, default=str), now_utc),
            )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def fetch_pending_ui_commands(self) -> list[dict[str, Any]]:
        with self._lock:
            self._conn.row_factory = sqlite3.Row
            cur = self._conn.execute(
                "SELECT * FROM ui_control_commands WHERE processed = 0 ORDER BY id ASC"
            )
            rows = []
            for r in cur.fetchall():
                d = dict(r)
                d["payload"] = json.loads(d["payload_json"])
                rows.append(d)
            self._conn.row_factory = None
            return rows

    def mark_ui_command_done(self, cmd_row_id: int) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE ui_control_commands SET processed = 1 WHERE id = ?", (int(cmd_row_id),)
            )
            self._conn.commit()

    def set_runtime_state(self, key: str, value: Any) -> None:
        now_utc = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO runtime_state (key, value_json, updated_at_utc)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json=excluded.value_json,
                    updated_at_utc=excluded.updated_at_utc
                """,
                (str(key), json.dumps(value, default=str), now_utc),
            )
            self._conn.commit()

    def get_runtime_state(self, key: str, default: Any = None) -> Any:
        with self._lock:
            cur = self._conn.execute(
                "SELECT value_json FROM runtime_state WHERE key = ?", (str(key),)
            )
            row = cur.fetchone()
            if row is None:
                return default
            return json.loads(row[0])

    def list_scenario_ids(self) -> list[str]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT DISTINCT scenario_id FROM telemetry_streams ORDER BY scenario_id DESC"
            )
            return [str(r[0]) for r in cur.fetchall()]

    def apply_simulated_load_action_in_db(
        self,
        scenario_id: str,
        load_id: str,
        start_ts: str,
        target_state: str = "off",
        undo: bool = False,
        setback_reduction: float = 0.12,
        response_delay_bins: int = 1,
        bin_minutes: int = 15,
    ) -> int:
        """Update simulated_with_action_w in SQLite for UI Approve / Undo feedback."""
        ts_start = pd.Timestamp(start_ts) + pd.Timedelta(minutes=response_delay_bins * bin_minutes)
        with self._lock:
            self._conn.row_factory = sqlite3.Row
            rows = self._conn.execute(
                """
                SELECT id, sim_timestamp, recorded_w
                FROM telemetry_streams
                WHERE scenario_id = ? AND load_id = ?
                ORDER BY sim_timestamp ASC
                """,
                (str(scenario_id), str(load_id)),
            ).fetchall()
            self._conn.row_factory = None
            updates: list[tuple[float, int]] = []
            for r in rows:
                t_val = pd.Timestamp(r["sim_timestamp"])
                rec = float(r["recorded_w"]) if r["recorded_w"] is not None else 0.0
                if t_val >= ts_start:
                    if undo:
                        new_w = rec
                    elif target_state == "off":
                        new_w = 0.0
                    elif target_state == "setback_2c":
                        new_w = rec * (1.0 - setback_reduction)
                    else:
                        new_w = rec
                    updates.append((new_w, int(r["id"])))
            if updates:
                self._conn.executemany(
                    "UPDATE telemetry_streams SET simulated_with_action_w = ? WHERE id = ?",
                    updates,
                )
                self._conn.commit()
            return len(updates)
