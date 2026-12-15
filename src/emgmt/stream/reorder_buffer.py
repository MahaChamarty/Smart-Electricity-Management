"""2-bin reorder buffer with deduplication, late-message logging, and scenario reset."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class BufferedMessage:
    """Normalized incoming telemetry reading inside the reorder buffer."""

    scenario_id: str
    load_id: str
    timestamp: pd.Timestamp
    seq: int
    payload: dict[str, Any]


@dataclass
class ReorderBuffer:
    """Holds up to `buffer_bins` of readings, emits in timestamp order, drops dupes & late msgs."""

    active_scenario_id: str
    buffer_bins: int = 2
    bin_minutes: int = 15
    max_seen_ts: pd.Timestamp | None = None
    _buffer: list[BufferedMessage] = field(default_factory=list)
    _seen_seq_keys: set[tuple[str, str, str, int]] = field(default_factory=set)
    _seen_load_ts: set[tuple[str, str, str]] = field(default_factory=set)
    late_messages: list[dict[str, Any]] = field(default_factory=list)
    dropped_duplicates: int = 0
    ignored_old_scenario: int = 0

    def reset(self, new_scenario_id: str) -> None:
        """Clear buffer, watermark, dedup sets, and late log for a new/jumped scenario."""
        self.active_scenario_id = str(new_scenario_id)
        self.max_seen_ts = None
        self._buffer.clear()
        self._seen_seq_keys.clear()
        self._seen_load_ts.clear()
        self.late_messages.clear()
        self.dropped_duplicates = 0
        self.ignored_old_scenario = 0

    def watermark_ts(self) -> pd.Timestamp | None:
        """Oldest timestamp still accepted inside the reorder window."""
        if self.max_seen_ts is None:
            return None
        return self.max_seen_ts - pd.Timedelta(minutes=self.buffer_bins * self.bin_minutes)

    def push(self, msg: dict[str, Any]) -> str:
        """Ingest one MQTT telemetry message.

        Returns status: 'buffered', 'duplicate', 'late_dropped', or 'ignored_old_scenario'.
        """
        scen = str(msg.get("scenario_id", ""))
        if scen != self.active_scenario_id:
            self.ignored_old_scenario += 1
            return "ignored_old_scenario"

        lid = str(msg["load_id"])
        ts = pd.Timestamp(msg["timestamp"])
        ts_iso = ts.isoformat()
        seq = int(msg["seq"])

        seq_key = (scen, lid, ts_iso, seq)
        load_ts_key = (scen, lid, ts_iso)
        if seq_key in self._seen_seq_keys or load_ts_key in self._seen_load_ts:
            self.dropped_duplicates += 1
            return "duplicate"

        wm = self.watermark_ts()
        if wm is not None and ts < wm:
            self.late_messages.append(
                {
                    "scenario_id": scen,
                    "load_id": lid,
                    "timestamp": ts_iso,
                    "seq": seq,
                    "watermark": wm.isoformat(),
                    "reason": "arrived_past_reorder_buffer_dropped_without_alert",
                }
            )
            return "late_dropped"

        self._seen_seq_keys.add(seq_key)
        self._seen_load_ts.add(load_ts_key)
        if self.max_seen_ts is None or ts > self.max_seen_ts:
            self.max_seen_ts = ts

        self._buffer.append(
            BufferedMessage(
                scenario_id=scen,
                load_id=lid,
                timestamp=ts,
                seq=seq,
                payload=dict(msg),
            )
        )
        return "buffered"

    def flush_ready(self, force_all: bool = False) -> list[dict[str, Any]]:
        """Return messages ready to process in strict (timestamp, load_id, seq) order."""
        if not self._buffer:
            return []

        if force_all:
            ready = sorted(self._buffer, key=lambda m: (m.timestamp, m.load_id, m.seq))
            self._buffer.clear()
            return [m.payload for m in ready]

        wm = self.watermark_ts()
        if wm is None:
            return []

        ready_msgs = [m for m in self._buffer if m.timestamp <= wm]
        if not ready_msgs:
            return []
        self._buffer = [m for m in self._buffer if m.timestamp > wm]
        ready_msgs.sort(key=lambda m: (m.timestamp, m.load_id, m.seq))
        return [m.payload for m in ready_msgs]
