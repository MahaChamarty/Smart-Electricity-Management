"""Control safety engine: approval modes, kill switch, overrides, bookings, camera gate, retries."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from emgmt.config import RESTRICTED_AUTO_CONTROL_KEYWORDS, ControlConfig, LoadEntry

APPROVAL_MODES = ("suggest_only", "auto_after_hours", "auto_allow_listed")
# Priority order on conflict: lower number wins ('off' beats 'setback_2c')
ACTION_PRIORITY = {"off": 1, "setback_2c": 2}


@dataclass
class PendingCommand:
    """Command tracked for ACK, timeout, deduplication, conflict priority, and retries."""

    scenario_id: str
    command_id: str
    load_id: str
    action_type: str
    target_state: str
    approval_mode: str
    is_automatic: bool
    created_ts: pd.Timestamp
    expiry_ts: pd.Timestamp
    sent_wall_ts: float
    retries: int = 0
    status: str = "pending"
    ack_ts: str | None = None
    error_msg: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class ActionEngine:
    """Evaluates alerts into safe suggestions or auto commands with full audit trail."""

    registry_by_load: dict[str, LoadEntry]
    control_cfg: ControlConfig
    scenario_id: str
    approval_mode: str = "suggest_only"
    kill_switch_active: bool = False
    seq_counter: int = 0

    # Per-load runtime safety states
    manual_overrides: dict[str, pd.Timestamp] = field(default_factory=dict)
    cooldown_until: dict[str, pd.Timestamp] = field(default_factory=dict)
    pending_by_load: dict[str, PendingCommand] = field(default_factory=dict)
    command_history: dict[str, PendingCommand] = field(default_factory=dict)

    # Context providers: booked zones & opted-in camera consecutive-zero counters
    booked_zones: set[tuple[str, str]] = field(default_factory=set)  # (zone, YYYY-MM-DD HH:MM)
    opted_in_camera_zones: set[str] = field(default_factory=set)
    camera_zero_streak: dict[str, int] = field(default_factory=dict)
    camera_last_count: dict[str, int] = field(default_factory=dict)

    # Outputs / audit feed
    suggestions: list[dict[str, Any]] = field(default_factory=list)
    override_notices: list[dict[str, Any]] = field(default_factory=list)
    failed_commands: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.approval_mode not in APPROVAL_MODES:
            raise ValueError(f"Invalid approval_mode '{self.approval_mode}'")

    def reset_scenario(self, new_scenario_id: str) -> None:
        """Cancel pending commands and clear cooldowns, overrides, and suggestions."""
        self.scenario_id = str(new_scenario_id)
        for cmd in self.pending_by_load.values():
            cmd.status = "cancelled_scenario_reset"
        self.pending_by_load.clear()
        self.command_history.clear()
        self.manual_overrides.clear()
        self.cooldown_until.clear()
        self.camera_zero_streak.clear()
        self.suggestions.clear()
        self.override_notices.clear()
        self.failed_commands.clear()
        self.seq_counter = 0

    def set_approval_mode(self, mode: str) -> None:
        if mode not in APPROVAL_MODES:
            raise ValueError(f"approval_mode must be one of {APPROVAL_MODES}")
        self.approval_mode = mode

    def set_kill_switch(self, active: bool) -> None:
        """Global kill switch: cancels pending auto commands and forces suggest_only behavior."""
        self.kill_switch_active = bool(active)
        if self.kill_switch_active:
            for lid, cmd in list(self.pending_by_load.items()):
                if cmd.is_automatic:
                    cmd.status = "cancelled_kill_switch"
                    del self.pending_by_load[lid]

    def set_zone_booking(self, zone: str, bin_ts: pd.Timestamp) -> None:
        self.booked_zones.add((str(zone), pd.Timestamp(bin_ts).isoformat()))

    def update_camera_count(self, zone: str, count: int) -> None:
        """Update aggregate local people-count for an opted-in zone."""
        z = str(zone)
        self.opted_in_camera_zones.add(z)
        c = int(count)
        self.camera_last_count[z] = c
        if c == 0:
            self.camera_zero_streak[z] = self.camera_zero_streak.get(z, 0) + 1
        else:
            self.camera_zero_streak[z] = 0

    def trigger_manual_override(
        self,
        load_id: str,
        sim_now: pd.Timestamp,
        reason: str = "Facility operator manual override",
    ) -> dict[str, Any]:
        """Manual override wins: cancels pending command and pauses automation."""
        lid = str(load_id)
        pause_until = sim_now + pd.Timedelta(
            minutes=self.control_cfg.manual_override_pause_minutes
        )
        self.manual_overrides[lid] = pause_until
        if lid in self.pending_by_load:
            self.pending_by_load[lid].status = "cancelled_manual_override"
            del self.pending_by_load[lid]

        self.seq_counter += 1
        notice = {
            "scenario_id": self.scenario_id,
            "load_id": lid,
            "timestamp": sim_now.isoformat(),
            "seq": self.seq_counter,
            "pause_until": pause_until.isoformat(),
            "pause_minutes": self.control_cfg.manual_override_pause_minutes,
            "reason": (
                f"MANUAL OVERRIDE ACTIVE on {lid} until "
                f"{pause_until.strftime('%H:%M')}: {reason}"
            ),
        }
        self.override_notices.append(notice)
        return notice

    def _is_restricted(self, entry: LoadEntry) -> bool:
        haystack = f"{entry.zone} {entry.load} {entry.load_class}".lower()
        return any(kw in haystack for kw in RESTRICTED_AUTO_CONTROL_KEYWORDS)

    def _suggested_target_state(self, entry: LoadEntry, alert: dict[str, Any]) -> str:
        is_work = bool(alert.get("is_working_hour", False))
        if entry.load_class.startswith("ac") and is_work:
            return "setback_2c"
        return "off"

    def evaluate_alert(
        self,
        alert: dict[str, Any],
        current_load_state: str,
        sim_now: pd.Timestamp,
        wall_now: float,
    ) -> dict[str, Any]:
        """Decide between no_action, suggestion, check_this_notice, or auto_command."""
        if str(alert.get("scenario_id", "")) != self.scenario_id:
            return {"decision": "ignored_old_scenario"}

        lid = str(alert["load_id"])
        entry = self.registry_by_load.get(lid)
        if entry is None:
            return {"decision": "ignored_unknown_load"}

        # Only waste alerts can act or count towards savings (Hard Rule 6)
        if alert.get("waste_label") != "waste" or not alert.get("action_eligible", False):
            return {
                "decision": "notice_only",
                "notice_type": "check this",
                "load_id": lid,
                "reason": alert.get("reason", ""),
            }

        target_state = self._suggested_target_state(entry, alert)
        # Check current state first
        if current_load_state == target_state:
            return {"decision": "no_op_already_in_state", "load_id": lid}

        # Check manual override (always wins & shows in alert feed)
        ov_until = self.manual_overrides.get(lid)
        if ov_until is not None and sim_now < ov_until:
            return {
                "decision": "paused_manual_override",
                "load_id": lid,
                "pause_until": ov_until.isoformat(),
                "reason": f"Automation paused by manual override until {ov_until.isoformat()}.",
            }

        # Check critical-load safety and allow-list
        if self._is_restricted(entry) or not entry.auto_control_allowed:
            return self._record_suggestion(
                lid, target_state, sim_now, "not_allow_listed_or_restricted"
            )

        # Check schedule & room bookings
        zone = str(alert.get("zone", entry.zone))
        if (zone, sim_now.isoformat()) in self.booked_zones:
            return self._record_suggestion(lid, target_state, sim_now, "zone_has_active_booking")

        # Check opted-in camera people-count gate
        if zone in self.opted_in_camera_zones:
            req_bins = self.control_cfg.camera_zero_consecutive_bins
            streak = self.camera_zero_streak.get(zone, 0)
            if streak < req_bins:
                return self._record_suggestion(
                    lid,
                    target_state,
                    sim_now,
                    f"camera_occupancy_gate_waiting ({streak}/{req_bins} zero bins)",
                )

        # Check cooldown against flapping
        cd_until = self.cooldown_until.get(lid)
        if cd_until is not None and sim_now < cd_until:
            return self._record_suggestion(lid, target_state, sim_now, "cooldown_active")

        # Global kill switch turns all automatic actions into suggestions
        if self.kill_switch_active:
            return self._record_suggestion(lid, target_state, sim_now, "kill_switch_active")

        # Approval mode check
        is_work = bool(alert.get("is_working_hour", False))
        is_wknd = bool(alert.get("is_weekend", False))
        is_hol = bool(alert.get("is_holiday", False))
        clear_after_hours = (not is_work) or is_wknd or is_hol

        allow_auto = (
            self.approval_mode == "auto_allow_listed"
            or (self.approval_mode == "auto_after_hours" and clear_after_hours)
        )
        if not allow_auto:
            return self._record_suggestion(lid, target_state, sim_now, f"mode={self.approval_mode}")

        return self.issue_command(
            load_id=lid,
            target_state=target_state,
            sim_now=sim_now,
            wall_now=wall_now,
            is_automatic=True,
            reason=alert.get("reason", ""),
        )

    def _record_suggestion(
        self, load_id: str, target_state: str, sim_now: pd.Timestamp, gate_reason: str
    ) -> dict[str, Any]:
        self.seq_counter += 1
        sug = {
            "decision": "suggestion",
            "scenario_id": self.scenario_id,
            "load_id": load_id,
            "target_state": target_state,
            "timestamp": sim_now.isoformat(),
            "seq": self.seq_counter,
            "gate_reason": gate_reason,
        }
        self.suggestions.append(sug)
        return sug

    def issue_command(
        self,
        load_id: str,
        target_state: str,
        sim_now: pd.Timestamp,
        wall_now: float,
        is_automatic: bool = True,
        reason: str = "",
    ) -> dict[str, Any]:
        """Create and enqueue a command with duplicate, conflict-priority, and expiry checks."""
        lid = str(load_id)
        entry = self.registry_by_load.get(lid)
        if entry is None:
            return {"decision": "rejected_unknown_load", "load_id": lid}
        if self._is_restricted(entry):
            return {"decision": "rejected_safety_restricted", "load_id": lid}
        if is_automatic and not entry.auto_control_allowed:
            return {"decision": "rejected_not_allow_listed", "load_id": lid}

        # Conflict & duplicate check against pending command on same load
        existing = self.pending_by_load.get(lid)
        if existing is not None and existing.status == "pending":
            if existing.target_state == target_state:
                return {"decision": "ignored_duplicate_pending", "load_id": lid}
            new_prio = ACTION_PRIORITY.get(target_state, 99)
            old_prio = ACTION_PRIORITY.get(existing.target_state, 99)
            if new_prio >= old_prio:
                # Existing higher-priority command (e.g. 'off' over 'setback_2c') wins
                return {
                    "decision": "dropped_lower_priority_conflict",
                    "load_id": lid,
                    "kept_target": existing.target_state,
                }
            # Higher priority (e.g. 'off') supersedes lower priority ('setback_2c')
            existing.status = "superseded_by_higher_priority"

        self.seq_counter += 1
        cmd_id = f"CMD_{self.seq_counter:06d}_{uuid.uuid4().hex[:6]}"
        expiry_ts = sim_now + pd.Timedelta(minutes=self.control_cfg.command_expiry_minutes)
        payload = {
            "scenario_id": self.scenario_id,
            "command_id": cmd_id,
            "load_id": lid,
            "timestamp": sim_now.isoformat(),
            "seq": self.seq_counter,
            "action_type": f"switch_{target_state}" if target_state == "off" else target_state,
            "target_state": target_state,
            "approval_mode": self.approval_mode,
            "is_automatic": is_automatic,
            "created_ts": sim_now.isoformat(),
            "expiry_ts": expiry_ts.isoformat(),
            "reason": reason,
        }
        cmd = PendingCommand(
            scenario_id=self.scenario_id,
            command_id=cmd_id,
            load_id=lid,
            action_type=payload["action_type"],
            target_state=target_state,
            approval_mode=self.approval_mode,
            is_automatic=is_automatic,
            created_ts=sim_now,
            expiry_ts=expiry_ts,
            sent_wall_ts=wall_now,
            payload=payload,
        )
        self.pending_by_load[lid] = cmd
        self.command_history[cmd_id] = cmd
        self.cooldown_until[lid] = sim_now + pd.Timedelta(minutes=self.control_cfg.cooldown_minutes)
        return {"decision": "command_issued", "command": cmd, "payload": payload}

    def process_ack(self, ack: dict[str, Any]) -> None:
        """Record command ACK from a virtual load."""
        if str(ack.get("scenario_id", "")) != self.scenario_id:
            return
        cmd_id = str(ack.get("command_id", ""))
        cmd = self.command_history.get(cmd_id)
        if cmd is None:
            return
        cmd.status = str(ack.get("status", "acked"))
        cmd.ack_ts = str(ack.get("timestamp", ""))
        cmd.error_msg = str(ack.get("error_msg", "")) or None
        if self.pending_by_load.get(cmd.load_id) is cmd:
            del self.pending_by_load[cmd.load_id]

    def check_timeouts_and_retries(
        self, sim_now: pd.Timestamp, wall_now: float
    ) -> list[dict[str, Any]]:
        """Retry timed-out unacknowledged commands up to max_retries; fail cleanly afterwards."""
        events: list[dict[str, Any]] = []
        timeout_sec = self.control_cfg.command_ack_timeout_sec
        max_retries = self.control_cfg.command_max_retries

        for lid, cmd in list(self.pending_by_load.items()):
            if cmd.status != "pending":
                del self.pending_by_load[lid]
                continue
            if sim_now > cmd.expiry_ts:
                cmd.status = "expired"
                cmd.error_msg = "Expired before ACK"
                del self.pending_by_load[lid]
                self.failed_commands.append(
                    {"command_id": cmd.command_id, "load_id": lid, "status": "expired"}
                )
                events.append({"event": "expired", "command": cmd})
                continue
            if (wall_now - cmd.sent_wall_ts) >= timeout_sec:
                if cmd.retries < max_retries:
                    cmd.retries += 1
                    cmd.sent_wall_ts = wall_now
                    events.append({"event": "retry", "command": cmd, "payload": cmd.payload})
                else:
                    cmd.status = "failed"
                    cmd.error_msg = f"No ACK after {max_retries} retries"
                    del self.pending_by_load[lid]
                    fail_rec = {
                        "command_id": cmd.command_id,
                        "load_id": lid,
                        "status": "failed",
                        "error_msg": cmd.error_msg,
                    }
                    self.failed_commands.append(fail_rec)
                    events.append({"event": "failed", "command": cmd})
        return events

    def undo_command(
        self, command_id: str, sim_now: pd.Timestamp, wall_now: float
    ) -> dict[str, Any]:
        """Issue an undo command restoring prior state for a previously issued command."""
        orig = self.command_history.get(command_id)
        if orig is None:
            return {"decision": "rejected_unknown_command", "command_id": command_id}
        self.seq_counter += 1
        undo_id = f"UNDO_{self.seq_counter:06d}_{uuid.uuid4().hex[:6]}"
        expiry_ts = sim_now + pd.Timedelta(minutes=self.control_cfg.command_expiry_minutes)
        payload = {
            "scenario_id": self.scenario_id,
            "command_id": undo_id,
            "load_id": orig.load_id,
            "timestamp": sim_now.isoformat(),
            "seq": self.seq_counter,
            "action_type": "undo",
            "target_state": "undo",
            "approval_mode": self.approval_mode,
            "is_automatic": False,
            "created_ts": sim_now.isoformat(),
            "expiry_ts": expiry_ts.isoformat(),
            "undo_for_command_id": command_id,
        }
        cmd = PendingCommand(
            scenario_id=self.scenario_id,
            command_id=undo_id,
            load_id=orig.load_id,
            action_type="undo",
            target_state="undo",
            approval_mode=self.approval_mode,
            is_automatic=False,
            created_ts=sim_now,
            expiry_ts=expiry_ts,
            sent_wall_ts=wall_now,
            payload=payload,
        )
        self.pending_by_load[orig.load_id] = cmd
        self.command_history[undo_id] = cmd
        return {"decision": "command_issued", "command": cmd, "payload": payload}
