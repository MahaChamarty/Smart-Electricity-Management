"""Virtual load state manager maintaining untouched recorded vs simulated 'with action' streams.

Setpoint-change assumption (M5 Item 8):
    Applying a +2 degC cooling setpoint setback ('setback_2c') is assumed to reduce
    HVAC load power by 12% (~6% per degC), based on the US DOE / ASHRAE commercial
    thermostat setback rule of thumb
    (https://www.energy.gov/energysaver/programmable-thermostats).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from emgmt.config import RESTRICTED_AUTO_CONTROL_KEYWORDS, LoadEntry

SETBACK_2C_REDUCTION_FRACTION = 0.12  # 6% per degC * 2 degC (US DOE / ASHRAE rule of thumb)


@dataclass
class VirtualLoadState:
    """State of one load from config/registry.yaml during a simulation scenario."""

    entry: LoadEntry
    state: str = "off"  # 'on' | 'off' | 'setback_2c' | 'outage' | 'missing'
    active_action: str = "none"  # 'none' | 'off' | 'setback_2c'
    recorded_w: float = 0.0
    with_action_w: float = 0.0
    last_applied_cmd_ts: pd.Timestamp | None = None
    last_applied_cmd_id: str | None = None
    manual_override_until: pd.Timestamp | None = None
    override_reason: str = ""
    previous_action_before_last: str = "none"
    seq_counter: int = 0


@dataclass
class VirtualLoadManager:
    """Manages registry virtual loads, command validation, and simulated 'with action' stream."""

    loads: dict[str, VirtualLoadState] = field(default_factory=dict)
    active_scenario_id: str = ""

    @classmethod
    def from_registry(
        cls,
        entries: list[LoadEntry],
        scenario_id: str,
    ) -> VirtualLoadManager:
        mgr = cls(active_scenario_id=str(scenario_id))
        for entry in entries:
            # Hard Rule 7 safety check: critical zones/classes never auto-controlled
            haystack = f"{entry.zone} {entry.load} {entry.load_class}".lower()
            if entry.auto_control_allowed and any(
                kw in haystack for kw in RESTRICTED_AUTO_CONTROL_KEYWORDS
            ):
                raise ValueError(
                    f"Unsafe registry load with auto_control_allowed=True: {entry.load}"
                )
            mgr.loads[entry.load] = VirtualLoadState(entry=entry)
        return mgr

    def reset_scenario(self, new_scenario_id: str) -> None:
        """Reset all virtual load states, overrides, and action history for a new scenario."""
        self.active_scenario_id = str(new_scenario_id)
        for st in self.loads.values():
            st.state = "off"
            st.active_action = "none"
            st.recorded_w = 0.0
            st.with_action_w = 0.0
            st.last_applied_cmd_ts = None
            st.last_applied_cmd_id = None
            st.manual_override_until = None
            st.override_reason = ""
            st.previous_action_before_last = "none"
            st.seq_counter = 0

    def apply_recorded_bin(
        self,
        scenario_id: str,
        load_id: str,
        sim_ts: pd.Timestamp,
        recorded_w: float,
        quality_flag: str,
        is_outage: bool,
        is_working_hour: bool,
    ) -> tuple[float, float] | None:
        """Update untouched recorded_w and compute simulated with_action_w."""
        if str(scenario_id) != self.active_scenario_id:
            return None
        st = self.loads.get(str(load_id))
        if st is None:
            return None

        rec = float(recorded_w) if pd.notna(recorded_w) else 0.0
        st.recorded_w = rec

        # Release unscheduled shutoff when working hours resume or natural load drops
        if st.active_action == "off" and (is_working_hour or rec <= 50.0):
            st.active_action = "none"
        elif st.active_action == "setback_2c" and rec <= 50.0:
            st.active_action = "none"

        # If manual override is still active, release simulated action back to recorded
        if st.manual_override_until is not None and sim_ts < st.manual_override_until:
            st.active_action = "none"

        if is_outage:
            st.state = "outage"
            st.with_action_w = 0.0
        elif quality_flag != "ok":
            st.state = "missing"
            st.with_action_w = rec
        elif st.active_action == "off":
            st.state = "off"
            st.with_action_w = 0.0
        elif st.active_action == "setback_2c":
            st.state = "setback_2c"
            st.with_action_w = round(rec * (1.0 - SETBACK_2C_REDUCTION_FRACTION), 2)
        else:
            st.state = "on" if rec > 50.0 else "off"
            st.with_action_w = rec

        return st.recorded_w, st.with_action_w

    def apply_manual_override(
        self,
        scenario_id: str,
        load_id: str,
        pause_until: pd.Timestamp,
        reason: str = "manual_override",
    ) -> bool:
        """Apply human override: wins immediately, releases simulated action, pauses automation."""
        if str(scenario_id) != self.active_scenario_id:
            return False
        st = self.loads.get(str(load_id))
        if st is None:
            return False
        st.manual_override_until = pause_until
        st.override_reason = reason
        st.active_action = "none"
        st.with_action_w = st.recorded_w
        st.state = "on" if st.recorded_w > 50.0 else "off"
        return True

    def handle_command(
        self,
        cmd: dict[str, Any],
        sim_now: pd.Timestamp,
    ) -> dict[str, Any]:
        """Validate and apply a control command to the simulated load state; return ACK dict."""
        scen = str(cmd.get("scenario_id", ""))
        cmd_id = str(cmd.get("command_id", ""))
        lid = str(cmd.get("load_id", ""))
        target_state = str(cmd.get("target_state", ""))
        is_automatic = bool(cmd.get("is_automatic", True))
        created_ts = pd.Timestamp(cmd["created_ts"])
        expiry_ts = pd.Timestamp(cmd["expiry_ts"])

        def _ack(status: str, error_msg: str = "") -> dict[str, Any]:
            st_obj = self.loads.get(lid)
            if st_obj is not None:
                st_obj.seq_counter += 1
                seq_num = st_obj.seq_counter
                cur_state = st_obj.state
                cur_w = st_obj.with_action_w
            else:
                seq_num = 0
                cur_state = "unknown"
                cur_w = 0.0
            return {
                "scenario_id": scen,
                "command_id": cmd_id,
                "load_id": lid,
                "timestamp": sim_now.isoformat(),
                "seq": seq_num,
                "status": status,
                "applied_state": cur_state,
                "with_action_w": cur_w,
                "recorded_w": st_obj.recorded_w if st_obj else 0.0,
                "error_msg": error_msg,
            }

        if scen != self.active_scenario_id:
            return _ack(
                "ignored_old_scenario",
                f"Scenario {scen} != active {self.active_scenario_id}",
            )

        st = self.loads.get(lid)
        if st is None:
            return _ack("rejected_unknown_load", f"Unknown load_id: {lid}")

        if sim_now > expiry_ts:
            return _ack("dropped_expired", f"Command expired at {expiry_ts.isoformat()}")

        # Check restricted critical safety keywords unconditionally
        haystack = f"{st.entry.zone} {st.entry.load} {st.entry.load_class}".lower()
        if any(kw in haystack for kw in RESTRICTED_AUTO_CONTROL_KEYWORDS):
            return _ack("rejected_safety_restricted", "Critical load/zone is never controllable")

        if is_automatic and not st.entry.auto_control_allowed:
            return _ack("rejected_not_allow_listed", "auto_control_allowed is False")

        if st.manual_override_until is not None and sim_now < st.manual_override_until:
            return _ack(
                "rejected_manual_override",
                f"Automation paused until {st.manual_override_until.isoformat()}",
            )

        if st.last_applied_cmd_ts is not None and created_ts <= st.last_applied_cmd_ts:
            return _ack("dropped_stale_order", "Overtaken by newer command/state change")

        if target_state == "undo":
            restore_action = st.previous_action_before_last
            st.active_action = restore_action
            if restore_action == "off":
                st.with_action_w = 0.0
                st.state = "off"
            elif restore_action == "setback_2c":
                st.with_action_w = round(st.recorded_w * (1.0 - SETBACK_2C_REDUCTION_FRACTION), 2)
                st.state = "setback_2c"
            else:
                st.with_action_w = st.recorded_w
                st.state = "on" if st.recorded_w > 50.0 else "off"
            st.last_applied_cmd_ts = created_ts
            st.last_applied_cmd_id = cmd_id
            return _ack("acked_undone")

        # Check current state before switching
        if target_state == st.state and target_state == st.active_action:
            return _ack("no_op_already_in_state", f"Load already in state '{target_state}'")

        st.previous_action_before_last = st.active_action
        if target_state == "off":
            st.active_action = "off"
            st.with_action_w = 0.0
            st.state = "off"
        elif target_state == "setback_2c":
            st.active_action = "setback_2c"
            st.with_action_w = round(st.recorded_w * (1.0 - SETBACK_2C_REDUCTION_FRACTION), 2)
            st.state = "setback_2c"
        else:
            return _ack("rejected_invalid_target", f"Unsupported target_state: {target_state}")

        st.last_applied_cmd_ts = created_ts
        st.last_applied_cmd_id = cmd_id
        return _ack("acked_applied")
