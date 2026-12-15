"""Single-clock MQTT telemetry replayer with scenario and continuous modes (M5 Items 2 & 3)."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

import paho.mqtt.client as mqtt
import pandas as pd

from emgmt.data.splits import (
    get_split_bounds,
    validate_day_in_test_period,
    validate_replay_in_test_period,
)
from emgmt.stream.protocol import (
    DEFAULT_TOPIC_PREFIX,
    make_envelope,
    publish_json,
    topic_control,
    topic_telemetry,
)


class ScenarioReplayer:
    """Publishes real recorded test-period readings over MQTT with a single simulated clock."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 1883,
        topic_prefix: str = DEFAULT_TOPIC_PREFIX,
        seed: int = 42,
    ) -> None:
        self.host = host
        self.port = port
        self.topic_prefix = topic_prefix
        self.seed = seed
        self.seq = 0
        self.client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=f"emgmt-replayer-{uuid.uuid4().hex[:8]}",
        )
        self.client.max_inflight_messages_set(256)

    def connect(self) -> None:
        import threading

        connected = threading.Event()
        self.client.on_connect = lambda *_args: connected.set()
        self.client.connect(self.host, self.port, keepalive=60)
        self.client.loop_start()
        if not connected.wait(timeout=10.0):
            raise RuntimeError("ScenarioReplayer timed out connecting to MQTT broker")

    def disconnect(self) -> None:
        self.client.loop_stop()
        self.client.disconnect()

    def _next_seq(self) -> int:
        self.seq += 1
        return self.seq

    def publish_control_reset(self, new_scenario_id: str, sim_ts: pd.Timestamp) -> None:
        msg = make_envelope(
            scenario_id=new_scenario_id,
            load_id="system",
            sim_timestamp=sim_ts,
            seq=self._next_seq(),
            action="reset",
        )
        publish_json(
            self.client,
            topic_control("reset", self.topic_prefix),
            msg,
            wait_for_pub=True,
        )

    def publish_scenario_end(self, scenario_id: str, sim_ts: pd.Timestamp) -> None:
        msg = make_envelope(
            scenario_id=scenario_id,
            load_id="system",
            sim_timestamp=sim_ts,
            seq=self._next_seq(),
            action="scenario_end",
        )
        publish_json(
            self.client,
            topic_control("scenario_end", self.topic_prefix),
            msg,
            wait_for_pub=True,
        )

    def replay_dataframe(
        self,
        replay_df: pd.DataFrame,
        scenario_id: str,
        mode: str = "scenario",
        bin_interval_sec: float = 1.0,
        emit_reset: bool = True,
        split_path: str | Path | None = Path("config/split.json"),
    ) -> dict[str, Any]:
        """Replay a chronologically sorted slice of real recorded bins over MQTT.

        Modes:
        - 'scenario': plays one chosen day at `bin_interval_sec` (default 1.0s per 15-min bin).
        - 'continuous': plays multi-day stream at adjustable `bin_interval_sec`.
        """
        if replay_df.empty:
            raise ValueError("replay_df is empty")

        if split_path is not None and Path(split_path).exists():
            validate_replay_in_test_period(replay_df, split_path=split_path, time_col="bin_end")

        ordered = replay_df.sort_values(["bin_end", "load_id"]).copy()
        ordered["load_id"] = ordered["load_id"].astype(str)
        start_ts = pd.Timestamp(ordered["bin_end"].min())
        end_ts = pd.Timestamp(ordered["bin_end"].max())

        print(
            f"[REPLAYER] Simulated clock replaying REAL recorded CU-BEMS interval "
            f"[{start_ts} .. {end_ts}] (scenario_id={scenario_id}, mode={mode}, "
            f"seed={self.seed}, bin_interval={bin_interval_sec:.3f}s; NOT live hardware)."
        )

        if emit_reset:
            self.seq = 0
            self.publish_control_reset(scenario_id, start_ts)
            time.sleep(0.05)

        n_msgs = 0
        n_bins = 0
        for bin_ts, grp in ordered.groupby("bin_end", sort=True):
            n_bins += 1
            for row in grp.itertuples(index=False):
                msg = make_envelope(
                    scenario_id=scenario_id,
                    load_id=str(row.load_id),
                    sim_timestamp=bin_ts,
                    seq=self._next_seq(),
                    building=str(getattr(row, "building", "")),
                    floor=str(getattr(row, "floor", "")),
                    zone=str(getattr(row, "zone", "")),
                    load_class=str(getattr(row, "load_class", "")),
                    mean_power_w=(
                        None if pd.isna(row.mean_power_w) else float(row.mean_power_w)
                    ),
                    expected_w=float(getattr(row, "expected_w", 0.0)),
                    quality_flag=str(row.quality_flag),
                    is_outage=bool(row.is_outage),
                    is_working_hour=bool(getattr(row, "is_working_hour", False)),
                    is_weekend=bool(getattr(row, "is_weekend", False)),
                    is_holiday=bool(getattr(row, "is_holiday", False)),
                    outside_temp_c=(
                        None
                        if pd.isna(getattr(row, "outside_temp_c", float("nan")))
                        else float(row.outside_temp_c)
                    ),
                )
                publish_json(
                    self.client,
                    topic_telemetry(str(row.load_id), self.topic_prefix),
                    msg,
                    wait_for_pub=False,
                )
                n_msgs += 1
            if bin_interval_sec > 0.0:
                time.sleep(bin_interval_sec)

        self.publish_scenario_end(scenario_id, end_ts)
        return {
            "scenario_id": scenario_id,
            "mode": mode,
            "start_ts": start_ts.isoformat(),
            "end_ts": end_ts.isoformat(),
            "n_bins": n_bins,
            "n_messages": n_msgs,
        }


def slice_scenario_and_preload(
    test_eval_df: pd.DataFrame,
    day_str: str,
    preload_days: int = 7,
    split_path: str | Path | None = Path("config/split.json"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract preload window (`[day - preload_days, day)`) and held-out test day slice."""
    df = test_eval_df.copy()
    if split_path is not None and Path(split_path).exists():
        validate_day_in_test_period(day_str, split_path=split_path)
        bounds = get_split_bounds(split_path)
        df = df[(df["bin_end"] > bounds["val_end"]) & (df["bin_end"] <= bounds["test_end"])].copy()

    dates = df["bin_end"].dt.date.astype(str)
    day_df = df[dates == day_str].sort_values(["bin_end", "load_id"])
    if day_df.empty:
        raise ValueError(f"No rows found in held-out test data for day={day_str}")

    if split_path is not None and Path(split_path).exists():
        validate_replay_in_test_period(day_df, split_path=split_path, time_col="bin_end")

    day_start = day_df["bin_end"].min()
    preload_start = day_start - pd.Timedelta(days=preload_days)
    preload_df = df[(df["bin_end"] >= preload_start) & (df["bin_end"] < day_start)].sort_values(
        ["bin_end", "load_id"]
    )
    return preload_df, day_df
