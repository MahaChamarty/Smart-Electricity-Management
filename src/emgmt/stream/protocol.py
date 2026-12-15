"""MQTT topic conventions, QoS=1 non-retained policy, and message envelope builders."""

from __future__ import annotations

import json
from typing import Any

import paho.mqtt.client as mqtt
import pandas as pd

MQTT_QOS = 1
MQTT_RETAIN = False
DEFAULT_TOPIC_PREFIX = "emgmt"


def topic_telemetry(load_id: str, prefix: str = DEFAULT_TOPIC_PREFIX) -> str:
    return f"{prefix}/telemetry/{load_id}"


def topic_alerts(load_id: str, prefix: str = DEFAULT_TOPIC_PREFIX) -> str:
    return f"{prefix}/alerts/{load_id}"


def topic_commands(load_id: str, prefix: str = DEFAULT_TOPIC_PREFIX) -> str:
    return f"{prefix}/commands/{load_id}"


def topic_acks(load_id: str, prefix: str = DEFAULT_TOPIC_PREFIX) -> str:
    return f"{prefix}/acks/{load_id}"


def topic_state(load_id: str, prefix: str = DEFAULT_TOPIC_PREFIX) -> str:
    return f"{prefix}/state/{load_id}"


def topic_control(event: str, prefix: str = DEFAULT_TOPIC_PREFIX) -> str:
    return f"{prefix}/control/{event}"


def make_envelope(
    scenario_id: str,
    load_id: str,
    sim_timestamp: str | pd.Timestamp,
    seq: int,
    **payload: Any,
) -> dict[str, Any]:
    """Construct a standard MQTT payload carrying scenario_id, load_id, timestamp, and seq."""
    ts_str = (
        sim_timestamp.isoformat()
        if isinstance(sim_timestamp, pd.Timestamp)
        else str(sim_timestamp)
    )
    msg: dict[str, Any] = {
        "scenario_id": str(scenario_id),
        "load_id": str(load_id),
        "timestamp": ts_str,
        "seq": int(seq),
    }
    msg.update(payload)
    return msg


def publish_json(
    client: mqtt.Client,
    topic: str,
    payload: dict[str, Any],
    wait_for_pub: bool = False,
) -> None:
    """Publish JSON with mandatory QoS=1 and retain=False (alerts/commands never retained)."""
    encoded = json.dumps(payload, default=str)
    info = client.publish(topic, encoded, qos=MQTT_QOS, retain=MQTT_RETAIN)
    if wait_for_pub:
        info.wait_for_publish(timeout=5.0)
