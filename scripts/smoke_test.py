"""Milestone M1 environment smoke test.

Checks:
(a) Write and read a tiny Parquet file via pandas + pyarrow.
(b) Publish one MQTT message and receive it via Mosquitto + paho-mqtt.
(c) Start Streamlit headless with a one-chart Plotly page, verify HTTP 200, and shut down cleanly.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

import httpx
import paho.mqtt.client as mqtt
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from emgmt.config import load_settings  # noqa: E402


def check_parquet() -> None:
    """Verify Parquet write and read round-trip."""
    expected = pd.DataFrame(
        {
            "bin_end": pd.to_datetime(["2026-01-01T00:15:00Z", "2026-01-01T00:30:00Z"]),
            "power_w": [400.0, 800.0],
            "energy_wh": [100.0, 200.0],
            "quality_flag": ["ok", "ok"],
        }
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "smoke.parquet"
        expected.to_parquet(path, engine="pyarrow", index=False)
        actual = pd.read_parquet(path, engine="pyarrow")
    pd.testing.assert_frame_equal(expected, actual)
    print("[PASS] Parquet write/read round-trip")


def check_mqtt(host: str, port: int, scenario_id: str) -> None:
    """Verify MQTT publish and subscribe round-trip against the local broker."""
    topic = f"emgmt/smoke/{uuid.uuid4().hex}"
    expected_payload = json.dumps({"scenario_id": scenario_id, "seq": 1, "power_w": 400.0})

    subscribed = threading.Event()
    received = threading.Event()
    received_messages: list[str] = []

    def on_subscribe(
        client: mqtt.Client,
        userdata: object,
        mid: int,
        reason_code_list: list[mqtt.ReasonCode],
        properties: mqtt.Properties | None,
    ) -> None:
        subscribed.set()

    def on_message(
        client: mqtt.Client,
        userdata: object,
        message: mqtt.MQTTMessage,
    ) -> None:
        received_messages.append(message.payload.decode("utf-8"))
        received.set()

    sub_client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=f"emgmt-smoke-sub-{uuid.uuid4().hex[:8]}",
    )
    pub_client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=f"emgmt-smoke-pub-{uuid.uuid4().hex[:8]}",
    )
    sub_client.on_subscribe = on_subscribe
    sub_client.on_message = on_message

    try:
        sub_client.connect(host, port, keepalive=30)
        sub_client.loop_start()
        sub_client.subscribe(topic, qos=1)
        if not subscribed.wait(timeout=5.0):
            raise RuntimeError(f"Timed out waiting for MQTT subscribe ACK on {host}:{port}")

        pub_client.connect(host, port, keepalive=30)
        pub_client.loop_start()
        info = pub_client.publish(topic, expected_payload, qos=1)
        info.wait_for_publish(timeout=5.0)

        if not received.wait(timeout=5.0):
            raise RuntimeError(f"Timed out waiting for MQTT message on topic '{topic}'")
        if received_messages != [expected_payload]:
            raise RuntimeError(
                f"MQTT payload mismatch: expected {expected_payload!r}, got {received_messages!r}"
            )
    finally:
        pub_client.loop_stop()
        pub_client.disconnect()
        sub_client.loop_stop()
        sub_client.disconnect()

    print(f"[PASS] MQTT pub/sub round-trip on {host}:{port}")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def check_streamlit() -> None:
    """Start headless Streamlit with one Plotly chart, verify HTTP 200, then terminate."""
    port = _find_free_port()
    app_code = (
        "import plotly.express as px\n"
        "import streamlit as st\n"
        "st.title('emgmt Smoke Test')\n"
        "fig = px.line(x=['00:15', '00:30'], y=[400.0, 800.0], "
        "labels={'x': 'Bin End', 'y': 'Power (W)'})\n"
        "st.plotly_chart(fig)\n"
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        app_path = Path(tmpdir) / "smoke_app.py"
        app_path.write_text(app_code, encoding="utf-8")

        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(app_path),
                "--server.headless",
                "true",
                "--server.address",
                "127.0.0.1",
                "--server.port",
                str(port),
                "--browser.gatherUsageStats",
                "false",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            health_url = f"http://127.0.0.1:{port}/_stcore/health"
            root_url = f"http://127.0.0.1:{port}/"
            deadline = time.monotonic() + 25.0
            healthy = False
            with httpx.Client(timeout=2.0) as client:
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        stderr = proc.stderr.read() if proc.stderr else ""
                        raise RuntimeError(
                            f"Streamlit exited early with code {proc.returncode}: {stderr}"
                        )
                    try:
                        resp = client.get(health_url)
                        root_resp = client.get(root_url)
                        if resp.status_code == 200 and root_resp.status_code == 200:
                            healthy = True
                            break
                    except httpx.RequestError:
                        pass
                    time.sleep(0.5)

            if not healthy:
                raise RuntimeError(f"Streamlit failed to respond on port {port} within timeout")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    print(f"[PASS] Headless Streamlit one-chart server answered on 127.0.0.1:{port}")


def main() -> int:
    try:
        settings = load_settings(ROOT_DIR / "config" / "settings.yaml")
        check_parquet()
        check_mqtt(
            host=settings.mqtt.host,
            port=settings.mqtt.port,
            scenario_id=settings.mqtt.scenario_id,
        )
        check_streamlit()
    except Exception as exc:
        print(f"[FAIL] Smoke test failed: {exc}", file=sys.stderr)
        return 1
    print("All M1 smoke checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
