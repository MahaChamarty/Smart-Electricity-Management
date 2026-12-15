"""Backend runner ('run-backend'): starts broker check, model service, action engine, replayer."""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
for p in (str(ROOT_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from emgmt.config import load_app_config  # noqa: E402
from emgmt.control.engine import ActionEngine  # noqa: E402
from emgmt.detect.pipeline import DetectorBundle  # noqa: E402
from emgmt.savings.calculator import compute_savings_report  # noqa: E402
from emgmt.stream.replayer import ScenarioReplayer, slice_scenario_and_preload  # noqa: E402
from emgmt.stream.service import ModelService  # noqa: E402
from emgmt.stream.storage import EventStore  # noqa: E402
from emgmt.stream.virtual_loads import VirtualLoadManager  # noqa: E402

PROC_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"


def _is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        return sock.connect_ex((host, port)) == 0


def _ensure_mosquitto(host: str, port: int) -> subprocess.Popen[str] | None:
    """Verify Mosquitto is listening; start local mosquitto.exe if not already running."""
    if _is_port_open(host, port):
        print(f"[BROKER] Mosquitto already listening on {host}:{port}")
        return None
    exe = Path(r"C:\Program Files\mosquitto\mosquitto.exe")
    if not exe.exists():
        raise RuntimeError(
            f"Mosquitto not listening on {host}:{port} and binary not found at {exe}"
        )
    proc = subprocess.Popen(
        [str(exe), "-p", str(port)],
        cwd=str(exe.parent),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if _is_port_open(host, port):
            print(f"[BROKER] Started local Mosquitto on {host}:{port}")
            return proc
        time.sleep(0.2)
    proc.terminate()
    raise RuntimeError(f"Failed to start local Mosquitto on {host}:{port}")


def run_backend_scenario(
    day: str | None = None,
    approval_mode: str = "auto_after_hours",
    bin_interval_sec: float | None = None,
    scenario_id: str | None = None,
) -> dict[str, object]:
    """Run one full scenario day end-to-end through Mosquitto + SQLite + Savings."""
    cfg = load_app_config(ROOT_DIR / "config")
    target_day = day or cfg.settings.stream.hero_demo_day
    scen_id = scenario_id or f"cubems_{target_day.replace('-', '')}_{approval_mode}"
    interval = (
        bin_interval_sec
        if bin_interval_sec is not None
        else cfg.settings.stream.scenario_bin_interval_sec
    )

    broker_proc = _ensure_mosquitto(cfg.settings.mqtt.host, cfg.settings.mqtt.port)
    store = EventStore(ROOT_DIR / cfg.settings.storage.sqlite_path)
    store.clear_scenario(scen_id)

    try:
        detector_bundle: DetectorBundle = joblib.load(MODELS_DIR / "detector_bundle.joblib")
        eval_df = pd.read_parquet(PROC_DIR / "cubems_test_eval_cache.parquet")
        preload_df, day_df = slice_scenario_and_preload(
            eval_df, day_str=target_day, preload_days=cfg.settings.stream.preload_days
        )

        reg_map = {e.load: e for e in cfg.registry.loads}
        vloads = VirtualLoadManager.from_registry(cfg.registry.loads, scenario_id=scen_id)
        engine = ActionEngine(
            registry_by_load=reg_map,
            control_cfg=cfg.settings.control,
            scenario_id=scen_id,
            approval_mode=approval_mode,
        )
        service = ModelService(
            app_cfg=cfg,
            detector_bundle=detector_bundle,
            store=store,
            virtual_loads=vloads,
            action_engine=engine,
            enable_mqtt=True,
        )
        service.start_mqtt()
        service.preload_history_silently(preload_df)

        replayer = ScenarioReplayer(
            host=cfg.settings.mqtt.host,
            port=cfg.settings.mqtt.port,
            seed=cfg.settings.random_seed,
        )
        replayer.connect()
        try:
            replay_info = replayer.replay_dataframe(
                day_df,
                scenario_id=scen_id,
                mode="scenario",
                bin_interval_sec=interval,
                emit_reset=False,  # preload already loaded for scen_id
            )
            if not service.wait_for_scenario_end(timeout_sec=120.0):
                raise RuntimeError("Timed out waiting for ModelService scenario_end flush")
        finally:
            replayer.disconnect()
            service.stop_mqtt()

        # Compute savings from persisted SQLite streams & alerts
        tel_df = pd.DataFrame(store.read_table("telemetry_streams", scen_id))
        al_df = pd.DataFrame(store.read_table("alerts", scen_id))
        cmd_df = pd.DataFrame(store.read_table("commands", scen_id))
        mqtt_count = store.count_rows("mqtt_messages", scen_id)

        savings = compute_savings_report(
            tel_df,
            al_df,
            tariff=cfg.tariff,
            bin_minutes=cfg.settings.bin_minutes,
            response_delay_bins=cfg.settings.control.response_delay_bins,
            rebound_share=cfg.settings.control.rebound_share,
        )
        store.log_savings(scen_id, savings)

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        out_summary = {
            "scenario_id": scen_id,
            "demo_day": target_day,
            "demo_day_note": "Chosen hero day (2019-09-20) from M4 natural waste analysis.",
            "approval_mode": approval_mode,
            "replay": replay_info,
            "mqtt_messages_logged": mqtt_count,
            "telemetry_rows": int(len(tel_df)),
            "alerts_count": int(len(al_df)),
            "waste_alerts_count": (
                int((al_df["waste_label"] == "waste").sum()) if not al_df.empty else 0
            ),
            "commands_count": int(len(cmd_df)),
            "suggestions_count": int(len(engine.suggestions)),
            "savings": savings,
        }
        (REPORTS_DIR / "m5_backend_demo.json").write_text(
            json.dumps(out_summary, indent=2), encoding="utf-8"
        )
        print(json.dumps(out_summary, indent=2))
        return out_summary
    finally:
        store.close()
        if broker_proc is not None:
            broker_proc.terminate()
            broker_proc.wait(timeout=5)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run M5 MQTT streaming backend in scenario mode")
    parser.add_argument("--day", default=None, help="YYYY-MM-DD test day (default hero_demo_day)")
    parser.add_argument(
        "--approval-mode",
        default="auto_after_hours",
        choices=["suggest_only", "auto_after_hours", "auto_allow_listed"],
    )
    parser.add_argument(
        "--bin-interval-sec",
        type=float,
        default=None,
        help="Seconds per 15-min bin (default from settings.yaml: 1.0s)",
    )
    args = parser.parse_args()
    run_backend_scenario(
        day=args.day,
        approval_mode=args.approval_mode,
        bin_interval_sec=args.bin_interval_sec,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
