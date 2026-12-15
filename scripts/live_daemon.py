"""Background streaming daemon started by `tasks.py run` (Mosquitto + ModelService + Replayer)."""

from __future__ import annotations

import argparse
import signal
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

from scripts.run_backend import _ensure_mosquitto  # noqa: E402

from emgmt.config import load_app_config  # noqa: E402
from emgmt.control.engine import ActionEngine  # noqa: E402
from emgmt.detect.pipeline import DetectorBundle  # noqa: E402
from emgmt.occupancy.camera_counter import CameraZoneCounter  # noqa: E402
from emgmt.stream.replayer import ScenarioReplayer, slice_scenario_and_preload  # noqa: E402
from emgmt.stream.service import ModelService  # noqa: E402
from emgmt.stream.storage import EventStore  # noqa: E402
from emgmt.stream.virtual_loads import VirtualLoadManager  # noqa: E402


def _replay_one_day(
    cfg: object,
    detector_bundle: DetectorBundle,
    eval_df: pd.DataFrame,
    store: EventStore,
    service: ModelService,
    replayer: ScenarioReplayer,
    day_str: str,
    scen_id: str,
    bin_interval_sec: float,
) -> None:
    store.clear_scenario(scen_id)
    preload_df, day_df = slice_scenario_and_preload(
        eval_df, day_str=day_str, preload_days=cfg.settings.stream.preload_days
    )
    service.reset_scenario(scen_id)
    service.preload_history_silently(preload_df)
    replayer.replay_dataframe(
        day_df,
        scenario_id=scen_id,
        mode="scenario",
        bin_interval_sec=bin_interval_sec,
        emit_reset=False,
    )
    service.wait_for_scenario_end(timeout_sec=120.0)
    store.set_runtime_state("active_scenario_id", scen_id)
    store.set_runtime_state("day_str", day_str)


def main() -> int:
    parser = argparse.ArgumentParser(description="Live MQTT backend daemon for `tasks.py run`")
    parser.add_argument("--day", default=None)
    parser.add_argument("--approval-mode", default=None)
    parser.add_argument("--bin-interval-sec", type=float, default=0.08)
    args = parser.parse_args()

    cfg = load_app_config(ROOT_DIR / "config")
    target_day = args.day or cfg.settings.stream.hero_demo_day
    approval_mode = args.approval_mode or cfg.settings.control.default_approval_mode
    scen_id = f"cubems_{target_day.replace('-', '')}_live"

    broker_proc = _ensure_mosquitto(cfg.settings.mqtt.host, cfg.settings.mqtt.port)
    store = EventStore(ROOT_DIR / cfg.settings.storage.sqlite_path)
    store.set_runtime_state("approval_mode", approval_mode)
    store.set_runtime_state("kill_switch_active", False)
    store.set_runtime_state("camera_live_override", False)
    store.set_runtime_state("manual_overrides", {})

    detector_bundle: DetectorBundle = joblib.load(ROOT_DIR / "models" / "detector_bundle.joblib")
    eval_df = pd.read_parquet(
        ROOT_DIR / cfg.settings.storage.processed_dir / "cubems_test_eval_cache.parquet"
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
        scenario_id=scen_id,
    )
    service.start_mqtt()

    replayer = ScenarioReplayer(
        host=cfg.settings.mqtt.host,
        port=cfg.settings.mqtt.port,
        seed=cfg.settings.random_seed,
    )
    replayer.connect()

    stopping = False

    def _sig_handler(_signum: int, _frame: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    try:
        _replay_one_day(
            cfg,
            detector_bundle,
            eval_df,
            store,
            service,
            replayer,
            target_day,
            scen_id,
            args.bin_interval_sec,
        )

        # Publish initial demo-only local camera count (0 = empty) for opted-in zone
        if cfg.settings.occupancy.opted_in_camera_zones:
            cam_zone = cfg.settings.occupancy.opted_in_camera_zones[0]
            cam = CameraZoneCounter(
                zone=cam_zone,
                occupancy_cfg=cfg.settings.occupancy,
                allow_demo_silhouette=True,
            )
            cam.run_stream(
                source="demo-silhouette",
                scenario_id=scen_id,
                mqtt_host=cfg.settings.mqtt.host,
                mqtt_port=cfg.settings.mqtt.port,
                interval_sec=0.0,
                max_intervals=2,
                preview=False,
                publish_mqtt=True,
            )

        store.set_runtime_state("daemon_ready", True)
        print(f"[DAEMON] Ready on scenario={scen_id} (approval_mode={approval_mode}).")

        while not stopping:
            pending = store.fetch_pending_ui_commands()
            for cmd in pending:
                ctype = cmd["command_type"]
                payload = cmd["payload"]
                if ctype == "jump_day":
                    j_day = str(payload.get("day", target_day))
                    j_scen = f"cubems_{j_day.replace('-', '')}_live"
                    _replay_one_day(
                        cfg,
                        detector_bundle,
                        eval_df,
                        store,
                        service,
                        replayer,
                        j_day,
                        j_scen,
                        args.bin_interval_sec,
                    )
                store.mark_ui_command_done(int(cmd["id"]))
            time.sleep(0.5)
    finally:
        store.set_runtime_state("daemon_ready", False)
        replayer.disconnect()
        service.stop_mqtt()
        store.close()
        if broker_proc is not None:
            broker_proc.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
