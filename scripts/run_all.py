"""One-command launcher (`python tasks.py run`): broker + live daemon + Streamlit dashboard."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
for p in (str(ROOT_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.run_backend import _ensure_mosquitto  # noqa: E402
from scripts.stop_all import stop_all_processes  # noqa: E402

from emgmt.config import load_app_config  # noqa: E402
from emgmt.stream.storage import EventStore  # noqa: E402

PID_FILE = ROOT_DIR / "data" / "interim" / "emgmt_pids.json"


def _write_pid_file(info: dict[str, object]) -> None:
    PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(json.dumps(info, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Start Smart Electricity Management stack")
    parser.add_argument("--day", default=None)
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument(
        "--detach", action="store_true", help="Exit once healthy (stop with tasks.py stop)"
    )
    args = parser.parse_args()

    # Stop any leftover previous run cleanly first
    if PID_FILE.exists():
        stop_all_processes(PID_FILE)

    cfg = load_app_config(ROOT_DIR / "config")
    broker_proc = _ensure_mosquitto(cfg.settings.mqtt.host, cfg.settings.mqtt.port)

    store = EventStore(ROOT_DIR / cfg.settings.storage.sqlite_path)
    store.set_runtime_state("daemon_ready", False)
    store.close()

    daemon_cmd = [sys.executable, str(ROOT_DIR / "scripts" / "live_daemon.py")]
    if args.day:
        daemon_cmd.extend(["--day", args.day])

    env = os.environ.copy()
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    env["PYTHONUNBUFFERED"] = "1"
    (ROOT_DIR / "data" / "interim").mkdir(parents=True, exist_ok=True)

    bundle_path = ROOT_DIR / "models" / "detector_bundle.joblib"
    eval_path = ROOT_DIR / cfg.settings.storage.processed_dir / "cubems_test_eval_cache.parquet"
    daemon_proc: subprocess.Popen[str] | None = None

    if bundle_path.exists() and eval_path.exists():
        daemon_log = (ROOT_DIR / "data" / "interim" / "live_daemon.log").open("w", encoding="utf-8")
        daemon_proc = subprocess.Popen(
            daemon_cmd,
            cwd=ROOT_DIR,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=daemon_log,
            stderr=subprocess.STDOUT,
            text=True,
        )

        # Wait briefly for daemon initial scenario seed so dashboard opens populated
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            if daemon_proc.poll() is not None:
                raise RuntimeError(
                    f"live_daemon exited early (code {daemon_proc.returncode}); "
                    "see data/interim/live_daemon.log"
                )
            st_check = EventStore(ROOT_DIR / cfg.settings.storage.sqlite_path)
            ready = bool(st_check.get_runtime_state("daemon_ready", False))
            st_check.close()
            if ready:
                break
            time.sleep(0.5)
    else:
        print(
            "[RUN] Real data/models not found (fresh clone); "
            "starting Broker + Dashboard in Dummy Data Prototype mode."
        )

    st_log = (ROOT_DIR / "data" / "interim" / "streamlit.log").open("w", encoding="utf-8")
    st_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(ROOT_DIR / "dashboard" / "app.py"),
            "--server.headless",
            "true",
            "--server.address",
            "127.0.0.1",
            "--server.port",
            str(args.port),
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=ROOT_DIR,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=st_log,
        stderr=subprocess.STDOUT,
        text=True,
    )

    health_url = f"http://127.0.0.1:{args.port}/_stcore/health"
    st_deadline = time.monotonic() + 30.0
    healthy = False
    with httpx.Client(timeout=2.0) as client:
        while time.monotonic() < st_deadline:
            if st_proc.poll() is not None:
                raise RuntimeError(
                    f"Streamlit exited early (code {st_proc.returncode}); "
                    "see data/interim/streamlit.log"
                )
            try:
                if client.get(health_url).status_code == 200:
                    healthy = True
                    break
            except httpx.RequestError:
                pass
            time.sleep(0.5)

    if not healthy:
        st_proc.terminate()
        if daemon_proc is not None:
            daemon_proc.terminate()
        if broker_proc is not None:
            broker_proc.terminate()
        raise RuntimeError(f"Streamlit failed health check on port {args.port}")

    pid_info = {
        "mosquitto_pid": broker_proc.pid if broker_proc is not None else None,
        "daemon_pid": daemon_proc.pid if daemon_proc is not None else None,
        "streamlit_pid": st_proc.pid,
        "url": f"http://127.0.0.1:{args.port}",
    }
    _write_pid_file(pid_info)
    print(f"[RUN] Dashboard live at http://127.0.0.1:{args.port}")
    print("[RUN] Stop everything with: .\\.venv\\Scripts\\python.exe tasks.py stop")

    if args.detach:
        return 0

    try:
        while st_proc.poll() is None and (daemon_proc is None or daemon_proc.poll() is None):
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[RUN] Ctrl+C received; shutting down cleanly...")
    finally:
        stop_all_processes(PID_FILE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
