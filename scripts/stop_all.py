"""Clean stop script (`python tasks.py stop`): shuts down dashboard, daemon & broker."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
PID_FILE = ROOT_DIR / "data" / "interim" / "emgmt_pids.json"


def _kill_pid(pid: int) -> None:
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def stop_all_processes(pid_file: Path = PID_FILE) -> list[str]:
    if not pid_file.exists():
        print("[STOP] No active run PID file found.")
        return []
    info = json.loads(pid_file.read_text(encoding="utf-8"))
    stopped: list[str] = []
    for key in ("streamlit_pid", "daemon_pid", "mosquitto_pid"):
        pid = info.get(key)
        if pid is not None:
            _kill_pid(int(pid))
            stopped.append(f"{key}={pid}")
    pid_file.unlink(missing_ok=True)
    print(f"[STOP] Terminated: {', '.join(stopped) if stopped else 'none'}")
    return stopped


def main() -> int:
    stop_all_processes(PID_FILE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
