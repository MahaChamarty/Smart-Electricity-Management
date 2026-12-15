"""Cross-platform task runner (used on Windows where `make` is unavailable).

Usage:
    python tasks.py <target>

Targets:
    setup        Ensure workspace directories exist and install Python requirements
    test         Run pytest suite
    lint         Run ruff linter
    smoke        Run end-to-end M1 smoke test (Parquet, MQTT, Streamlit)
    run-backend  Start Mosquitto check, model service, action engine, and scenario replayer
    run          Start full stack (broker, live daemon, action engine, Streamlit dashboard)
    demo         Start full stack directly on the chosen hero demo scenario (2019-09-20)
    stop         Stop all processes started by `run` or `demo`
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

REQUIRED_DIRS = (
    "data/raw",
    "data/interim",
    "data/processed",
    "models",
    "reports",
    "scripts",
    "tests",
    "dashboard",
    "config",
    "docs/milestones",
    "src/emgmt",
)


def _venv_python() -> Path:
    win_python = ROOT_DIR / ".venv" / "Scripts" / "python.exe"
    posix_python = ROOT_DIR / ".venv" / "bin" / "python"
    if win_python.exists():
        return win_python
    if posix_python.exists():
        return posix_python
    return Path(sys.executable)


def _run(cmd: list[str]) -> int:
    result = subprocess.run(cmd, cwd=ROOT_DIR)
    return int(result.returncode)


def cmd_setup() -> int:
    for rel_dir in REQUIRED_DIRS:
        (ROOT_DIR / rel_dir).mkdir(parents=True, exist_ok=True)
    req_file = ROOT_DIR / "requirements.txt"
    py = str(_venv_python())
    if req_file.exists():
        return _run([py, "-m", "pip", "install", "-r", str(req_file)])
    print("Created directories; requirements.txt not found yet.")
    return 0


def cmd_test() -> int:
    return _run([str(_venv_python()), "-m", "pytest", "-v"])


def cmd_lint() -> int:
    return _run(
        [
            str(_venv_python()),
            "-m",
            "ruff",
            "check",
            "src",
            "tests",
            "scripts",
            "dashboard",
            "tasks.py",
        ]
    )


def cmd_smoke() -> int:
    return _run([str(_venv_python()), str(ROOT_DIR / "scripts" / "smoke_test.py")])


def cmd_run_backend(extra_args: list[str] | None = None) -> int:
    cmd = [str(_venv_python()), str(ROOT_DIR / "scripts" / "run_backend.py")]
    if extra_args:
        cmd.extend(extra_args)
    return _run(cmd)


def cmd_run(extra_args: list[str] | None = None) -> int:
    cmd = [str(_venv_python()), str(ROOT_DIR / "scripts" / "run_all.py")]
    if extra_args:
        cmd.extend(extra_args)
    return _run(cmd)


def cmd_demo(extra_args: list[str] | None = None) -> int:
    """Start full stack directly on the chosen hero demo scenario (2019-09-20)."""
    cmd = [str(_venv_python()), str(ROOT_DIR / "scripts" / "run_all.py"), "--day", "2019-09-20"]
    if extra_args:
        cmd.extend(extra_args)
    return _run(cmd)


def cmd_stop() -> int:
    return _run([str(_venv_python()), str(ROOT_DIR / "scripts" / "stop_all.py")])


TARGETS = {
    "setup": cmd_setup,
    "test": cmd_test,
    "lint": cmd_lint,
    "smoke": cmd_smoke,
    "run-backend": cmd_run_backend,
    "run": cmd_run,
    "demo": cmd_demo,
    "stop": cmd_stop,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Project task runner")
    parser.add_argument("target", choices=sorted(TARGETS.keys()), help="Task target to execute")
    args, extra = parser.parse_known_args()
    if args.target == "run-backend":
        return cmd_run_backend(extra)
    if args.target == "run":
        return cmd_run(extra)
    if args.target == "demo":
        return cmd_demo(extra)
    return TARGETS[args.target]()


if __name__ == "__main__":
    raise SystemExit(main())
