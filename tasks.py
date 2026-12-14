"""Cross-platform task runner (used on Windows where `make` is unavailable).

Usage:
    python tasks.py <target>

Targets:
    setup  Ensure workspace directories exist and install Python requirements
    test   Run pytest suite
    lint   Run ruff linter
    smoke  Run end-to-end M1 smoke test (Parquet, MQTT, Streamlit)
    run    Placeholder for full pipeline run (implemented in later milestones)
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
    return _run([str(_venv_python()), "-m", "ruff", "check", "src", "tests", "scripts", "tasks.py"])


def cmd_smoke() -> int:
    return _run([str(_venv_python()), str(ROOT_DIR / "scripts" / "smoke_test.py")])


def cmd_run() -> int:
    print("Placeholder: full pipeline `run` target will be wired in later milestones.")
    return 0


TARGETS = {
    "setup": cmd_setup,
    "test": cmd_test,
    "lint": cmd_lint,
    "smoke": cmd_smoke,
    "run": cmd_run,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Project task runner")
    parser.add_argument("target", choices=sorted(TARGETS.keys()), help="Task target to execute")
    args = parser.parse_args()
    return TARGETS[args.target]()


if __name__ == "__main__":
    raise SystemExit(main())
