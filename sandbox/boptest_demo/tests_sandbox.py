"""Isolated unit & Streamlit AppTest checks for sandbox/boptest_demo."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

SANDBOX_DIR = Path(__file__).resolve().parent
REPO_ROOT = SANDBOX_DIR.parents[1]
SRC_DIR = REPO_ROOT / "src"
for p in (str(REPO_ROOT), str(SRC_DIR), str(SANDBOX_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from sim_data import build_boptest_registry, k_to_c  # noqa: E402


def test_boptest_registry_safety_and_units() -> None:
    """Plug load must stay non-auto-controllable and Kelvin converts accurately."""
    reg = build_boptest_registry({"BOPTEST_bestest_air__Zone1__fcu_cool": 1050.0})
    assert reg["BOPTEST_bestest_air__Zone1__fcu_cool"].auto_control_allowed is True
    assert reg["BOPTEST_bestest_air__Zone1__plug"].auto_control_allowed is False
    assert abs(k_to_c(293.15) - 20.0) < 1e-6


def test_g5_three_runs_and_charts_exist() -> None:
    """G5 summary covers all 3 runs, PNG charts, and hourly rebound CSV."""
    out = SANDBOX_DIR / "outputs"
    g5 = json.loads((out / "g5_summary.json").read_text(encoding="utf-8"))
    assert g5["status"] == "PASS"
    assert g5["repeatability"]["run_a1_vs_a2_passed"] is True
    assert g5["fault_window_energy"]["hvac_saved_wh"] > 0.0
    assert "hvac_no_fault_wh" in g5["fault_window_energy"]
    assert "scripted approval" in g5.get("approval_policy", "")
    assert (out / "g5_no_fault_no_action.parquet").exists()
    assert (out / "g5_hourly_hvac_wh.csv").exists()
    assert (out / "boptest_closed_loop_power.png").exists()
    assert (out / "boptest_closed_loop_temp.png").exists()
    assert (out / "boptest_g4_wape.png").exists()


def test_boptest_panel_renders_without_error() -> None:
    """Streamlit panel renders Simulated building (BOPTEST), scripted approval & 3-run table."""
    at = AppTest.from_file(str(SANDBOX_DIR / "panel.py"), default_timeout=20.0)
    at.run()
    assert not at.exception
    titles = " ".join(t.value for t in at.title)
    assert "Simulated building (BOPTEST)" in titles
    warnings = " ".join(w.value for w in at.warning)
    assert "not real data" in warnings
    assert "injected, synthetic" in warnings
    assert "scripted approval" in warnings
