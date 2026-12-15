"""Entry point for BOPTEST closed-loop demo sandbox: python sandbox/boptest_demo/run.py <g1..all>."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import requests

SANDBOX_DIR = Path(__file__).resolve().parent
REPO_ROOT = SANDBOX_DIR.parents[1]
SRC_DIR = REPO_ROOT / "src"
for p in (str(REPO_ROOT), str(SRC_DIR), str(SANDBOX_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from client import BoptestClient  # noqa: E402

VENDOR_DIR = SANDBOX_DIR / "vendor" / "project1-boptest"
OVERRIDE_COMPOSE = SANDBOX_DIR / "docker-compose.boptest-override.yml"
LOGS_DIR = SANDBOX_DIR / "logs"
MODELS_DIR = SANDBOX_DIR / "models"
OUTPUTS_DIR = SANDBOX_DIR / "outputs"

TESTCASE_ID = "bestest_air"
STEP_SEC = 900  # 15-minute completed bins per PROJECT_BRIEF.md


def _compose_cmd(*args: str) -> list[str]:
    return [
        "docker",
        "compose",
        "--project-directory",
        str(VENDOR_DIR),
        "-f",
        str(VENDOR_DIR / "docker-compose.yml"),
        "-f",
        str(OVERRIDE_COMPOSE),
        *args,
    ]


def run_g1() -> None:
    """G1: Verify cloned BOPTEST v0.9.0, start stack detached, wait for GET /testcases."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    if not VENDOR_DIR.exists():
        raise RuntimeError(f"BOPTEST vendor checkout missing at {VENDOR_DIR}")
    commit = subprocess.check_output(
        ["git", "-C", str(VENDOR_DIR), "rev-parse", "HEAD"], text=True
    ).strip()
    tag = subprocess.check_output(
        ["git", "-C", str(VENDOR_DIR), "describe", "--tags", "--exact-match"], text=True
    ).strip()

    subprocess.run(_compose_cmd("up", "-d", "web", "worker", "provision"), check=True)
    client = BoptestClient()
    dl = time.monotonic() + 120.0
    testcases: list[dict[str, object]] = []
    while time.monotonic() < dl:
        try:
            tc = client.list_testcases()
            if tc:
                testcases = tc
                break
        except requests.RequestException:
            pass
        time.sleep(2.0)
    if not testcases:
        raise TimeoutError("GET /testcases returned empty within 120s")

    info = {
        "gate": "G1",
        "status": "PASS",
        "tag": tag,
        "commit": commit,
        "testcases": testcases,
        "chosen_testcase": TESTCASE_ID,
        "reason": (
            "Simplest single-zone air HVAC building with zone temp (zon_reaTRooAir_y), "
            "cooling & fan electrical power (fcu_reaPCoo_y, fcu_reaPFan_y), outside temp "
            "(zon_weaSta_reaWeaTDryBul_y), Occupancy[1] schedule forecast, and "
            "overridable cooling setpoint (con_oveTSetCoo_u / _activate)."
        ),
    }
    (LOGS_DIR / "g1_summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"[G1] PASS — {len(testcases)} testcases live; chosen={TESTCASE_ID} ({tag} @ {commit[:8]})")


def run_g2() -> None:
    """G2: API smoke test (select, measurements/inputs, scenario + initialize, advance, results, stop)."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    client = BoptestClient()
    testid = client.select_testcase(TESTCASE_ID)
    try:
        name_meta = client.get_name(testid)
        measurements = client.get_measurements(testid)
        inputs = client.get_inputs(testid)
        fpoints = client.get_forecast_points(testid)

        # Verify scenario API on typical_cool_day first
        scen_init = client.set_scenario(
            testid, {"time_period": "typical_cool_day", "electricity_price": "constant"}
        )
        # Re-initialize directly at day 150 (June 1, cooling season) with 3-day warmup
        init_res = client.initialize(testid, start_time=150 * 86400, warmup_period=3 * 86400)
        step_res = client.set_step(testid, STEP_SEC)

        t0 = time.perf_counter()
        n_steps = 8
        last_y: dict[str, float] = {}
        for _ in range(n_steps):
            last_y = client.advance(testid, {})
        elapsed = time.perf_counter() - t0
        sec_per_step = elapsed / n_steps

        wanted = [
            "zon_reaTRooAir_y",
            "fcu_reaPCoo_y",
            "fcu_reaPFan_y",
            "zon_weaSta_reaWeaTDryBul_y",
            "con_oveTSetCoo_u",
        ]
        valid_points = [p for p in wanted if p in measurements or p in inputs]
        results = client.get_results(
            testid,
            point_names=valid_points,
            start_time=150 * 86400,
            final_time=150 * 86400 + n_steps * STEP_SEC,
        )
        fc_points = [k for k in ("Occupancy[1]", "UpperSetp[1]", "LowerSetp[1]", "TDryBul") if k in fpoints]
        fc_sample = client.get_forecast(testid, fc_points, horizon=STEP_SEC * 4, interval=STEP_SEC) if fc_points else {}
        kpi = client.get_kpi(testid)

        smoke = {
            "gate": "G2",
            "status": "PASS",
            "testcase": TESTCASE_ID,
            "name": name_meta,
            "testid": testid,
            "measurements": measurements,
            "inputs": inputs,
            "forecast_points": fpoints,
            "forecast_sample": fc_sample,
            "scenario_probe": scen_init,
            "initialize_probe": {"time": init_res.get("time"), "step": step_res.get("step")},
            "n_steps": n_steps,
            "elapsed_sec": round(elapsed, 3),
            "sec_per_15min_step": round(sec_per_step, 4),
            "last_y": last_y,
            "results_len": len(results.get("time", [])),
            "kpi": kpi,
        }
        (LOGS_DIR / "api_smoke.json").write_text(json.dumps(smoke, indent=2), encoding="utf-8")
        print(
            f"[G2] PASS — {len(measurements)} measurements, {len(inputs)} inputs, "
            f"{sec_per_step:.4f} s / 15-min step ({n_steps} steps in {elapsed:.2f}s)"
        )
    finally:
        client.stop(testid)


def main() -> int:
    parser = argparse.ArgumentParser(description="BOPTEST Sandbox Gate Runner")
    parser.add_argument("gate", choices=["g1", "g2", "g3", "g4", "g5", "g6", "all"])
    parser.add_argument("--serve", action="store_true", help="Keep Streamlit panel serving on port 8502 (with g6)")
    args = parser.parse_args()

    from pipeline_boptest import run_g3, run_g4, run_g5, run_g6  # noqa: E402

    if args.gate in ("g1", "all"):
        run_g1()
    if args.gate in ("g2", "all"):
        run_g2()
    if args.gate in ("g3", "all"):
        run_g3()
    if args.gate in ("g4", "all"):
        run_g4()
    if args.gate in ("g5", "all"):
        run_g5()
    if args.gate in ("g6", "all"):
        run_g6(serve=args.serve and args.gate == "g6")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
