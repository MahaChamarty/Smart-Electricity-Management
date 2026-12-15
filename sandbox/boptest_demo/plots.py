"""Generate PNG charts in sandbox/boptest_demo/outputs/ for video editing and reporting."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

SANDBOX_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = SANDBOX_DIR / "outputs"


def generate_all_charts(outputs_dir: Path = OUTPUTS_DIR) -> list[Path]:
    """Read G4/G5 outputs and save labeled PNG charts in outputs/."""
    summary = json.loads((outputs_dir / "g5_summary.json").read_text(encoding="utf-8"))
    df_a = pd.read_parquet(outputs_dir / "g5_no_action.parquet")
    df_b = pd.read_parquet(outputs_dir / "g5_with_action.parquet")
    no_fault_path = outputs_dir / "g5_no_fault_no_action.parquet"
    df_c = pd.read_parquet(no_fault_path) if no_fault_path.exists() else None
    df_a["bin_end"] = pd.to_datetime(df_a["bin_end"])
    df_b["bin_end"] = pd.to_datetime(df_b["bin_end"])
    if df_c is not None:
        df_c["bin_end"] = pd.to_datetime(df_c["bin_end"])

    fw_start = pd.Timestamp(summary["fault_window"]["start"])
    fw_end = pd.Timestamp(summary["fault_window"]["end"])
    hvac_a = df_a["fcu_cool_w"] + df_a["fcu_fan_w"]
    hvac_b = df_b["fcu_cool_w"] + df_b["fcu_fan_w"]
    fw_kpi = summary["fault_window_energy"]

    saved_paths: list[Path] = []

    # 1. Closed-loop HVAC power chart (three-run comparison)
    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=200)
    ax.axvspan(fw_start, fw_end, color="#f59e0b", alpha=0.16, label="Fault window (injected, synthetic)")
    ax.plot(
        df_a["bin_end"],
        hvac_a,
        linestyle=":",
        linewidth=2.3,
        color="#dc2626",
        label="what happened without action (fault)",
    )
    ax.plot(
        df_b["bin_end"],
        hvac_b,
        linestyle="-",
        linewidth=2.3,
        color="#0f766e",
        label="if the action had been taken (scripted approval)",
    )
    if df_c is not None:
        hvac_c = df_c["fcu_cool_w"] + df_c["fcu_fan_w"]
        ax.plot(
            df_c["bin_end"],
            hvac_c,
            linestyle="--",
            linewidth=1.5,
            color="#475569",
            alpha=0.85,
            label="no fault, no action (reference)",
        )
    actions = summary["detection_and_action"]["actions"]
    if actions:
        act_ts = pd.Timestamp(actions[0]["bin_end"])
        ax.axvline(act_ts, color="#1d4ed8", linestyle="-.", linewidth=1.4, label=f"Scripted approval applied ({act_ts.strftime('%H:%M')})")

    ax.set_title(
        "Simulated building (BOPTEST), not real data — Three-Run HVAC Power (W)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.set_ylabel("HVAC Power (W)")
    no_fault_wh = fw_kpi.get("hvac_no_fault_wh", 0.0)
    ax.set_xlabel(
        f"Fault-window HVAC: no_action={fw_kpi['hvac_no_action_wh']:.1f} Wh, "
        f"with_action={fw_kpi['hvac_with_action_wh']:.1f} Wh, no_fault={no_fault_wh:.1f} Wh "
        f"(saved {fw_kpi['hvac_saved_wh']:.1f} Wh / {fw_kpi['hvac_saved_pct']:.1f}%)"
    )
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.0)
    fig.tight_layout()
    p1 = outputs_dir / "boptest_closed_loop_power.png"
    fig.savefig(p1)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Zone indoor temperature chart (C)
    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=200)
    ax.axvspan(fw_start, fw_end, color="#f59e0b", alpha=0.14, label="Fault window (injected, synthetic)")
    ax.plot(
        df_a["bin_end"],
        df_a["indoor_temp_c"],
        linestyle=":",
        linewidth=2.2,
        color="#dc2626",
        label="what happened without action",
    )
    ax.plot(
        df_b["bin_end"],
        df_b["indoor_temp_c"],
        linestyle="-",
        linewidth=2.2,
        color="#0f766e",
        label="if the action had been taken",
    )
    if df_c is not None:
        ax.plot(
            df_c["bin_end"],
            df_c["indoor_temp_c"],
            linestyle="--",
            linewidth=1.4,
            color="#475569",
            alpha=0.8,
            label="no fault, no action",
        )
    ax.plot(
        df_b["bin_end"],
        df_b["upper_setp_c"],
        linestyle="--",
        linewidth=1.0,
        color="#94a3b8",
        label="Scheduled cooling upper limit (C)",
    )
    ax.set_title(
        "Simulated building (BOPTEST), not real data — Zone Air Temperature (C)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.set_ylabel("Indoor Temp (C)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.0)
    fig.tight_layout()
    p2 = outputs_dir / "boptest_closed_loop_temp.png"
    fig.savefig(p2)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. G4 Per-load Forecast WAPE chart
    metrics_path = outputs_dir / "g4_forecast_metrics.csv"
    if metrics_path.exists():
        mdf = pd.read_csv(metrics_path)
        fig, ax = plt.subplots(figsize=(8.5, 3.8), dpi=200)
        names = [s.split("__")[-1] for s in mdf["load_id"]]
        x = range(len(names))
        w = 0.35
        ax.bar([i - w / 2 for i in x], mdf["test_wape_chosen"], width=w, color="#0f766e", label="Chosen model WAPE")
        ax.bar([i + w / 2 for i in x], mdf["test_wape_seasonal_4w"], width=w, color="#94a3b8", label="Seasonal 4w baseline WAPE")
        ax.set_xticks(list(x))
        ax.set_xticklabels(names)
        ax.set_ylabel("Test WAPE (fraction)")
        ax.set_title("Simulated building (BOPTEST), not real data — G4 Per-Load Forecast WAPE", fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        p3 = outputs_dir / "boptest_g4_wape.png"
        fig.savefig(p3)
        plt.close(fig)
        saved_paths.append(p3)

    return saved_paths
