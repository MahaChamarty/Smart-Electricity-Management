"""Weekly facility waste report builder & HTML / PDF exporters (M6 Item 8)."""

from __future__ import annotations

import datetime as dt
import html
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from emgmt.config import TariffConfig
from emgmt.savings.calculator import SETPOINT_CITATION, compute_savings_report
from emgmt.units import power_w_to_energy_wh, wh_to_kwh


def build_weekly_waste_report_data(
    telemetry_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
    tariff: TariffConfig,
    feedback_records: list[dict[str, Any]] | None = None,
    scenario_id: str = "",
    window_label: str = "Weekly Test Summary",
    bin_minutes: int = 15,
    response_delay_bins: int = 1,
    rebound_share: float = 0.15,
) -> dict[str, Any]:
    """Aggregate weekly top wasted loads/zones, savings ranges, and action decisions."""
    savings = compute_savings_report(
        telemetry_df,
        alerts_df,
        tariff=tariff,
        bin_minutes=bin_minutes,
        response_delay_bins=response_delay_bins,
        rebound_share=rebound_share,
    )

    al = alerts_df.copy() if not alerts_df.empty else pd.DataFrame()
    if not al.empty:
        al["excess_w"] = pd.to_numeric(al.get("excess_w", 0.0), errors="coerce").fillna(0.0)
        al["excess_kwh"] = wh_to_kwh(power_w_to_energy_wh(al["excess_w"], bin_minutes=bin_minutes))
        waste_al = al[
            (al.get("waste_label", "").astype(str) == "waste")
            & (~al.get("is_injected", False).astype(bool) if "is_injected" in al.columns else True)
        ].copy()
    else:
        waste_al = pd.DataFrame()

    if not waste_al.empty:
        top_loads = (
            waste_al.groupby(["load_id", "zone"], as_index=False)
            .agg(
                waste_bins=("load_id", "count"),
                excess_kwh=("excess_kwh", "sum"),
            )
            .assign(wasted_hours=lambda d: (d["waste_bins"] * bin_minutes / 60.0).round(2))
            .assign(excess_kwh=lambda d: d["excess_kwh"].round(2))
            .sort_values("excess_kwh", ascending=False)
            .head(10)
        )
        top_zones = (
            waste_al.groupby("zone", as_index=False)
            .agg(
                waste_bins=("load_id", "count"),
                excess_kwh=("excess_kwh", "sum"),
            )
            .assign(wasted_hours=lambda d: (d["waste_bins"] * bin_minutes / 60.0).round(2))
            .assign(excess_kwh=lambda d: d["excess_kwh"].round(2))
            .sort_values("excess_kwh", ascending=False)
            .head(10)
        )
    else:
        top_loads = pd.DataFrame(
            columns=["load_id", "zone", "waste_bins", "wasted_hours", "excess_kwh"]
        )
        top_zones = pd.DataFrame(columns=["zone", "waste_bins", "wasted_hours", "excess_kwh"])

    # Decision counts (approved / auto / rejected / expected / pending)
    decision_counts = {
        "approved": 0,
        "auto_executed": 0,
        "rejected": 0,
        "marked_expected": 0,
        "undone": 0,
        "unreviewed": int(len(al)) if not al.empty else 0,
    }
    if feedback_records:
        seen: dict[str, str] = {}
        for rec in feedback_records:
            aid = str(rec.get("alert_id", ""))
            act = str(rec.get("decision", ""))
            if aid:
                seen[aid] = act
        for act in seen.values():
            if act in decision_counts:
                decision_counts[act] += 1
        decision_counts["unreviewed"] = max(0, (int(len(al)) if not al.empty else 0) - len(seen))

    return {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "scenario_id": scenario_id,
        "window_label": window_label,
        "total_alerts": int(len(al)),
        "waste_alerts": int(len(waste_al)),
        "top_loads": top_loads,
        "top_zones": top_zones,
        "savings": savings,
        "decision_counts": decision_counts,
        "region": tariff.region,
        "consumer_category": tariff.consumer_category,
        "power_factor": tariff.power_factor_assumption,
        "setpoint_citation": SETPOINT_CITATION,
    }


def render_weekly_report_html(report_data: dict[str, Any]) -> str:
    """Render a standalone styled HTML weekly waste report."""
    sav = report_data["savings"]
    scens = sav.get("scenarios", {})
    dec = report_data["decision_counts"]
    top_loads: pd.DataFrame = report_data["top_loads"]
    top_zones: pd.DataFrame = report_data["top_zones"]

    def _df_rows(df: pd.DataFrame, cols: list[str]) -> str:
        if df.empty:
            return "<tr><td colspan='4'>No waste alerts in this window.</td></tr>"
        out = []
        for _, r in df.iterrows():
            tds = "".join(f"<td>{html.escape(str(r[c]))}</td>" for c in cols)
            out.append(f"<tr>{tds}</tr>")
        return "\n".join(out)

    scen_rows = ""
    for label in ("100%", "50%", "25%"):
        s = scens.get(label, {})
        scen_rows += (
            f"<tr><td>{label} Acceptance</td>"
            f"<td>{s.get('saved_kwh', 0.0):.2f} kWh ({s.get('saved_pct', 0.0):.2f}%)</td>"
            f"<td>{s.get('with_action_peak_kw', 0.0):.2f} kW "
            f"(-{s.get('peak_kw_reduction', 0.0):.2f} kW)</td>"
            f"<td>INR {s.get('estimated_bill_savings', 0.0):,.2f}</td></tr>\n"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Weekly Electricity Waste Report - {html.escape(str(report_data["window_label"]))}</title>
<style>
  body {{ font-family: Segoe UI, Arial, sans-serif; margin: 32px; color: #1f2937; }}
  h1, h2 {{ color: #0f172a; }}
  .note {{ background: #f8fafc; border-left: 4px solid #0284c7; padding: 10px 14px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 12px 0 22px 0; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; font-size: 13px; }}
  th {{ background: #e2e8f0; }}
  .kpi-row {{ display: flex; gap: 16px; margin-bottom: 18px; }}
  .kpi {{ border: 1px solid #cbd5e1; border-radius: 6px; padding: 10px 16px; flex: 1; }}
  .kpi b {{ font-size: 18px; display: block; margin-top: 4px; }}
</style>
</head>
<body>
<h1>Weekly Electricity Waste &amp; Savings Report</h1>
<p><strong>Window:</strong> {html.escape(str(report_data["window_label"]))} &nbsp;|&nbsp;
   <strong>Scenario:</strong> {html.escape(str(report_data["scenario_id"]))} &nbsp;|&nbsp;
   <strong>Generated:</strong> {html.escape(str(report_data["generated_utc"]))}</p>
<div class="note">
  <strong>Tariff &amp; Honesty Disclosure:</strong>
  Region <em>{html.escape(str(report_data["region"]))}</em>,
  Category <em>{html.escape(str(report_data["consumer_category"]))}</em>
  (PF={report_data["power_factor"]}).
  kWh and peak kW are primary results; INR amounts are illustrative
  (CU-BEMS is a Bangkok office building).
  Only natural waste alerts count towards savings.
  {html.escape(str(report_data["setpoint_citation"]))}
</div>
<div class="kpi-row">
  <div class="kpi">Recorded Energy<b>{sav.get("recorded_kwh", 0.0):,.2f} kWh</b></div>
  <div class="kpi">Recorded Peak<b>{sav.get("recorded_peak_kw", 0.0):,.2f} kW</b></div>
  <div class="kpi">Alerts (Total/Waste)<b>
  {report_data["total_alerts"]} / {report_data["waste_alerts"]}</b></div>
  <div class="kpi">Actions (App/Rej/Exp)<b>
  {dec["approved"] + dec["auto_executed"]} / {dec["rejected"]} / {dec["marked_expected"]}
  </b></div>
</div>
<h2>Savings Ranges ({sav.get("rebound_share", 0.15) * 100:.0f}% Rebound,
 {sav.get("response_delay_bins", 1)}-Bin Delay)</h2>
<table>
  <tr><th>Scenario</th><th>Energy Saved</th>
  <th>Peak Demand</th><th>Illustrative Savings</th></tr>
  {scen_rows}
</table>
<h2>Top Wasted Loads</h2>
<table>
  <tr><th>Load</th><th>Zone</th><th>Wasted Hours</th><th>Excess Energy (kWh)</th></tr>
  {_df_rows(top_loads, ["load_id", "zone", "wasted_hours", "excess_kwh"])}
</table>
<h2>Top Wasted Zones</h2>
<table>
  <tr><th>Zone</th><th>Wasted Hours</th><th>Excess Energy (kWh)</th></tr>
  {_df_rows(top_zones, ["zone", "wasted_hours", "excess_kwh"])}
</table>
</body>
</html>
"""


def export_weekly_report_html(report_data: dict[str, Any], out_path: str | Path) -> Path:
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(render_weekly_report_html(report_data), encoding="utf-8")
    return dest


def export_weekly_report_pdf(report_data: dict[str, Any], out_path: str | Path) -> Path:
    """Export a clean multi-page PDF report using matplotlib PdfPages (zero system binary deps)."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    sav = report_data["savings"]
    scens = sav.get("scenarios", {})
    dec = report_data["decision_counts"]
    top_loads: pd.DataFrame = report_data["top_loads"]
    top_zones: pd.DataFrame = report_data["top_zones"]

    with PdfPages(dest) as pdf:
        # Page 1: Executive Summary & Savings Ranges
        fig, ax = plt.subplots(figsize=(8.5, 11.0))
        ax.axis("off")
        lines = [
            ("Weekly Electricity Waste & Savings Report", 16, "bold"),
            (
                f"Window: {report_data['window_label']}  |  Scenario: {report_data['scenario_id']}",
                10,
                "normal",
            ),
            (f"Generated: {report_data['generated_utc']}", 9, "normal"),
            ("", 9, "normal"),
            (
                f"Tariff: {report_data['region']} "
                f"({report_data['consumer_category']}, PF={report_data['power_factor']})",
                9,
                "bold",
            ),
            (
                "Note: kWh and peak kW are primary results; "
                "INR figures are illustrative (CU-BEMS is Bangkok).",
                8.5,
                "normal",
            ),
            (f"Setpoint assumption: {report_data['setpoint_citation']}", 8.5, "normal"),
            ("", 9, "normal"),
            ("Summary Metrics", 12, "bold"),
            (f"  Recorded Energy: {sav.get('recorded_kwh', 0.0):,.2f} kWh", 10, "normal"),
            (f"  Recorded Peak Power: {sav.get('recorded_peak_kw', 0.0):,.2f} kW", 10, "normal"),
            (
                f"  Natural Alerts (Total / Waste): "
                f"{report_data['total_alerts']} / {report_data['waste_alerts']}",
                10,
                "normal",
            ),
            (
                f"  Operator Actions: Approved/Auto={dec['approved'] + dec['auto_executed']}, "
                f"Rejected={dec['rejected']}, Expected={dec['marked_expected']}, "
                f"Undone={dec['undone']}, Unreviewed={dec['unreviewed']}",
                10,
                "normal",
            ),
            ("", 9, "normal"),
            ("Savings Ranges (Natural Waste Only, With Rebound)", 12, "bold"),
        ]
        for label in ("100%", "50%", "25%"):
            s = scens.get(label, {})
            lines.append(
                (
                    f"  {label} acceptance: {s.get('saved_kwh', 0.0):.2f} kWh saved "
                    f"({s.get('saved_pct', 0.0):.2f}%), Peak "
                    f"{s.get('with_action_peak_kw', 0.0):.2f} kW "
                    f"(-{s.get('peak_kw_reduction', 0.0):.2f} kW), "
                    f"Illustrative INR {s.get('estimated_bill_savings', 0.0):,.2f}",
                    9.5,
                    "normal",
                )
            )
        lines.append(("", 9, "normal"))
        lines.append(("Top Wasted Zones", 12, "bold"))
        if top_zones.empty:
            lines.append(("  No natural waste zones recorded.", 9.5, "normal"))
        else:
            for _, r in top_zones.head(6).iterrows():
                lines.append(
                    (
                        f"  {r['zone']}: {r['wasted_hours']:.2f} hrs, "
                        f"{r['excess_kwh']:.2f} kWh excess",
                        9.5,
                        "normal",
                    )
                )
        y = 0.95
        for text, size, weight in lines:
            ax.text(
                0.05, y, text, fontsize=size, fontweight=weight, va="top", transform=ax.transAxes
            )
            y -= 0.032 if text else 0.018
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Page 2: Top Wasted Loads Bar Chart
        fig2, ax2 = plt.subplots(figsize=(8.5, 5.5))
        if not top_loads.empty:
            sub = top_loads.head(10).iloc[::-1]
            ax2.barh(sub["load_id"], sub["excess_kwh"], color="#d97706")
            ax2.set_xlabel("Estimated Excess Energy (kWh)")
            ax2.set_title("Top Wasted Loads (Natural Waste Alerts)")
            ax2.grid(axis="x", alpha=0.3)
        else:
            ax2.text(0.5, 0.5, "No natural waste loads flagged in window", ha="center", va="center")
            ax2.axis("off")
        pdf.savefig(fig2, bbox_inches="tight")
        plt.close(fig2)

    return dest
