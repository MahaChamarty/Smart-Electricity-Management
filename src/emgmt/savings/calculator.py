"""Savings calculator comparing untouched recorded vs simulated 'with action' streams (M5 Item 8).

Setpoint-change savings citation:
    +2 degC cooling setpoint setback assumes 12% power reduction (~6% per degC) per
    US DOE / ASHRAE commercial thermostat setback rule of thumb
    (https://www.energy.gov/energysaver/programmable-thermostats).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from emgmt.config import TariffConfig
from emgmt.units import power_w_to_energy_wh, w_to_kw, wh_to_kwh

SETPOINT_CITATION = (
    "+2 degC cooling setback assumes 12% power reduction (~6% per degC), "
    "citing US DOE / ASHRAE commercial thermostat setback rule of thumb."
)


def _tod_rate_for_hour(hour: int, tariff: TariffConfig) -> float:
    """Resolve Time-of-Day rate (per kWh) for an hour of day, falling back to flat energy_rate."""
    for slot in tariff.time_of_day_rates:
        if slot.start_hour < slot.end_hour:
            if slot.start_hour <= hour < slot.end_hour:
                return float(slot.rate_per_kwh)
        else:
            # Wrap-around overnight window (e.g. 22 -> 6)
            if hour >= slot.start_hour or hour < slot.end_hour:
                return float(slot.rate_per_kwh)
    return float(tariff.energy_rate)


def _monthly_bill_components(
    df_with_kwh: pd.DataFrame,
    energy_col_kwh: str,
    power_col_w: str,
    tariff: TariffConfig,
) -> dict[str, float]:
    """Apply ToD energy rates, monthly fixed charge, and kVA demand charge to monthly totals."""
    if df_with_kwh.empty:
        return {
            "energy_cost": 0.0,
            "demand_cost": 0.0,
            "fixed_cost": 0.0,
            "total_bill": 0.0,
            "peak_kw": 0.0,
        }
    work = df_with_kwh.copy()
    ts = pd.to_datetime(work["sim_timestamp"])
    work["month_key"] = ts.dt.strftime("%Y-%m")
    work["rate"] = ts.dt.hour.map(lambda h: _tod_rate_for_hour(int(h), tariff))
    work["bin_energy_cost"] = work[energy_col_kwh] * work["rate"]

    energy_cost = float(work["bin_energy_cost"].sum())

    # Whole-building simultaneous power per timestamp for monthly peak demand
    bldg_ts = work.groupby(["month_key", "sim_timestamp"], as_index=False)[power_col_w].sum()
    monthly_peaks_kw = bldg_ts.groupby("month_key")[power_col_w].max().map(w_to_kw)
    n_months = max(1, len(monthly_peaks_kw))
    peak_kw = float(monthly_peaks_kw.max()) if not monthly_peaks_kw.empty else 0.0
    demand_cost = float(
        (monthly_peaks_kw / tariff.power_factor_assumption).sum()
        * tariff.demand_charge_per_kva
    )
    fixed_cost = float(n_months * tariff.fixed_charge)
    return {
        "energy_cost": round(energy_cost, 2),
        "demand_cost": round(demand_cost, 2),
        "fixed_cost": round(fixed_cost, 2),
        "total_bill": round(energy_cost + demand_cost + fixed_cost, 2),
        "peak_kw": round(peak_kw, 3),
    }


def compute_savings_report(
    telemetry_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
    tariff: TariffConfig,
    bin_minutes: int = 15,
    response_delay_bins: int = 1,
    rebound_share: float = 0.15,
    acceptance_levels: tuple[float, ...] = (1.0, 0.5, 0.25),
) -> dict[str, Any]:
    """Compare untouched recorded data vs simulated 'with action' across acceptance ranges.

    Rules enforced:
    - Counts ONLY natural 'waste' alerts (never synthetic/injected or unusual_but_plausible).
    - Overlapping alerts on one load count once.
    - Savings start after action + `response_delay_bins`.
    - Applies `rebound_share` where a fraction of saved energy rebounds when loads restart.
    - Converts Wh -> kWh only here; kWh and peak kW are primary results.
    """
    if telemetry_df.empty:
        return {
            "recorded_kwh": 0.0,
            "recorded_peak_kw": 0.0,
            "scenarios": {},
            "region": tariff.region,
            "consumer_category": tariff.consumer_category,
            "power_factor_assumption": tariff.power_factor_assumption,
            "rebound_share": rebound_share,
            "setpoint_assumption": SETPOINT_CITATION,
        }

    tel = telemetry_df.copy()
    tel["ts"] = pd.to_datetime(tel["sim_timestamp"])
    tel["recorded_w"] = pd.to_numeric(tel["recorded_w"], errors="coerce").fillna(0.0)
    tel["simulated_with_action_w"] = pd.to_numeric(
        tel["simulated_with_action_w"], errors="coerce"
    ).fillna(tel["recorded_w"])

    # Filter strictly to natural waste alerts (never injected/synthetic)
    eligible_keys: set[tuple[str, pd.Timestamp]] = set()
    if not alerts_df.empty:
        al = alerts_df.copy()
        if "is_synthetic" in al.columns:
            al = al[~al["is_synthetic"].fillna(False).astype(bool)]
        al = al[
            (al["waste_label"] == "waste")
            & (al["action_eligible"].astype(bool))
        ]
        for _, row in al.iterrows():
            raw_ts = row["sim_timestamp"] if "sim_timestamp" in row else row["timestamp"]
            ts_val = pd.Timestamp(raw_ts)
            eligible_keys.add((str(row["load_id"]), ts_val))

    # Build deduplicated eligibility mask: active on load starting after response_delay_bins
    # from the first waste alert bin on an active stretch
    tel = tel.sort_values(["load_id", "ts"]).reset_index(drop=True)
    delay_td = pd.Timedelta(minutes=response_delay_bins * bin_minutes)

    # Identify bins eligible for savings (overlapping alerts on one load deduplicated!)
    is_waste_bin = np.array(
        [(str(lid), ts_v) in eligible_keys for lid, ts_v in zip(tel["load_id"], tel["ts"])],
        dtype=bool,
    )
    # Also include bins where the simulated stream is strictly below recorded due to an active
    # prior waste action (still skipping initial `response_delay_bins` after episode start)
    sim_diff_arr = ((tel["recorded_w"] - tel["simulated_with_action_w"]) > 1e-6).to_numpy(
        dtype=bool
    )
    load_arr = tel["load_id"].astype(str).tolist()
    ts_arr = tel["ts"].tolist()

    eligible_mask = np.zeros(len(tel), dtype=bool)
    first_alert_by_load: dict[str, pd.Timestamp] = {}
    for i, (lid, ts_v, has_diff, is_wb) in enumerate(
        zip(load_arr, ts_arr, sim_diff_arr, is_waste_bin)
    ):
        if is_wb and lid not in first_alert_by_load:
            first_alert_by_load[lid] = ts_v
        if has_diff:
            start_ts = first_alert_by_load.get(lid, ts_v)
            if ts_v >= (start_ts + delay_td):
                eligible_mask[i] = True
        elif not is_wb:
            first_alert_by_load.pop(lid, None)

    raw_delta_w = np.where(
        eligible_mask,
        np.maximum(0.0, tel["recorded_w"].to_numpy() - tel["simulated_with_action_w"].to_numpy()),
        0.0,
    )
    # Apply rebound share to saved delta (net power reduction)
    net_delta_w = raw_delta_w * (1.0 - float(rebound_share))

    tel["recorded_wh"] = power_w_to_energy_wh(tel["recorded_w"], bin_minutes=bin_minutes)
    tel["recorded_kwh"] = wh_to_kwh(tel["recorded_wh"])
    rec_bill = _monthly_bill_components(tel, "recorded_kwh", "recorded_w", tariff)
    rec_kwh = float(tel["recorded_kwh"].sum())

    scenarios_out: dict[str, dict[str, Any]] = {}
    for acc in acceptance_levels:
        label = f"{int(round(acc * 100))}%"
        adj_w = np.maximum(0.0, tel["recorded_w"].to_numpy() - acc * net_delta_w)
        adj_wh = power_w_to_energy_wh(adj_w, bin_minutes=bin_minutes)
        tel["_tmp_w"] = adj_w
        tel["_tmp_kwh"] = wh_to_kwh(adj_wh)

        act_bill = _monthly_bill_components(tel, "_tmp_kwh", "_tmp_w", tariff)
        act_kwh = float(tel["_tmp_kwh"].sum())
        saved_kwh = rec_kwh - act_kwh
        peak_kw_saved = rec_bill["peak_kw"] - act_bill["peak_kw"]

        scenarios_out[label] = {
            "acceptance": acc,
            "with_action_kwh": round(act_kwh, 3),
            "saved_kwh": round(saved_kwh, 3),
            "saved_pct": round(100.0 * saved_kwh / max(rec_kwh, 1e-9), 2),
            "with_action_peak_kw": act_bill["peak_kw"],
            "peak_kw_reduction": round(peak_kw_saved, 3),
            "with_action_bill": act_bill["total_bill"],
            "estimated_bill_savings": round(rec_bill["total_bill"] - act_bill["total_bill"], 2),
        }

    return {
        "recorded_kwh": round(rec_kwh, 3),
        "recorded_peak_kw": rec_bill["peak_kw"],
        "recorded_bill": rec_bill,
        "scenarios": scenarios_out,
        "natural_waste_alert_bins": int(len(eligible_keys)),
        "response_delay_bins": response_delay_bins,
        "rebound_share": rebound_share,
        "region": tariff.region,
        "consumer_category": tariff.consumer_category,
        "power_factor_assumption": tariff.power_factor_assumption,
        "setpoint_assumption": SETPOINT_CITATION,
        "honesty_note": (
            "Illustrative currency figures (CU-BEMS is a Bangkok building); "
            "kWh and peak kW are primary results; no extrapolation beyond recorded period."
        ),
    }
