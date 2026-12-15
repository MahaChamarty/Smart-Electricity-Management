"""Budget & peak kW tracker comparing test days strictly against earlier training baseline."""

from __future__ import annotations

from typing import Any

import pandas as pd

from emgmt.config import TariffConfig
from emgmt.savings.calculator import _monthly_bill_components
from emgmt.units import power_w_to_energy_wh, w_to_kw, wh_to_kwh


def _normalize_building_bins(
    df: pd.DataFrame,
    time_col: str,
    power_col: str,
    bin_minutes: int,
) -> pd.DataFrame:
    work = df.copy()
    work["sim_timestamp"] = pd.to_datetime(work[time_col])
    work["_w"] = pd.to_numeric(work[power_col], errors="coerce").fillna(0.0)
    work["_kwh"] = wh_to_kwh(power_w_to_energy_wh(work["_w"], bin_minutes=bin_minutes))
    bldg = work.groupby("sim_timestamp", as_index=False).agg(
        power_w=("_w", "sum"),
        energy_kwh=("_kwh", "sum"),
    )
    bldg["date_str"] = bldg["sim_timestamp"].dt.date.astype(str)
    bldg["month_key"] = bldg["sim_timestamp"].dt.strftime("%Y-%m")
    return bldg.sort_values("sim_timestamp")


def compute_training_baseline(
    train_df: pd.DataFrame,
    tariff: TariffConfig,
    bin_minutes: int = 15,
    time_col: str = "bin_end",
    power_col: str = "mean_power_w",
) -> dict[str, Any]:
    """Compute baseline daily/monthly energy, peak kW, and bill from earlier training days only."""
    if "split" in train_df.columns:
        non_train = train_df[train_df["split"].astype(str) != "train"]
        if not non_train.empty:
            raise ValueError(
                "Training baseline must use strictly 'split == train' rows (never test/val days)."
            )
    if train_df.empty:
        return {
            "source_period": "empty",
            "n_days": 0,
            "mean_daily_kwh": 0.0,
            "monthly_equiv_kwh": 0.0,
            "peak_kw": 0.0,
            "mean_monthly_bill": 0.0,
        }

    bldg = _normalize_building_bins(
        train_df, time_col=time_col, power_col=power_col, bin_minutes=bin_minutes
    )
    daily = bldg.groupby("date_str", as_index=False).agg(
        daily_kwh=("energy_kwh", "sum"),
        daily_peak_w=("power_w", "max"),
    )
    n_days = max(1, len(daily))
    mean_daily_kwh = float(daily["daily_kwh"].mean())
    peak_kw = float(w_to_kw(bldg["power_w"].max()))

    monthly_bills = []
    for _, grp in bldg.groupby("month_key"):
        comp = _monthly_bill_components(grp, "energy_kwh", "power_w", tariff)
        monthly_bills.append(comp["total_bill"])
    mean_monthly_bill = float(sum(monthly_bills) / max(1, len(monthly_bills)))

    return {
        "source_period": f"{bldg['date_str'].min()} to {bldg['date_str'].max()}",
        "train_start": str(bldg["sim_timestamp"].min().isoformat()),
        "train_end": str(bldg["sim_timestamp"].max().isoformat()),
        "n_days": n_days,
        "mean_daily_kwh": round(mean_daily_kwh, 2),
        "monthly_equiv_kwh": round(mean_daily_kwh * 30.0, 2),
        "peak_kw": round(peak_kw, 2),
        "mean_monthly_bill": round(mean_monthly_bill, 2),
        "region": tariff.region,
        "consumer_category": tariff.consumer_category,
    }


def evaluate_test_budget_and_peak(
    test_df: pd.DataFrame,
    train_baseline: dict[str, Any],
    tariff: TariffConfig,
    bin_minutes: int = 15,
    time_col: str = "bin_end",
    power_col: str = "mean_power_w",
) -> dict[str, Any]:
    """Compare held-out test days' cost and peak kW against the earlier training baseline."""
    if test_df.empty:
        return {
            "test_period": "empty",
            "n_test_days": 0,
            "daily_table": pd.DataFrame(),
            "monthly_table": pd.DataFrame(),
            "test_mean_daily_kwh": 0.0,
            "test_peak_kw": 0.0,
            "test_total_bill": 0.0,
            "baseline_mean_daily_kwh": train_baseline.get("mean_daily_kwh", 0.0),
            "baseline_peak_kw": train_baseline.get("peak_kw", 0.0),
            "daily_kwh_vs_baseline_pct": 0.0,
            "peak_kw_vs_baseline_pct": 0.0,
        }

    bldg = _normalize_building_bins(
        test_df, time_col=time_col, power_col=power_col, bin_minutes=bin_minutes
    )

    # Guard strict chronological separation from training baseline
    train_end = train_baseline.get("train_end")
    if train_end is not None and str(train_end):
        if pd.Timestamp(bldg["sim_timestamp"].min()) < pd.Timestamp(train_end):
            raise ValueError(
                "Test budget overlaps with training baseline window; keep splits disjoint."
            )

    daily = bldg.groupby("date_str", as_index=False).agg(
        daily_kwh=("energy_kwh", "sum"),
        daily_peak_w=("power_w", "max"),
    )
    daily["daily_peak_kw"] = daily["daily_peak_w"].map(w_to_kw).round(2)
    daily["baseline_daily_kwh"] = train_baseline.get("mean_daily_kwh", 0.0)
    daily["baseline_peak_kw"] = train_baseline.get("peak_kw", 0.0)
    daily["variance_kwh"] = (daily["daily_kwh"] - daily["baseline_daily_kwh"]).round(2)

    monthly_rows: list[dict[str, Any]] = []
    for month_key, grp in bldg.groupby("month_key"):
        comp = _monthly_bill_components(grp, "energy_kwh", "power_w", tariff)
        monthly_rows.append(
            {
                "month": month_key,
                "days": int(grp["date_str"].nunique()),
                "total_kwh": round(float(grp["energy_kwh"].sum()), 2),
                "peak_kw": comp["peak_kw"],
                "energy_cost": comp["energy_cost"],
                "demand_cost": comp["demand_cost"],
                "fixed_cost": comp["fixed_cost"],
                "total_bill": comp["total_bill"],
            }
        )
    monthly_df = pd.DataFrame(monthly_rows)
    total_bill = float(monthly_df["total_bill"].sum()) if not monthly_df.empty else 0.0

    test_mean_daily_kwh = float(daily["daily_kwh"].mean())
    test_peak_kw = float(daily["daily_peak_kw"].max())
    base_kwh = float(train_baseline.get("mean_daily_kwh", 0.0))
    base_peak = float(train_baseline.get("peak_kw", 0.0))

    kwh_pct = ((test_mean_daily_kwh - base_kwh) / base_kwh * 100.0) if base_kwh > 0 else 0.0
    peak_pct = ((test_peak_kw - base_peak) / base_peak * 100.0) if base_peak > 0 else 0.0

    return {
        "test_period": f"{bldg['date_str'].min()} to {bldg['date_str'].max()}",
        "n_test_days": int(len(daily)),
        "daily_table": daily,
        "monthly_table": monthly_df,
        "test_mean_daily_kwh": round(test_mean_daily_kwh, 2),
        "test_peak_kw": round(test_peak_kw, 2),
        "test_total_bill": round(total_bill, 2),
        "baseline_mean_daily_kwh": round(base_kwh, 2),
        "baseline_peak_kw": round(base_peak, 2),
        "daily_kwh_vs_baseline_pct": round(kwh_pct, 2),
        "peak_kw_vs_baseline_pct": round(peak_pct, 2),
        "region": tariff.region,
        "consumer_category": tariff.consumer_category,
        "power_factor_assumption": tariff.power_factor_assumption,
    }
