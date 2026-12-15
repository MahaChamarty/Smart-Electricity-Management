"""Generate validation/test daily CSV and per-day inspection plots (M4 Item 2).

Clean days are defined strictly from data quality facts (absence of building-wide
outages, low missingness, no obvious sensor flat-lines or human fault override) —
NEVER chosen using anomaly detector outputs.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from emgmt.data.quality import FLAG_MISSING, FLAG_OK, FLAG_SUSPECT  # noqa: E402
from emgmt.data.splits import apply_split_from_bounds, load_split_config  # noqa: E402

PROC_DIR = ROOT_DIR / "data" / "processed"
REPORTS_DIR = ROOT_DIR / "reports"
DAYS_FIG_DIR = REPORTS_DIR / "figures" / "days"


def build_val_test_days_table(
    loads_df: pd.DataFrame,
    split_bounds: dict[str, object],
    existing_csv: Path | None = None,
) -> pd.DataFrame:
    """Summarize each validation and test day using raw quality facts only."""
    df = loads_df.copy()
    df["split"] = apply_split_from_bounds(df["bin_end"], split_bounds)
    vt = df[df["split"].isin(["val", "test"])].copy()
    vt["date"] = vt["bin_end"].dt.date
    vt["hour"] = vt["bin_end"].dt.hour

    # Check human override from existing CSV if user has marked any days faulty
    human_faulty_dates: set[str] = set()
    if existing_csv is not None and existing_csv.exists():
        prev = pd.read_csv(existing_csv)
        if "human_marked_faulty" in prev.columns:
            marked = prev[prev["human_marked_faulty"].fillna(False).astype(bool)]
            human_faulty_dates = set(marked["date"].astype(str))

    rows = []
    for date_val, grp in vt.groupby("date", sort=True):
        split_name = str(grp["split"].iloc[0])
        n_cells = len(grp)
        outage_bins = int(grp.groupby("bin_end")["is_outage"].max().sum())
        suspect_cells = int((grp["quality_flag"].astype(str) == FLAG_SUSPECT).sum())
        missing_cells = int((grp["quality_flag"].astype(str) == FLAG_MISSING).sum())
        ok_grp = grp[grp["quality_flag"].astype(str) == FLAG_OK]

        per_bin_total = ok_grp.groupby("bin_end")["mean_power_w"].sum()
        per_bin_energy_wh = ok_grp.groupby("bin_end")["energy_wh"].sum()
        total_kwh = float(per_bin_energy_wh.sum() / 1000.0)
        peak_kw = float(per_bin_total.max() / 1000.0) if not per_bin_total.empty else 0.0

        after_bins = ok_grp[(ok_grp["hour"] >= 21) | (ok_grp["hour"] < 6)]
        after_per_bin = after_bins.groupby("bin_end")["mean_power_w"].sum()
        after_mean_kw = (
            float(after_per_bin.mean() / 1000.0) if not after_per_bin.empty else 0.0
        )

        # Whole-day flatline / data-quality check (never uses detector scores):
        suspect_pct = 100.0 * suspect_cells / max(n_cells, 1)
        missing_pct = 100.0 * missing_cells / max(n_cells, 1)
        low_energy_flat = total_kwh < 100.0  # building essentially dead/unrecorded
        human_faulty = str(date_val) in human_faulty_dates

        reasons: list[str] = []
        if outage_bins > 0:
            reasons.append(f"outage_bins={outage_bins}")
        if suspect_pct > 15.0:
            reasons.append(f"high_suspect_or_flatline={suspect_pct:.1f}%")
        if missing_pct > 25.0:
            reasons.append(f"high_missing={missing_pct:.1f}%")
        if low_energy_flat:
            reasons.append("whole_day_flat_or_zero")
        if human_faulty:
            reasons.append("human_marked_faulty")

        is_clean = len(reasons) == 0
        rows.append(
            {
                "date": str(date_val),
                "split": split_name,
                "day_of_week": int(pd.Timestamp(date_val).day_of_week),
                "total_energy_kwh": round(total_kwh, 2),
                "peak_kw": round(peak_kw, 2),
                "after_hours_mean_kw": round(after_mean_kw, 2),
                "outage_bin_count": outage_bins,
                "suspect_pct": round(suspect_pct, 2),
                "missing_pct": round(missing_pct, 2),
                "human_marked_faulty": human_faulty,
                "is_clean": is_clean,
                "exclusion_reason": "; ".join(reasons),
            }
        )

    return pd.DataFrame(rows)


def plot_val_test_days(
    loads_df: pd.DataFrame,
    days_df: pd.DataFrame,
    out_dir: Path,
) -> int:
    """Save one daily building-total kW plot per validation/test day for eye review."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ok = loads_df[loads_df["quality_flag"].astype(str) == FLAG_OK].copy()
    daily_series = (
        ok.groupby("bin_end", as_index=False)["mean_power_w"]
        .sum()
        .sort_values("bin_end")
    )
    daily_series["date"] = daily_series["bin_end"].dt.date.astype(str)
    meta_by_date = days_df.set_index("date").to_dict(orient="index")

    count = 0
    for date_str, grp in daily_series.groupby("date", sort=True):
        if date_str not in meta_by_date:
            continue
        info = meta_by_date[date_str]
        fig, ax = plt.subplots(figsize=(8.0, 2.8))
        ax.plot(
            grp["bin_end"].dt.hour + grp["bin_end"].dt.minute / 60.0,
            grp["mean_power_w"] / 1000.0,
            color="#1f77b4" if info["is_clean"] else "#d62728",
            linewidth=1.4,
        )
        status = "CLEAN" if info["is_clean"] else f"NOT CLEAN ({info['exclusion_reason']})"
        ax.set_title(
            f"{date_str} [{info['split']}] — {status} | "
            f"{info['total_energy_kwh']:.0f} kWh, peak {info['peak_kw']:.0f} kW",
            fontsize=9,
        )
        ax.set_xlim(0, 24)
        ax.set_xlabel("Hour of Day", fontsize=8)
        ax.set_ylabel("Power (kW)", fontsize=8)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / f"{date_str}.png", dpi=90)
        plt.close(fig)
        count += 1
    return count


def main() -> int:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    split_bounds = load_split_config(ROOT_DIR / "config" / "split.json")["cu_bems"]
    loads_df = pd.read_parquet(
        PROC_DIR / "cubems_15min_loads.parquet",
        columns=["bin_end", "load_id", "mean_power_w", "energy_wh", "quality_flag", "is_outage"],
    )
    csv_path = REPORTS_DIR / "val_test_days.csv"
    days_df = build_val_test_days_table(loads_df, split_bounds, existing_csv=csv_path)
    days_df.to_csv(csv_path, index=False)
    n_plots = plot_val_test_days(loads_df, days_df, DAYS_FIG_DIR)

    val_clean = int(days_df[(days_df["split"] == "val") & days_df["is_clean"]].shape[0])
    test_clean = int(days_df[(days_df["split"] == "test") & days_df["is_clean"]].shape[0])
    print(
        f"Saved {len(days_df)} days to {csv_path.relative_to(ROOT_DIR)} "
        f"(val_clean={val_clean}, test_clean={test_clean}) and {n_plots} daily plots."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
