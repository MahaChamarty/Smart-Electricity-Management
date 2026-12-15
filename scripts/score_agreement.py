"""Score inter-rater agreement (Cohen's kappa) between two filled blind review CSV sheets."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix

VALID_LABELS = ("clean", "unusual_but_plausible", "waste")


def compute_agreement(sheet_a_path: Path, sheet_b_path: Path) -> dict[str, object]:
    """Load two filled review sheets and compute Cohen's kappa and confusion matrix."""
    df_a = pd.read_csv(sheet_a_path)
    df_b = pd.read_csv(sheet_b_path)

    for name, df in (("Reviewer A", df_a), ("Reviewer B", df_b)):
        if "sample_id" not in df.columns or "human_label" not in df.columns:
            raise ValueError(f"{name} sheet must contain 'sample_id' and 'human_label' columns")

    merged = df_a[["sample_id", "human_label"]].merge(
        df_b[["sample_id", "human_label"]],
        on="sample_id",
        suffixes=("_a", "_b"),
    )
    merged["human_label_a"] = merged["human_label_a"].astype(str).str.strip().str.lower()
    merged["human_label_b"] = merged["human_label_b"].astype(str).str.strip().str.lower()

    valid = merged[
        merged["human_label_a"].isin(VALID_LABELS) & merged["human_label_b"].isin(VALID_LABELS)
    ].copy()
    if valid.empty:
        raise ValueError(
            "No rows with valid labels ('clean', 'unusual_but_plausible', 'waste') in both sheets."
        )

    y_a = valid["human_label_a"]
    y_b = valid["human_label_b"]
    kappa = float(cohen_kappa_score(y_a, y_b, labels=list(VALID_LABELS)))
    pct_agree = float((y_a == y_b).mean())
    cm = confusion_matrix(y_a, y_b, labels=list(VALID_LABELS))
    report = classification_report(y_a, y_b, labels=list(VALID_LABELS), zero_division=0)

    return {
        "n_paired_valid": int(len(valid)),
        "cohen_kappa": round(kappa, 4),
        "percent_agreement": round(100.0 * pct_agree, 2),
        "labels": list(VALID_LABELS),
        "confusion_matrix": cm.tolist(),
        "report": report,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute Cohen's kappa between two review CSVs")
    parser.add_argument("sheet_a", type=Path, help="Filled CSV from Reviewer A")
    parser.add_argument("sheet_b", type=Path, help="Filled CSV from Reviewer B")
    args = parser.parse_args()

    res = compute_agreement(args.sheet_a, args.sheet_b)
    print(f"Paired valid samples : {res['n_paired_valid']}")
    print(f"Percent agreement    : {res['percent_agreement']}%")
    print(f"Cohen's kappa        : {res['cohen_kappa']}")
    print("\nConfusion Matrix (rows=A, cols=B) for", res["labels"])
    print(res["confusion_matrix"])
    print("\nDetailed breakdown:\n", res["report"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
