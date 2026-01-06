#!/usr/bin/env python3
"""
Generate the 6 First Experiments figures from experiment_results.csv.

Expected input CSV columns:
Dataset,K,DT,Specialized,Math_Type,Sqrt,Compiler_Flags,Median_Time_s,IQR,Accuracy
"""

from __future__ import annotations
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


BASELINE_DESC = "(-O1, K=3, non-specialized, sqrt)"


def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {
        "Dataset","K","DT","Specialized","Math_Type","Sqrt",
        "Compiler_Flags","Median_Time_s","IQR","Accuracy"
    }
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Missing required columns: {sorted(missing)}")
    return df


def compute_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Baseline per dataset:
      -O1, K=3, DT=1, SPECIALIZED=0, USE_SQRT=1, MATH_TYPE=1, Compiler_Flags == "-O1"
    Returns a DataFrame indexed by Dataset with baseline time and accuracy.
    """
    m = (
        (df["K"] == 3) &
        (df["DT"] == 1) &
        (df["Specialized"] == 0) &
        (df["Sqrt"] == 1) &
        (df["Math_Type"] == 1) &
        (df["Compiler_Flags"].astype(str).str.strip() == "-O1")
    )
    base = df.loc[m, ["Dataset","Median_Time_s","Accuracy"]].copy()
    if base.empty:
        raise SystemExit("Baseline not found. Check that the baseline config exists in the CSV.")
    # ensure one row per dataset
    base = base.drop_duplicates(subset=["Dataset"]).set_index("Dataset").sort_index()
    if base.index.duplicated().any():
        raise SystemExit("Multiple baseline rows per dataset found. Please deduplicate baseline definition.")
    base = base.rename(columns={"Median_Time_s":"Baseline_Time_s","Accuracy":"Baseline_Acc"})
    return base


def add_speedup(df: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    out = df.merge(baseline, left_on="Dataset", right_index=True, how="left")
    if out["Baseline_Time_s"].isna().any():
        missing = out.loc[out["Baseline_Time_s"].isna(), "Dataset"].unique()
        raise SystemExit(f"Missing baseline for dataset(s): {missing}")
    out["Speedup"] = out["Baseline_Time_s"] / out["Median_Time_s"]
    return out


def save_speedup_hist(df: pd.DataFrame, dataset: str, out_png: Path) -> None:
    d = df[df["Dataset"] == dataset]
    plt.figure(figsize=(14, 8))
    plt.hist(d["Speedup"], bins=40)
    plt.title(f"{dataset}: Speedup distribution across all configurations")
    plt.xlabel(f"Speedup vs baseline {BASELINE_DESC}")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_png, dpi=100)
    plt.close()


def save_acc_vs_time(df: pd.DataFrame, dataset: str, out_png: Path) -> None:
    d = df[df["Dataset"] == dataset]
    base_acc = float(d["Baseline_Acc"].iloc[0])
    plt.figure(figsize=(12, 9))
    plt.scatter(d["Median_Time_s"], d["Accuracy"], alpha=0.5)
    plt.axhline(base_acc, linestyle="--")
    plt.title(f"{dataset}: Accuracy vs runtime across configurations")
    plt.xlabel("Median time (s)")
    plt.ylabel("Accuracy (%)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=100)
    plt.close()


def save_topflags_bar(df: pd.DataFrame, dataset: str, out_png: Path, top_n: int = 12) -> None:
    """
    "Top compiler flag speedups" computed on the *baseline code variant*:
      K=3, DT=1, SPECIALIZED=0, USE_SQRT=1, MATH_TYPE=1,
    then keep only rows with accuracy >= baseline accuracy, and rank Compiler_Flags by speedup.
    """
    m_variant = (
        (df["Dataset"] == dataset) &
        (df["K"] == 3) &
        (df["DT"] == 1) &
        (df["Specialized"] == 0) &
        (df["Sqrt"] == 1) &
        (df["Math_Type"] == 1)
    )
    d = df.loc[m_variant].copy()
    if d.empty:
        raise SystemExit(f"No baseline-variant rows found for dataset={dataset}.")
    base_acc = float(d["Baseline_Acc"].iloc[0])
    d = d[d["Accuracy"] >= base_acc - 1e-9]
    if d.empty:
        raise SystemExit(f"No rows with Accuracy >= baseline for dataset={dataset} in baseline variant.")
    # Rank by speedup (already computed vs the -O1 baseline time)
    top = d.sort_values("Speedup", ascending=False).head(top_n)
    labels = top["Compiler_Flags"].astype(str).tolist()
    vals = top["Speedup"].tolist()

    plt.figure(figsize=(20, 6))
    plt.bar(range(len(vals)), vals)
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
    plt.ylabel("Speedup vs baseline (-O1)")
    plt.title(f"{dataset}: Top compiler flag speedups (acc ≥ baseline)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=100)
    plt.close()


def main() -> None:
    in_csv = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("experiment_results.csv")
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_csv(in_csv)
    baseline = compute_baseline(df)
    df = add_speedup(df, baseline)

    # 1–2) Speedup histograms
    save_speedup_hist(df, "WISDM", out_dir / "firstexp_wisdm_speedup_hist.png")
    save_speedup_hist(df, "PAMAP2", out_dir / "firstexp_pamap2_speedup_hist.png")

    # 3–4) Accuracy vs time scatter
    save_acc_vs_time(df, "WISDM", out_dir / "firstexp_wisdm_acc_vs_time.png")
    save_acc_vs_time(df, "PAMAP2", out_dir / "firstexp_pamap2_acc_vs_time.png")

    # 5–6) Top compiler flags (baseline code variant only)
    save_topflags_bar(df, "WISDM", out_dir / "firstexp_wisdm_topflags_speedup_acc.png")
    save_topflags_bar(df, "PAMAP2", out_dir / "firstexp_pamap2_topflags_speedup_acc.png")

    print(f"Wrote figures to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
