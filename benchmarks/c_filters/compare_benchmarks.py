#!/usr/bin/env python3
"""
Compare Python and C filter benchmark results.

Reads both Python (benchmark_results.csv) and C (c_benchmark_results.csv)
benchmark CSVs and produces:
  1. Side-by-side bar chart (Python vs C per filter)
  2. Speedup ratio table
  3. Combined comparison CSV

Usage:
    python3 compare_benchmarks.py \
        --python-csv ../python_filters/benchmark_results.csv \
        --c-csv build/c_benchmark_results.csv \
        --output-dir .
"""

import argparse
import csv
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_results(csv_path):
    """Load benchmark results CSV into a DataFrame."""
    df = pd.read_csv(csv_path)
    return df


def main():
    parser = argparse.ArgumentParser(
        description="Compare Python vs C filter benchmark results")
    parser.add_argument("--python-csv", type=str, required=True,
                        help="Path to Python benchmark_results.csv")
    parser.add_argument("--c-csv", type=str, required=True,
                        help="Path to C c_benchmark_results.csv")
    parser.add_argument("--output-dir", type=str, default=".",
                        help="Output directory for plots and CSV")
    parser.add_argument("--primary-n", type=int, default=128,
                        help="Primary signal length to compare (default: 128)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    py_df = load_results(args.python_csv)
    c_df = load_results(args.c_csv)

    N = args.primary_n

    # Filter to primary N
    py_n = py_df[py_df["N"] == N].copy()
    c_n = c_df[c_df["N"] == N].copy()

    if py_n.empty or c_n.empty:
        print(f"ERROR: No data found for N={N}")
        sys.exit(1)

    # Merge on filter name
    merged = pd.merge(
        py_n[["filter_name", "wall_median_us"]],
        c_n[["filter_name", "wall_median_us"]],
        on="filter_name",
        suffixes=("_python", "_c"),
        how="inner",
    )

    if merged.empty:
        print("ERROR: No matching filters found between Python and C results")
        sys.exit(1)

    # Compute speedup
    merged["speedup"] = merged["wall_median_us_python"] / merged["wall_median_us_c"]
    merged = merged.sort_values("wall_median_us_python")

    # Print summary table
    print(f"\n{'='*80}")
    print(f"  Python vs C Filter Benchmark Comparison (N={N})")
    print(f"{'='*80}")
    print(f"  {'Filter':<25s} {'Python(µs)':>12s} {'C(µs)':>12s} {'Speedup':>10s}")
    print("  " + "-" * 60)

    for _, row in merged.iterrows():
        print(f"  {row['filter_name']:<25s} "
              f"{row['wall_median_us_python']:>12.2f} "
              f"{row['wall_median_us_c']:>12.2f} "
              f"{row['speedup']:>9.1f}×")

    avg_speedup = merged["speedup"].mean()
    med_speedup = merged["speedup"].median()
    print(f"\n  Average speedup: {avg_speedup:.1f}×")
    print(f"  Median speedup:  {med_speedup:.1f}×")

    # Save comparison CSV
    csv_path = os.path.join(args.output_dir, "python_vs_c_comparison.csv")
    merged.to_csv(csv_path, index=False)
    print(f"\nComparison CSV saved to {csv_path}")

    # Plot: side-by-side bar chart
    fig, ax = plt.subplots(figsize=(16, 10))

    names = merged["filter_name"].tolist()
    py_vals = merged["wall_median_us_python"].tolist()
    c_vals = merged["wall_median_us_c"].tolist()
    speedups = merged["speedup"].tolist()

    y_pos = np.arange(len(names))
    bar_h = 0.35

    bars_py = ax.barh(y_pos - bar_h / 2, py_vals, bar_h,
                      label="Python (NumPy/SciPy)", color="#4C72B0",
                      edgecolor="k", linewidth=0.4, zorder=3)
    bars_c = ax.barh(y_pos + bar_h / 2, c_vals, bar_h,
                     label="C (libfilters)", color="#DD8452",
                     edgecolor="k", linewidth=0.4, zorder=3)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9.5)
    ax.set_xlabel("Median Wall-Clock Time (µs)")
    ax.set_title(
        f"Python vs C Filter Performance (N={N})",
        fontweight="bold", pad=12)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.grid(axis="x", alpha=0.25, linestyle="--")

    # Speedup annotations
    for y, sp in zip(y_pos, speedups):
        ax.text(max(py_vals) * 1.5, y,
                f"{sp:.0f}×", va="center", fontsize=9, fontweight="bold",
                color="#2ca02c" if sp > 10 else "#666")

    ax.legend(loc="lower right", fontsize=10)
    fig.tight_layout()

    plot_path = os.path.join(args.output_dir, "python_vs_c_comparison.png")
    fig.savefig(plot_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Comparison plot saved to {plot_path}")

    # Plot: speedup bar chart
    fig2, ax2 = plt.subplots(figsize=(14, 9))
    merged_sorted = merged.sort_values("speedup", ascending=True)

    names_sp = merged_sorted["filter_name"].tolist()
    sp_vals = merged_sorted["speedup"].tolist()

    y_pos2 = np.arange(len(names_sp))
    colors = ["#2ca02c" if s > 10 else "#4C72B0" if s > 1 else "#d62728"
              for s in sp_vals]

    ax2.barh(y_pos2, sp_vals, 0.6, color=colors, edgecolor="k",
             linewidth=0.4, zorder=3)
    ax2.axvline(x=1, color="k", linewidth=1.5, linestyle="--", zorder=5)
    ax2.set_yticks(y_pos2)
    ax2.set_yticklabels(names_sp, fontsize=10)
    ax2.set_xlabel("Speedup (C vs Python)")
    ax2.set_title(
        f"C Implementation Speedup Over Python (N={N})",
        fontweight="bold", pad=12)
    ax2.grid(axis="x", alpha=0.25, linestyle="--")

    for y, val in zip(y_pos2, sp_vals):
        ax2.text(val + max(sp_vals) * 0.02, y,
                 f"{val:.1f}×", va="center", fontsize=9.5)

    fig2.tight_layout()
    plot2_path = os.path.join(args.output_dir, "speedup_comparison.png")
    fig2.savefig(plot2_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig2)
    print(f"Speedup plot saved to {plot2_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
