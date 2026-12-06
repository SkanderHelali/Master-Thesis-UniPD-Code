#!/usr/bin/env python3
"""
Empirical computational load benchmark for the filtering strategies.

Measures the ACTUAL computational cost of each signal filter used in the
sensor fingerprinting pipeline through direct empirical measurement.

No theoretical assumptions and no estimated FLOPs: every number reported
is measured on running code.

Measurements:
  1. Wall-clock time       (time.perf_counter_ns, nanosecond resolution)
  2. CPU process time      (time.process_time_ns, excludes sleep/IO)
  3. Peak memory delta     (tracemalloc, bytes allocated during filter)
  4. Throughput            (samples processed per second)

Statistical rigour:
  - Each filter is run N_REPEATS times (default: 1000)
  - A warmup phase (50 runs) is performed first to stabilise caches
  - Reported: median, mean, std, min, max, IQR (Q1, Q3)
  - Median is the primary metric (robust to GC/OS jitter)

Test signals:
  - Synthetic random walk (mimics detrended pressure sensor noise)
  - Multiple signal lengths tested: 64, 128, 256, 512, 1024

System information is captured and embedded in all outputs.

Usage:
    python benchmark_filters.py                    # Full benchmark
    python benchmark_filters.py --repeats 500      # Fewer repetitions
    python benchmark_filters.py --signal-lengths 128 1024  # Specific lengths

Outputs:
    benchmark_results.csv       Machine-readable results
    benchmark_summary.csv       Condensed summary (median times, ranks)
    benchmark_comparison.png    Bar chart comparing filters
    benchmark_scaling.png       Timing vs signal length
    benchmark_system_info.txt   System specifications
"""

import argparse
import csv
import gc
import json
import os
import platform
import subprocess
import sys
import time
import tracemalloc

import numpy as np
import pandas as pd
from scipy.signal import (
    butter,
    filtfilt,
    medfilt,
    savgol_filter,
    welch,
    wiener as scipy_wiener,
)
import pywt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Filter definitions (the evaluation pipeline's EVAL_FILTERS)
EVAL_FILTERS = [
    {"name": "Original",              "method": None},
    {"name": "MovingAvg_W5",          "method": "moving_average",       "window_size": 5},
    {"name": "MovingAvg_W10",         "method": "moving_average",       "window_size": 10},
    {"name": "Gaussian_Sigma0.5",     "method": "gaussian_noise",       "sigma": 0.5},
    {"name": "Gaussian_Sigma1.0",     "method": "gaussian_noise",       "sigma": 1.0},
    {"name": "Gaussian_Sigma2.0",     "method": "gaussian_noise",       "sigma": 2.0},
    {"name": "Wavelet_Denoise",       "method": "wavelet_denoise",      "wavelet": "db4", "level": 4},
    {"name": "Wavelet_Notch_d1",      "method": "wavelet_d1_notch",     "wavelet": "db4", "level": 4},
    {"name": "Wavelet_Notch_Naive",   "method": "wavelet_notch",        "wavelet": "db4", "level": 4},
    {"name": "Butterworth_LP_0.3",    "method": "butterworth_lowpass",   "cutoff": 0.3, "order": 4},
    {"name": "Butterworth_LP_0.1",    "method": "butterworth_lowpass",   "cutoff": 0.1, "order": 2},
    {"name": "Butterworth_HP_0.5",    "method": "butterworth_highpass",  "cutoff": 0.5, "order": 2},
    {"name": "Median_K5",             "method": "median",               "kernel_size": 5},
    {"name": "Median_K11",            "method": "median",               "kernel_size": 11},
    {"name": "SavGol_W11_P3",         "method": "savgol",               "window_length": 11, "polyorder": 3},
    {"name": "SavGol_W21_P3",         "method": "savgol",               "window_length": 21, "polyorder": 3},
    {"name": "Wiener_K3",             "method": "wiener",               "mysize": 3},
    {"name": "Quantization_P1",       "method": "quantize",             "precision": 1},
]

# Category labels for plotting
CATEGORY_MAP = {
    None:                   "No-op",
    "moving_average":       "Smoothing",
    "gaussian_noise":       "Noise Injection",
    "wavelet_denoise":      "Wavelet",
    "wavelet_d1_notch":     "Wavelet",
    "wavelet_notch":        "Wavelet",
    "butterworth_lowpass":  "IIR (Butterworth)",
    "butterworth_highpass": "IIR (Butterworth)",
    "median":               "Non-linear",
    "savgol":               "Polynomial",
    "wiener":               "Statistical",
    "quantize":             "Quantization",
}


# Filter execution (SensorFilter.apply of the evaluation pipeline)
class SensorFilter:
    """
    Replica of the evaluation pipeline's SensorFilter class.
    """

    def __init__(self, method="moving_average", **kwargs):
        self.method = method
        self.params = kwargs

    def apply(self, signal):
        signal = np.asarray(signal)

        if self.method == "moving_average":
            window_size = self.params.get("window_size", 5)
            s = pd.Series(signal)
            filtered = s.rolling(window=window_size, center=True, min_periods=1).mean()
            return filtered.values

        elif self.method == "gaussian_noise":
            sigma = self.params.get("sigma", 1.0)
            noise = np.random.normal(0, sigma, size=len(signal))
            return signal + noise

        elif self.method == "wavelet_denoise":
            wavelet = self.params.get("wavelet", "db4")
            level = self.params.get("level", 4)
            coeffs = pywt.wavedec(signal, wavelet, level=level)
            sigma_est = np.median(np.abs(coeffs[-1])) / 0.6745
            threshold = sigma_est * np.sqrt(2 * np.log(len(signal)))
            new_coeffs = [coeffs[0]]
            for i in range(1, len(coeffs)):
                new_coeffs.append(pywt.threshold(coeffs[i], threshold, mode="soft"))
            filtered = pywt.waverec(new_coeffs, wavelet)
            if len(filtered) > len(signal):
                filtered = filtered[: len(signal)]
            return filtered

        elif self.method == "wavelet_d1_notch":
            wavelet = self.params.get("wavelet", "db4")
            level = self.params.get("level", 4)
            coeffs = pywt.wavedec(signal, wavelet, level=level)
            coeffs[-1] = np.zeros_like(coeffs[-1])
            filtered = pywt.waverec(coeffs, wavelet)
            if len(filtered) > len(signal):
                filtered = filtered[: len(signal)]
            return filtered

        elif self.method == "wavelet_notch":
            wavelet = self.params.get("wavelet", "db4")
            level = self.params.get("level", 4)
            coeffs = pywt.wavedec(signal, wavelet, level=level)
            new_coeffs = [coeffs[0]]
            for i in range(1, len(coeffs)):
                new_coeffs.append(np.zeros_like(coeffs[i]))
            filtered = pywt.waverec(new_coeffs, wavelet)
            if len(filtered) > len(signal):
                filtered = filtered[: len(signal)]
            return filtered

        elif self.method == "butterworth_lowpass":
            cutoff = self.params.get("cutoff", 0.1)
            order = self.params.get("order", 2)
            b, a = butter(order, cutoff, btype="low", analog=False)
            filtered = filtfilt(b, a, signal)
            return filtered

        elif self.method == "butterworth_highpass":
            cutoff = self.params.get("cutoff", 0.5)
            order = self.params.get("order", 2)
            b, a = butter(order, cutoff, btype="high", analog=False)
            filtered = filtfilt(b, a, signal)
            return filtered

        elif self.method == "wiener":
            mysize = self.params.get("mysize", 3)
            return scipy_wiener(signal, mysize=mysize)

        elif self.method == "quantize":
            precision = self.params.get("precision", 1)
            return np.round(signal, precision)

        elif self.method == "median":
            kernel_size = self.params.get("kernel_size", 5)
            if kernel_size % 2 == 0:
                kernel_size += 1
            return medfilt(signal, kernel_size=kernel_size)

        elif self.method == "savgol":
            window_length = self.params.get("window_length", 11)
            polyorder = self.params.get("polyorder", 3)
            if window_length % 2 == 0:
                window_length += 1
            if len(signal) < window_length:
                return signal
            return savgol_filter(signal, window_length, polyorder)

        else:
            return signal


# System information
def collect_system_info():
    """Collect hardware and software specifications."""
    info = {}

    # OS
    info["os"] = f"{platform.system()} {platform.release()}"
    info["os_version"] = platform.version()

    # CPU
    info["cpu_arch"] = platform.machine()
    try:
        with open("/proc/cpuinfo", "r") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":")[1].strip()
                    break
                if line.startswith("Hardware"):  # ARM
                    info["cpu_model"] = line.split(":")[1].strip()
    except FileNotFoundError:
        info["cpu_model"] = platform.processor() or "Unknown"

    info["cpu_count_logical"] = os.cpu_count()

    # CPU frequency
    try:
        with open("/proc/cpuinfo", "r") as f:
            for line in f:
                if "cpu MHz" in line.lower():
                    info["cpu_freq_mhz"] = float(line.split(":")[1].strip())
                    break
    except (FileNotFoundError, ValueError):
        info["cpu_freq_mhz"] = "Unknown"

    # RAM
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    kb = int(line.split()[1])
                    info["ram_total_gb"] = round(kb / (1024 ** 2), 1)
                    break
    except FileNotFoundError:
        info["ram_total_gb"] = "Unknown"

    # Python and library versions
    info["python_version"] = platform.python_version()
    info["numpy_version"] = np.__version__
    info["scipy_version"] = __import__("scipy").__version__
    info["pywt_version"] = pywt.__version__
    info["pandas_version"] = pd.__version__

    return info


def format_system_info(info):
    """Format system info as a readable string."""
    lines = [
        "=" * 60,
        "SYSTEM SPECIFICATIONS",
        "=" * 60,
        f"  OS:             {info.get('os', 'Unknown')}",
        f"  CPU:            {info.get('cpu_model', 'Unknown')}",
        f"  CPU Arch:       {info.get('cpu_arch', 'Unknown')}",
        f"  CPU Cores:      {info.get('cpu_count_logical', 'Unknown')} (logical)",
        f"  CPU Freq:       {info.get('cpu_freq_mhz', 'Unknown')} MHz",
        f"  RAM:            {info.get('ram_total_gb', 'Unknown')} GB",
        f"  Python:         {info.get('python_version', 'Unknown')}",
        f"  NumPy:          {info.get('numpy_version', 'Unknown')}",
        f"  SciPy:          {info.get('scipy_version', 'Unknown')}",
        f"  PyWavelets:     {info.get('pywt_version', 'Unknown')}",
        f"  Pandas:         {info.get('pandas_version', 'Unknown')}",
        "=" * 60,
    ]
    return "\n".join(lines)


# Benchmark engine
def benchmark_single_filter(filt_config, signal, n_repeats=1000, n_warmup=50):
    """
    Benchmark a single filter configuration.

    Returns a dict with all measured statistics.
    """
    method = filt_config["method"]
    name = filt_config["name"]

    if method is None:
        # Original / no-op: measure the overhead of np.asarray + return
        params = {}
        sf = SensorFilter(method="identity_noop")
    else:
        params = {k: v for k, v in filt_config.items() if k not in ("name", "method")}
        sf = SensorFilter(method=method, **params)

    # --- Warmup phase (stabilise CPU caches, JIT if applicable) ---
    for _ in range(n_warmup):
        if method is None:
            _ = np.asarray(signal)  # no-op baseline
        else:
            sf.apply(signal)

    # Force garbage collection before timing
    gc.collect()
    gc.disable()  # disable GC during timing

    wall_times_ns = []
    cpu_times_ns = []

    try:
        for _ in range(n_repeats):
            # Wall-clock time (highest resolution available)
            t_wall_start = time.perf_counter_ns()
            t_cpu_start = time.process_time_ns()

            if method is None:
                _ = np.asarray(signal)
            else:
                sf.apply(signal)

            t_cpu_end = time.process_time_ns()
            t_wall_end = time.perf_counter_ns()

            wall_times_ns.append(t_wall_end - t_wall_start)
            cpu_times_ns.append(t_cpu_end - t_cpu_start)
    finally:
        gc.enable()

    # --- Memory measurement (separate pass, tracemalloc has overhead) ---
    gc.collect()
    tracemalloc.start()
    snapshot_before = tracemalloc.take_snapshot()

    if method is None:
        _ = np.asarray(signal)
    else:
        sf.apply(signal)

    snapshot_after = tracemalloc.take_snapshot()
    tracemalloc.stop()

    # Compute memory delta
    stats_after = snapshot_after.statistics("lineno")
    peak_mem_bytes = sum(stat.size for stat in stats_after)

    # --- Compute statistics ---
    wall_arr = np.array(wall_times_ns, dtype=np.float64)
    cpu_arr = np.array(cpu_times_ns, dtype=np.float64)

    # Convert to microseconds for readability
    wall_us = wall_arr / 1000.0
    cpu_us = cpu_arr / 1000.0

    N = len(signal)

    result = {
        "filter_name": name,
        "method": method if method else "none",
        "category": CATEGORY_MAP.get(method, "Unknown"),
        "N": N,
        "n_repeats": n_repeats,
        # Wall-clock time (µs)
        "wall_median_us": float(np.median(wall_us)),
        "wall_mean_us": float(np.mean(wall_us)),
        "wall_std_us": float(np.std(wall_us)),
        "wall_min_us": float(np.min(wall_us)),
        "wall_max_us": float(np.max(wall_us)),
        "wall_q1_us": float(np.percentile(wall_us, 25)),
        "wall_q3_us": float(np.percentile(wall_us, 75)),
        "wall_iqr_us": float(np.percentile(wall_us, 75) - np.percentile(wall_us, 25)),
        # CPU time (µs)
        "cpu_median_us": float(np.median(cpu_us)),
        "cpu_mean_us": float(np.mean(cpu_us)),
        "cpu_std_us": float(np.std(cpu_us)),
        # Memory (bytes)
        "peak_mem_bytes": peak_mem_bytes,
        "peak_mem_kb": round(peak_mem_bytes / 1024, 2),
        # Throughput
        "throughput_samples_per_sec": N / (float(np.median(wall_us)) / 1e6)
        if float(np.median(wall_us)) > 0
        else float("inf"),
    }

    return result


# Main benchmark
def run_benchmark(signal_lengths, n_repeats, output_dir):
    """Run the full benchmark suite."""
    all_results = []

    for N in signal_lengths:
        # Generate test signal: random walk mimicking detrended sensor noise
        np.random.seed(42)
        signal = np.cumsum(np.random.randn(N)) * 0.01

        print(f"\n{'='*75}")
        print(f"  Benchmarking at signal length N = {N}  ({n_repeats} repetitions each)")
        print(f"{'='*75}")
        print(
            f"  {'Filter':<25s} {'Median (µs)':>12s} {'Mean (µs)':>11s} "
            f"{'Std (µs)':>10s} {'IQR (µs)':>10s} {'Mem (KB)':>10s} "
            f"{'Throughput':>14s}"
        )
        print("  " + "-" * 95)

        for filt in EVAL_FILTERS:
            result = benchmark_single_filter(filt, signal, n_repeats=n_repeats)
            all_results.append(result)

            tp = result["throughput_samples_per_sec"]
            if tp > 1e9:
                tp_str = f"{tp/1e9:.1f} G/s"
            elif tp > 1e6:
                tp_str = f"{tp/1e6:.1f} M/s"
            elif tp > 1e3:
                tp_str = f"{tp/1e3:.1f} K/s"
            else:
                tp_str = f"{tp:.0f} /s"

            print(
                f"  {result['filter_name']:<25s} "
                f"{result['wall_median_us']:>12.2f} "
                f"{result['wall_mean_us']:>11.2f} "
                f"{result['wall_std_us']:>10.2f} "
                f"{result['wall_iqr_us']:>10.2f} "
                f"{result['peak_mem_kb']:>10.1f} "
                f"{tp_str:>14s}"
            )

    return all_results


def save_results(results, output_dir):
    """Save full results and condensed summary to CSV."""
    # --- Full results ---
    full_path = os.path.join(output_dir, "benchmark_results.csv")
    fieldnames = [
        "filter_name", "method", "category", "N", "n_repeats",
        "wall_median_us", "wall_mean_us", "wall_std_us",
        "wall_min_us", "wall_max_us", "wall_q1_us", "wall_q3_us", "wall_iqr_us",
        "cpu_median_us", "cpu_mean_us", "cpu_std_us",
        "peak_mem_bytes", "peak_mem_kb",
        "throughput_samples_per_sec",
    ]
    with open(full_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(r)
    print(f"\nFull results saved to {full_path}")

    # --- Summary (sorted by median wall time at each N) ---
    summary_path = os.path.join(output_dir, "benchmark_summary.csv")
    summary_fields = [
        "rank", "filter_name", "category", "N",
        "wall_median_us", "wall_iqr_us", "cpu_median_us",
        "peak_mem_kb", "throughput_samples_per_sec",
    ]
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()

        # Group by N and rank
        from itertools import groupby
        results_sorted = sorted(results, key=lambda x: (x["N"], x["wall_median_us"]))
        for n_val, group in groupby(results_sorted, key=lambda x: x["N"]):
            for rank, r in enumerate(group, 1):
                writer.writerow({
                    "rank": rank,
                    "filter_name": r["filter_name"],
                    "category": r["category"],
                    "N": r["N"],
                    "wall_median_us": round(r["wall_median_us"], 2),
                    "wall_iqr_us": round(r["wall_iqr_us"], 2),
                    "cpu_median_us": round(r["cpu_median_us"], 2),
                    "peak_mem_kb": r["peak_mem_kb"],
                    "throughput_samples_per_sec": round(r["throughput_samples_per_sec"], 0),
                })
    print(f"Summary saved to {summary_path}")


def save_plots(results, output_dir, primary_N):
    """Create plots from the benchmarked data."""

    from matplotlib.patches import Patch
    import matplotlib.ticker as mticker

    # Colour palette: one colour per filter (not per category)
    # so every line / bar is visually distinguishable.
    filter_names_ordered = list(dict.fromkeys(r["filter_name"] for r in results))
    n_filters = len(filter_names_ordered)
    # Qualitative palette
    _cmap = plt.cm.get_cmap("tab20", max(n_filters, 20))
    filter_colors = {name: _cmap(i) for i, name in enumerate(filter_names_ordered)}

    # Category colours (for legends on bar charts)
    categories_ordered = list(dict.fromkeys(r["category"] for r in results))
    _cat_cmap = plt.cm.get_cmap("Set2", len(categories_ordered))
    cat_colors = {cat: _cat_cmap(i) for i, cat in enumerate(categories_ordered)}
    legend_handles_cat = [Patch(facecolor=cat_colors[c], edgecolor="k",
                                linewidth=0.6, label=c)
                          for c in categories_ordered]

    # Shared plot style
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    })

    # Figure 1: bar chart at primary N (two panels)
    data_n = sorted(
        [r for r in results if r["N"] == primary_N],
        key=lambda x: x["wall_median_us"],
    )
    names = [d["filter_name"] for d in data_n]
    medians = [d["wall_median_us"] for d in data_n]
    iqrs = [d["wall_iqr_us"] for d in data_n]
    colors = [cat_colors[d["category"]] for d in data_n]

    fig, axes = plt.subplots(1, 2, figsize=(22, 10),
                              gridspec_kw={"wspace": 0.35})

    for ax, scale in zip(axes, ["linear", "log"]):
        y_pos = np.arange(len(names))
        bars = ax.barh(y_pos, medians, color=colors, edgecolor="k",
                       linewidth=0.5, height=0.65, zorder=3)
        # IQR error bars
        ax.errorbar(medians, y_pos, xerr=iqrs, fmt="none",
                    ecolor="dimgray", elinewidth=1, capsize=3, capthick=1,
                    zorder=4)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=9.5)
        ax.set_xlabel("Median Wall-Clock Time (µs)")
        ax.set_title(
            f"Execution Time per Filter (N={primary_N}, {scale} scale)",
            fontweight="bold", pad=10,
        )
        ax.set_xscale(scale)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.25, linestyle="--")
        ax.tick_params(axis="y", labelsize=9)

        # Value annotations
        if scale == "linear":
            xmax = max(medians) * 1.25
            ax.set_xlim(0, xmax)
            for bar, val, iqr in zip(bars, medians, iqrs):
                x_label = val + iqr + xmax * 0.015
                ax.text(x_label, bar.get_y() + bar.get_height() / 2,
                        f"{val:.1f} µs", va="center", fontsize=8.5)
        else:
            xmin = min(m for m in medians if m > 0) * 0.5
            xmax = max(medians) * 3.5
            ax.set_xlim(xmin, xmax)
            for bar, val in zip(bars, medians):
                ax.text(val * 1.30, bar.get_y() + bar.get_height() / 2,
                        f"{val:.1f} µs", va="center", fontsize=8.5)

    # Category legend below the figure
    fig.legend(
        handles=legend_handles_cat, loc="lower center",
        ncol=len(categories_ordered), fontsize=9,
        frameon=True, fancybox=True, shadow=False,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    path1 = os.path.join(output_dir, "benchmark_comparison.png")
    fig.savefig(path1, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Comparison plot saved to {path1}")

    # Figure 2: scaling with N
    unique_N = sorted(set(r["N"] for r in results))
    if len(unique_N) > 1:
        fig2, ax2 = plt.subplots(figsize=(14, 8))

        # Use distinct markers for each filter
        markers = ["o", "s", "^", "D", "v", "P", "X", "p", "h", "*",
                    "d", "<", ">", "H", "8", "+", "x", "1"]

        for idx, filt in enumerate(EVAL_FILTERS):
            fname = filt["name"]
            if filt["method"] is None:
                continue
            f_data = sorted(
                [r for r in results if r["filter_name"] == fname],
                key=lambda x: x["N"],
            )
            ns = [r["N"] for r in f_data]
            ts = [r["wall_median_us"] for r in f_data]
            mkr = markers[idx % len(markers)]
            ax2.plot(
                ns, ts, linestyle="-", marker=mkr, label=fname,
                color=filter_colors.get(fname, "gray"),
                linewidth=1.8, markersize=6, markeredgecolor="k",
                markeredgewidth=0.4,
            )

        ax2.set_xlabel("Signal Length N (samples)")
        ax2.set_ylabel("Median Wall-Clock Time (µs)")
        ax2.set_title(
            "Execution Time Scaling with Signal Length",
            fontweight="bold", pad=12,
        )
        ax2.set_xscale("log")
        ax2.set_yscale("log")
        # Format x-axis to show actual N values
        ax2.set_xticks(unique_N)
        ax2.xaxis.set_major_formatter(mticker.ScalarFormatter())
        ax2.xaxis.set_tick_params(which="minor", size=0)
        ax2.grid(True, alpha=0.25, which="major", linestyle="--")
        ax2.grid(True, alpha=0.12, which="minor", linestyle=":")

        # Place legend outside the plot on the right
        ax2.legend(
            fontsize=8.5, ncol=1, loc="center left",
            bbox_to_anchor=(1.02, 0.5), frameon=True,
            fancybox=True, borderaxespad=0,
        )
        fig2.tight_layout()
        path2 = os.path.join(output_dir, "benchmark_scaling.png")
        fig2.savefig(path2, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig2)
        print(f"Scaling plot saved to {path2}")

    # Figure 3: memory comparison at primary N
    fig3, ax3 = plt.subplots(figsize=(13, 9))
    data_mem = sorted(
        [r for r in results if r["N"] == primary_N],
        key=lambda x: x["peak_mem_kb"],
    )
    mem_names = [d["filter_name"] for d in data_mem]
    mem_vals = [d["peak_mem_kb"] for d in data_mem]
    mem_colors = [cat_colors[d["category"]] for d in data_mem]

    y_pos = np.arange(len(mem_names))
    bars_m = ax3.barh(y_pos, mem_vals, color=mem_colors, edgecolor="k",
                      linewidth=0.5, height=0.65, zorder=3)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(mem_names, fontsize=10)
    ax3.set_xlabel("Peak Memory Allocation (KB)")
    ax3.set_title(
        f"Peak Memory Usage per Filter (N={primary_N})",
        fontweight="bold", pad=12,
    )
    ax3.invert_yaxis()
    ax3.grid(axis="x", alpha=0.25, linestyle="--")
    xmax_mem = max(mem_vals) * 1.28
    ax3.set_xlim(0, xmax_mem)
    for bar, val in zip(bars_m, mem_vals):
        ax3.text(
            val + xmax_mem * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f} KB", va="center", fontsize=9.5,
        )
    # Legend outside the plot, on the right
    ax3.legend(
        handles=legend_handles_cat, loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=9, frameon=True, fancybox=True,
        borderaxespad=0,
    )
    fig3.tight_layout()
    path3 = os.path.join(output_dir, "benchmark_memory.png")
    fig3.savefig(path3, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig3)
    print(f"Memory plot saved to {path3}")

    # Figure 4: throughput comparison
    fig4, ax4 = plt.subplots(figsize=(13, 9))
    data_tp = sorted(
        [r for r in results if r["N"] == primary_N],
        key=lambda x: x["throughput_samples_per_sec"],
        reverse=True,
    )
    tp_names = [d["filter_name"] for d in data_tp]
    tp_vals = [d["throughput_samples_per_sec"] / 1e6 for d in data_tp]
    tp_colors = [cat_colors[d["category"]] for d in data_tp]

    y_pos = np.arange(len(tp_names))
    bars_t = ax4.barh(y_pos, tp_vals, color=tp_colors, edgecolor="k",
                      linewidth=0.5, height=0.65, zorder=3)
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(tp_names, fontsize=10)
    ax4.set_xlabel("Throughput (Million Samples / Second)")
    ax4.set_title(
        f"Filter Throughput (N={primary_N})",
        fontweight="bold", pad=12,
    )
    ax4.invert_yaxis()
    ax4.grid(axis="x", alpha=0.25, linestyle="--")
    ax4.set_xscale("log")
    xmax_tp = max(tp_vals) * 2.5
    ax4.set_xlim(min(tp_vals) * 0.5, xmax_tp)
    for bar, val in zip(bars_t, tp_vals):
        if val > 0:
            ax4.text(
                val * 1.15,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.1f} M/s", va="center", fontsize=9.5,
            )
    # Legend outside the plot, on the right
    ax4.legend(
        handles=legend_handles_cat, loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=9, frameon=True, fancybox=True,
        borderaxespad=0,
    )
    fig4.tight_layout()
    path4 = os.path.join(output_dir, "benchmark_throughput.png")
    fig4.savefig(path4, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig4)
    print(f"Throughput plot saved to {path4}")


# Ranked summary
def print_summary(results, primary_N, sys_info):
    """Print a ranked summary table to console."""
    data = sorted(
        [r for r in results if r["N"] == primary_N],
        key=lambda x: x["wall_median_us"],
    )

    # Relative to fastest non-baseline
    non_noop = [d for d in data if d["method"] != "none"]
    baseline_us = non_noop[0]["wall_median_us"] if non_noop else 1.0

    print(f"\n{'='*85}")
    print(f"  RANKED SUMMARY — N = {primary_N} (pipeline window size)")
    print(f"{'='*85}")
    print(
        f"  {'Rank':<6s} {'Filter':<25s} {'Median':>10s} {'IQR':>10s} "
        f"{'Mem':>8s} {'Relative':>10s}"
    )
    print(
        f"  {'':6s} {'':25s} {'(µs)':>10s} {'(µs)':>10s} "
        f"{'(KB)':>8s} {'':>10s}"
    )
    print("  " + "-" * 75)

    for rank, d in enumerate(data, 1):
        rel = d["wall_median_us"] / baseline_us if baseline_us > 0 else 0
        rel_str = f"{rel:.1f}×" if d["method"] != "none" else "—"
        print(
            f"  {rank:<6d} {d['filter_name']:<25s} "
            f"{d['wall_median_us']:>10.2f} {d['wall_iqr_us']:>10.2f} "
            f"{d['peak_mem_kb']:>8.1f} {rel_str:>10s}"
        )

    print(f"\n  Baseline for relative cost: {non_noop[0]['filter_name']}" if non_noop else "")
    print(f"  All times are median of {data[0]['n_repeats']} runs.")
    print(f"  System: {sys_info.get('cpu_model', 'Unknown')}")
    print()


# Entry point
def main():
    parser = argparse.ArgumentParser(
        description="Empirical Computational Load Benchmark for Filtering Strategies"
    )
    parser.add_argument(
        "--repeats", type=int, default=1000,
        help="Number of repetitions per filter (default: 1000)",
    )
    parser.add_argument(
        "--signal-lengths", type=int, nargs="+", default=[64, 128, 256, 512, 1024],
        help="Signal lengths to benchmark (default: 64 128 256 512 1024)",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory (default: script directory)",
    )
    args = parser.parse_args()

    output_dir = args.output_dir or os.path.dirname(os.path.abspath(__file__))
    os.makedirs(output_dir, exist_ok=True)

    # Collect system info
    sys_info = collect_system_info()
    sys_info_str = format_system_info(sys_info)
    print(sys_info_str)

    # Save system info
    info_path = os.path.join(output_dir, "benchmark_system_info.txt")
    with open(info_path, "w") as f:
        f.write(sys_info_str + "\n")
        f.write(f"\nBenchmark date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Repetitions per filter: {args.repeats}\n")
        f.write(f"Signal lengths: {args.signal_lengths}\n")
        f.write(f"Warmup runs: 50\n")
        f.write(f"Timing: time.perf_counter_ns (wall), time.process_time_ns (CPU)\n")
        f.write(f"Memory: tracemalloc\n")
        f.write(f"GC disabled during timing runs\n")
    print(f"System info saved to {info_path}")

    print(f"\nBenchmark configuration:")
    print(f"  Repeats: {args.repeats}")
    print(f"  Signal lengths: {args.signal_lengths}")
    print(f"  Filters: {len(EVAL_FILTERS)}")
    print(f"  Total measurements: {len(EVAL_FILTERS) * len(args.signal_lengths)}")

    # Run benchmark
    results = run_benchmark(args.signal_lengths, args.repeats, output_dir)

    # Save results
    save_results(results, output_dir)

    # Save plots
    primary_N = 128 if 128 in args.signal_lengths else args.signal_lengths[0]
    save_plots(results, output_dir, primary_N)

    # Print summary
    print_summary(results, primary_N, sys_info)

    # Also save system info as JSON
    json_path = os.path.join(output_dir, "benchmark_system_info.json")
    with open(json_path, "w") as f:
        json.dump(sys_info, f, indent=2)

    print("Done. All outputs in:", output_dir)


if __name__ == "__main__":
    main()
