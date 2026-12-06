#!/usr/bin/env python3
"""
Parallel dual-sensor benchmark.

Measures the memory and speed implications of running two filter streams
concurrently (simulating two sensors feeding data simultaneously) vs.
running them sequentially.

Three execution modes are compared:
  1. Sequential:       filter(signal_A), then filter(signal_B)
  2. Threading:        two threads, each filtering one signal
  3. Multiprocessing:  two processes, each filtering one signal

For each mode and each filter, this script records:
  - Total wall-clock time
  - Per-stream CPU time (process-level)
  - Peak RSS delta (platform-dependent, Linux /proc/self/status)
  - Throughput (2×N / total wall-clock time)

Uses the same SensorFilter implementations as benchmark_filters.py.

Usage:
    python benchmark_parallel.py                           # Full benchmark
    python benchmark_parallel.py --repeats 500             # Fewer reps
    python benchmark_parallel.py --signal-lengths 128 256  # Specific lengths

Outputs:
    parallel_results.csv        Full results
    parallel_summary.csv        Condensed summary
    parallel_comparison.png     Grouped bar chart (seq vs thread vs mp)
    parallel_memory.png         RSS comparison
    parallel_overhead.csv       Overhead % of parallelism vs twice-sequential
    parallel_system_info.txt    System specifications
"""

import argparse
import csv
import gc
import json
import os
import platform
import resource
import sys
import time
import threading
import multiprocessing
import multiprocessing.sharedctypes
import psutil

import numpy as np
import pandas as pd
from scipy.signal import (
    butter,
    filtfilt,
    medfilt,
    savgol_filter,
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
    info["os"] = f"{platform.system()} {platform.release()}"
    info["os_version"] = platform.version()
    info["cpu_arch"] = platform.machine()
    try:
        with open("/proc/cpuinfo", "r") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":")[1].strip()
                    break
                if line.startswith("Hardware"):
                    info["cpu_model"] = line.split(":")[1].strip()
    except FileNotFoundError:
        info["cpu_model"] = platform.processor() or "Unknown"
    info["cpu_count_logical"] = os.cpu_count()
    try:
        with open("/proc/cpuinfo", "r") as f:
            for line in f:
                if "cpu MHz" in line.lower():
                    info["cpu_freq_mhz"] = float(line.split(":")[1].strip())
                    break
    except (FileNotFoundError, ValueError):
        info["cpu_freq_mhz"] = "Unknown"
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    kb = int(line.split()[1])
                    info["ram_total_gb"] = round(kb / (1024 ** 2), 1)
                    break
    except FileNotFoundError:
        info["ram_total_gb"] = "Unknown"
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


# RSS measurement (Linux)
def get_rss_kb():
    """Get total memory footprint in KB. Uses PSS if available to account for shared pages."""
    try:
        parent = psutil.Process(os.getpid())
        total_mem = 0
        for proc in [parent] + parent.children(recursive=True):
            try:
                # PSS is more accurate for forked processes sharing libraries
                info = proc.memory_full_info()
                total_mem += getattr(info, 'pss', info.rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return total_mem // 1024
    except Exception:
        return 0

class MemorySampler(threading.Thread):
    """Background thread to sample peak RSS of process group."""
    def __init__(self, interval=0.05):
        super().__init__()
        self.interval = interval
        self.peak_rss = 0
        self.running = True

    def run(self):
        while self.running:
            curr = get_rss_kb()
            if curr > self.peak_rss:
                self.peak_rss = curr
            time.sleep(self.interval)

    def stop(self):
        self.running = False


# Worker functions
def _run_filter_core(method, params, signal, n_repeats):
    """
    Run a single filter n_repeats times without warmup or GC overhead.
    Returns (wall_times_ns, cpu_times_ns) as lists.
    """
    if method is None:
        sf = SensorFilter(method="identity_noop")
    else:
        sf = SensorFilter(method=method, **params)

    gc.disable()
    wall_times_ns = []
    cpu_times_ns = []

    try:
        for _ in range(n_repeats):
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

    return wall_times_ns, cpu_times_ns

def _warmup_filter(method, params, signal, n_warmup):
    """Run warmup iterations."""
    if method is None:
        sf = SensorFilter(method="identity_noop")
    else:
        sf = SensorFilter(method=method, **params)

    for _ in range(n_warmup):
        if method is None:
            _ = np.asarray(signal)
        else:
            sf.apply(signal)
    gc.collect()


def _thread_worker(method, params, signal, n_repeats, results_list, index):
    """Worker for threading mode."""
    wall, cpu = _run_filter_core(method, params, signal, n_repeats)
    results_list[index] = (wall, cpu)

def _mp_worker(method, params, signal_arr, signal_len, n_repeats, conn):
    """Worker for multiprocessing mode."""
    signal = np.array(signal_arr[:signal_len])
    wall, cpu = _run_filter_core(method, params, signal, n_repeats)
    # Send median values
    wall_arr = np.array(wall, dtype=np.float64)
    cpu_arr = np.array(cpu, dtype=np.float64)
    conn.send({
        "wall_median_ns": float(np.median(wall_arr)),
        "cpu_median_ns": float(np.median(cpu_arr)),
    })
    conn.close()


# Benchmark engine: parallel
def benchmark_filter_parallel(filt_config, signal_a, signal_b, n_repeats=1000, n_warmup=50):
    """
    Benchmark a single filter in three modes: sequential, threaded, multiprocessing.
    Returns a dict with all measured statistics for each mode.
    """
    method = filt_config["method"]
    name = filt_config["name"]
    params = {k: v for k, v in filt_config.items() if k not in ("name", "method")}
    N = len(signal_a)

    results = {
        "filter_name": name,
        "method": method if method else "none",
        "category": CATEGORY_MAP.get(method, "Unknown"),
        "N": N,
        "n_repeats": n_repeats,
    }

    # Mode 1: sequential
    # Warmup outside the timed block
    _warmup_filter(method, params, signal_a, n_warmup)
    _warmup_filter(method, params, signal_b, n_warmup)
    
    gc.collect()
    rss_base = get_rss_kb()
    sampler = MemorySampler()
    sampler.start()

    t_wall_start = time.perf_counter_ns()
    wall_a, cpu_a = _run_filter_core(method, params, signal_a, n_repeats)
    wall_b, cpu_b = _run_filter_core(method, params, signal_b, n_repeats)
    t_wall_end = time.perf_counter_ns()
    
    sampler.stop()
    sampler.join()

    # Total duration for both streams
    dur_ns = t_wall_end - t_wall_start
    seq_wall_median_us = (dur_ns / n_repeats) / 1000.0
    
    seq_cpu_median_us = (float(np.median(cpu_a)) + float(np.median(cpu_b))) / 1000.0
    seq_rss_delta_kb = max(0, sampler.peak_rss - rss_base)

    results["seq_wall_median_us"] = round(seq_wall_median_us, 3)
    results["seq_cpu_median_us"] = round(seq_cpu_median_us, 3)
    results["seq_rss_delta_kb"] = seq_rss_delta_kb
    results["seq_throughput_sps"] = (2 * N) / (seq_wall_median_us / 1e6) if seq_wall_median_us > 0 else float("inf")

    # Mode 2: threading
    # Warmup outside the timed block
    _warmup_filter(method, params, signal_a, n_warmup)
    _warmup_filter(method, params, signal_b, n_warmup)

    gc.collect()
    rss_base = get_rss_kb()
    sampler = MemorySampler()
    sampler.start()

    thread_results = [None, None]
    t_wall_start = time.perf_counter_ns()

    t1 = threading.Thread(target=_thread_worker,
                          args=(method, params, signal_a, n_repeats, thread_results, 0))
    t2 = threading.Thread(target=_thread_worker,
                          args=(method, params, signal_b, n_repeats, thread_results, 1))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    t_wall_end = time.perf_counter_ns()
    sampler.stop()
    sampler.join()

    thr_dur_ns = t_wall_end - t_wall_start
    thr_wall_median_us = (thr_dur_ns / n_repeats) / 1000.0
    
    thr_cpu_a = np.array(thread_results[0][1], dtype=np.float64)
    thr_cpu_b = np.array(thread_results[1][1], dtype=np.float64)
    thr_cpu_median_us = (float(np.median(thr_cpu_a)) + float(np.median(thr_cpu_b))) / 1000.0
    thr_rss_delta_kb = max(0, sampler.peak_rss - rss_base)

    results["thr_wall_median_us"] = round(thr_wall_median_us, 3)
    results["thr_cpu_median_us"] = round(thr_cpu_median_us, 3)
    results["thr_rss_delta_kb"] = thr_rss_delta_kb
    results["thr_throughput_sps"] = (2 * N) / (thr_wall_median_us / 1e6) if thr_wall_median_us > 0 else float("inf")

    # Mode 3: multiprocessing
    # Warmup outside the timed block
    _warmup_filter(method, params, signal_a, n_warmup)
    _warmup_filter(method, params, signal_b, n_warmup)

    gc.collect()
    rss_base = get_rss_kb()
    sampler = MemorySampler()
    sampler.start()

    # Prepare signal data for child processes
    sig_a_list = signal_a.tolist()
    sig_b_list = signal_b.tolist()

    parent_a, child_a = multiprocessing.Pipe()
    parent_b, child_b = multiprocessing.Pipe()

    t_wall_start = time.perf_counter_ns()

    p1 = multiprocessing.Process(
        target=_mp_worker,
        args=(method, params, sig_a_list, len(signal_a), n_repeats, child_a),
    )
    p2 = multiprocessing.Process(
        target=_mp_worker,
        args=(method, params, sig_b_list, len(signal_b), n_repeats, child_b),
    )
    p1.start()
    p2.start()

    mp_res_a = parent_a.recv()
    mp_res_b = parent_b.recv()

    p1.join()
    p2.join()

    t_wall_end = time.perf_counter_ns()
    sampler.stop()
    sampler.join()

    mp_dur_ns = t_wall_end - t_wall_start
    mp_wall_median_us = (mp_dur_ns / n_repeats) / 1000.0
    
    mp_cpu_median_us = (mp_res_a["cpu_median_ns"] + mp_res_b["cpu_median_ns"]) / 1000.0
    mp_rss_delta_kb = max(0, sampler.peak_rss - rss_base)

    results["mp_wall_median_us"] = round(mp_wall_median_us, 3)
    results["mp_cpu_median_us"] = round(mp_cpu_median_us, 3)
    results["mp_rss_delta_kb"] = mp_rss_delta_kb
    results["mp_throughput_sps"] = (2 * N) / (mp_wall_median_us / 1e6) if mp_wall_median_us > 0 else float("inf")

    # Overhead calculations
    if seq_wall_median_us > 0:
        results["thr_overhead_pct"] = round(
            (thr_wall_median_us - seq_wall_median_us) / seq_wall_median_us * 100, 2
        )
        results["mp_overhead_pct"] = round(
            (mp_wall_median_us - seq_wall_median_us) / seq_wall_median_us * 100, 2
        )
    else:
        results["thr_overhead_pct"] = 0.0
        results["mp_overhead_pct"] = 0.0

    return results


# Main benchmark
def run_benchmark(signal_lengths, n_repeats, output_dir):
    """Run the full parallel benchmark suite."""
    all_results = []

    for N in signal_lengths:
        # Generate two distinct test signals (different seeds, simulating two sensors)
        np.random.seed(42)
        signal_a = np.cumsum(np.random.randn(N)) * 0.01

        np.random.seed(137)
        signal_b = np.cumsum(np.random.randn(N)) * 0.01

        print(f"\n{'='*80}")
        print(f"  Parallel Benchmark — N = {N}  ({n_repeats} reps, 2 streams)")
        print(f"{'='*80}")
        print(
            f"  {'Filter':<25s} {'Sequential':>14s} {'Threading':>14s} "
            f"{'Multiproc':>14s} {'Thr OH%':>10s} {'MP OH%':>10s}"
        )
        print("  " + "-" * 90)

        for filt in EVAL_FILTERS:
            result = benchmark_filter_parallel(filt, signal_a, signal_b,
                                               n_repeats=n_repeats)
            all_results.append(result)

            print(
                f"  {result['filter_name']:<25s} "
                f"{result['seq_wall_median_us']:>12.2f}µs "
                f"{result['thr_wall_median_us']:>12.2f}µs "
                f"{result['mp_wall_median_us']:>12.2f}µs "
                f"{result['thr_overhead_pct']:>9.1f}% "
                f"{result['mp_overhead_pct']:>9.1f}%"
            )

    return all_results


# Save results
RESULT_FIELDS = [
    "filter_name", "method", "category", "N", "n_repeats",
    "seq_wall_median_us", "seq_wall_mean_us", "seq_cpu_median_us",
    "seq_rss_delta_kb", "seq_throughput_sps",
    "thr_wall_median_us", "thr_wall_mean_us", "thr_cpu_median_us",
    "thr_rss_delta_kb", "thr_throughput_sps",
    "mp_wall_median_us", "mp_wall_mean_us", "mp_cpu_median_us",
    "mp_rss_delta_kb", "mp_throughput_sps",
    "thr_overhead_pct", "mp_overhead_pct",
]


def save_results(results, output_dir):
    """Save full results and overhead summary."""
    # Full results
    full_path = os.path.join(output_dir, "parallel_results.csv")
    with open(full_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k, "") for k in RESULT_FIELDS})
    print(f"\nFull results saved to {full_path}")

    # Summary — sorted by sequential time at each N
    summary_path = os.path.join(output_dir, "parallel_summary.csv")
    summary_fields = [
        "rank", "filter_name", "category", "N",
        "seq_wall_median_us", "thr_wall_median_us", "mp_wall_median_us",
        "thr_overhead_pct", "mp_overhead_pct",
        "seq_rss_delta_kb", "thr_rss_delta_kb", "mp_rss_delta_kb",
    ]
    from itertools import groupby
    results_sorted = sorted(results, key=lambda x: (x["N"], x["seq_wall_median_us"]))
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        for n_val, group in groupby(results_sorted, key=lambda x: x["N"]):
            for rank, r in enumerate(group, 1):
                writer.writerow({
                    "rank": rank,
                    **{k: r.get(k, "") for k in summary_fields if k != "rank"},
                })
    print(f"Summary saved to {summary_path}")

    # Overhead CSV
    overhead_path = os.path.join(output_dir, "parallel_overhead.csv")
    overhead_fields = [
        "filter_name", "N", "seq_wall_median_us",
        "thr_wall_median_us", "thr_overhead_pct",
        "mp_wall_median_us", "mp_overhead_pct",
    ]
    with open(overhead_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=overhead_fields)
        writer.writeheader()
        for r in results_sorted:
            writer.writerow({k: r.get(k, "") for k in overhead_fields})
    print(f"Overhead saved to {overhead_path}")


# Plots
def save_plots(results, output_dir, primary_N):
    """Create comparison plots."""
    from matplotlib.patches import Patch

    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    })

    # Filter to primary N
    data = sorted(
        [r for r in results if r["N"] == primary_N],
        key=lambda x: x["seq_wall_median_us"],
    )
    if not data:
        print("No data at primary N for plotting")
        return

    # Colour palette
    categories_ordered = list(dict.fromkeys(r["category"] for r in data))
    _cat_cmap = plt.cm.get_cmap("Set2", len(categories_ordered))
    cat_colors = {cat: _cat_cmap(i) for i, cat in enumerate(categories_ordered)}

    names = [d["filter_name"] for d in data]
    seq_vals = [d["seq_wall_median_us"] for d in data]
    thr_vals = [d["thr_wall_median_us"] for d in data]
    mp_vals = [d["mp_wall_median_us"] for d in data]

    # Figure 1: Grouped horizontal bar chart
    fig, ax = plt.subplots(figsize=(16, 10))
    y_pos = np.arange(len(names))
    bar_height = 0.25

    bars_seq = ax.barh(y_pos - bar_height, seq_vals, bar_height,
                       label="Sequential", color="#4C72B0", edgecolor="k",
                       linewidth=0.4, zorder=3)
    bars_thr = ax.barh(y_pos, thr_vals, bar_height,
                       label="Threading", color="#55A868", edgecolor="k",
                       linewidth=0.4, zorder=3)
    bars_mp = ax.barh(y_pos + bar_height, mp_vals, bar_height,
                      label="Multiprocessing", color="#C44E52", edgecolor="k",
                      linewidth=0.4, zorder=3)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9.5)
    ax.set_xlabel("Median Wall-Clock Time for 2 Streams (µs)")
    ax.set_title(
        f"Parallel vs. Sequential Filter Execution (N={primary_N}, 2 streams)",
        fontweight="bold", pad=12,
    )
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    ax.legend(loc="lower right", fontsize=10)

    # Value annotations
    for bars, vals in [(bars_seq, seq_vals), (bars_thr, thr_vals), (bars_mp, mp_vals)]:
        for bar, val in zip(bars, vals):
            ax.text(val * 1.15, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}", va="center", fontsize=7.5)

    fig.tight_layout()
    path1 = os.path.join(output_dir, "parallel_comparison.png")
    fig.savefig(path1, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Comparison plot saved to {path1}")

    # Figure 2: Memory comparison
    fig2, ax2 = plt.subplots(figsize=(14, 9))

    seq_rss = [d["seq_rss_delta_kb"] for d in data]
    thr_rss = [d["thr_rss_delta_kb"] for d in data]
    mp_rss = [d["mp_rss_delta_kb"] for d in data]

    y_pos = np.arange(len(names))

    ax2.barh(y_pos - bar_height, seq_rss, bar_height,
             label="Sequential", color="#4C72B0", edgecolor="k", linewidth=0.4, zorder=3)
    ax2.barh(y_pos, thr_rss, bar_height,
             label="Threading", color="#55A868", edgecolor="k", linewidth=0.4, zorder=3)
    ax2.barh(y_pos + bar_height, mp_rss, bar_height,
             label="Multiprocessing", color="#C44E52", edgecolor="k", linewidth=0.4, zorder=3)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names, fontsize=9.5)
    ax2.set_xlabel("Peak RSS Delta (KB)")
    ax2.set_title(
        f"Memory Overhead: Parallel vs. Sequential (N={primary_N})",
        fontweight="bold", pad=12,
    )
    ax2.invert_yaxis()
    ax2.grid(axis="x", alpha=0.25, linestyle="--")
    ax2.legend(loc="lower right", fontsize=10)

    fig2.tight_layout()
    path2 = os.path.join(output_dir, "parallel_memory.png")
    fig2.savefig(path2, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig2)
    print(f"Memory plot saved to {path2}")

    # Figure 3: Overhead percentage bar chart
    fig3, ax3 = plt.subplots(figsize=(14, 9))

    thr_oh = [d["thr_overhead_pct"] for d in data]
    mp_oh = [d["mp_overhead_pct"] for d in data]

    y_pos = np.arange(len(names))
    bar_h2 = 0.35

    ax3.barh(y_pos - bar_h2 / 2, thr_oh, bar_h2,
             label="Threading Overhead", color="#55A868", edgecolor="k",
             linewidth=0.4, zorder=3)
    ax3.barh(y_pos + bar_h2 / 2, mp_oh, bar_h2,
             label="Multiprocessing Overhead", color="#C44E52", edgecolor="k",
             linewidth=0.4, zorder=3)

    ax3.axvline(x=0, color="k", linewidth=0.8, zorder=5)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(names, fontsize=9.5)
    ax3.set_xlabel("Overhead vs. Sequential (%)")
    ax3.set_title(
        f"Parallelism Overhead (N={primary_N}) — negative = faster than sequential",
        fontweight="bold", pad=12,
    )
    ax3.invert_yaxis()
    ax3.grid(axis="x", alpha=0.25, linestyle="--")
    ax3.legend(loc="lower right", fontsize=10)

    fig3.tight_layout()
    path3 = os.path.join(output_dir, "parallel_overhead.png")
    fig3.savefig(path3, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig3)
    print(f"Overhead plot saved to {path3}")


# Print summary
def print_summary(results, primary_N, sys_info):
    """Print a ranked summary table to console."""
    data = sorted(
        [r for r in results if r["N"] == primary_N],
        key=lambda x: x["seq_wall_median_us"],
    )

    print(f"\n{'='*100}")
    print(f"  PARALLEL BENCHMARK SUMMARY — N = {primary_N} (2 concurrent streams)")
    print(f"{'='*100}")
    print(
        f"  {'Rank':<6s} {'Filter':<25s} {'Sequential':>12s} {'Threading':>12s} "
        f"{'Multiproc':>12s} {'Thr OH':>10s} {'MP OH':>10s}"
    )
    print(
        f"  {'':6s} {'':25s} {'(µs)':>12s} {'(µs)':>12s} "
        f"{'(µs)':>12s} {'(%)':>10s} {'(%)':>10s}"
    )
    print("  " + "-" * 95)

    for rank, d in enumerate(data, 1):
        print(
            f"  {rank:<6d} {d['filter_name']:<25s} "
            f"{d['seq_wall_median_us']:>12.2f} "
            f"{d['thr_wall_median_us']:>12.2f} "
            f"{d['mp_wall_median_us']:>12.2f} "
            f"{d['thr_overhead_pct']:>9.1f}% "
            f"{d['mp_overhead_pct']:>9.1f}%"
        )

    print(f"\n  System: {sys_info.get('cpu_model', 'Unknown')}")
    print(f"  All times are median of {data[0]['n_repeats']} runs per stream.")
    print()


# Entry point
def main():
    parser = argparse.ArgumentParser(
        description="Parallel Dual-Sensor Benchmark for Filtering Strategies"
    )
    parser.add_argument(
        "--repeats", type=int, default=1000,
        help="Number of repetitions per filter per stream (default: 1000)",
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

    # System info
    sys_info = collect_system_info()
    sys_info_str = format_system_info(sys_info)
    print(sys_info_str)

    info_path = os.path.join(output_dir, "parallel_system_info.txt")
    with open(info_path, "w") as f:
        f.write(sys_info_str + "\n")
        f.write(f"\nBenchmark date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Repetitions per filter per stream: {args.repeats}\n")
        f.write(f"Signal lengths: {args.signal_lengths}\n")
        f.write(f"Warmup runs: 50\n")
        f.write(f"Modes: sequential, threading, multiprocessing\n")
        f.write(f"Streams: 2 (simulating dual-sensor input)\n")
    print(f"System info saved to {info_path}")

    json_path = os.path.join(output_dir, "parallel_system_info.json")
    with open(json_path, "w") as f:
        json.dump(sys_info, f, indent=2)

    print(f"\nBenchmark configuration:")
    print(f"  Repeats per stream: {args.repeats}")
    print(f"  Signal lengths: {args.signal_lengths}")
    print(f"  Filters: {len(EVAL_FILTERS)}")
    print(f"  Modes: sequential, threading, multiprocessing")
    print(f"  Total measurements: {len(EVAL_FILTERS) * len(args.signal_lengths) * 3}")

    # Run benchmark
    results = run_benchmark(args.signal_lengths, args.repeats, output_dir)

    # Save results
    save_results(results, output_dir)

    # Save plots
    primary_N = 128 if 128 in args.signal_lengths else args.signal_lengths[0]
    save_plots(results, output_dir, primary_N)

    # Print summary
    print_summary(results, primary_N, sys_info)

    print("Done. All outputs in:", output_dir)


if __name__ == "__main__":
    main()
