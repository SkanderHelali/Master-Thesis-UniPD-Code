#!/usr/bin/env python3
"""
Unified memory profiler, run on the Raspberry Pi.

Measures memory usage for all three runtimes using the same method:
Linux /proc/self/status VmRSS (Resident Set Size) in KB.

For each runtime and each filter:
  1. Baseline RSS: memory after imports / process start, before any filter work
  2. Per-filter peak RSS: high-water RSS while running the filter
  3. Per-filter delta: peak - baseline

Additionally for CPython:
  - tracemalloc peak: precise per-allocation tracking (Python heap only)

Usage (on the Pi):
    python3 memory_profile.py [output_dir]
    python3 memory_profile.py results/memory

Outputs:
    memory_results_python.csv
    memory_results_c.csv
    memory_results_micropython.csv
    memory_baseline.csv          baseline RSS per runtime
"""

import csv
import gc
import os
import platform
import subprocess
import sys
import time
import tracemalloc
import json

import numpy as np
import pandas as pd
from scipy.signal import (
    butter, filtfilt, medfilt, savgol_filter,
    wiener as scipy_wiener,
)
import pywt

# VmRSS reading (Linux /proc, works for any process)

def get_self_rss_kb():
    """Read VmRSS from /proc/self/status (KB)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])  # already in KB
    except:
        pass
    return 0

def get_pid_rss_kb(pid):
    """Read VmRSS from /proc/<pid>/status (KB)."""
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except:
        pass
    return 0

def get_self_vmpeak_kb():
    """Read VmPeak from /proc/self/status (KB)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmPeak:"):
                    return int(line.split()[1])
    except:
        pass
    return 0


# Filter definitions (same as benchmark_filters.py)

class SensorFilter:
    def __init__(self, method="moving_average", **kwargs):
        self.method = method
        self.params = kwargs

    def apply(self, signal):
        signal = np.asarray(signal)
        if self.method == "moving_average":
            ws = self.params.get("window_size", 5)
            return pd.Series(signal).rolling(window=ws, center=True, min_periods=1).mean().values
        elif self.method == "gaussian_noise":
            sigma = self.params.get("sigma", 1.0)
            return signal + np.random.normal(0, sigma, size=len(signal))
        elif self.method == "wavelet_denoise":
            wavelet = self.params.get("wavelet", "db4")
            level = self.params.get("level", 4)
            coeffs = pywt.wavedec(signal, wavelet, level=level)
            sigma_est = np.median(np.abs(coeffs[-1])) / 0.6745
            threshold = sigma_est * np.sqrt(2 * np.log(len(signal)))
            new_coeffs = [coeffs[0]] + [pywt.threshold(c, threshold, mode="soft") for c in coeffs[1:]]
            filtered = pywt.waverec(new_coeffs, wavelet)
            return filtered[:len(signal)]
        elif self.method == "wavelet_d1_notch":
            wavelet = self.params.get("wavelet", "db4")
            level = self.params.get("level", 4)
            coeffs = pywt.wavedec(signal, wavelet, level=level)
            coeffs[-1] = np.zeros_like(coeffs[-1])
            filtered = pywt.waverec(coeffs, wavelet)
            return filtered[:len(signal)]
        elif self.method == "wavelet_notch":
            wavelet = self.params.get("wavelet", "db4")
            level = self.params.get("level", 4)
            coeffs = pywt.wavedec(signal, wavelet, level=level)
            new_coeffs = [coeffs[0]] + [np.zeros_like(c) for c in coeffs[1:]]
            filtered = pywt.waverec(new_coeffs, wavelet)
            return filtered[:len(signal)]
        elif self.method == "butterworth_lowpass":
            cutoff = self.params.get("cutoff", 0.1)
            order = self.params.get("order", 2)
            b, a = butter(order, cutoff, btype="low", analog=False)
            return filtfilt(b, a, signal)
        elif self.method == "butterworth_highpass":
            cutoff = self.params.get("cutoff", 0.5)
            order = self.params.get("order", 2)
            b, a = butter(order, cutoff, btype="high", analog=False)
            return filtfilt(b, a, signal)
        elif self.method == "wiener":
            mysize = self.params.get("mysize", 3)
            return scipy_wiener(signal, mysize=mysize)
        elif self.method == "quantize":
            precision = self.params.get("precision", 1)
            return np.round(signal, precision)
        elif self.method == "median":
            ks = self.params.get("kernel_size", 5)
            if ks % 2 == 0: ks += 1
            return medfilt(signal, kernel_size=ks)
        elif self.method == "savgol":
            wl = self.params.get("window_length", 11)
            po = self.params.get("polyorder", 3)
            if wl % 2 == 0: wl += 1
            if len(signal) < wl: return signal
            return savgol_filter(signal, wl, po)
        else:
            return signal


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

CATEGORY_MAP = {
    None: "No-op", "moving_average": "Smoothing", "gaussian_noise": "Noise Injection",
    "wavelet_denoise": "Wavelet", "wavelet_d1_notch": "Wavelet", "wavelet_notch": "Wavelet",
    "butterworth_lowpass": "IIR (Butterworth)", "butterworth_highpass": "IIR (Butterworth)",
    "median": "Non-linear", "savgol": "Polynomial", "wiener": "Statistical",
    "quantize": "Quantization",
}


# Phase 1: CPython memory profiling

def profile_python(output_dir):
    """Measure memory for CPython filters using both VmRSS and tracemalloc."""
    print("\n" + "=" * 60)
    print("  PYTHON (CPython) MEMORY PROFILE")
    print("=" * 60)

    signal_lengths = [128, 512, 1024]
    results = []

    baseline_rss_kb = get_self_rss_kb()
    baseline_vmpeak_kb = get_self_vmpeak_kb()
    print(f"  Baseline VmRSS: {baseline_rss_kb} KB")
    print(f"  Baseline VmPeak: {baseline_vmpeak_kb} KB")

    for N in signal_lengths:
        np.random.seed(42)
        signal = np.cumsum(np.random.randn(N)) * 0.01

        print(f"\n  N={N}:")
        print(f"  {'Filter':<25s} {'VmRSS(KB)':>10s} {'Delta(KB)':>10s} {'tracemalloc(B)':>15s}")
        print(f"  {'-'*65}")

        for filt in EVAL_FILTERS:
            method = filt["method"]
            name = filt["name"]
            params = {k: v for k, v in filt.items() if k not in ("name", "method")}

            # Force GC and settle RSS
            gc.collect()
            time.sleep(0.01)
            rss_before = get_self_rss_kb()

            # tracemalloc measurement
            gc.collect()
            tracemalloc.start()
            snap_before = tracemalloc.take_snapshot()

            if method is None:
                _ = np.asarray(signal)
            else:
                sf = SensorFilter(method=method, **params)
                sf.apply(signal)

            snap_after = tracemalloc.take_snapshot()
            tracemalloc.stop()

            # tracemalloc delta
            tm_stats = snap_after.statistics("lineno")
            tm_peak_bytes = sum(s.size for s in tm_stats)

            # VmRSS after
            rss_after = get_self_rss_kb()
            rss_delta = max(0, rss_after - rss_before)

            print(f"  {name:<25s} {rss_after:>10d} {rss_delta:>10d} {tm_peak_bytes:>15d}")

            results.append({
                "runtime": "cpython",
                "filter_name": name,
                "category": CATEGORY_MAP.get(method, "Unknown"),
                "N": N,
                "baseline_rss_kb": baseline_rss_kb,
                "rss_after_kb": rss_after,
                "rss_delta_kb": rss_delta,
                "tracemalloc_bytes": tm_peak_bytes,
                "tracemalloc_kb": round(tm_peak_bytes / 1024, 2),
            })

    # Save
    csv_path = os.path.join(output_dir, "memory_results_python.csv")
    fieldnames = list(results[0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\n  Saved to {csv_path}")
    return baseline_rss_kb


# Phase 2: C memory profiling (via subprocess)

C_MEM_PROFILER_SRC = r"""
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>

extern long g_peak_mem;
extern long g_curr_mem;
extern int g_track_mem;
#include "include/filters.h"

#define MAX_FILTERS 18

typedef struct {
    const char *name;
    const char *category;
    int (*run)(const Signal *in, SignalOut *out);
} FilterEntry;

static int run_identity(const Signal *in, SignalOut *out)     { return filter_identity(in, out); }
static int run_mavg5(const Signal *in, SignalOut *out)        { return filter_moving_average(in, out, 5); }
static int run_mavg10(const Signal *in, SignalOut *out)       { return filter_moving_average(in, out, 10); }
static int run_gauss05(const Signal *in, SignalOut *out)      { return filter_gaussian_noise(in, out, 0.5, 42); }
static int run_gauss10(const Signal *in, SignalOut *out)      { return filter_gaussian_noise(in, out, 1.0, 42); }
static int run_gauss20(const Signal *in, SignalOut *out)      { return filter_gaussian_noise(in, out, 2.0, 42); }
static int run_wav_denoise(const Signal *in, SignalOut *out)  { return filter_wavelet_denoise(in, out, 4); }
static int run_wav_d1(const Signal *in, SignalOut *out)       { return filter_wavelet_notch_d1(in, out, 4); }
static int run_wav_naive(const Signal *in, SignalOut *out)    { return filter_wavelet_notch_naive(in, out, 4); }
static int run_bw_lp03(const Signal *in, SignalOut *out)      { return filter_butterworth_lp(in, out, 0.3, 4); }
static int run_bw_lp01(const Signal *in, SignalOut *out)      { return filter_butterworth_lp(in, out, 0.1, 2); }
static int run_bw_hp05(const Signal *in, SignalOut *out)      { return filter_butterworth_hp(in, out, 0.5, 2); }
static int run_med5(const Signal *in, SignalOut *out)         { return filter_median(in, out, 5); }
static int run_med11(const Signal *in, SignalOut *out)        { return filter_median(in, out, 11); }
static int run_sg_11_3(const Signal *in, SignalOut *out)      { return filter_savgol(in, out, 11, 3); }
static int run_sg_21_3(const Signal *in, SignalOut *out)      { return filter_savgol(in, out, 21, 3); }
static int run_wiener3(const Signal *in, SignalOut *out)      { return filter_wiener(in, out, 3); }
static int run_quant1(const Signal *in, SignalOut *out)       { return filter_quantize(in, out, 1); }

static FilterEntry FILTERS[MAX_FILTERS] = {
    {"Original",           "No-op",               run_identity},
    {"MovingAvg_W5",       "Smoothing",            run_mavg5},
    {"MovingAvg_W10",      "Smoothing",            run_mavg10},
    {"Gaussian_Sigma0.5",  "Noise Injection",      run_gauss05},
    {"Gaussian_Sigma1.0",  "Noise Injection",      run_gauss10},
    {"Gaussian_Sigma2.0",  "Noise Injection",      run_gauss20},
    {"Wavelet_Denoise",    "Wavelet",              run_wav_denoise},
    {"Wavelet_Notch_d1",   "Wavelet",              run_wav_d1},
    {"Wavelet_Notch_Naive","Wavelet",              run_wav_naive},
    {"Butterworth_LP_0.3", "IIR (Butterworth)",    run_bw_lp03},
    {"Butterworth_LP_0.1", "IIR (Butterworth)",    run_bw_lp01},
    {"Butterworth_HP_0.5", "IIR (Butterworth)",    run_bw_hp05},
    {"Median_K5",          "Non-linear",           run_med5},
    {"Median_K11",         "Non-linear",           run_med11},
    {"SavGol_W11_P3",      "Polynomial",           run_sg_11_3},
    {"SavGol_W21_P3",      "Polynomial",           run_sg_21_3},
    {"Wiener_K3",          "Statistical",          run_wiener3},
    {"Quantization_P1",    "Quantization",         run_quant1},
};

static long get_vmrss_kb(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    long rss = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            sscanf(line + 6, "%ld", &rss);
            break;
        }
    }
    fclose(f);
    return rss;
}

static long get_vmpeak_kb(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    long peak = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmPeak:", 7) == 0) {
            sscanf(line + 7, "%ld", &peak);
            break;
        }
    }
    fclose(f);
    return peak;
}

static void gen_signal(double *out, int n) {
    unsigned int seed = 42;
    double cumsum = 0.0;
    for (int i = 0; i < n; i++) {
        double sum = 0.0;
        for (int j = 0; j < 12; j++) {
            seed = seed * 1103515245 + 12345;
            sum += (double)(seed & 0x7FFFFFFF) / (double)0x7FFFFFFF;
        }
        cumsum += (sum - 6.0) * 0.01;
        out[i] = cumsum;
    }
}

int main(int argc, char **argv) {
    const char *output_dir = argc > 1 ? argv[1] : ".";
    int signal_lengths[] = {128, 512, 1024};
    int n_lengths = 3;

    long baseline_rss = get_vmrss_kb();
    long baseline_peak = get_vmpeak_kb();

    printf("C_BASELINE_RSS_KB=%ld\n", baseline_rss);
    printf("C_BASELINE_VMPEAK_KB=%ld\n", baseline_peak);

    /* CSV output */
    char csv_path[512];
    snprintf(csv_path, sizeof(csv_path), "%s/memory_results_c.csv", output_dir);
    FILE *fp = fopen(csv_path, "w");
    if (!fp) { fprintf(stderr, "Cannot open %s\n", csv_path); return 1; }

    fprintf(fp, "runtime,filter_name,category,N,baseline_rss_kb,rss_after_kb,rss_delta_kb\n");

    for (int li = 0; li < n_lengths; li++) {
        int N = signal_lengths[li];
        double *signal = (double *)malloc((size_t)N * sizeof(double));
        gen_signal(signal, N);
        double *out_buf = (double *)malloc((size_t)N * sizeof(double));

        Signal in_sig = { .data = signal, .length = N };
        SignalOut out_sig = { .data = out_buf, .length = N };

        for (int fi = 0; fi < MAX_FILTERS; fi++) {
            /* Settle */
            usleep(5000);
            long rss_before = get_vmrss_kb();

            /* Run filter 10 times to make RSS delta measurable */
            for (int r = 0; r < 10; r++)
                FILTERS[fi].run(&in_sig, &out_sig);

            long rss_after = get_vmrss_kb();
            long delta = rss_after - rss_before;
            if (delta < 0) delta = 0;

            fprintf(fp, "c,%s,%s,%d,%ld,%ld,%ld\n",
                    FILTERS[fi].name, FILTERS[fi].category, N,
                    baseline_rss, rss_after, delta);

            printf("  %-25s N=%4d  RSS=%6ld KB  delta=%4ld KB\n",
                   FILTERS[fi].name, N, rss_after, delta);
        }

        free(signal);
        free(out_buf);
    }

    fclose(fp);
    printf("Saved to %s\n", csv_path);
    return 0;
}
"""


def profile_c(output_dir, c_filter_dir, remote=False):
    """Build and run C memory profiler, parse results."""
    print("\n" + "=" * 60)
    print("  C (NATIVE) MEMORY PROFILE")
    print("=" * 60)

    # Write C source to temp location
    c_src_path = os.path.join(output_dir, "c_mem_profile.c")
    with open(c_src_path, "w") as f:
        f.write(C_MEM_PROFILER_SRC)

    # Build from the c_filters directory (has src/ and include/)
    src_names = "filters wavelet butterworth median savgol wiener utils mem_tracker"
    objs = " ".join(f"build/{s}.o" for s in src_names.split())

    # Compile c_mem_profile
    build_cmd = (
        f"cd {c_filter_dir} && "
        f"gcc -O2 -Wall -std=c99 -Iinclude -Isrc "
        f"-o build/c_mem_profile {c_src_path} {objs} -lm"
    )
    print(f"  Building: {build_cmd}")
    rc = os.system(build_cmd)
    if rc != 0:
        print("  BUILD FAILED")
        return 0

    # Run
    run_cmd = f"{c_filter_dir}/build/c_mem_profile {output_dir}"
    print(f"  Running: {run_cmd}")
    result = subprocess.run(run_cmd, shell=True, capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print(f"  STDERR: {result.stderr[:300]}")

    # Extract baseline
    baseline = 0
    for line in result.stdout.split("\n"):
        if line.startswith("C_BASELINE_RSS_KB="):
            baseline = int(line.split("=")[1])
    print(f"  C Baseline VmRSS: {baseline} KB")
    return baseline


# Phase 3: MicroPython memory profiling (via subprocess)

UPYTHON_MEM_SCRIPT = r"""
import gc
import sys
import os
import time
import math

# Read VmRSS from /proc/self/status
def get_rss_kb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    return int(parts[1])
    except:
        pass
    return 0

# Minimal filter implementations
def array_copy(a): return [x for x in a]
def array_zeros(n): return [0.0]*n

class RNG:
    def __init__(s,seed=42):s.st=seed&0xFFFFFFFF
    def _n(s):s.st=(s.st*1103515245+12345)&0x7FFFFFFF;return s.st
    def u(s):return(s._n()+1)/(0x7FFFFFFF+2.0)
    def g(s,mu=0,si=1):
        u1=s.u();u2=s.u()
        return mu+si*math.sqrt(-2*math.log(u1))*math.cos(2*math.pi*u2)

def f_identity(s):return array_copy(s)
def f_mavg(s,w=5):
    n=len(s);r=array_zeros(n);h=w//2
    for i in range(n):
        lo=max(0,i-h);hi=min(n,i+h+1);r[i]=sum(s[lo:hi])/(hi-lo)
    return r
def f_gauss(s,sigma=1):rng=RNG(42);return[s[i]+rng.g(0,sigma)for i in range(len(s))]
def f_haar_dec(s,level):
    coeffs=[];c=array_copy(s)
    for _ in range(level):
        n=len(c);
        if n<2:break
        h=n//2;a=array_zeros(h);d=array_zeros(h)
        sq=math.sqrt(2)
        for j in range(h):a[j]=(c[2*j]+c[2*j+1])/sq;d[j]=(c[2*j]-c[2*j+1])/sq
        coeffs.append(d);c=a
    coeffs.append(c);coeffs.reverse();return coeffs
def f_haar_rec(coeffs):
    c=coeffs[0]
    for k in range(1,len(coeffs)):
        d=coeffs[k];n=len(c);r=array_zeros(n*2);sq=math.sqrt(2)
        for j in range(n):r[2*j]=(c[j]+d[j])/sq;r[2*j+1]=(c[j]-d[j])/sq
        c=r
    return c
def f_wav_denoise(s,lv=4):
    ol=len(s);n=1
    while n<ol:n*=2
    p=s+[s[-1]]*(n-ol) if n>ol else array_copy(s)
    co=f_haar_dec(p,lv);fi=co[-1]
    se=sorted([abs(x)for x in fi])[len(fi)//2]/0.6745;th=se*math.sqrt(2*math.log(max(n,2)))
    nc=[co[0]]
    for i in range(1,len(co)):nc.append([(0 if abs(v)<=th else v-th if v>0 else v+th)for v in co[i]])
    return f_haar_rec(nc)[:ol]
def f_wav_d1(s,lv=4):
    ol=len(s);n=1
    while n<ol:n*=2
    p=s+[s[-1]]*(n-ol) if n>ol else array_copy(s)
    co=f_haar_dec(p,lv);co[-1]=array_zeros(len(co[-1]));return f_haar_rec(co)[:ol]
def f_wav_naive(s,lv=4):
    ol=len(s);n=1
    while n<ol:n*=2
    p=s+[s[-1]]*(n-ol) if n>ol else array_copy(s)
    co=f_haar_dec(p,lv);nc=[co[0]]
    for i in range(1,len(co)):nc.append(array_zeros(len(co[i])))
    return f_haar_rec(nc)[:ol]
def f_bw(s,cutoff,order,btype):
    wc=math.tan(math.pi*cutoff/2)
    if order==2:
        a0=1+math.sqrt(2)*wc+wc*wc
        if btype=="low":b=[wc*wc/a0,2*wc*wc/a0,wc*wc/a0]
        else:b=[1/a0,-2/a0,1/a0]
        a=[1,(2*(wc*wc-1))/a0,(1-math.sqrt(2)*wc+wc*wc)/a0]
        secs=[(b,a)]
    elif order==4:
        secs=[]
        for k in range(2):
            ang=math.pi*(2*k+order+1)/(2*order);re=math.cos(ang)
            a0=1-2*re*wc+wc*wc
            if btype=="low":b=[wc*wc/a0,2*wc*wc/a0,wc*wc/a0]
            else:b=[1/a0,-2/a0,1/a0]
            a=[1,(2*(wc*wc-1))/a0,(1+2*re*wc+wc*wc)/a0]
            secs.append((b,a))
    else:secs=[]
    r=array_copy(s)
    for(b,a)in secs:
        n=len(r);y=array_zeros(n)
        for i in range(n):
            y[i]=b[0]*r[i]
            if i>=1:y[i]+=b[1]*r[i-1]-a[1]*y[i-1]
            if i>=2:y[i]+=b[2]*r[i-2]-a[2]*y[i-2]
        z=array_zeros(n)
        for i in range(n-1,-1,-1):
            z[i]=b[0]*y[i]
            if i<n-1:z[i]+=b[1]*y[i+1]-a[1]*z[i+1]
            if i<n-2:z[i]+=b[2]*y[i+2]-a[2]*z[i+2]
        r=z
    return r
def f_median(s,ks=5):
    if ks%2==0:ks+=1
    n=len(s);h=ks//2;r=array_zeros(n)
    for i in range(n):lo=max(0,i-h);hi=min(n,i+h+1);w=sorted(s[lo:hi]);r[i]=w[len(w)//2]
    return r
def f_savgol(s,wl=11,po=3):
    if wl%2==0:wl+=1
    n=len(s);
    if n<wl:return array_copy(s)
    h=wl//2;r=array_copy(s);o=min(po,wl-1)
    J=[[(1 if k==0 else J_row[-1]*i) for k in range(o+1)] if True else [] for i in range(-h,h+1) for J_row in [[]]]
    J=[];
    for i in range(-h,h+1):
        row=[1.0]
        for k in range(1,o+1):row.append(row[-1]*i)
        J.append(row)
    nc=o+1;nr=wl
    JtJ=[[sum(J[r2][i]*J[r2][j]for r2 in range(nr))for j in range(nc)]for i in range(nc)]
    aug=[[JtJ[i][j]if j<nc else(1.0 if j-nc==i else 0.0)for j in range(2*nc)]for i in range(nc)]
    for col in range(nc):
        mx=col
        for row in range(col+1,nc):
            if abs(aug[row][col])>abs(aug[mx][col]):mx=row
        aug[col],aug[mx]=aug[mx],aug[col]
        pv=aug[col][col]
        if abs(pv)<1e-15:continue
        for j in range(2*nc):aug[col][j]/=pv
        for row in range(nc):
            if row==col:continue
            f=aug[row][col]
            for j in range(2*nc):aug[row][j]-=f*aug[col][j]
    inv=[[aug[i][nc+j]for j in range(nc)]for i in range(nc)]
    sg=[sum(inv[0][j]*J[k][j]for j in range(nc))for k in range(nr)]
    for i in range(h,n-h):r[i]=sum(sg[k]*s[i-h+k]for k in range(nr))
    return r
def f_wiener(s,ms=3):
    n=len(s);h=ms//2
    df=[s[i+1]-s[i]for i in range(n-1)]
    nv=sum(d*d for d in df)/(2*len(df))if df else 1
    r=array_zeros(n)
    for i in range(n):
        lo=max(0,i-h);hi=min(n,i+h+1);w=s[lo:hi]
        lm=sum(w)/len(w);lv=sum((x-lm)**2 for x in w)/len(w)
        r[i]=lm+(lv-nv)/lv*(s[i]-lm)if lv>nv else lm
    return r
def f_quant(s,p=1):return[round(x,p)for x in s]

FILTERS=[
    ("Original",lambda s:f_identity(s)),
    ("MovingAvg_W5",lambda s:f_mavg(s,5)),
    ("MovingAvg_W10",lambda s:f_mavg(s,10)),
    ("Gaussian_Sigma0.5",lambda s:f_gauss(s,0.5)),
    ("Gaussian_Sigma1.0",lambda s:f_gauss(s,1.0)),
    ("Gaussian_Sigma2.0",lambda s:f_gauss(s,2.0)),
    ("Wavelet_Denoise",lambda s:f_wav_denoise(s,4)),
    ("Wavelet_Notch_d1",lambda s:f_wav_d1(s,4)),
    ("Wavelet_Notch_Naive",lambda s:f_wav_naive(s,4)),
    ("Butterworth_LP_0.3",lambda s:f_bw(s,0.3,4,"low")),
    ("Butterworth_LP_0.1",lambda s:f_bw(s,0.1,2,"low")),
    ("Butterworth_HP_0.5",lambda s:f_bw(s,0.5,2,"high")),
    ("Median_K5",lambda s:f_median(s,5)),
    ("Median_K11",lambda s:f_median(s,11)),
    ("SavGol_W11_P3",lambda s:f_savgol(s,11,3)),
    ("SavGol_W21_P3",lambda s:f_savgol(s,21,3)),
    ("Wiener_K3",lambda s:f_wiener(s,3)),
    ("Quantization_P1",lambda s:f_quant(s,1)),
]
CATS={"Original":"No-op","MovingAvg_W5":"Smoothing","MovingAvg_W10":"Smoothing",
"Gaussian_Sigma0.5":"Noise Injection","Gaussian_Sigma1.0":"Noise Injection","Gaussian_Sigma2.0":"Noise Injection",
"Wavelet_Denoise":"Wavelet","Wavelet_Notch_d1":"Wavelet","Wavelet_Notch_Naive":"Wavelet",
"Butterworth_LP_0.3":"IIR","Butterworth_LP_0.1":"IIR","Butterworth_HP_0.5":"IIR",
"Median_K5":"Non-linear","Median_K11":"Non-linear",
"SavGol_W11_P3":"Polynomial","SavGol_W21_P3":"Polynomial",
"Wiener_K3":"Statistical","Quantization_P1":"Quantization"}

def gen_sig(n,seed=42):
    rng=RNG(seed);s=[0.0]*n;c=0
    for i in range(n):c+=rng.g()*0.01;s[i]=c
    return s

# Main
args=sys.argv[1:]
output_dir=args[0] if args else "."
try:os.makedirs(output_dir)
except:pass

signal_lengths=[128,512,1024]
baseline_rss=get_rss_kb()
gc.collect()
baseline_alloc=gc.mem_alloc()

print("UPYTHON_BASELINE_RSS_KB="+str(baseline_rss))
print("UPYTHON_BASELINE_GCALLOC="+str(baseline_alloc))

results=[]
for N in signal_lengths:
    sig=gen_sig(N,42)
    for name,fn in FILTERS:
        gc.collect()
        time.sleep_ms(10)
        rss_before=get_rss_kb()
        gc_before=gc.mem_alloc()
        fn(sig)
        rss_after=get_rss_kb()
        gc_after=gc.mem_alloc()
        gc.collect()
        delta=rss_after-rss_before
        if delta<0:delta=0
        gc_delta=gc_after-gc_before
        if gc_delta<0:gc_delta=0
        print("  %-25s N=%4d RSS=%6d delta=%4d gc_delta=%6d"%(name,N,rss_after,delta,gc_delta))
        results.append("%s,%s,%s,%d,%d,%d,%d,%d,%d"%(
            "micropython",name,CATS.get(name,"?"),N,baseline_rss,rss_after,delta,gc_delta,round(gc_delta/1024)))

csv_path=output_dir+"/memory_results_micropython.csv"
with open(csv_path,"w") as f:
    f.write("runtime,filter_name,category,N,baseline_rss_kb,rss_after_kb,rss_delta_kb,gc_delta_bytes,gc_delta_kb\n")
    for row in results:
        f.write(row+"\n")
print("Saved to "+csv_path)
"""


def profile_micropython(output_dir, mp_bin):
    """Run MicroPython memory profiler via subprocess."""
    print("\n" + "=" * 60)
    print("  MICROPYTHON MEMORY PROFILE")
    print("=" * 60)

    # Write script
    script_path = os.path.join(output_dir, "upython_mem_profile.py")
    with open(script_path, "w") as f:
        f.write(UPYTHON_MEM_SCRIPT)

    # Run
    cmd = f"{mp_bin} {script_path} {output_dir}"
    print(f"  Running: {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=600)
    print(result.stdout[-2000:] if len(result.stdout) > 2000 else result.stdout)
    if result.returncode != 0:
        print(f"  STDERR: {result.stderr[:500]}")

    baseline = 0
    for line in result.stdout.split("\n"):
        if line.startswith("UPYTHON_BASELINE_RSS_KB="):
            baseline = int(line.split("=")[1])
    print(f"  µPython Baseline VmRSS: {baseline} KB")
    return baseline


# Main

def main():
    output_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    c_filter_dir = sys.argv[2] if len(sys.argv) > 2 else "/home/pi/bench_runtime/c_filters"
    mp_bin = sys.argv[3] if len(sys.argv) > 3 else "/home/pi/micropython_src/ports/unix/build-standard/micropython"

    os.makedirs(output_dir, exist_ok=True)

    baselines = {}

    # Python
    baselines["cpython"] = profile_python(output_dir)

    # C
    baselines["c"] = profile_c(output_dir, c_filter_dir)

    # MicroPython
    baselines["micropython"] = profile_micropython(output_dir, mp_bin)

    # Save baselines
    baseline_path = os.path.join(output_dir, "memory_baseline.csv")
    with open(baseline_path, "w") as f:
        f.write("runtime,baseline_rss_kb\n")
        for rt, bl in baselines.items():
            f.write(f"{rt},{bl}\n")
    print(f"\n  Baselines saved to {baseline_path}")

    print("\n" + "=" * 60)
    print("  BASELINE RSS COMPARISON")
    print("=" * 60)
    for rt, bl in baselines.items():
        print(f"  {rt:<20s}: {bl:>8d} KB ({bl/1024:.1f} MB)")
    print("=" * 60)
    print("Done!")


if __name__ == "__main__":
    main()
