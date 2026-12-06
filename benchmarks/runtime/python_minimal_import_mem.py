#!/usr/bin/env python3
"""
Per-filter minimal-import memory footprint test.
Each filter is run in a separate subprocess that only imports
what that specific filter needs. Measures VmRSS + VmPeak from
/proc/self/status.

Outputs: python_minimal_import_mem.csv

Usage (on the Pi):
    python3 python_minimal_import_mem.py [output_dir]
"""
import csv
import json
import os
import subprocess
import sys

N = 128

# Each entry: (filter_name, category, python_code)
# The python_code is a self-contained snippet that:
#   1. Imports only what's needed
#   2. Reads VmRSS after import (import_rss)
#   3. Creates signal + runs filter
#   4. Reads VmRSS after filter (filter_rss)
#   5. Prints JSON result

FILTER_TESTS = [
    ("None (bare python)", "Baseline", f"""
import json
def rss():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmRSS:'): return int(l.split()[1])
    return 0
def peak():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmPeak:'): return int(l.split()[1])
    return 0
bare_rss = rss()
bare_peak = peak()
print(json.dumps({{"import_rss_kb": bare_rss, "import_peak_kb": bare_peak,
                   "filter_rss_kb": bare_rss, "filter_peak_kb": bare_peak,
                   "import_list": "none"}}))
"""),

    ("None (numpy only)", "Baseline", f"""
import json, numpy as np
def rss():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmRSS:'): return int(l.split()[1])
    return 0
def peak():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmPeak:'): return int(l.split()[1])
    return 0
import_rss = rss(); import_peak = peak()
np.random.seed(42)
sig = np.cumsum(np.random.randn({N})) * 0.01
_ = np.asarray(sig)
filter_rss = rss(); filter_peak = peak()
print(json.dumps({{"import_rss_kb": import_rss, "import_peak_kb": import_peak,
                   "filter_rss_kb": filter_rss, "filter_peak_kb": filter_peak,
                   "import_list": "numpy"}}))
"""),

    ("Original (numpy)", "No-op", f"""
import json, numpy as np
def rss():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmRSS:'): return int(l.split()[1])
    return 0
def peak():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmPeak:'): return int(l.split()[1])
    return 0
import_rss = rss(); import_peak = peak()
np.random.seed(42)
sig = np.cumsum(np.random.randn({N})) * 0.01
_ = np.copy(sig)
filter_rss = rss(); filter_peak = peak()
print(json.dumps({{"import_rss_kb": import_rss, "import_peak_kb": import_peak,
                   "filter_rss_kb": filter_rss, "filter_peak_kb": filter_peak,
                   "import_list": "numpy"}}))
"""),

    ("MovingAvg_W5", "Smoothing", f"""
import json, numpy as np, pandas as pd
def rss():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmRSS:'): return int(l.split()[1])
    return 0
def peak():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmPeak:'): return int(l.split()[1])
    return 0
import_rss = rss(); import_peak = peak()
np.random.seed(42)
sig = np.cumsum(np.random.randn({N})) * 0.01
_ = pd.Series(sig).rolling(window=5, center=True, min_periods=1).mean().values
filter_rss = rss(); filter_peak = peak()
print(json.dumps({{"import_rss_kb": import_rss, "import_peak_kb": import_peak,
                   "filter_rss_kb": filter_rss, "filter_peak_kb": filter_peak,
                   "import_list": "numpy,pandas"}}))
"""),

    ("Gaussian_Sigma1.0", "Noise Injection", f"""
import json, numpy as np
def rss():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmRSS:'): return int(l.split()[1])
    return 0
def peak():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmPeak:'): return int(l.split()[1])
    return 0
import_rss = rss(); import_peak = peak()
np.random.seed(42)
sig = np.cumsum(np.random.randn({N})) * 0.01
_ = sig + np.random.normal(0, 1.0, size=len(sig))
filter_rss = rss(); filter_peak = peak()
print(json.dumps({{"import_rss_kb": import_rss, "import_peak_kb": import_peak,
                   "filter_rss_kb": filter_rss, "filter_peak_kb": filter_peak,
                   "import_list": "numpy"}}))
"""),

    ("Wavelet_Denoise", "Wavelet", f"""
import json, numpy as np, pywt
def rss():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmRSS:'): return int(l.split()[1])
    return 0
def peak():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmPeak:'): return int(l.split()[1])
    return 0
import_rss = rss(); import_peak = peak()
np.random.seed(42)
sig = np.cumsum(np.random.randn({N})) * 0.01
coeffs = pywt.wavedec(sig, 'db4', level=4)
sigma = np.median(np.abs(coeffs[-1])) / 0.6745
thresh = sigma * np.sqrt(2 * np.log(len(sig)))
new_c = [coeffs[0]] + [pywt.threshold(c, thresh, mode='soft') for c in coeffs[1:]]
_ = pywt.waverec(new_c, 'db4')[:len(sig)]
filter_rss = rss(); filter_peak = peak()
print(json.dumps({{"import_rss_kb": import_rss, "import_peak_kb": import_peak,
                   "filter_rss_kb": filter_rss, "filter_peak_kb": filter_peak,
                   "import_list": "numpy,pywt"}}))
"""),

    ("Butterworth_LP_0.3", "IIR (Butterworth)", f"""
import json, numpy as np
from scipy.signal import butter, filtfilt
def rss():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmRSS:'): return int(l.split()[1])
    return 0
def peak():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmPeak:'): return int(l.split()[1])
    return 0
import_rss = rss(); import_peak = peak()
np.random.seed(42)
sig = np.cumsum(np.random.randn({N})) * 0.01
b, a = butter(4, 0.3, btype='low', analog=False)
_ = filtfilt(b, a, sig)
filter_rss = rss(); filter_peak = peak()
print(json.dumps({{"import_rss_kb": import_rss, "import_peak_kb": import_peak,
                   "filter_rss_kb": filter_rss, "filter_peak_kb": filter_peak,
                   "import_list": "numpy,scipy.signal"}}))
"""),

    ("Median_K5", "Non-linear", f"""
import json, numpy as np
from scipy.signal import medfilt
def rss():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmRSS:'): return int(l.split()[1])
    return 0
def peak():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmPeak:'): return int(l.split()[1])
    return 0
import_rss = rss(); import_peak = peak()
np.random.seed(42)
sig = np.cumsum(np.random.randn({N})) * 0.01
_ = medfilt(sig, kernel_size=5)
filter_rss = rss(); filter_peak = peak()
print(json.dumps({{"import_rss_kb": import_rss, "import_peak_kb": import_peak,
                   "filter_rss_kb": filter_rss, "filter_peak_kb": filter_peak,
                   "import_list": "numpy,scipy.signal"}}))
"""),

    ("SavGol_W11_P3", "Polynomial", f"""
import json, numpy as np
from scipy.signal import savgol_filter
def rss():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmRSS:'): return int(l.split()[1])
    return 0
def peak():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmPeak:'): return int(l.split()[1])
    return 0
import_rss = rss(); import_peak = peak()
np.random.seed(42)
sig = np.cumsum(np.random.randn({N})) * 0.01
_ = savgol_filter(sig, 11, 3)
filter_rss = rss(); filter_peak = peak()
print(json.dumps({{"import_rss_kb": import_rss, "import_peak_kb": import_peak,
                   "filter_rss_kb": filter_rss, "filter_peak_kb": filter_peak,
                   "import_list": "numpy,scipy.signal"}}))
"""),

    ("Wiener_K3", "Statistical", f"""
import json, numpy as np
from scipy.signal import wiener
def rss():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmRSS:'): return int(l.split()[1])
    return 0
def peak():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmPeak:'): return int(l.split()[1])
    return 0
import_rss = rss(); import_peak = peak()
np.random.seed(42)
sig = np.cumsum(np.random.randn({N})) * 0.01
_ = wiener(sig, mysize=3)
filter_rss = rss(); filter_peak = peak()
print(json.dumps({{"import_rss_kb": import_rss, "import_peak_kb": import_peak,
                   "filter_rss_kb": filter_rss, "filter_peak_kb": filter_peak,
                   "import_list": "numpy,scipy.signal"}}))
"""),

    ("Quantization_P1", "Quantization", f"""
import json, numpy as np
def rss():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmRSS:'): return int(l.split()[1])
    return 0
def peak():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmPeak:'): return int(l.split()[1])
    return 0
import_rss = rss(); import_peak = peak()
np.random.seed(42)
sig = np.cumsum(np.random.randn({N})) * 0.01
_ = np.round(sig, 1)
filter_rss = rss(); filter_peak = peak()
print(json.dumps({{"import_rss_kb": import_rss, "import_peak_kb": import_peak,
                   "filter_rss_kb": filter_rss, "filter_peak_kb": filter_peak,
                   "import_list": "numpy"}}))
"""),

    ("All imports (full stack)", "Baseline", f"""
import json, numpy as np, pandas as pd, pywt
from scipy.signal import butter, filtfilt, medfilt, savgol_filter, wiener
def rss():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmRSS:'): return int(l.split()[1])
    return 0
def peak():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmPeak:'): return int(l.split()[1])
    return 0
import_rss = rss(); import_peak = peak()
print(json.dumps({{"import_rss_kb": import_rss, "import_peak_kb": import_peak,
                   "filter_rss_kb": import_rss, "filter_peak_kb": import_peak,
                   "import_list": "numpy,pandas,scipy.signal,pywt"}}))
"""),
]


def main():
    output_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(output_dir, exist_ok=True)

    results = []
    print("Python Per-Filter Minimal-Import Memory Test")
    print("=" * 70)
    print(f"  {'Filter':<30s} {'Imports':>25s} {'Import RSS':>12s} {'After RSS':>12s}")
    print(f"  {'-'*80}")

    for name, category, code in FILTER_TESTS:
        try:
            proc = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True, text=True, timeout=30
            )
            if proc.returncode != 0:
                print(f"  {name:<30s} FAILED: {proc.stderr[:100]}")
                continue
            data = json.loads(proc.stdout.strip())
            data["filter_name"] = name
            data["category"] = category
            results.append(data)
            print(f"  {name:<30s} {data['import_list']:>25s} "
                  f"{data['import_rss_kb']:>8d} KB  {data['filter_rss_kb']:>8d} KB")
        except Exception as e:
            print(f"  {name:<30s} ERROR: {e}")

    # Save CSV
    csv_path = os.path.join(output_dir, "python_minimal_import_mem.csv")
    if results:
        fieldnames = ["filter_name", "category", "import_list",
                      "import_rss_kb", "import_peak_kb",
                      "filter_rss_kb", "filter_peak_kb"]
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        print(f"\nSaved to {csv_path}")


if __name__ == "__main__":
    main()
