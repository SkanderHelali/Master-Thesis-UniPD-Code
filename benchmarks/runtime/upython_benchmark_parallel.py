"""
MicroPython dual-stream filter benchmark.

Measures the cost of running two filter streams concurrently on
MicroPython. Since MicroPython has limited threading support,
we test:
  1. Sequential: filter(A) then filter(B)
  2. _thread (if available): two threads, one per stream

Reuses filter implementations from upython_benchmark.py.

Usage:
    micropython upython_benchmark_parallel.py [repeats] [output_dir]
"""

import gc
import sys
import os
import time
import math

# MicroPython has no importlib and limited import path handling, so the
# filter code of upython_benchmark.py that is needed here is duplicated.

# Pure-Python math helpers

def array_copy(arr):
    return [x for x in arr]

def array_zeros(n):
    return [0.0] * n

def array_abs(arr):
    return [abs(x) for x in arr]

def array_median(arr):
    s = sorted(arr)
    n = len(s)
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2.0

def array_round(arr, precision):
    return [round(x, precision) for x in arr]


class SimpleRNG:
    def __init__(self, seed=42):
        self.state = seed & 0xFFFFFFFF

    def _next(self):
        self.state = (self.state * 1103515245 + 12345) & 0x7FFFFFFF
        return self.state

    def uniform(self):
        return (self._next() + 1) / (0x7FFFFFFF + 2.0)

    def gauss(self, mu=0.0, sigma=1.0):
        u1 = self.uniform()
        u2 = self.uniform()
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        return mu + sigma * z


# Filter implementations (same as upython_benchmark.py)

def filter_identity(signal):
    return array_copy(signal)

def filter_moving_average(signal, window_size=5):
    n = len(signal)
    result = array_zeros(n)
    half = window_size // 2
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        result[i] = sum(signal[lo:hi]) / (hi - lo)
    return result

def filter_gaussian_noise(signal, sigma=1.0):
    rng = SimpleRNG(42)
    return [signal[i] + rng.gauss(0, sigma) for i in range(len(signal))]

def _haar_decompose(signal, level):
    coeffs = []
    current = array_copy(signal)
    for _ in range(level):
        n = len(current)
        if n < 2:
            break
        half = n // 2
        approx = array_zeros(half)
        detail = array_zeros(half)
        for j in range(half):
            approx[j] = (current[2*j] + current[2*j+1]) / math.sqrt(2)
            detail[j] = (current[2*j] - current[2*j+1]) / math.sqrt(2)
        coeffs.append(detail)
        current = approx
    coeffs.append(current)
    coeffs.reverse()
    return coeffs

def _haar_reconstruct(coeffs):
    current = coeffs[0]
    for k in range(1, len(coeffs)):
        detail = coeffs[k]
        n = len(current)
        result = array_zeros(n * 2)
        for j in range(n):
            result[2*j]   = (current[j] + detail[j]) / math.sqrt(2)
            result[2*j+1] = (current[j] - detail[j]) / math.sqrt(2)
        current = result
    return current

def filter_wavelet_denoise(signal, level=4):
    orig_len = len(signal)
    n = 1
    while n < orig_len:
        n *= 2
    padded = signal + [signal[-1]] * (n - orig_len) if n > orig_len else array_copy(signal)
    coeffs = _haar_decompose(padded, level)
    finest = coeffs[-1]
    abs_finest = array_abs(finest)
    sigma_est = array_median(abs_finest) / 0.6745 if abs_finest else 1.0
    threshold = sigma_est * math.sqrt(2 * math.log(max(len(padded), 2)))
    new_coeffs = [coeffs[0]]
    for i in range(1, len(coeffs)):
        d = coeffs[i]
        new_d = []
        for v in d:
            if abs(v) <= threshold:
                new_d.append(0.0)
            else:
                new_d.append(v - threshold if v > 0 else v + threshold)
        new_coeffs.append(new_d)
    result = _haar_reconstruct(new_coeffs)
    return result[:orig_len]

def filter_wavelet_notch_d1(signal, level=4):
    orig_len = len(signal)
    n = 1
    while n < orig_len:
        n *= 2
    padded = signal + [signal[-1]] * (n - orig_len) if n > orig_len else array_copy(signal)
    coeffs = _haar_decompose(padded, level)
    coeffs[-1] = array_zeros(len(coeffs[-1]))
    result = _haar_reconstruct(coeffs)
    return result[:orig_len]

def filter_wavelet_notch_naive(signal, level=4):
    orig_len = len(signal)
    n = 1
    while n < orig_len:
        n *= 2
    padded = signal + [signal[-1]] * (n - orig_len) if n > orig_len else array_copy(signal)
    coeffs = _haar_decompose(padded, level)
    new_coeffs = [coeffs[0]]
    for i in range(1, len(coeffs)):
        new_coeffs.append(array_zeros(len(coeffs[i])))
    result = _haar_reconstruct(new_coeffs)
    return result[:orig_len]

def _butter_coefs(order, cutoff, btype="low"):
    wc = math.tan(math.pi * cutoff / 2.0)
    sections = []
    if order == 2:
        a0 = 1 + math.sqrt(2) * wc + wc * wc
        if btype == "low":
            b = [wc*wc/a0, 2*wc*wc/a0, wc*wc/a0]
        else:
            b = [1.0/a0, -2.0/a0, 1.0/a0]
        a = [1.0, (2*(wc*wc - 1))/a0, (1 - math.sqrt(2)*wc + wc*wc)/a0]
        sections.append((b, a))
    elif order == 4:
        for k in range(2):
            angle = math.pi * (2*k + order + 1) / (2 * order)
            re = math.cos(angle)
            a0 = 1.0 - 2.0 * re * wc + wc * wc
            if btype == "low":
                b = [wc*wc/a0, 2*wc*wc/a0, wc*wc/a0]
            else:
                b = [1.0/a0, -2.0/a0, 1.0/a0]
            a = [1.0, (2.0*(wc*wc - 1.0))/a0, (1.0 + 2.0*re*wc + wc*wc)/a0]
            sections.append((b, a))
    return sections

def _filtfilt_section(signal, b, a):
    n = len(signal)
    y = array_zeros(n)
    for i in range(n):
        y[i] = b[0] * signal[i]
        if i >= 1:
            y[i] += b[1] * signal[i-1] - a[1] * y[i-1]
        if i >= 2:
            y[i] += b[2] * signal[i-2] - a[2] * y[i-2]
    z = array_zeros(n)
    for i in range(n-1, -1, -1):
        z[i] = b[0] * y[i]
        if i < n-1:
            z[i] += b[1] * y[i+1] - a[1] * z[i+1]
        if i < n-2:
            z[i] += b[2] * y[i+2] - a[2] * z[i+2]
    return z

def filter_butterworth_lowpass(signal, cutoff=0.1, order=2):
    sections = _butter_coefs(order, cutoff, "low")
    result = array_copy(signal)
    for (b, a) in sections:
        result = _filtfilt_section(result, b, a)
    return result

def filter_butterworth_highpass(signal, cutoff=0.5, order=2):
    sections = _butter_coefs(order, cutoff, "high")
    result = array_copy(signal)
    for (b, a) in sections:
        result = _filtfilt_section(result, b, a)
    return result

def filter_median(signal, kernel_size=5):
    if kernel_size % 2 == 0:
        kernel_size += 1
    n = len(signal)
    half = kernel_size // 2
    result = array_zeros(n)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        window = sorted(signal[lo:hi])
        result[i] = window[len(window) // 2]
    return result

def filter_savgol(signal, window_length=11, polyorder=3):
    if window_length % 2 == 0:
        window_length += 1
    n = len(signal)
    if n < window_length:
        return array_copy(signal)
    half = window_length // 2
    result = array_copy(signal)
    order = min(polyorder, window_length - 1)
    m = half
    J = []
    for i in range(-m, m+1):
        row = [1.0]
        for k in range(1, order+1):
            row.append(row[-1] * i)
        J.append(row)
    ncols = order + 1
    nrows = window_length
    JtJ = [[0.0]*ncols for _ in range(ncols)]
    for i in range(ncols):
        for j in range(ncols):
            s = 0.0
            for r in range(nrows):
                s += J[r][i] * J[r][j]
            JtJ[i][j] = s
    aug = [[0.0]*(2*ncols) for _ in range(ncols)]
    for i in range(ncols):
        for j in range(ncols):
            aug[i][j] = JtJ[i][j]
        aug[i][ncols + i] = 1.0
    for col in range(ncols):
        max_row = col
        for row in range(col+1, ncols):
            if abs(aug[row][col]) > abs(aug[max_row][col]):
                max_row = row
        aug[col], aug[max_row] = aug[max_row], aug[col]
        pivot = aug[col][col]
        if abs(pivot) < 1e-15:
            continue
        for j in range(2*ncols):
            aug[col][j] /= pivot
        for row in range(ncols):
            if row == col:
                continue
            factor = aug[row][col]
            for j in range(2*ncols):
                aug[row][j] -= factor * aug[col][j]
    inv_JtJ = [[aug[i][ncols+j] for j in range(ncols)] for i in range(ncols)]
    sg_coeffs = array_zeros(nrows)
    for k in range(nrows):
        s = 0.0
        for j in range(ncols):
            s += inv_JtJ[0][j] * J[k][j]
        sg_coeffs[k] = s
    for i in range(half, n - half):
        s = 0.0
        for k in range(nrows):
            s += sg_coeffs[k] * signal[i - half + k]
        result[i] = s
    return result

def filter_wiener(signal, mysize=3):
    n = len(signal)
    half = mysize // 2
    diffs = [signal[i+1] - signal[i] for i in range(n-1)]
    noise_var = sum(d*d for d in diffs) / (2.0 * len(diffs)) if diffs else 1.0
    result = array_zeros(n)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        window = signal[lo:hi]
        local_mean = sum(window) / len(window)
        local_var = sum((x - local_mean)**2 for x in window) / len(window)
        if local_var > noise_var:
            result[i] = local_mean + (local_var - noise_var) / local_var * (signal[i] - local_mean)
        else:
            result[i] = local_mean
    return result

def filter_quantize(signal, precision=1):
    return array_round(signal, precision)


# Filter registry

EVAL_FILTERS = [
    ("Original",            lambda s: filter_identity(s)),
    ("MovingAvg_W5",        lambda s: filter_moving_average(s, 5)),
    ("MovingAvg_W10",       lambda s: filter_moving_average(s, 10)),
    ("Gaussian_Sigma0.5",   lambda s: filter_gaussian_noise(s, 0.5)),
    ("Gaussian_Sigma1.0",   lambda s: filter_gaussian_noise(s, 1.0)),
    ("Gaussian_Sigma2.0",   lambda s: filter_gaussian_noise(s, 2.0)),
    ("Wavelet_Denoise",     lambda s: filter_wavelet_denoise(s, 4)),
    ("Wavelet_Notch_d1",    lambda s: filter_wavelet_notch_d1(s, 4)),
    ("Wavelet_Notch_Naive", lambda s: filter_wavelet_notch_naive(s, 4)),
    ("Butterworth_LP_0.3",  lambda s: filter_butterworth_lowpass(s, 0.3, 4)),
    ("Butterworth_LP_0.1",  lambda s: filter_butterworth_lowpass(s, 0.1, 2)),
    ("Butterworth_HP_0.5",  lambda s: filter_butterworth_highpass(s, 0.5, 2)),
    ("Median_K5",           lambda s: filter_median(s, 5)),
    ("Median_K11",          lambda s: filter_median(s, 11)),
    ("SavGol_W11_P3",       lambda s: filter_savgol(s, 11, 3)),
    ("SavGol_W21_P3",       lambda s: filter_savgol(s, 21, 3)),
    ("Wiener_K3",           lambda s: filter_wiener(s, 3)),
    ("Quantization_P1",     lambda s: filter_quantize(s, 1)),
]

CATEGORY_MAP = {
    "Original": "No-op",
    "MovingAvg_W5": "Smoothing", "MovingAvg_W10": "Smoothing",
    "Gaussian_Sigma0.5": "Noise Injection", "Gaussian_Sigma1.0": "Noise Injection",
    "Gaussian_Sigma2.0": "Noise Injection",
    "Wavelet_Denoise": "Wavelet", "Wavelet_Notch_d1": "Wavelet",
    "Wavelet_Notch_Naive": "Wavelet",
    "Butterworth_LP_0.3": "IIR (Butterworth)", "Butterworth_LP_0.1": "IIR (Butterworth)",
    "Butterworth_HP_0.5": "IIR (Butterworth)",
    "Median_K5": "Non-linear", "Median_K11": "Non-linear",
    "SavGol_W11_P3": "Polynomial", "SavGol_W21_P3": "Polynomial",
    "Wiener_K3": "Statistical",
    "Quantization_P1": "Quantization",
}


# Test signal generation

def generate_signal(n, seed=42):
    rng = SimpleRNG(seed)
    signal = [0.0] * n
    cumsum = 0.0
    for i in range(n):
        cumsum += rng.gauss() * 0.01
        signal[i] = cumsum
    return signal


# Parallel benchmark

def benchmark_dual_sequential(name, fn, sig_a, sig_b, n_repeats, n_warmup=10):
    """Run filter on both streams sequentially, measure total time."""
    for _ in range(n_warmup):
        fn(sig_a)
        fn(sig_b)
    gc.collect()

    wall_times = []
    for _ in range(n_repeats):
        t0 = time.ticks_us()
        fn(sig_a)
        fn(sig_b)
        t1 = time.ticks_us()
        wall_times.append(time.ticks_diff(t1, t0))

    wall_times.sort()
    n = len(wall_times)
    gc.collect()
    mem_before = gc.mem_alloc()
    fn(sig_a)
    fn(sig_b)
    mem_after = gc.mem_alloc()

    return {
        "wall_median_us": wall_times[n // 2],
        "wall_mean_us": round(sum(wall_times) / n, 2),
        "mem_bytes": max(0, mem_after - mem_before),
    }


def benchmark_dual_threaded(name, fn, sig_a, sig_b, n_repeats, n_warmup=10):
    """Run filter on both streams via _thread, measure total time."""
    try:
        import _thread
    except ImportError:
        return None  # _thread not available

    for _ in range(n_warmup):
        fn(sig_a)
        fn(sig_b)
    gc.collect()

    wall_times = []
    lock = _thread.allocate_lock()
    done = [False]

    def worker(signal):
        for _ in range(n_repeats):
            fn(signal)
        lock.acquire()
        done[0] = True
        lock.release()

    for _ in range(n_repeats):
        done[0] = False
        t0 = time.ticks_us()
        _thread.start_new_thread(worker_single, (fn, sig_b))
        fn(sig_a)
        # Wait for thread
        while True:
            lock.acquire()
            is_done = done[0]
            lock.release()
            if is_done:
                break
            time.sleep_ms(1)
        t1 = time.ticks_us()
        wall_times.append(time.ticks_diff(t1, t0))

    wall_times.sort()
    n = len(wall_times)

    return {
        "wall_median_us": wall_times[n // 2],
        "wall_mean_us": round(sum(wall_times) / n, 2),
        "mem_bytes": 0,
    }


def worker_single(fn, signal):
    """Thread worker that applies filter once."""
    fn(signal)


# CSV writer

def write_csv(filepath, headers, rows):
    with open(filepath, "w") as f:
        f.write(",".join(headers) + "\n")
        for row in rows:
            f.write(",".join(str(row.get(h, "")) for h in headers) + "\n")


# Main

def main():
    args = sys.argv[1:]
    n_repeats = int(args[0]) if len(args) > 0 else 100
    output_dir = args[1] if len(args) > 1 else "."

    try:
        os.makedirs(output_dir)
    except:
        pass

    N = 128  # Fixed signal length for parallel benchmark
    sig_a = generate_signal(N, seed=42)
    sig_b = generate_signal(N, seed=137)

    print("MicroPython Parallel Filter Benchmark")
    print("=====================================")
    print("  N:", N, " Repeats:", n_repeats)
    print("  Modes: sequential", end="")

    has_thread = False
    try:
        import _thread
        has_thread = True
        print(", _thread")
    except ImportError:
        print(" (_thread NOT available)")

    print()

    all_results = []

    print("  %-25s %14s %14s %10s" % (
        "Filter", "Sequential(us)", "Threaded(us)", "Overhead%"))
    print("  " + "-" * 70)

    for name, fn in EVAL_FILTERS:
        gc.collect()

        # Sequential
        seq = benchmark_dual_sequential(name, fn, sig_a, sig_b, n_repeats)

        # Threaded (if available)
        thr_wall = 0
        thr_overhead = 0.0
        if has_thread:
            thr = benchmark_dual_threaded(name, fn, sig_a, sig_b, n_repeats)
            if thr:
                thr_wall = thr["wall_median_us"]
                if seq["wall_median_us"] > 0:
                    thr_overhead = (thr_wall - seq["wall_median_us"]) / seq["wall_median_us"] * 100
        else:
            thr_wall = 0
            thr_overhead = 0.0

        print("  %-25s %14d %14d %9.1f%%" % (
            name, seq["wall_median_us"],
            thr_wall, thr_overhead))

        seq_tp = (2 * N) / (seq["wall_median_us"] / 1e6) if seq["wall_median_us"] > 0 else 0
        thr_tp = (2 * N) / (thr_wall / 1e6) if thr_wall > 0 else 0

        all_results.append({
            "filter_name": name,
            "category": CATEGORY_MAP.get(name, "Unknown"),
            "N": N,
            "n_repeats": n_repeats,
            "seq_wall_median_us": seq["wall_median_us"],
            "seq_wall_mean_us": seq["wall_mean_us"],
            "seq_mem_bytes": seq["mem_bytes"],
            "thr_wall_median_us": thr_wall,
            "thr_overhead_pct": round(thr_overhead, 2),
            "seq_throughput_sps": round(seq_tp, 0),
            "thr_throughput_sps": round(thr_tp, 0),
        })

    headers = [
        "filter_name", "category", "N", "n_repeats",
        "seq_wall_median_us", "seq_wall_mean_us", "seq_mem_bytes",
        "thr_wall_median_us", "thr_overhead_pct",
        "seq_throughput_sps", "thr_throughput_sps",
    ]
    csv_path = output_dir + "/upython_parallel_results.csv"
    write_csv(csv_path, headers, all_results)
    print("\nResults saved to", csv_path)


main()
