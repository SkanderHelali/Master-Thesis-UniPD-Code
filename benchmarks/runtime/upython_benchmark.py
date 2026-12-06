"""
MicroPython filter benchmark (single stream).

Pure-Python implementations of all 18 EVAL_FILTERS, compatible with
MicroPython's unix port. Uses time.ticks_us() for timing and
gc.mem_alloc()/gc.mem_free() for memory tracking.

Usage:
    micropython upython_benchmark.py [repeats] [output_dir]
    micropython upython_benchmark.py 500 results/micropython/single

Outputs:
    upython_benchmark_results.csv
    upython_system_info.txt
"""

import gc
import sys
import os
import time
import math

# Pure-Python math helpers (no numpy/scipy)

def array_copy(arr):
    """Return a copy of a list."""
    return [x for x in arr]

def array_zeros(n):
    """Return a list of n zeros."""
    return [0.0] * n

def array_add(a, b):
    """Element-wise addition."""
    return [a[i] + b[i] for i in range(len(a))]

def array_sub(a, b):
    """Element-wise subtraction."""
    return [a[i] - b[i] for i in range(len(a))]

def array_mul_scalar(a, s):
    """Multiply array by scalar."""
    return [x * s for x in a]

def array_median(arr):
    """Median of a list."""
    s = sorted(arr)
    n = len(s)
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2.0

def array_mean(arr):
    """Mean of a list."""
    return sum(arr) / len(arr)

def array_std(arr):
    """Standard deviation."""
    m = array_mean(arr)
    return math.sqrt(sum((x - m) ** 2 for x in arr) / len(arr))

def array_abs(arr):
    """Element-wise absolute value."""
    return [abs(x) for x in arr]

def array_round(arr, precision):
    """Element-wise round."""
    return [round(x, precision) for x in arr]


# Simple PRNG (Box-Muller for Gaussian noise)

class SimpleRNG:
    """Simple LCG-based PRNG for reproducibility."""
    def __init__(self, seed=42):
        self.state = seed & 0xFFFFFFFF

    def _next(self):
        self.state = (self.state * 1103515245 + 12345) & 0x7FFFFFFF
        return self.state

    def uniform(self):
        """Random float in (0, 1)."""
        return (self._next() + 1) / (0x7FFFFFFF + 2.0)

    def gauss(self, mu=0.0, sigma=1.0):
        """Gaussian via Box-Muller."""
        u1 = self.uniform()
        u2 = self.uniform()
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        return mu + sigma * z

    def randn_list(self, n):
        """List of n standard normal samples."""
        return [self.gauss() for _ in range(n)]


_rng = SimpleRNG(42)


# Pure-Python filter implementations

def filter_identity(signal):
    """No-op: return a copy."""
    return array_copy(signal)


def filter_moving_average(signal, window_size=5):
    """Centered moving average with min_periods=1."""
    n = len(signal)
    result = array_zeros(n)
    half = window_size // 2
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        result[i] = sum(signal[lo:hi]) / (hi - lo)
    return result


def filter_gaussian_noise(signal, sigma=1.0):
    """Add Gaussian noise."""
    rng = SimpleRNG(42)
    return [signal[i] + rng.gauss(0, sigma) for i in range(len(signal))]


# Wavelet (Haar approximation for db4-like behaviour)
# MicroPython has no pywt, so a simple Haar wavelet
# decomposition/reconstruction is implemented instead.

def _haar_decompose(signal, level):
    """Multi-level Haar wavelet decomposition."""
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
    coeffs.append(current)  # final approximation
    coeffs.reverse()  # [approx, d_deepest, ..., d_finest]
    return coeffs


def _haar_reconstruct(coeffs):
    """Multi-level Haar wavelet reconstruction."""
    current = coeffs[0]  # approximation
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
    """Wavelet denoise using Haar (soft thresholding)."""
    # Pad to power-of-2 length
    orig_len = len(signal)
    n = 1
    while n < orig_len:
        n *= 2
    padded = signal + [signal[-1]] * (n - orig_len) if n > orig_len else array_copy(signal)

    coeffs = _haar_decompose(padded, level)
    # Estimate noise from finest detail
    finest = coeffs[-1]
    abs_finest = array_abs(finest)
    sigma_est = array_median(abs_finest) / 0.6745 if abs_finest else 1.0
    threshold = sigma_est * math.sqrt(2 * math.log(max(len(padded), 2)))

    # Soft thresholding on detail coefficients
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
    """Wavelet notch d1: zero out finest detail coefficients."""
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
    """Wavelet notch naive: zero out all detail coefficients."""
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


# Butterworth (simple IIR, 2nd-order sections)
def _butter_coefs(order, cutoff, btype="low"):
    """
    Compute simple Butterworth IIR coefficients.
    cutoff is normalized frequency (0..1, 1 = Nyquist).
    Only supports order 2 and 4 (via cascaded 2nd-order sections).
    """
    # Pre-warp
    wc = math.tan(math.pi * cutoff / 2.0)

    sections = []
    if order == 2:
        # Single 2nd-order section
        a0 = 1 + math.sqrt(2) * wc + wc * wc
        if btype == "low":
            b = [wc*wc/a0, 2*wc*wc/a0, wc*wc/a0]
        else:
            b = [1.0/a0, -2.0/a0, 1.0/a0]
        a = [1.0, (2*(wc*wc - 1))/a0, (1 - math.sqrt(2)*wc + wc*wc)/a0]
        sections.append((b, a))
    elif order == 4:
        # Two cascaded 2nd-order sections
        for k in range(2):
            theta = math.pi * (2*k + 1) / (2 * order) + math.pi / 2
            alpha = -2.0 * math.cos(theta)
            # For Butterworth: poles on unit circle in s-domain
            a0 = 1 + alpha * wc + wc * wc
            if btype == "low":
                b = [wc*wc/a0, 2*wc*wc/a0, wc*wc/a0]
            else:
                b = [1.0/a0, -2.0/a0, 1.0/a0]
            a = [1.0, (2*(wc*wc - 1))/a0, (1 + alpha*wc + wc*wc)/a0]
            # Not used: the sections come from the loop below.
            pass
        # Simplified: use bilinear transform with proper pole locations
        for k in range(2):
            angle = math.pi * (2*k + order + 1) / (2 * order)
            re = math.cos(angle)
            # 2nd-order section from complex pole pair
            a0 = 1.0 - 2.0 * re * wc + wc * wc
            if btype == "low":
                b = [wc*wc/a0, 2*wc*wc/a0, wc*wc/a0]
            else:
                b = [1.0/a0, -2.0/a0, 1.0/a0]
            a = [1.0, (2.0*(wc*wc - 1.0))/a0,
                 (1.0 + 2.0*re*wc + wc*wc)/a0]
            sections.append((b, a))
    else:
        # Fallback: simple 1st order
        if btype == "low":
            alpha = wc / (1 + wc)
            b = [alpha, alpha, 0]
            a = [1, -(1 - alpha)/(1), 0]
        else:
            alpha = 1 / (1 + wc)
            b = [alpha, -alpha, 0]
            a = [1, -(1 - 1/(1+wc)), 0]
        sections.append((b, a))

    return sections


def _filtfilt_section(signal, b, a):
    """Apply a single IIR section forward-backward (zero-phase)."""
    n = len(signal)
    # Forward pass
    y = array_zeros(n)
    for i in range(n):
        y[i] = b[0] * signal[i]
        if i >= 1:
            y[i] += b[1] * signal[i-1] - a[1] * y[i-1]
        if i >= 2:
            y[i] += b[2] * signal[i-2] - a[2] * y[i-2]
    # Backward pass
    z = array_zeros(n)
    for i in range(n-1, -1, -1):
        z[i] = b[0] * y[i]
        if i < n-1:
            z[i] += b[1] * y[i+1] - a[1] * z[i+1]
        if i < n-2:
            z[i] += b[2] * y[i+2] - a[2] * z[i+2]
    return z


def filter_butterworth_lowpass(signal, cutoff=0.1, order=2):
    """Butterworth lowpass via cascaded biquads + filtfilt."""
    sections = _butter_coefs(order, cutoff, "low")
    result = array_copy(signal)
    for (b, a) in sections:
        result = _filtfilt_section(result, b, a)
    return result


def filter_butterworth_highpass(signal, cutoff=0.5, order=2):
    """Butterworth highpass via cascaded biquads + filtfilt."""
    sections = _butter_coefs(order, cutoff, "high")
    result = array_copy(signal)
    for (b, a) in sections:
        result = _filtfilt_section(result, b, a)
    return result


def filter_median(signal, kernel_size=5):
    """Median filter."""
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
    """
    Savitzky-Golay filter (simplified: uses local polynomial fitting).
    Since we can't do full least-squares easily, we approximate with
    a moving polynomial fit using Vandermonde + pseudo-inverse.
    """
    if window_length % 2 == 0:
        window_length += 1
    n = len(signal)
    if n < window_length:
        return array_copy(signal)

    half = window_length // 2
    result = array_copy(signal)

    # Precompute convolution coefficients for center point
    # Using the Gram polynomial approach for SavGol
    # For simplicity, we compute the coefficients once
    m = half
    order = min(polyorder, window_length - 1)

    # Build Vandermonde-like matrix and solve for coefficients
    # J[i,k] = i^k for i in [-m..m], k in [0..order]
    J = []
    for i in range(-m, m+1):
        row = [1.0]
        for k in range(1, order+1):
            row.append(row[-1] * i)
        J.append(row)

    # Compute (J^T J)^{-1} J^T, take first row for smoothing
    # This gives the SavGol coefficients
    ncols = order + 1
    nrows = window_length

    # J^T J
    JtJ = [[0.0]*ncols for _ in range(ncols)]
    for i in range(ncols):
        for j in range(ncols):
            s = 0.0
            for r in range(nrows):
                s += J[r][i] * J[r][j]
            JtJ[i][j] = s

    # Invert JtJ (small matrix, use Gauss-Jordan)
    aug = [[0.0]*(2*ncols) for _ in range(ncols)]
    for i in range(ncols):
        for j in range(ncols):
            aug[i][j] = JtJ[i][j]
        aug[i][ncols + i] = 1.0

    for col in range(ncols):
        # Find pivot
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

    # SavGol coefficients = first row of (J^T J)^{-1} J^T
    # i.e., c[k] = sum_j inv_JtJ[0][j] * J[k][j]
    sg_coeffs = array_zeros(nrows)
    for k in range(nrows):
        s = 0.0
        for j in range(ncols):
            s += inv_JtJ[0][j] * J[k][j]
        sg_coeffs[k] = s

    # Apply convolution
    for i in range(half, n - half):
        s = 0.0
        for k in range(nrows):
            s += sg_coeffs[k] * signal[i - half + k]
        result[i] = s

    return result


def filter_wiener(signal, mysize=3):
    """
    Simple Wiener filter approximation.
    Estimates local mean and variance, applies noise reduction.
    """
    n = len(signal)
    half = mysize // 2
    # Estimate overall noise variance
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
    """Quantize to given decimal precision."""
    return array_round(signal, precision)


# Filter registry (matching EVAL_FILTERS order)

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
    """Generate random walk test signal."""
    rng = SimpleRNG(seed)
    signal = [0.0] * n
    cumsum = 0.0
    for i in range(n):
        cumsum += rng.gauss() * 0.01
        signal[i] = cumsum
    return signal


# Benchmark engine

def benchmark_filter(name, fn, signal, n_repeats, n_warmup=20):
    """Benchmark a single filter. Returns a dict of metrics."""
    # Warmup
    for _ in range(n_warmup):
        fn(signal)

    gc.collect()

    # Timed runs
    wall_times = []
    for _ in range(n_repeats):
        t0 = time.ticks_us()
        fn(signal)
        t1 = time.ticks_us()
        wall_times.append(time.ticks_diff(t1, t0))

    # Memory measurement
    gc.collect()
    mem_before = gc.mem_alloc()
    fn(signal)
    mem_after = gc.mem_alloc()
    mem_delta = max(0, mem_after - mem_before)

    # Statistics (in microseconds)
    wall_times.sort()
    n = len(wall_times)
    median_us = wall_times[n // 2]
    mean_us = sum(wall_times) / n
    min_us = wall_times[0]
    max_us = wall_times[-1]
    q1 = wall_times[n // 4]
    q3 = wall_times[3 * n // 4]
    iqr = q3 - q1

    std_us = math.sqrt(sum((x - mean_us)**2 for x in wall_times) / n)

    N = len(signal)
    throughput = N / (median_us / 1e6) if median_us > 0 else 0

    return {
        "filter_name": name,
        "category": CATEGORY_MAP.get(name, "Unknown"),
        "N": N,
        "n_repeats": n_repeats,
        "wall_median_us": median_us,
        "wall_mean_us": round(mean_us, 2),
        "wall_std_us": round(std_us, 2),
        "wall_min_us": min_us,
        "wall_max_us": max_us,
        "wall_q1_us": q1,
        "wall_q3_us": q3,
        "wall_iqr_us": iqr,
        "peak_mem_bytes": mem_delta,
        "throughput_sps": round(throughput, 0),
    }


# CSV writer (no csv module in MicroPython)

def write_csv(filepath, headers, rows):
    """Write a CSV file manually."""
    with open(filepath, "w") as f:
        f.write(",".join(headers) + "\n")
        for row in rows:
            f.write(",".join(str(row.get(h, "")) for h in headers) + "\n")


# Main

def main():
    # Parse args (MicroPython style)
    args = sys.argv[1:]
    n_repeats = int(args[0]) if len(args) > 0 else 200
    output_dir = args[1] if len(args) > 1 else "."

    signal_lengths = [64, 128, 256, 512, 1024]

    # Create output directory
    try:
        os.makedirs(output_dir)
    except:
        pass

    # System info
    info_path = output_dir + "/upython_system_info.txt"
    with open(info_path, "w") as f:
        f.write("MicroPython Filter Benchmark - System Info\n")
        f.write("=" * 50 + "\n")
        f.write("  Runtime: MicroPython\n")
        f.write("  Version: " + sys.version + "\n")
        f.write("  Platform: " + sys.platform + "\n")
        f.write("  Repeats: " + str(n_repeats) + "\n")
        f.write("  Signal lengths: " + str(signal_lengths) + "\n")
        f.write("  Filters: " + str(len(EVAL_FILTERS)) + "\n")
        try:
            f.write("  Free mem: " + str(gc.mem_free()) + " bytes\n")
            f.write("  Alloc mem: " + str(gc.mem_alloc()) + " bytes\n")
        except:
            pass
        f.write("=" * 50 + "\n")

    print("MicroPython Filter Benchmark")
    print("============================")
    print("  Repeats:", n_repeats)
    print("  Signal lengths:", signal_lengths)
    print("  Filters:", len(EVAL_FILTERS))

    all_results = []
    for N in signal_lengths:
        signal = generate_signal(N, seed=42)

        print("\n=== N =", N, "===")
        print("  %-25s %12s %12s %12s" % ("Filter", "Median(us)", "Mean(us)", "Mem(B)"))
        print("  " + "-" * 65)

        for name, fn in EVAL_FILTERS:
            gc.collect()
            result = benchmark_filter(name, fn, signal, n_repeats)
            all_results.append(result)
            print("  %-25s %12d %12.1f %12d" % (
                name, result["wall_median_us"], result["wall_mean_us"],
                result["peak_mem_bytes"]))

    # Save results
    headers = [
        "filter_name", "category", "N", "n_repeats",
        "wall_median_us", "wall_mean_us", "wall_std_us",
        "wall_min_us", "wall_max_us", "wall_q1_us", "wall_q3_us", "wall_iqr_us",
        "peak_mem_bytes", "throughput_sps",
    ]
    csv_path = output_dir + "/upython_benchmark_results.csv"
    write_csv(csv_path, headers, all_results)
    print("\nResults saved to", csv_path)


main()
