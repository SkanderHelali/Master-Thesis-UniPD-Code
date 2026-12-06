#!/usr/bin/env python3
"""
Validate C filter outputs against the Python SensorFilter.

For every filter and every test signal length, this script:
  1. Generates the same test signal (seed=42)
  2. Applies the Python SensorFilter
  3. Calls the C filter via ctypes
  4. Asserts max|py - c| < tolerance

Usage:
    # Build the shared library first:
    make lib

    # Run validation:
    python3 test_validation.py

    # Verbose mode (print per-filter results):
    python3 test_validation.py -v
"""

import ctypes
import os
import sys
import numpy as np
import argparse

# Add the python_filters directory to the path to import SensorFilter
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python_filters'))
from benchmark_filters import SensorFilter, EVAL_FILTERS


# Load the C shared library
def load_library():
    """Load libfilters.so from the build directory."""
    lib_path = os.path.join(os.path.dirname(__file__), 'build', 'libfilters.so')
    if not os.path.exists(lib_path):
        print(f"ERROR: {lib_path} not found. Run 'make lib' first.")
        sys.exit(1)
    return ctypes.CDLL(lib_path)


# ctypes wrappers
class CSignal(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.POINTER(ctypes.c_double)),
        ("length", ctypes.c_int),
    ]

class CSignalOut(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.POINTER(ctypes.c_double)),
        ("length", ctypes.c_int),
    ]


def make_signal(arr):
    """Convert a numpy array to a CSignal."""
    arr = np.ascontiguousarray(arr, dtype=np.float64)
    sig = CSignal()
    sig.data = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    sig.length = ctypes.c_int(len(arr))
    return sig, arr  # return arr to keep reference alive


def make_output(n):
    """Create a CSignalOut with allocated buffer."""
    buf = np.zeros(n, dtype=np.float64)
    out = CSignalOut()
    out.data = buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    out.length = ctypes.c_int(n)
    return out, buf


def call_c_filter(lib, filter_name, signal, filt_config):
    """Call the appropriate C filter function and return the output array."""
    N = len(signal)
    in_sig, in_arr = make_signal(signal)
    out_sig, out_arr = make_output(N)

    method = filt_config.get("method")

    if method is None:
        rc = lib.filter_identity(ctypes.byref(in_sig), ctypes.byref(out_sig))

    elif method == "moving_average":
        ws = filt_config.get("window_size", 5)
        rc = lib.filter_moving_average(
            ctypes.byref(in_sig), ctypes.byref(out_sig), ctypes.c_int(ws))

    elif method == "gaussian_noise":
        # Gaussian noise uses a different RNG in C (PCG32) than in Python (NumPy MT19937),
        # so output equality cannot be validated for this filter.
        return None, "skip_gaussian"

    elif method == "wavelet_denoise":
        level = filt_config.get("level", 4)
        rc = lib.filter_wavelet_denoise(
            ctypes.byref(in_sig), ctypes.byref(out_sig), ctypes.c_int(level))

    elif method == "wavelet_d1_notch":
        level = filt_config.get("level", 4)
        rc = lib.filter_wavelet_notch_d1(
            ctypes.byref(in_sig), ctypes.byref(out_sig), ctypes.c_int(level))

    elif method == "wavelet_notch":
        level = filt_config.get("level", 4)
        rc = lib.filter_wavelet_notch_naive(
            ctypes.byref(in_sig), ctypes.byref(out_sig), ctypes.c_int(level))

    elif method == "butterworth_lowpass":
        cutoff = filt_config.get("cutoff", 0.1)
        order = filt_config.get("order", 2)
        rc = lib.filter_butterworth_lp(
            ctypes.byref(in_sig), ctypes.byref(out_sig),
            ctypes.c_double(cutoff), ctypes.c_int(order))

    elif method == "butterworth_highpass":
        cutoff = filt_config.get("cutoff", 0.5)
        order = filt_config.get("order", 2)
        rc = lib.filter_butterworth_hp(
            ctypes.byref(in_sig), ctypes.byref(out_sig),
            ctypes.c_double(cutoff), ctypes.c_int(order))

    elif method == "median":
        ks = filt_config.get("kernel_size", 5)
        rc = lib.filter_median(
            ctypes.byref(in_sig), ctypes.byref(out_sig), ctypes.c_int(ks))

    elif method == "savgol":
        wl = filt_config.get("window_length", 11)
        po = filt_config.get("polyorder", 3)
        rc = lib.filter_savgol(
            ctypes.byref(in_sig), ctypes.byref(out_sig),
            ctypes.c_int(wl), ctypes.c_int(po))

    elif method == "wiener":
        ms = filt_config.get("mysize", 3)
        rc = lib.filter_wiener(
            ctypes.byref(in_sig), ctypes.byref(out_sig), ctypes.c_int(ms))

    elif method == "quantize":
        prec = filt_config.get("precision", 1)
        rc = lib.filter_quantize(
            ctypes.byref(in_sig), ctypes.byref(out_sig), ctypes.c_int(prec))

    else:
        return None, f"unknown method: {method}"

    if rc != 0:
        return None, f"C function returned error code {rc}"

    return out_arr.copy(), None


# Validation
def validate_filter(lib, filt_config, signal, tolerance, verbose=False):
    """
    Compare C and Python filter outputs.
    Returns (passed: bool, max_diff: float, message: str)
    """
    name = filt_config["name"]
    method = filt_config.get("method")

    # Python reference
    if method is None:
        py_out = np.asarray(signal)
    else:
        params = {k: v for k, v in filt_config.items() if k not in ("name", "method")}
        sf = SensorFilter(method=method, **params)
        # Fix seed for gaussian noise
        np.random.seed(42)
        py_out = sf.apply(signal)

    # C output
    c_out, err = call_c_filter(lib, name, signal, filt_config)

    if err == "skip_gaussian":
        return True, 0.0, f"{name}: SKIPPED (different RNG — statistical validation only)"

    if err is not None:
        return False, float('inf'), f"{name}: ERROR — {err}"

    # Compare
    diff = np.abs(py_out[:len(c_out)] - c_out[:len(py_out)])
    max_diff = float(np.max(diff))

    passed = max_diff < tolerance
    status = "PASS" if passed else "FAIL"

    msg = f"{name}: {status} (max_diff = {max_diff:.2e}, tol = {tolerance:.0e})"
    return passed, max_diff, msg


def main():
    parser = argparse.ArgumentParser(description="Validate C filters against Python")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Print per-filter results")
    parser.add_argument("--tolerance", type=float, default=1e-6,
                        help="Max absolute difference tolerance (default: 1e-6)")
    parser.add_argument("--signal-lengths", type=int, nargs="+",
                        default=[64, 128, 256, 512, 1024],
                        help="Signal lengths to test")
    args = parser.parse_args()

    lib = load_library()

    print("=" * 70)
    print("  C Filter Validation — Python vs. C Output Comparison")
    print("=" * 70)
    print(f"  Tolerance: {args.tolerance:.0e}")
    print(f"  Signal lengths: {args.signal_lengths}")
    print(f"  Filters: {len(EVAL_FILTERS)}")
    print()

    total_pass = 0
    total_fail = 0
    total_skip = 0
    failures = []

    for N in args.signal_lengths:
        np.random.seed(42)
        signal = np.cumsum(np.random.randn(N)) * 0.01

        print(f"--- N = {N} ---")

        for filt in EVAL_FILTERS:
            passed, max_diff, msg = validate_filter(
                lib, filt, signal, args.tolerance, args.verbose)

            if "SKIPPED" in msg:
                total_skip += 1
                if args.verbose:
                    print(f"  {msg}")
            elif passed:
                total_pass += 1
                if args.verbose:
                    print(f"  {msg}")
            else:
                total_fail += 1
                failures.append((N, msg))
                print(f"  {msg}")

        print()

    # Summary
    print("=" * 70)
    print(f"  RESULTS: {total_pass} passed, {total_fail} failed, {total_skip} skipped")
    print("=" * 70)

    if failures:
        print("\nFAILURES:")
        for N, msg in failures:
            print(f"  [N={N}] {msg}")
        print()

    # Gaussian noise
    print("NOTE: Gaussian noise filters are skipped because the C implementation")
    print("uses PCG32 + Box-Muller while Python uses MT19937 + Ziggurat.")
    print("The outputs are statistically equivalent but not bit-identical.")
    print("To validate, compare distribution properties (mean ≈ 0, std ≈ sigma).")

    sys.exit(0 if total_fail == 0 else 1)


if __name__ == "__main__":
    main()
