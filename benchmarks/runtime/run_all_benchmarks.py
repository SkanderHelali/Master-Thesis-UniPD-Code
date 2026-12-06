#!/usr/bin/env python3
"""
Benchmark orchestrator.

Deploys and runs Python, C, and MicroPython filter benchmarks on the
Raspberry Pi via SSH. All results are downloaded back to the local
directory tree next to this script.

Usage:
    python run_all_benchmarks.py                   # Run everything
    python run_all_benchmarks.py --skip-micropython  # Skip MicroPython
    python run_all_benchmarks.py --skip-c            # Skip C
    python run_all_benchmarks.py --skip-python       # Skip Python
    python run_all_benchmarks.py --repeats 500       # Custom repeat count

Requires: paramiko, scp  (pip install paramiko scp)
"""

import argparse
import os
import sys
import time

import paramiko
from scp import SCPClient

# Connection settings
PI_HOST = "raspberrypi.local"
PI_USER = "pi"
PI_PASS = os.environ.get("PI_PASS", "")
PI_WORK = "/home/pi/bench_runtime"

# Local paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PREV_DIR = os.path.dirname(SCRIPT_DIR)
COMP_LOAD_DIR = os.path.join(PREV_DIR, "python_filters")
C_FILTER_DIR = os.path.join(PREV_DIR, "c_filters")

LOCAL_PY_SINGLE = os.path.join(SCRIPT_DIR, "python", "single")
LOCAL_PY_DUAL = os.path.join(SCRIPT_DIR, "python", "dual")
LOCAL_C_SINGLE = os.path.join(SCRIPT_DIR, "c", "single")
LOCAL_C_DUAL = os.path.join(SCRIPT_DIR, "c", "dual")
LOCAL_MP_SINGLE = os.path.join(SCRIPT_DIR, "micropython", "single")
LOCAL_MP_DUAL = os.path.join(SCRIPT_DIR, "micropython", "dual")

# Signal lengths for benchmarks
SIGNAL_LENGTHS = "64 128 256 512 1024"


def ssh_connect():
    """Establish SSH connection to the Pi."""
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    print(f"Connecting to {PI_USER}@{PI_HOST}...")
    client.connect(PI_HOST, username=PI_USER, password=PI_PASS, timeout=15)
    print("  Connected!")
    return client


def ssh_exec(client, cmd, check=True, timeout=600):
    """Execute a command over SSH and return (stdout, stderr, exit_code)."""
    print(f"  [SSH] {cmd}")
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode()
    err = stderr.read().decode()
    rc = stdout.channel.recv_exit_status()
    if out.strip():
        # Print first 80 lines max to avoid flooding
        lines = out.strip().split("\n")
        for line in lines[:80]:
            print(f"    {line}")
        if len(lines) > 80:
            print(f"    ... ({len(lines) - 80} more lines)")
    if err.strip():
        print(f"  [STDERR] {err.strip()[:500]}")
    if check and rc != 0:
        print(f"  [ERROR] exit code {rc}")
    return out, err, rc


def scp_upload(scp_client, local_path, remote_path):
    """Upload a file via SCP."""
    if os.path.exists(local_path):
        print(f"  Uploading {os.path.basename(local_path)}...")
        scp_client.put(local_path, remote_path)
    else:
        print(f"  SKIP {local_path} (not found)")


def scp_download(scp_client, remote_path, local_path):
    """Download a file via SCP, creating local dirs if needed."""
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    try:
        scp_client.get(remote_path, local_path)
        print(f"  Downloaded {os.path.basename(remote_path)} → {local_path}")
    except Exception as e:
        print(f"  Could not download {remote_path}: {e}")


def print_header(title):
    """Print a section header."""
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


# Phase 0: system info
def phase_system_info(client):
    """Collect and display Pi system information."""
    print_header("RASPBERRY PI SYSTEM INFO")
    ssh_exec(client, "uname -a")
    ssh_exec(client, "cat /proc/cpuinfo | grep 'model name' | head -1")
    ssh_exec(client, "cat /proc/cpuinfo | grep 'Hardware' | head -1")
    ssh_exec(client, "free -h | head -2")
    ssh_exec(client, "python3 --version 2>&1")
    ssh_exec(client, "gcc --version | head -1")
    ssh_exec(client, "micropython --version 2>&1 || echo 'MicroPython not found'")
    ssh_exec(client, f"mkdir -p {PI_WORK}", check=False)


# Phase 1: Python (CPython) benchmarks
def phase_python(client, scp_client, repeats):
    """Deploy and run CPython benchmarks."""
    print_header("PHASE 1: PYTHON (CPython) BENCHMARKS")
    remote_dir = f"{PI_WORK}/python"
    ssh_exec(client, f"mkdir -p {remote_dir}")

    # Upload benchmark scripts
    scp_upload(scp_client,
               os.path.join(COMP_LOAD_DIR, "benchmark_filters.py"),
               f"{remote_dir}/")
    scp_upload(scp_client,
               os.path.join(COMP_LOAD_DIR, "benchmark_parallel.py"),
               f"{remote_dir}/")

    # 1a. Single-stream benchmark
    print_header("1a. Python Single-Stream Benchmark")
    ssh_exec(client,
             f"cd {remote_dir} && python3 benchmark_filters.py "
             f"--repeats {repeats} --signal-lengths {SIGNAL_LENGTHS} "
             f"--output-dir {remote_dir}/single",
             timeout=1800)

    # Download results
    for fname in ["benchmark_results.csv", "benchmark_summary.csv",
                   "benchmark_system_info.txt", "benchmark_system_info.json"]:
        scp_download(scp_client,
                     f"{remote_dir}/single/{fname}",
                     os.path.join(LOCAL_PY_SINGLE, fname))

    # 1b. Dual-stream benchmark
    print_header("1b. Python Dual-Stream Benchmark")
    ssh_exec(client,
             f"cd {remote_dir} && python3 benchmark_parallel.py "
             f"--repeats {repeats} --signal-lengths 128 "
             f"--output-dir {remote_dir}/dual",
             timeout=1800)

    # Download results
    for fname in ["parallel_results.csv", "parallel_summary.csv",
                   "parallel_overhead.csv",
                   "parallel_system_info.txt", "parallel_system_info.json"]:
        scp_download(scp_client,
                     f"{remote_dir}/dual/{fname}",
                     os.path.join(LOCAL_PY_DUAL, fname))


# Phase 2: C (native) benchmarks
def phase_c(client, scp_client, repeats):
    """Deploy, compile, and run C benchmarks."""
    print_header("PHASE 2: C (NATIVE) BENCHMARKS")
    remote_dir = f"{PI_WORK}/c_filters"
    ssh_exec(client, f"mkdir -p {remote_dir}/src {remote_dir}/include {remote_dir}/build")

    # Upload C sources
    c_src_files = [
        ("src/filters.c", f"{remote_dir}/src/"),
        ("src/wavelet.c", f"{remote_dir}/src/"),
        ("src/butterworth.c", f"{remote_dir}/src/"),
        ("src/median.c", f"{remote_dir}/src/"),
        ("src/savgol.c", f"{remote_dir}/src/"),
        ("src/wiener.c", f"{remote_dir}/src/"),
        ("src/utils.c", f"{remote_dir}/src/"),
        ("src/utils.h", f"{remote_dir}/src/"),
        ("src/mem_tracker.c", f"{remote_dir}/src/"),
        ("include/filters.h", f"{remote_dir}/include/"),
        ("benchmark.c", f"{remote_dir}/"),
        ("Makefile", f"{remote_dir}/"),
    ]
    for local_rel, remote_path in c_src_files:
        scp_upload(scp_client,
                   os.path.join(C_FILTER_DIR, local_rel),
                   remote_path)

    # Upload parallel benchmark
    scp_upload(scp_client,
               os.path.join(SCRIPT_DIR, "benchmark_parallel.c"),
               f"{remote_dir}/")

    # Compile on Pi (native, no cross-compile)
    print("\n  Compiling C sources on Pi...")
    src_names = "filters wavelet butterworth median savgol wiener utils mem_tracker"
    for src in src_names.split():
        out, err, rc = ssh_exec(client,
            f"cd {remote_dir} && gcc -O2 -Wall -std=c99 -fPIC -Iinclude -Isrc "
            f"-c src/{src}.c -o build/{src}.o 2>&1")
        if rc != 0:
            print(f"  COMPILE ERROR: {src}.c")
            return

    # Link benchmark (single-stream)
    objs = " ".join(f"build/{s}.o" for s in src_names.split())
    out, err, rc = ssh_exec(client,
        f"cd {remote_dir} && gcc -O2 -Wall -std=c99 -Iinclude -Isrc "
        f"-o build/benchmark benchmark.c {objs} -lm 2>&1")
    if rc != 0:
        print("  BENCHMARK LINK ERROR")
        return
    print("  Single-stream benchmark linked OK")

    # Link parallel benchmark
    out, err, rc = ssh_exec(client,
        f"cd {remote_dir} && gcc -O2 -Wall -std=c99 -Iinclude -Isrc "
        f"-o build/benchmark_parallel benchmark_parallel.c {objs} -lm -lpthread 2>&1")
    if rc != 0:
        print("  PARALLEL BENCHMARK LINK ERROR")
        return
    print("  Parallel benchmark linked OK")

    # 2a. Single-stream C benchmark
    print_header("2a. C Single-Stream Benchmark")
    ssh_exec(client,
             f"cd {remote_dir} && ./build/benchmark "
             f"--repeats {repeats * 5} "
             f"--signal-lengths {SIGNAL_LENGTHS} "
             f"--output-dir {remote_dir}",
             timeout=600)

    scp_download(scp_client,
                 f"{remote_dir}/c_benchmark_results.csv",
                 os.path.join(LOCAL_C_SINGLE, "c_benchmark_results.csv"))

    # 2b. Dual-stream C benchmark
    print_header("2b. C Dual-Stream Benchmark")
    ssh_exec(client,
             f"cd {remote_dir} && ./build/benchmark_parallel "
             f"--repeats {repeats * 5} "
             f"--signal-lengths 128 "
             f"--output-dir {remote_dir}",
             timeout=600)

    scp_download(scp_client,
                 f"{remote_dir}/c_parallel_results.csv",
                 os.path.join(LOCAL_C_DUAL, "c_parallel_results.csv"))


# Phase 3: MicroPython benchmarks
def phase_micropython(client, scp_client, repeats):
    """Deploy and run MicroPython benchmarks."""
    print_header("PHASE 3: MICROPYTHON BENCHMARKS")
    remote_dir = f"{PI_WORK}/micropython"
    ssh_exec(client, f"mkdir -p {remote_dir}")

    # Check if MicroPython is installed
    out, err, rc = ssh_exec(client, "which micropython 2>&1", check=False)
    if rc != 0:
        print("  MicroPython not found, attempting install...")
        ssh_exec(client, "sudo apt-get update -qq && sudo apt-get install -y -qq micropython 2>&1",
                 check=False, timeout=120)
        out, err, rc = ssh_exec(client, "which micropython 2>&1", check=False)
        if rc != 0:
            # Try snap
            ssh_exec(client, "sudo snap install micropython 2>&1", check=False, timeout=120)
            out, err, rc = ssh_exec(client, "which micropython 2>&1", check=False)
            if rc != 0:
                print("  WARNING: MicroPython could not be installed. Skipping.")
                return

    ssh_exec(client, "micropython --version 2>&1", check=False)

    # Upload MicroPython benchmark scripts
    scp_upload(scp_client,
               os.path.join(SCRIPT_DIR, "upython_benchmark.py"),
               f"{remote_dir}/")
    scp_upload(scp_client,
               os.path.join(SCRIPT_DIR, "upython_benchmark_parallel.py"),
               f"{remote_dir}/")

    # 3a. Single-stream MicroPython benchmark
    print_header("3a. MicroPython Single-Stream Benchmark")
    mp_repeats = max(repeats // 2, 100)  # fewer repeats, MicroPython is slow
    ssh_exec(client,
             f"cd {remote_dir} && micropython upython_benchmark.py "
             f"{mp_repeats} {remote_dir}/single",
             timeout=3600)

    scp_download(scp_client,
                 f"{remote_dir}/single/upython_benchmark_results.csv",
                 os.path.join(LOCAL_MP_SINGLE, "upython_benchmark_results.csv"))
    scp_download(scp_client,
                 f"{remote_dir}/single/upython_system_info.txt",
                 os.path.join(LOCAL_MP_SINGLE, "upython_system_info.txt"))

    # 3b. Dual-stream MicroPython benchmark
    print_header("3b. MicroPython Dual-Stream Benchmark")
    ssh_exec(client,
             f"cd {remote_dir} && micropython upython_benchmark_parallel.py "
             f"{mp_repeats} {remote_dir}/dual",
             timeout=3600)

    scp_download(scp_client,
                 f"{remote_dir}/dual/upython_parallel_results.csv",
                 os.path.join(LOCAL_MP_DUAL, "upython_parallel_results.csv"))


# Main
def main():
    parser = argparse.ArgumentParser(
        description="Benchmark Orchestrator — deploy & run on Pi")
    parser.add_argument("--repeats", type=int, default=1000,
                        help="Repetitions per filter (default: 1000)")
    parser.add_argument("--skip-python", action="store_true")
    parser.add_argument("--skip-c", action="store_true")
    parser.add_argument("--skip-micropython", action="store_true")
    args = parser.parse_args()

    print(f"Benchmark Orchestrator")
    print(f"{'='*50}")
    print(f"  Target: {PI_USER}@{PI_HOST}")
    print(f"  Repeats: {args.repeats}")
    print(f"  Signal lengths: {SIGNAL_LENGTHS}")
    print(f"  Skip Python: {args.skip_python}")
    print(f"  Skip C: {args.skip_c}")
    print(f"  Skip MicroPython: {args.skip_micropython}")
    print()

    t_start = time.time()

    client = ssh_connect()
    scp_client = SCPClient(client.get_transport())

    try:
        phase_system_info(client)

        if not args.skip_python:
            phase_python(client, scp_client, args.repeats)

        if not args.skip_c:
            phase_c(client, scp_client, args.repeats)

        if not args.skip_micropython:
            phase_micropython(client, scp_client, args.repeats)

    finally:
        scp_client.close()
        client.close()

    elapsed = time.time() - t_start
    print_header("ALL DONE")
    print(f"  Total time: {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"  Results saved to: {SCRIPT_DIR}")


if __name__ == "__main__":
    main()
