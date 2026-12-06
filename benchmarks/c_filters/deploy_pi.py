#!/usr/bin/env python3
"""
Deploy C filter sources, benchmark, and validation scripts to Raspberry Pi.
Then compile and run benchmarks remotely.
"""
import paramiko
import os
import sys
from scp import SCPClient

PI_HOST = "raspberrypi.local"
PI_USER = "pi"
PI_PASS = os.environ.get("PI_PASS", "")
PI_DIR  = "/home/pi/c_filters"

BASE = os.path.dirname(os.path.abspath(__file__))

def ssh_connect():
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(PI_HOST, username=PI_USER, password=PI_PASS, timeout=10)
    return client

def ssh_exec(client, cmd, check=True):
    print(f"  [SSH] {cmd}")
    stdin, stdout, stderr = client.exec_command(cmd, timeout=120)
    out = stdout.read().decode()
    err = stderr.read().decode()
    rc = stdout.channel.recv_exit_status()
    if out.strip():
        print(out.strip())
    if err.strip():
        print(f"  [STDERR] {err.strip()}")
    if check and rc != 0:
        print(f"  [ERROR] exit code {rc}")
    return out, err, rc

def main():
    print("=== Connecting to Raspberry Pi ===")
    client = ssh_connect()
    print("  Connected!")

    # Get system info
    print("\n=== Pi System Info ===")
    ssh_exec(client, "uname -a")
    ssh_exec(client, "cat /proc/cpuinfo | grep 'model name' | head -1")
    ssh_exec(client, "free -h | head -2")
    ssh_exec(client, "python3 --version 2>&1 || python --version 2>&1")
    ssh_exec(client, "gcc --version | head -1")

    # Create remote directory
    ssh_exec(client, f"mkdir -p {PI_DIR}/src {PI_DIR}/include {PI_DIR}/build", check=False)

    # Upload files
    print("\n=== Uploading source files ===")
    scp = SCPClient(client.get_transport())

    files_to_upload = [
        ("src/filters.c", f"{PI_DIR}/src/"),
        ("src/wavelet.c", f"{PI_DIR}/src/"),
        ("src/butterworth.c", f"{PI_DIR}/src/"),
        ("src/median.c", f"{PI_DIR}/src/"),
        ("src/savgol.c", f"{PI_DIR}/src/"),
        ("src/wiener.c", f"{PI_DIR}/src/"),
        ("src/utils.c", f"{PI_DIR}/src/"),
        ("src/utils.h", f"{PI_DIR}/src/"),
        ("include/filters.h", f"{PI_DIR}/include/"),
        ("benchmark.c", f"{PI_DIR}/"),
    ]

    for local, remote in files_to_upload:
        local_path = os.path.join(BASE, local)
        if os.path.exists(local_path):
            print(f"  Uploading {local}...")
            scp.put(local_path, remote)
        else:
            print(f"  SKIP {local} (not found)")

    # Compile on Pi
    print("\n=== Compiling on Pi ===")
    src_files = "filters wavelet butterworth median savgol wiener utils"
    for src in src_files.split():
        out, err, rc = ssh_exec(client,
            f"cd {PI_DIR} && gcc -O2 -Wall -std=c99 -fPIC -Iinclude -Isrc "
            f"-c src/{src}.c -o build/{src}.o 2>&1")
        if rc != 0:
            print(f"  COMPILE ERROR: {src}.c")
            return

    # Link shared library
    objs = " ".join(f"build/{s}.o" for s in src_files.split())
    out, err, rc = ssh_exec(client,
        f"cd {PI_DIR} && gcc -shared -o build/libfilters.so {objs} -lm 2>&1")
    if rc != 0:
        print("  LINK ERROR")
        return
    print("  libfilters.so linked OK")

    # Link benchmark
    out, err, rc = ssh_exec(client,
        f"cd {PI_DIR} && gcc -O2 -Wall -std=c99 -Iinclude -Isrc "
        f"-o build/benchmark benchmark.c {objs} -lm 2>&1")
    if rc != 0:
        print("  BENCHMARK LINK ERROR")
        return
    print("  benchmark linked OK")

    # Run benchmark
    print("\n=== Running C Benchmark on Pi ===")
    out, err, rc = ssh_exec(client,
        f"cd {PI_DIR} && ./build/benchmark --repeats 2000 --signal-lengths 128")
    
    # Save results locally
    with open(os.path.join(BASE, "build", "pi_benchmark.log"), "w") as f:
        f.write(out)
    print(f"\n  Results saved to build/pi_benchmark.log")

    # Download CSV
    try:
        scp.get(f"{PI_DIR}/c_benchmark_results.csv",
                os.path.join(BASE, "build", "pi_c_benchmark_results.csv"))
        print("  CSV downloaded to build/pi_c_benchmark_results.csv")
    except Exception as e:
        print(f"  Could not download CSV: {e}")

    scp.close()
    client.close()
    print("\n=== Done ===")

if __name__ == "__main__":
    main()
