#!/usr/bin/env python3
"""
receiver.py — Raspberry Pi Serial Receiver for Arduino Anti-Fingerprinting Filters

Receiver for the non-reversible filter firmware (filters QT, CB, DR, GN, PT).
8-field $DATA lines include the raw values, from which the receiver computes
MSE/MAE utility loss in real time; it also parses the 6-field format without
raw values.

Serial Protocol (from Arduino):
  $INIT,S1=OK|FAIL,S2=OK|FAIL
  $DATA,<sid>,<filter>,<chA>,<chB>,<rawA>,<rawB>,<millis>
  $ACK,<message>

Commands sent to Arduino:
  $CMD,FILTER,<PT|GN|QT|CB|DR>
  $CMD,SIGMA,<float>
  $CMD,QSTEP_T,<float>     temperature quantization step
  $CMD,QSTEP_P,<float>     pressure quantization step
  $CMD,QSTEP,<float>       set BOTH (convenience)
  $CMD,BINS,<int>
  $CMD,PREC_T,<float>      temperature rounding precision
  $CMD,PREC_P,<float>      pressure rounding precision
  $CMD,PREC,<float>        set BOTH (convenience)
  $CMD,RATE,<int_ms>

Usage:
  python3 receiver.py                          # auto-detect port
  python3 receiver.py --port /dev/ttyACM0      # explicit port
  python3 receiver.py --filter QT --qstep-t 0.01 --qstep-p 1.0  # per-channel QT
  python3 receiver.py --filter DR --prec 10    # deterministic rounding

Requirements:
  pip install pyserial

Author:  Skander Helali
LLM Assistance Disclosure: Claude Opus 4.6 on Antigravity
Date:    April 30, 2026
Thesis:  Anti-Fingerprinting Filters for IoT Sensor Data: Implementation, Privacy–Utility Trade-offs, and Adversarial Evaluation
"""

import argparse
import csv
import glob
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    print("ERROR: pyserial is required. Install with: pip install pyserial")
    sys.exit(1)


# ANSI colour helpers
class C:
    """Terminal colour codes for pretty output."""
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    RED     = "\033[91m"
    GREEN   = "\033[92m"
    YELLOW  = "\033[93m"
    BLUE    = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN    = "\033[96m"

FILTER_COLOURS = {
    "PT":  C.DIM,       # passthrough
    "GN":  C.YELLOW,    # gaussian
    "QT":  C.CYAN,      # quantization
    "CB":  C.BLUE,      # clamping/binning
    "DR":  C.MAGENTA,   # deterministic rounding
}

FILTER_NAMES = {
    "PT":  "Passthrough",
    "GN":  "Gaussian Noise",
    "QT":  "Quantization",
    "CB":  "Clamp/Bin",
    "DR":  "Det. Rounding",
}


# Port auto-detection
def find_arduino_port():
    """Try to auto-detect the Arduino serial port."""
    # Common Arduino UNO patterns
    patterns = [
        "/dev/ttyACM*",   # Linux (CDC ACM)
        "/dev/ttyUSB*",   # Linux (FTDI/CH340)
        "/dev/cu.usbmodem*",  # macOS
    ]
    for pattern in patterns:
        ports = sorted(glob.glob(pattern))
        if ports:
            return ports[0]

    # Fallback: use pyserial port enumeration
    ports = serial.tools.list_ports.comports()
    for p in ports:
        desc = (p.description or "").lower()
        if "arduino" in desc or "ch340" in desc or "acm" in desc:
            return p.device

    return None


# Utility loss tracker
class UtilityTracker:
    """Tracks running MSE and MAE between filtered and raw values."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._count = 0
        self._sum_se_a = 0.0   # sum of squared errors for channel A
        self._sum_se_b = 0.0
        self._sum_ae_a = 0.0   # sum of absolute errors for channel A
        self._sum_ae_b = 0.0

    def update(self, filt_a, filt_b, raw_a, raw_b):
        self._count += 1
        ea = filt_a - raw_a
        eb = filt_b - raw_b
        self._sum_se_a += ea * ea
        self._sum_se_b += eb * eb
        self._sum_ae_a += abs(ea)
        self._sum_ae_b += abs(eb)

    @property
    def count(self):
        return self._count

    def mse(self):
        if self._count == 0:
            return 0.0, 0.0
        return (self._sum_se_a / self._count,
                self._sum_se_b / self._count)

    def mae(self):
        if self._count == 0:
            return 0.0, 0.0
        return (self._sum_ae_a / self._count,
                self._sum_ae_b / self._count)


# CSV logger
class CSVLogger:
    """Appends parsed sensor data to a CSV file (includes raw values)."""

    HEADER = [
        "timestamp_iso", "timestamp_ms", "sensor_id", "filter",
        "temperature_C", "pressure_Pa",
        "raw_temperature_C", "raw_pressure_Pa",
        "arduino_millis"
    ]

    def __init__(self, filepath):
        self.filepath = Path(filepath)
        self._file = None
        self._writer = None

    def open(self):
        write_header = not self.filepath.exists() or self.filepath.stat().st_size == 0
        self._file = open(self.filepath, "a", newline="", buffering=1)
        self._writer = csv.writer(self._file)
        if write_header:
            self._writer.writerow(self.HEADER)
        print(f"{C.GREEN}  Logging to: {self.filepath}{C.RESET}")

    def write(self, sensor_id, filt, temp, press, raw_temp, raw_press, arduino_ms):
        if self._writer is None:
            return
        now = datetime.now()
        self._writer.writerow([
            now.isoformat(timespec="milliseconds"),
            int(now.timestamp() * 1000),
            sensor_id,
            filt,
            f"{temp:.4f}",
            f"{press:.2f}",
            f"{raw_temp:.4f}",
            f"{raw_press:.2f}",
            arduino_ms,
        ])

    def close(self):
        if self._file:
            self._file.close()
            self._file = None
            self._writer = None


# Data line parser
def parse_data_line(line):
    """
    Parse: $DATA,<sid>,<filter>,<chA>,<chB>,<rawA>,<rawB>,<millis>  (8 fields)
    Also accepts: $DATA,<sid>,<filter>,<chA>,<chB>,<millis>   (6 fields)
    Returns dict or None on parse failure.
    """
    if not line.startswith("$DATA,"):
        return None
    parts = line.split(",")

    try:
        if len(parts) == 8:
            # 8-field format with raw values
            return {
                "sensor_id":    int(parts[1]),
                "filter":       parts[2],
                "temperature":  float(parts[3]),
                "pressure":     float(parts[4]),
                "raw_temp":     float(parts[5]),
                "raw_press":    float(parts[6]),
                "arduino_ms":   int(parts[7]),
                "has_raw":      True,
            }
        elif len(parts) == 6:
            # 6-field format (no raw values)
            temp = float(parts[3])
            press = float(parts[4])
            return {
                "sensor_id":    int(parts[1]),
                "filter":       parts[2],
                "temperature":  temp,
                "pressure":     press,
                "raw_temp":     temp,   # assume raw == filtered
                "raw_press":    press,
                "arduino_ms":   int(parts[5]),
                "has_raw":      False,
            }
        else:
            return None
    except (ValueError, IndexError):
        return None


# Display helpers
def print_banner():
    print(f"\n{C.BOLD}{'='*70}")
    print(f"  Arduino → Pi  Non-Reversible Anti-Fingerprinting Receiver")
    print(f"{'='*70}{C.RESET}\n")


def print_reading(data, count, utility_tracker=None):
    """Pretty-print a single sensor reading."""
    sid   = data["sensor_id"]
    filt  = data["filter"]
    temp  = data["temperature"]
    press = data["pressure"]
    ms    = data["arduino_ms"]

    fc = FILTER_COLOURS.get(filt, "")
    fn = FILTER_NAMES.get(filt, filt)

    line = (f"  {C.DIM}#{count:<6}{C.RESET}"
            f"  S{sid}"
            f"  {fc}{fn:<18}{C.RESET}"
            f"  {temp:>8.3f} °C"
            f"  {press:>10.2f} Pa"
            f"  {C.DIM}@{ms}ms{C.RESET}")

    # Show delta from raw if available
    if data["has_raw"] and filt != "PT":
        dt = data["temperature"] - data["raw_temp"]
        dp = data["pressure"] - data["raw_press"]
        line += f"  {C.DIM}Δ={dt:+.4f}°C {dp:+.2f}Pa{C.RESET}"

    print(line)

    # Print utility stats every 100 readings
    if utility_tracker and count % 100 == 0 and utility_tracker.count > 0:
        mse_a, mse_b = utility_tracker.mse()
        mae_a, mae_b = utility_tracker.mae()
        print(f"  {C.CYAN}  ── Utility Loss (n={utility_tracker.count}): "
              f"MAE={mae_a:.4f}°C / {mae_b:.2f}Pa  "
              f"MSE={mse_a:.6f}°C² / {mse_b:.2f}Pa²{C.RESET}")


def print_help():
    print(f"\n{C.BOLD}  Commands:{C.RESET}")
    print(f"    filter <PT|GN|QT|CB|DR>  — Change active filter")
    print(f"    sigma <float>            — Set Gaussian noise sigma")
    print(f"    qstep_t <float>          — Set quantization step (temperature)")
    print(f"    qstep_p <float>          — Set quantization step (pressure)")
    print(f"    qstep <float>            — Set BOTH qstep_t and qstep_p")
    print(f"    bins <int>               — Set number of bins (CB)")
    print(f"    prec_t <float>           — Set rounding precision (temperature)")
    print(f"    prec_p <float>           — Set rounding precision (pressure)")
    print(f"    prec <float>             — Set BOTH prec_t and prec_p")
    print(f"    rate <ms>                — Set sampling interval")
    print(f"    stats                    — Show utility loss statistics")
    print(f"    resetstats               — Reset utility loss tracker")
    print(f"    status                   — Show current config")
    print(f"    quit / q / Ctrl+C        — Exit")
    print()


# Command sender
def send_command(ser, cmd_str):
    """Send a $CMD to the Arduino and print it."""
    full = f"$CMD,{cmd_str}\n"
    ser.write(full.encode("ascii"))
    print(f"{C.YELLOW}  → Sent: {full.strip()}{C.RESET}")


# Interactive input (non-blocking)
def check_user_input(ser, utility_tracker):
    """
    Check for user keyboard input (non-blocking on Linux).
    Returns True if user wants to quit.
    """
    import select
    readable, _, _ = select.select([sys.stdin], [], [], 0)
    if not readable:
        return False

    line = sys.stdin.readline().strip().lower()
    if not line:
        return False

    if line in ("quit", "q", "exit"):
        return True

    parts = line.split()
    cmd = parts[0]

    if cmd == "filter" and len(parts) == 2:
        ftype = parts[1].upper()
        if ftype in FILTER_NAMES:
            send_command(ser, f"FILTER,{ftype}")
            utility_tracker.reset()
            print(f"{C.CYAN}  Utility tracker reset for new filter.{C.RESET}")
        else:
            print(f"{C.RED}  Unknown filter: {ftype}. "
                  f"Options: PT, GN, QT, CB, DR{C.RESET}")

    elif cmd == "sigma" and len(parts) == 2:
        try:
            val = float(parts[1])
            send_command(ser, f"SIGMA,{val}")
        except ValueError:
            print(f"{C.RED}  Invalid sigma value{C.RESET}")

    elif cmd == "qstep_t" and len(parts) == 2:
        try:
            val = float(parts[1])
            send_command(ser, f"QSTEP_T,{val}")
        except ValueError:
            print(f"{C.RED}  Invalid qstep value{C.RESET}")

    elif cmd == "qstep_p" and len(parts) == 2:
        try:
            val = float(parts[1])
            send_command(ser, f"QSTEP_P,{val}")
        except ValueError:
            print(f"{C.RED}  Invalid qstep value{C.RESET}")

    elif cmd == "qstep" and len(parts) == 2:
        try:
            val = float(parts[1])
            send_command(ser, f"QSTEP,{val}")
        except ValueError:
            print(f"{C.RED}  Invalid qstep value{C.RESET}")

    elif cmd == "bins" and len(parts) == 2:
        try:
            val = int(parts[1])
            send_command(ser, f"BINS,{val}")
        except ValueError:
            print(f"{C.RED}  Invalid bins value{C.RESET}")

    elif cmd == "prec_t" and len(parts) == 2:
        try:
            val = float(parts[1])
            send_command(ser, f"PREC_T,{val}")
        except ValueError:
            print(f"{C.RED}  Invalid precision value{C.RESET}")

    elif cmd == "prec_p" and len(parts) == 2:
        try:
            val = float(parts[1])
            send_command(ser, f"PREC_P,{val}")
        except ValueError:
            print(f"{C.RED}  Invalid precision value{C.RESET}")

    elif cmd == "prec" and len(parts) == 2:
        try:
            val = float(parts[1])
            send_command(ser, f"PREC,{val}")
        except ValueError:
            print(f"{C.RED}  Invalid precision value{C.RESET}")

    elif cmd == "rate" and len(parts) == 2:
        try:
            val = int(parts[1])
            send_command(ser, f"RATE,{val}")
        except ValueError:
            print(f"{C.RED}  Invalid rate value{C.RESET}")

    elif cmd == "stats":
        if utility_tracker.count > 0:
            mse_a, mse_b = utility_tracker.mse()
            mae_a, mae_b = utility_tracker.mae()
            print(f"\n{C.CYAN}  ── Utility Loss Statistics ──{C.RESET}")
            print(f"  Samples: {utility_tracker.count}")
            print(f"  MAE:  ChA={mae_a:.6f}  ChB={mae_b:.4f}")
            print(f"  MSE:  ChA={mse_a:.8f}  ChB={mse_b:.4f}")
            print()
        else:
            print(f"{C.DIM}  No data yet.{C.RESET}")

    elif cmd == "resetstats":
        utility_tracker.reset()
        print(f"{C.CYAN}  Utility tracker reset.{C.RESET}")

    elif cmd in ("help", "h", "?"):
        print_help()

    elif cmd == "status":
        print(f"{C.CYAN}  (Status is tracked Arduino-side; "
              f"check $ACK responses){C.RESET}")

    else:
        print(f"{C.RED}  Unknown command. Type 'help' for options.{C.RESET}")

    return False


# Main receiver loop
def run_receiver(port, baud, log_path, initial_filter, initial_sigma,
                 initial_rate, initial_qstep_t, initial_qstep_p,
                 initial_bins, initial_prec_t, initial_prec_p):
    """Main blocking loop: connect, read, display, log."""

    print_banner()
    print(f"  {C.BOLD}Port:{C.RESET}  {port}")
    print(f"  {C.BOLD}Baud:{C.RESET}  {baud}")

    # Open CSV logger if requested
    logger = None
    if log_path:
        logger = CSVLogger(log_path)
        logger.open()

    # Utility loss tracker
    utility_tracker = UtilityTracker()

    # Connect to Arduino
    print(f"\n{C.CYAN}  Connecting to {port}...{C.RESET}")
    try:
        ser = serial.Serial(port, baud, timeout=0.1)
    except serial.SerialException as e:
        print(f"{C.RED}  Failed to open {port}: {e}{C.RESET}")
        sys.exit(1)

    # Wait for Arduino reset (bootloader takes ~2s on UNO)
    time.sleep(2.5)

    # Flush any bootloader garbage
    ser.reset_input_buffer()

    # Send initial configuration if specified
    if initial_filter:
        send_command(ser, f"FILTER,{initial_filter.upper()}")
        time.sleep(0.1)
    if initial_sigma is not None:
        send_command(ser, f"SIGMA,{initial_sigma}")
        time.sleep(0.1)
    if initial_qstep_t is not None:
        send_command(ser, f"QSTEP_T,{initial_qstep_t}")
        time.sleep(0.1)
    if initial_qstep_p is not None:
        send_command(ser, f"QSTEP_P,{initial_qstep_p}")
        time.sleep(0.1)
    if initial_bins is not None:
        send_command(ser, f"BINS,{initial_bins}")
        time.sleep(0.1)
    if initial_prec_t is not None:
        send_command(ser, f"PREC_T,{initial_prec_t}")
        time.sleep(0.1)
    if initial_prec_p is not None:
        send_command(ser, f"PREC_P,{initial_prec_p}")
        time.sleep(0.1)
    if initial_rate is not None:
        send_command(ser, f"RATE,{initial_rate}")
        time.sleep(0.1)

    print(f"\n{C.GREEN}  Connected! Waiting for data...{C.RESET}")
    print(f"  {C.DIM}Type 'help' for commands.{C.RESET}\n")

    count = 0

    try:
        while True:
            # Check for user input (non-blocking)
            if check_user_input(ser, utility_tracker):
                break

            # Read available serial lines
            if ser.in_waiting > 0:
                try:
                    raw = ser.readline()
                    line = raw.decode("ascii", errors="replace").strip()
                except (UnicodeDecodeError, serial.SerialException):
                    continue

                if not line:
                    continue

                # Handle $INIT messages
                if line.startswith("$INIT,"):
                    print(f"\n{C.GREEN}  {C.BOLD}Arduino Init:{C.RESET} "
                          f"{C.GREEN}{line[6:]}{C.RESET}\n")
                    continue

                # Handle $ACK messages
                if line.startswith("$ACK,"):
                    msg = line[5:]
                    colour = C.GREEN if "ERR" not in msg else C.RED
                    print(f"  {colour}← ACK: {msg}{C.RESET}")
                    continue

                # Handle $DATA messages
                data = parse_data_line(line)
                if data:
                    count += 1

                    # Update utility tracker
                    if data["has_raw"]:
                        utility_tracker.update(
                            data["temperature"], data["pressure"],
                            data["raw_temp"], data["raw_press"])

                    print_reading(data, count, utility_tracker)

                    if logger:
                        logger.write(
                            data["sensor_id"],
                            data["filter"],
                            data["temperature"],
                            data["pressure"],
                            data["raw_temp"],
                            data["raw_press"],
                            data["arduino_ms"],
                        )
                else:
                    # Unknown line — print dimmed for debugging
                    print(f"  {C.DIM}[?] {line}{C.RESET}")

    except KeyboardInterrupt:
        print(f"\n\n{C.YELLOW}  Interrupted by user.{C.RESET}")
    finally:
        ser.close()
        if logger:
            logger.close()

        print(f"\n{C.GREEN}  Received {count} data points total.")
        if logger:
            print(f"  Log saved to: {logger.filepath}")

        # Final utility stats
        if utility_tracker.count > 0:
            mse_a, mse_b = utility_tracker.mse()
            mae_a, mae_b = utility_tracker.mae()
            print(f"\n  Final Utility Loss (n={utility_tracker.count}):")
            print(f"    MAE: ChA={mae_a:.6f}  ChB={mae_b:.4f}")
            print(f"    MSE: ChA={mse_a:.8f}  ChB={mse_b:.4f}")

        print(f"  Goodbye!{C.RESET}\n")


# Entry point
def main():
    parser = argparse.ArgumentParser(
        description="Raspberry Pi receiver for Arduino non-reversible anti-fingerprinting filters.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 receiver.py                             # auto-detect port
  python3 receiver.py --port /dev/ttyACM0         # explicit port
  python3 receiver.py --log data.csv                              # log to CSV
  python3 receiver.py --filter QT --qstep-t 0.01 --qstep-p 1.0   # per-channel QT
  python3 receiver.py --filter DR --prec-t 100 --prec-p 1         # per-channel DR
  python3 receiver.py --filter CB --bins 50                        # 50 bins clamping
  python3 receiver.py --filter GN --sigma 0.3                      # Gaussian
        """,
    )

    parser.add_argument(
        "--port", "-p",
        help="Serial port (default: auto-detect). e.g. /dev/ttyACM0"
    )
    parser.add_argument(
        "--baud", "-b", type=int, default=115200,
        help="Baud rate (default: 115200)"
    )
    parser.add_argument(
        "--log", "-l",
        help="Path to CSV log file (appends if exists)"
    )
    parser.add_argument(
        "--filter", "-f",
        choices=["PT", "GN", "QT", "CB", "DR"],
        help="Initial filter to set on Arduino"
    )
    parser.add_argument(
        "--sigma", "-s", type=float,
        help="Gaussian noise sigma (default: 0.5)"
    )
    parser.add_argument(
        "--qstep-t", type=float,
        help="Quantization step for temperature (default: 0.01°C)"
    )
    parser.add_argument(
        "--qstep-p", type=float,
        help="Quantization step for pressure (default: 1.0 Pa)"
    )
    parser.add_argument(
        "--bins", type=int,
        help="Number of bins for CB filter (default: 50)"
    )
    parser.add_argument(
        "--prec-t", type=float,
        help="Rounding precision for temperature (default: 100 → 0.01°C)"
    )
    parser.add_argument(
        "--prec-p", type=float,
        help="Rounding precision for pressure (default: 1 → 1 Pa)"
    )
    parser.add_argument(
        "--rate", "-r", type=int,
        help="Sampling rate in ms (default: 200)"
    )

    args = parser.parse_args()

    # Auto-detect port if not specified
    port = args.port
    if not port:
        port = find_arduino_port()
        if not port:
            print(f"{C.RED}ERROR: Could not auto-detect Arduino port.")
            print(f"Specify manually with --port /dev/ttyACM0{C.RESET}")
            sys.exit(1)
        print(f"{C.CYAN}  Auto-detected port: {port}{C.RESET}")

    # Default log filename with timestamp and filter type
    log_path = args.log
    if log_path is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filt_tag = args.filter if args.filter else "PT"
        log_path = f"{filt_tag}_sensor_data_{ts}.csv"

    run_receiver(
        port=port,
        baud=args.baud,
        log_path=log_path,
        initial_filter=args.filter,
        initial_sigma=args.sigma,
        initial_rate=args.rate,
        initial_qstep_t=getattr(args, 'qstep_t', None),
        initial_qstep_p=getattr(args, 'qstep_p', None),
        initial_bins=args.bins,
        initial_prec_t=getattr(args, 'prec_t', None),
        initial_prec_p=getattr(args, 'prec_p', None),
    )


if __name__ == "__main__":
    main()
