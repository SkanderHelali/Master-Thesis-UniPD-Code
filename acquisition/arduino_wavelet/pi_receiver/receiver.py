#!/usr/bin/env python3
"""
receiver.py — Raspberry Pi Serial Receiver for Arduino Anti-Fingerprinting Filters

Connects to an Arduino UNO R3 over USB-Serial to receive filtered BMP280
sensor data.

Serial Protocol (from Arduino):
  $INIT,S1=OK|FAIL,S2=OK|FAIL
  $DATA,<sensor_id>,<filter>,<temp_C>,<press_Pa>,<millis>
  $ACK,<message>

Commands sent to Arduino:
  $CMD,FILTER,<PT|GN|WD|WN1|WNN>
  $CMD,SIGMA,<float>
  $CMD,RATE,<int_ms>

Usage:
  python3 receiver.py                          # auto-detect port
  python3 receiver.py --port /dev/ttyACM0      # explicit port
  python3 receiver.py --port /dev/ttyACM0 --log data.csv
  python3 receiver.py --filter GN --sigma 0.3  # start with gaussian

Requirements:
  pip install pyserial

Author:  Skander Helali
LLM Assistance Disclosure: Claude Opus 4.6 on Antigravity
Date:    April 16, 2026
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
    "WD":  C.CYAN,      # wavelet denoise 
    "WN1": C.BLUE,      # wavelet notch d1
    "WNN": C.MAGENTA,   # wavelet notch naive
}

FILTER_NAMES = {
    "PT":  "Passthrough",
    "GN":  "Gaussian Noise",
    "WD":  "Wavelet Denoise",
    "WN1": "Wavelet Notch (d1)",
    "WNN": "Wavelet Notch (naive)",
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


# CSV Logger
class CSVLogger:
    """Appends parsed sensor data to a CSV file."""

    HEADER = [
        "timestamp_iso", "timestamp_ms", "sensor_id", "filter",
        "temperature_C", "pressure_Pa", "arduino_millis"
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

    def write(self, sensor_id, filt, temp, press, arduino_ms):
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
    Parse: $DATA,<sid>,<filter>,<temp>,<press>,<millis>
    Returns dict or None on parse failure.
    """
    if not line.startswith("$DATA,"):
        return None
    parts = line.split(",")
    if len(parts) != 6:
        return None
    try:
        return {
            "sensor_id":    int(parts[1]),
            "filter":       parts[2],
            "temperature":  float(parts[3]),
            "pressure":     float(parts[4]),
            "arduino_ms":   int(parts[5]),
        }
    except (ValueError, IndexError):
        return None


# Display helpers
def print_banner():
    print(f"\n{C.BOLD}{'='*64}")
    print(f"  Arduino → Pi  Sensor Anti-Fingerprinting Receiver")
    print(f"{'='*64}{C.RESET}\n")


def print_reading(data, count):
    """Pretty-print a single sensor reading."""
    sid   = data["sensor_id"]
    filt  = data["filter"]
    temp  = data["temperature"]
    press = data["pressure"]
    ms    = data["arduino_ms"]

    fc = FILTER_COLOURS.get(filt, "")
    fn = FILTER_NAMES.get(filt, filt)

    print(
        f"  {C.DIM}#{count:<6}{C.RESET}"
        f"  S{sid}"
        f"  {fc}{fn:<22}{C.RESET}"
        f"  {temp:>8.3f} °C"
        f"  {press:>10.2f} Pa"
        f"  {C.DIM}@{ms}ms{C.RESET}"
    )


def print_help():
    print(f"\n{C.BOLD}  Commands:{C.RESET}")
    print(f"    filter <PT|GN|WD|WN1|WNN>  — Change active filter")
    print(f"    sigma <float>              — Set Gaussian noise sigma")
    print(f"    rate <ms>                  — Set sampling interval")
    print(f"    status                     — Show current config")
    print(f"    quit / q / Ctrl+C          — Exit")
    print()


# Command sender
def send_command(ser, cmd_str):
    """Send a $CMD to the Arduino and print it."""
    full = f"$CMD,{cmd_str}\n"
    ser.write(full.encode("ascii"))
    print(f"{C.YELLOW}  → Sent: {full.strip()}{C.RESET}")


# Interactive input (non-blocking)
def check_user_input(ser):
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
        else:
            print(f"{C.RED}  Unknown filter: {ftype}. "
                  f"Options: PT, GN, WD, WN1, WNN{C.RESET}")

    elif cmd == "sigma" and len(parts) == 2:
        try:
            val = float(parts[1])
            send_command(ser, f"SIGMA,{val}")
        except ValueError:
            print(f"{C.RED}  Invalid sigma value{C.RESET}")

    elif cmd == "rate" and len(parts) == 2:
        try:
            val = int(parts[1])
            send_command(ser, f"RATE,{val}")
        except ValueError:
            print(f"{C.RED}  Invalid rate value{C.RESET}")

    elif cmd in ("help", "h", "?"):
        print_help()

    elif cmd == "status":
        print(f"{C.CYAN}  (Status is tracked Arduino-side; "
              f"check $ACK responses){C.RESET}")

    else:
        print(f"{C.RED}  Unknown command. Type 'help' for options.{C.RESET}")

    return False


# Main receiver loop
def run_receiver(port, baud, log_path, initial_filter, initial_sigma, initial_rate):
    """Main blocking loop: connect, read, display, log."""

    print_banner()
    print(f"  {C.BOLD}Port:{C.RESET}  {port}")
    print(f"  {C.BOLD}Baud:{C.RESET}  {baud}")

    # Open CSV logger if requested
    logger = None
    if log_path:
        logger = CSVLogger(log_path)
        logger.open()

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
    if initial_rate is not None:
        send_command(ser, f"RATE,{initial_rate}")
        time.sleep(0.1)

    print(f"\n{C.GREEN}  Connected! Waiting for data...{C.RESET}")
    print(f"  {C.DIM}Type 'help' for commands.{C.RESET}\n")

    count = 0

    try:
        while True:
            # Check for user input (non-blocking)
            if check_user_input(ser):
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
                    print_reading(data, count)

                    if logger:
                        logger.write(
                            data["sensor_id"],
                            data["filter"],
                            data["temperature"],
                            data["pressure"],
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
        print(f"  Goodbye!{C.RESET}\n")


# Entry point
def main():
    parser = argparse.ArgumentParser(
        description="Raspberry Pi receiver for Arduino sensor anti-fingerprinting filters.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 receiver.py                             # auto-detect port
  python3 receiver.py --port /dev/ttyACM0         # explicit port
  python3 receiver.py --log data.csv              # log to CSV
  python3 receiver.py --filter GN --sigma 0.3     # start with Gaussian (σ=0.3)
  python3 receiver.py --filter WD --rate 100      # wavelet denoise at 10 Hz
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
        choices=["PT", "GN", "WD", "WN1", "WNN"],
        help="Initial filter to set on Arduino"
    )
    parser.add_argument(
        "--sigma", "-s", type=float,
        help="Gaussian noise sigma (default: 0.5)"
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

    # Default log filename with timestamp
    log_path = args.log
    if log_path is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = f"sensor_data_{ts}.csv"

    run_receiver(
        port=port,
        baud=args.baud,
        log_path=log_path,
        initial_filter=args.filter,
        initial_sigma=args.sigma,
        initial_rate=args.rate,
    )


if __name__ == "__main__":
    main()
