"""Command line. Run from the directory that holds the package on the Pi: `python3 -m sensorlog <command> ...`.

    start         --config C --session S [--duration 24h] [--models M,M]   a session under systemd
    stop                                              end the active session
    status        [--json]                            its health: unit, heartbeat, units, power, runs
    resume                                            what sensorlog.service runs (service.py)
    scan          --config C [--models M,M]           what answers where
    run           --config C --session S [--duration 24h] [--models M,M] [--allow-missing]
    swap          --config C (--models M,M | --all)   record a position swap
    report        RUN_DIR | SESSION_DIR               rates, gaps, errors, pair skew | the runs and gaps
    check-ms56xx  --config C                          MS5607 or MS5611 on the HW-291?

`run` logs in the foreground (bench use); a campaign session is `start`ed. `run` and `swap` are
refused while a session is active, even in the seconds between two of its runs.
"""

import argparse
import datetime
import os
import re
import signal
import sys

from . import __version__, service
from .clock import Clock
from .config import ConfigError, load
from .driver import measure_blocking
from .drivers.ms5607 import compensate
from .report import format_report, format_session, session_runs, summarize
from .scan import scan
from .session import Rig, RunLock, Session, SetupError
from .state import State

UNITS_S = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def parse_duration(text):
    """'90' / '90s' / '10m' / '24h' / '1h30m' -> seconds."""
    text = text.strip().lower()
    if re.fullmatch(r"\d+(\.\d+)?", text):
        return float(text)
    parts = re.findall(r"(\d+(?:\.\d+)?)([smhd])", text)
    if not parts or "".join(n + u for n, u in parts) != text:
        raise argparse.ArgumentTypeError(f"not a duration: {text!r} (e.g. 90s, 10m, 24h, 1h30m)")
    return sum(float(n) * UNITS_S[u] for n, u in parts)


def model_list(text):
    return [m.strip() for m in text.split(",") if m.strip()]


def data_dir_of(args, cfg):
    return os.path.expanduser(args.data_dir or cfg.data_dir)


def cmd_scan(args, cfg, out):
    # Under the logger's lock: a scan selects mux channels, and 0x18 / 0x29 / 0x53 each sit on
    # several channels, so a scan under a running logger would feed it another chip's bytes.
    data_dir = data_dir_of(args, cfg)
    os.makedirs(data_dir, exist_ok=True)
    with RunLock(data_dir):
        return 1 if scan(cfg, State.load(data_dir), args.models, out=out, **args.factory) else 0


def refuse_during_session(args, what):
    active = service.active_session(args.session_file)
    if active:
        raise SetupError(f"session {active['label']} is active (until {active.get('end') or 'stopped'}): `stop` it before {what}")


def cmd_run(args, cfg, out):
    refuse_during_session(args, "a foreground run")
    session = Session(cfg, args.session, args.models, args.data_dir, args.allow_missing, out=out, **args.factory)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: session.request_stop("signal"))
    session.run(args.duration)
    return 0


def cmd_swap(args, cfg, out):
    models = cfg.models if args.all else args.models
    if not models:
        raise SetupError("name the models to swap (--models M,M) or --all")
    unknown = sorted(set(models) - set(cfg.models))
    if unknown:
        raise SetupError(f"model(s) {unknown} not in {cfg.path}")
    refuse_during_session(args, "swapping boards")
    data_dir = data_dir_of(args, cfg)
    pid = RunLock(data_dir).holder()
    if pid is not None:
        raise SetupError(f"a logger is running (pid {pid}): stop it before swapping boards")
    state = State.load(data_dir)
    state.swap(models, datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
    state.save()
    for m in models:
        slot_map = state.slot_map(m)
        dev = cfg.device(m)
        out(f"{m}: slot A <- {dev.unit(slot_map['A']).id}, slot B <- {dev.unit(slot_map['B']).id}")
    out("Recorded. With the logger stopped, exchange the boards now; the next run writes the swap rows.")
    return 0


def cmd_report(args, cfg, out):
    if os.path.exists(os.path.join(args.run_dir, "run.json")):
        out(format_report(summarize(args.run_dir)))
    else:
        out(format_session(session_runs(args.run_dir)))
    return 0


def cmd_start(args, cfg, out):
    return service.start(args, cfg, out)


def cmd_stop(args, cfg, out):
    return service.stop(args, out)


def cmd_status(args, cfg, out):
    return service.status(args, out)


def cmd_resume(args, cfg, out):
    return service.resume(args, out)


def cmd_check_ms56xx(args, cfg, out):
    """Read each HW-291 once, apply both datasheets' formulas, compare with the LPS22HB if present."""
    models = [m for m in ("MS5607", "LPS22HB") if m in cfg.models]
    if "MS5607" not in models:
        raise SetupError(f"no MS5607 in {cfg.path}")
    data_dir = data_dir_of(args, cfg)
    os.makedirs(data_dir, exist_ok=True)
    with RunLock(data_dir):  # it configures and reads the chips: never under a running logger
        return _check_ms56xx(Rig(cfg, State.load(data_dir), models, Clock(), **args.factory), out)


def _check_ms56xx(rig, out):
    try:
        reference = []
        rows = []
        for u in rig.units:
            if u.model == "MS5607":
                u.driver.settings["require_prom_crc"] = False  # this tool is how a bad PROM gets diagnosed
            cfg_row = u.driver.configure()
            readings = {r.rail: r for r in measure_blocking(u.driver)}
            if u.model == "LPS22HB":
                reference.append(readings["pressure_Pa"].value)
                out(f"{u.unit_id:<12} LPS22HB  P = {readings['pressure_Pa'].value:10.1f} Pa")
                continue
            d1, d2 = readings["pressure_Pa"].raw, readings["temperature_C"].raw
            c = u.driver.prom[1:7]
            p7, p11 = compensate(d1, d2, c, "MS5607")[1], compensate(d1, d2, c, "MS5611")[1]
            rows.append((u.unit_id, p7, p11))
            out(f"{u.unit_id:<12} MS5607 formula P = {p7:10.1f} Pa   MS5611 formula P = {p11:10.1f} Pa   PROM CRC ok: {cfg_row['prom_crc_ok']}")
    finally:
        rig.close()
    if reference:
        ref = sum(reference) / len(reference)
        for unit_id, p7, p11 in rows:
            verdict = "MS5607" if abs(p7 - ref) < abs(p11 - ref) else "MS5611"
            out(f"{unit_id}: closer to the LPS22HB ({ref:.1f} Pa) with the {verdict} formula ({abs(p7 - ref):.0f} vs {abs(p11 - ref):.0f} Pa off)")
    else:
        out("no LPS22HB configured: compare with a known local pressure (≈ 100 000 Pa near sea level, ≈ 101 000 in Padova at 12 m)")
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="sensorlog", description=__doc__.split("\n\n")[0])
    p.add_argument("--version", action="version", version=f"sensorlog {__version__}")
    p.add_argument("--session-file", default=service.SESSION_FILE, help=f"the session file (default {service.SESSION_FILE})")
    sub = p.add_subparsers(dest="command", required=True)

    def without_config(name, func, help):
        s = sub.add_parser(name, help=help)
        s.set_defaults(func=func, config=None)
        return s

    def with_config(name, func, help):
        s = sub.add_parser(name, help=help)
        s.add_argument("--config", required=True, help="campaign TOML file")
        s.add_argument("--data-dir", help="override [campaign] data_dir")
        s.set_defaults(func=func)
        return s

    s = with_config("start", cmd_start, "start a session under systemd: it resumes after a reboot or power cut")
    s.add_argument("--session", required=True, help="session label, e.g. s01, calib_20261020, s03_swapped")
    s.add_argument("--duration", type=parse_duration, help="until stopped if omitted")
    s.add_argument("--models", type=model_list)
    s.add_argument("--wait", type=parse_duration, default=300.0, help="how long to wait for the first run (default 300 s)")
    without_config("stop", cmd_stop, "end the active session")
    s = without_config("status", cmd_status, "the active session's health; exit 1 on a problem")
    s.add_argument("--json", action="store_true")
    without_config("resume", cmd_resume, "run the active session (what sensorlog.service runs)")
    s = with_config("scan", cmd_scan, "list what answers on every bus and channel")
    s.add_argument("--models", type=model_list)
    s = with_config("run", cmd_run, "log until --duration or Ctrl-C")
    s.add_argument("--session", required=True, help="session label, e.g. s01, calib_20261020, s03_swapped")
    s.add_argument("--duration", type=parse_duration)
    s.add_argument("--models", type=model_list)
    s.add_argument("--allow-missing", action="store_true", help="start even if units are missing (bench use)")
    s = with_config("swap", cmd_swap, "record that two units of a model exchange slots")
    s.add_argument("--models", type=model_list)
    s.add_argument("--all", action="store_true")
    with_config("check-ms56xx", cmd_check_ms56xx, "which datasheet formula fits the HW-291 boards")
    s = without_config("report", cmd_report, "summarize a run directory, or list a session directory's runs")
    s.add_argument("run_dir")
    return p


def main(argv=None, out=print, factory=None):
    args = build_parser().parse_args(argv)
    args.factory = {} if factory is None else {"bus_factory": factory}
    try:
        cfg = None if args.config is None else load(args.config)
        return args.func(args, cfg, out)
    except (ConfigError, SetupError, OSError) as e:
        print(f"sensorlog {args.command}: {e}", file=sys.stderr)
        return 2
