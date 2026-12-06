"""A session that runs by itself: started once, resumed after every reboot, crash or power cut.

    start   --config C --session S [--duration 24h] [--data-dir D] [--models M,M]
    stop
    status  [--json]
    resume  what `sensorlog.service` runs at every boot, not a command for the shell

`start` writes the session file (`~/campaign/session.json`: label, config, data dir, models, end
time) and starts the unit, then waits for the first run and reports it, or the refusal, as the
foreground `run` would. The unit runs `resume`, which does nothing unless a session is active and
before its end. Otherwise it waits for NTP (bounded: a run started before the clock is set keeps a
wrong `ts` for its whole length, though the `clock` rows let the analysis correct it), and logs
into a new run directory of the session until the end time or a signal. A signal does not end the
session: `sudo poweroff` mid-session resumes at the next boot. Only `stop`, the end time or a full
disk do.

Setup is retried `start_attempts` times, `start_retry_s` apart, since an AGS02MA can miss a single
probe. The first run of a session then refuses like `run` does (the session is marked `refused`);
a resumed run starts on its last attempt without a unit that is still missing (the scheduler keeps
trying to configure it, `status` names it), because 34 units beat none until someone is there. A
board with another unit's identity is never let go: exit code 3, which the unit does not restart.
Any other failure exits 1 and systemd restarts the unit after 30 s, for as long as it takes.
"""

import datetime
import fcntl
import json
import os
import signal
import subprocess
import threading
import time

from .config import load
from .durable import read_json, write_json
from .report import session_runs
from .rows import iso
from .session import HEARTBEAT, IdentityRefused, RunLock, Session, SetupError, ntp_status

SESSION_FILE = "~/campaign/session.json"
UNIT = "sensorlog.service"
WIFI_GUARD_LOG = "/var/lib/wifi-guard/events.log"
EXIT_IDENTITY = 3  # RestartPreventExitStatus= in sensorlog.service
NTP_POLL_S = 5.0
START_POLL_S = 2.0
HEARTBEAT_STALE = 3  # status intervals
LOW_DISK_GB = 10.0


def iso_s(t):
    return None if t is None else iso(int(t * 1e9))


class SessionFile:
    """The session file, read-modify-written under an flock so `stop` and the unit never race."""

    def __init__(self, path=SESSION_FILE):
        self.path = os.path.expanduser(path)

    def load(self):
        return read_json(self.path)

    def update(self, change):
        """Apply `change(data)` to the current content under the lock; the new content."""
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path + ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = self.load() or {}
            change(data)
            write_json(self.path, data)
            return data


def is_active(data, now):
    return bool(data) and data.get("state") == "active" and (data.get("end_unix") is None or now < data["end_unix"])


def active_session(path=SESSION_FILE, now=None):
    """The active session's content, or None."""
    data = SessionFile(path).load()
    return data if is_active(data, time.time() if now is None else now) else None


def systemctl(*args, run=subprocess.run, sudo=True):
    cmd = (["sudo", "-n"] if sudo else []) + ["systemctl", *args]
    return run(cmd, capture_output=True, text=True, timeout=180)


def unit_state(run=subprocess.run):
    """systemd's view of the unit: ActiveState, SubState, Result, NRestarts, ExecMainStatus, ..."""
    try:
        out = systemctl("show", UNIT, "--no-pager", "-p", "ActiveState", "-p", "SubState", "-p", "Result", "-p", "NRestarts",
                        "-p", "ExecMainStatus", "-p", "ExecMainStartTimestamp", run=run, sudo=False)
    except (OSError, subprocess.SubprocessError):
        return {}
    return dict(line.split("=", 1) for line in out.stdout.splitlines() if "=" in line)


# Start and stop

def start(args, cfg, out, run=subprocess.run, sleep=time.sleep, now=time.time):
    sf = SessionFile(args.session_file)
    current = sf.load()
    if is_active(current, now()):
        raise SetupError(f"session {current['label']} is active until {current.get('end') or 'stopped'}: `stop` it first")
    data_dir = os.path.abspath(os.path.expanduser(args.data_dir or cfg.data_dir))
    pid = RunLock(data_dir).holder()
    if pid is not None:
        raise SetupError(f"a logger is running (pid {pid}): stop it first")
    t = now()
    end = None if args.duration is None else t + args.duration
    fields = {"label": args.session, "config": os.path.abspath(args.config), "data_dir": data_dir, "models": args.models,
              "created": iso_s(t), "end": iso_s(end), "end_unix": end, "state": "active", "reason": None, "runs": [],
              "last_error": None, "ntp_at_start": ntp_status()}
    sf.update(lambda d: (d.clear(), d.update(fields)))
    result = systemctl("start", "--no-block", UNIT, run=run)
    if result.returncode != 0:
        sf.update(lambda d: d.update(state="stopped", reason=f"systemctl start failed: {result.stderr.strip()}"))
        raise SetupError(f"could not start {UNIT}: {result.stderr.strip()} (is the unit installed?)")
    out(f"session {args.session} started, until {iso_s(end) or 'stopped'}; data in {data_dir}/{args.session}")
    deadline = now() + args.wait
    while True:
        data = sf.load() or {}
        if data.get("runs"):
            out(f"logging: run {data['runs'][-1]}. `status` shows its health.")
            return 0
        if data.get("state") == "refused":
            out(f"refused, the session is not running:\n{data.get('reason')}")
            return 1
        if now() >= deadline:
            out(f"no run after {args.wait:g} s: see `status` and `journalctl -u {UNIT}`")
            return 1
        sleep(START_POLL_S)


def stop(args, out, run=subprocess.run, now=time.time):
    sf = SessionFile(args.session_file)
    data = sf.load()
    if is_active(data, now()):
        sf.update(lambda d: d.update(state="stopped", reason="stopped by hand", stopped=iso_s(now())))
        out(f"session {data['label']} stopped; waiting for the logger to write its stop row")
    else:
        out("no active session; stopping the unit anyway")
    result = systemctl("stop", UNIT, run=run)  # returns once the logger has exited
    if result.returncode != 0:
        raise SetupError(f"systemctl stop {UNIT}: {result.stderr.strip()}")
    return 0


# Resume (what the unit runs)

def shutting_down(run=subprocess.run):
    try:
        out = run(["systemctl", "is-system-running"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return False
    return out.stdout.strip() == "stopping"


def wait_ntp(limit_s, stop_event, out, status=ntp_status):
    """Wait up to `limit_s` for NTP; its last status ("yes" when synchronised)."""
    deadline = time.monotonic() + limit_s
    while True:
        state = status()
        if state == "yes":
            return state
        if time.monotonic() >= deadline:
            out(f"NTP not synchronised after {limit_s:g} s ({state}): starting anyway; the clock rows carry the correction")
            return state
        if stop_event.wait(NTP_POLL_S):
            return state


def resume(args, out, session_factory=Session, run=subprocess.run, ntp=ntp_status):
    sf = SessionFile(args.session_file)
    data = sf.load()
    if not is_active(data, time.time()):
        if data and data.get("state") == "active":
            sf.update(lambda d: d.update(state="done", reason="end time passed"))
        out("no active session")
        return 0
    stop_event = threading.Event()
    current = []

    def on_signal(*_):
        reason = "signal: system shutting down" if shutting_down(run) else "signal"
        stop_event.set()
        for s in current:
            s.request_stop(reason)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, on_signal)

    cfg = load(data["config"])
    wait_ntp(cfg.ntp_wait_s, stop_event, out, ntp)
    resumed = bool(data["runs"])

    def logging(run_id):
        sf.update(lambda d: (d.setdefault("runs", []).append(run_id), d.update(last_error=None)))

    attempt = 0
    while True:
        attempt += 1
        if stop_event.is_set():
            return 0
        if not is_active(data, time.time()):
            sf.update(lambda d: d.update(state="done", reason="end time passed"))
            return 0
        allow = resumed and attempt >= cfg.start_attempts
        session = session_factory(cfg, data["label"], data["models"], data["data_dir"], allow_missing=allow, out=out,
                                  end_unix=data["end_unix"], on_logging=logging)
        current[:] = [session]
        duration = None if data["end_unix"] is None else data["end_unix"] - time.time()
        try:
            meta = session.run(duration)
        except SetupError as e:
            error = str(e)
            sf.update(lambda d: d.update(last_error=error, last_error_at=iso_s(time.time())))
            final = isinstance(e, IdentityRefused) or attempt >= cfg.start_attempts
            if final and not resumed:
                sf.update(lambda d: d.update(state="refused", reason=error))
                out(f"refused: {error}")
                return 0
            if final:
                out(f"cannot resume: {error}")
                return EXIT_IDENTITY if isinstance(e, IdentityRefused) else 1
            out(f"attempt {attempt} of {cfg.start_attempts} refused, again in {cfg.start_retry_s:g} s: {error}")
            if stop_event.wait(cfg.start_retry_s):
                return 0
            continue
        reason = meta["reason"] or ""
        if reason == "duration":
            sf.update(lambda d: d.update(state="done", reason="duration"))
            return 0
        if reason.startswith("disk nearly full"):
            sf.update(lambda d: d.update(state="stopped", reason=reason))
            return 0
        return 0 if reason.startswith("signal") else 1


# Status

def wifi(run=subprocess.run):
    """(SSID, signal %) of the active Wi-Fi connection, or (None, None)."""
    try:
        out = run(["nmcli", "-t", "-f", "ACTIVE,SSID,SIGNAL", "device", "wifi", "list", "--rescan", "no"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None, None
    for line in out.stdout.splitlines():
        fields = line.split(":")
        if len(fields) == 3 and fields[0] == "yes":
            return fields[1], fields[2]
    return None, None


def last_line(path):
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    return lines[-1] if lines else None


def collect(path, run=subprocess.run, now=time.time, guard_log=WIFI_GUARD_LOG):
    """Everything `status` shows, and the problems and notes found in it."""
    data = SessionFile(path).load()
    unit = unit_state(run)
    ssid, signal_pct = wifi(run)
    report = {"session": data, "unit": unit, "wifi": {"ssid": ssid, "signal": signal_pct, "guard": last_line(guard_log)},
              "heartbeat": None, "runs": [], "problems": [], "notes": []}
    problems, notes = report["problems"], report["notes"]
    if ssid is None:
        notes.append("no active Wi-Fi connection seen")
    if not data:
        notes.append("no session file")
        return report
    active = is_active(data, now())
    hb = read_json(os.path.join(data["data_dir"], HEARTBEAT))
    report["heartbeat"] = hb
    report["runs"] = session_runs(os.path.join(data["data_dir"], data["label"]))
    if data.get("last_error"):
        (problems if active else notes).append(f"last setup error: {data['last_error']}")
    if not active:
        return report
    if unit.get("ActiveState") != "active":
        problems.append(f"the session is active but {UNIT} is {unit.get('ActiveState', 'unknown')} ({unit.get('SubState', '?')}, result {unit.get('Result', '?')})")
    if int(unit.get("NRestarts", 0) or 0):
        notes.append(f"{UNIT} restarted {unit['NRestarts']} time(s) since boot")
    if not hb or hb.get("session") != data["label"]:
        problems.append("no heartbeat from this session yet")
        return report
    current = report["runs"][-1] if report["runs"] else None
    if current and current["run"] != hb.get("run") and current["started"]:
        since = now() - datetime.datetime.fromisoformat(current["started"]).timestamp()
        if since > HEARTBEAT_STALE * hb["status_interval_s"]:
            problems.append(f"no heartbeat from run {current['run']}, started {since:.0f} s ago: the logger is not writing")
        else:
            notes.append(f"run {current['run']} started {since:.0f} s ago; the heartbeat below is still the previous run's")
    age = now() - hb["updated_unix"]
    if age > HEARTBEAT_STALE * hb["status_interval_s"]:
        problems.append(f"heartbeat {age:.0f} s old: the logger is not writing")
    for unit_id, u in sorted(hb["units"].items()):
        if not u.get("samples"):
            problems.append(f"{unit_id}: no samples in the last interval")
        elif u.get("errors"):
            notes.append(f"{unit_id}: {u['errors']} error(s) in the last interval")
    for unit_id in hb.get("missing_at_start") or []:  # the scheduler keeps trying it
        if hb["units"].get(unit_id, {}).get("samples"):
            notes.append(f"{unit_id} was missing at the start, logging since")
        else:
            problems.append(f"{unit_id} missing since the start")
    p = hb.get("power", {})
    if p.get("undervoltage_events") or p.get("undervoltage_now"):
        problems.append(f"under-voltage: {p.get('undervoltage_events')} event(s) this run, alarm now {p.get('undervoltage_now')}")
    flags = p.get("flags") or []
    live = [f for f in flags if not f.endswith("-occurred")]
    if live:
        problems.append(f"throttle flags now: {', '.join(live)}")
    elif flags:
        notes.append(f"throttle flags since boot: {', '.join(flags)}")
    if hb.get("ntp_synchronized") != "yes":
        notes.append(f"NTP synchronised: {hb.get('ntp_synchronized')}")
    if hb.get("disk_free_GB") is not None and hb["disk_free_GB"] < LOW_DISK_GB:
        notes.append(f"disk: {hb['disk_free_GB']:.1f} GB free")
    return report


def format_status(r, now=time.time):
    lines = []
    s = r["session"]
    if s:
        lines.append(f"session {s['label']}: {s['state']}" + (f" ({s['reason']})" if s.get("reason") else "")
                     + f", until {s.get('end') or 'stopped'}; {len(s.get('runs') or [])} run(s); data {s['data_dir']}")
    u = r["unit"]
    lines.append(f"unit: {u.get('ActiveState', '?')} ({u.get('SubState', '?')}), restarts {u.get('NRestarts', '?')}, since {u.get('ExecMainStartTimestamp') or '-'}")
    w = r["wifi"]
    lines.append(f"wifi: {w['ssid'] or '-'} {w['signal'] or ''}%" + (f"; guard: {w['guard']}" if w["guard"] else ""))
    hb = r["heartbeat"]
    if hb and s and hb.get("session") == s["label"]:
        p = hb["power"]
        lines.append(f"run {hb['run']}: heartbeat {now() - hb['updated_unix']:.0f} s ago, {hb['rows']} rows, part {hb['part']}, "
                     f"disk {hb['disk_free_GB']} GB free, NTP {hb['ntp_synchronized']}")
        lines.append(f"power: 5 V {p['ext5v_V']} V, throttled {p['throttled']}, under-voltage events {p['undervoltage_events']}; "
                     f"CPU {hb['cpu_temperature_C']} °C; buses " + ", ".join(f"{b} {v:.0%}" for b, v in sorted(hb["buses"].items())))
        lines.append(f"{'unit':<12} {'slot':<4} {'samples':>8} {'errors':>6} {'overruns':>8} {'late ms':>8}")
        for unit_id, x in sorted(hb["units"].items()):
            lines.append(f"{unit_id:<12} {x['slot']:<4} {x['samples']:>8} {x['errors']:>6} {x['overruns']:>8} {x['max_late_ms']:>8}")
    if r["runs"]:
        lines.append("runs:")
        for x in r["runs"]:
            gap = "" if x["gap_s"] is None else f"  (gap before: {x['gap_s']:.0f} s)"
            lines.append(f"  {x['run']}  {x['started']} -> {x['ended'] or '(running)'}  {x['reason'] or ''}{gap}")
    lines += [f"PROBLEM  {p}" for p in r["problems"]] + [f"note     {n}" for n in r["notes"]]
    lines.append("OK" if not r["problems"] else f"{len(r['problems'])} problem(s)")
    return "\n".join(lines)


def status(args, out, run=subprocess.run):
    r = collect(args.session_file, run)
    out(json.dumps(r, indent=1, sort_keys=True, default=str) if args.json else format_status(r))
    return 1 if r["problems"] else 0
