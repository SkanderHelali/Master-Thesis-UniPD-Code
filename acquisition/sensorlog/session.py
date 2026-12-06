"""One logging run: build the rig from the config, check every unit, log until told to stop.

Before a single sample is written, every unit is probed, configured and identified, and every
problem is reported at once: a board that is missing, the wrong chip, at the other unit's address
(the slot map says unit 1 but unit 2 answers), or carrying another unit's serial number. The run
then gets its own directory, `<data_dir>/<session>/<run id>/`, holding the per-model CSV parts,
a copy of the config file and `run.json` (who was where, identities, code hash, host, why it
stopped). A session label may hold several runs: `resume` (`service.py`) starts a new one after a
reboot, crash or power cut, and every run first closes out the earlier runs of its session that
ended without a stop row (`recover.py`), then records the gap since the last one in its `start`
row. Once a minute the SYSTEM rows get the clock drift, the CPU temperature, the supply
(`power.py`), NTP, disk and writer state, and `<data_dir>/status.json` is rewritten with the same
plus each unit's last status row: the heartbeat `sensorlog status` reads.
"""

import datetime
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import threading

from . import __version__, recover
from .bus import Mux, MuxedBus, SMBus2Bus
from .clock import Clock
from .config import SLOTS
from .drivers import DRIVERS
from .durable import write_json
from .power import Power, decode_throttled
from .rows import SYSTEM, TimeBase, iso, payload
from .scheduler import BusWorker, Unit
from .state import IdentityError, State
from .writer import Writer, gzip_in_background

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
CPU_TEMP = "/sys/class/thermal/thermal_zone0/temp"
BOOT_ID = "/proc/sys/kernel/random/boot_id"
UPTIME = "/proc/uptime"
HEARTBEAT = "status.json"
START_DELAY_S = 0.2
JOIN_TIMEOUT_S = 10.0
POWER_POLL_S = 1.0


class SetupError(RuntimeError):
    pass


class IdentityRefused(SetupError):
    """A board carries another unit's identity: never retried, never let go of."""


def code_hash():
    """sha256 over the package's source files: which logger code produced a run."""
    h = hashlib.sha256()
    for root, dirs, files in os.walk(PACKAGE_DIR):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in sorted(f for f in files if f.endswith(".py")):
            path = os.path.join(root, name)
            h.update(os.path.relpath(path, PACKAGE_DIR).encode())
            with open(path, "rb") as f:
                h.update(f.read())
    return h.hexdigest()[:16]


def ntp_status():
    try:
        out = subprocess.run(["timedatectl", "show", "-p", "NTPSynchronized", "--value"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def read_cpu_temp(path=CPU_TEMP):
    try:
        with open(path) as f:
            return int(f.read().strip()) / 1000.0
    except (OSError, ValueError):
        return None


def boot_id():
    try:
        with open(BOOT_ID) as f:
            return f.read().strip()
    except OSError:
        return ""


def uptime_s():
    try:
        with open(UPTIME) as f:
            return float(f.read().split()[0])
    except (OSError, ValueError, IndexError):
        return None


class RunLock:
    """`logger.lock` in the data directory: one logger at a time, and no `swap` during a run."""

    def __init__(self, data_dir):
        self.path = os.path.join(data_dir, "logger.lock")

    def holder(self):
        """The pid of a live process holding the lock, or None (a stale lock is removed).

        The lock holds "pid boot_id": after a reboot the old pid may belong to another process,
        so a lock from an earlier boot is stale whoever has that pid now."""
        try:
            with open(self.path) as f:
                fields = f.read().split()
        except FileNotFoundError:
            return None
        try:
            pid = int(fields[0]) if fields else 0
        except ValueError:
            pid = 0
        if len(fields) > 1 and fields[1] != boot_id():
            pid = 0
        if pid > 0:
            try:
                os.kill(pid, 0)
                return pid
            except ProcessLookupError:
                pass
            except PermissionError:
                return pid
        os.remove(self.path)
        return None

    def __enter__(self):
        pid = self.holder()
        if pid is not None:
            raise SetupError(f"another logger (pid {pid}) holds {self.path}")
        tmp = f"{self.path}.{os.getpid()}"
        with open(tmp, "w") as f:
            f.write(f"{os.getpid()} {boot_id()}")
        try:
            os.link(tmp, self.path)  # atomic, and the lock is never seen empty
        except FileExistsError:
            raise SetupError(f"another logger took {self.path} a moment ago") from None
        finally:
            os.remove(tmp)
        return self

    def __exit__(self, *exc):
        os.remove(self.path)


class Rig:
    """The buses, muxes and units for a set of models, under the current slot map."""

    def __init__(self, cfg, state, models, clock, bus_factory=SMBus2Bus):
        unknown = sorted(set(models) - set(cfg.models))
        if unknown:
            raise SetupError(f"model(s) {unknown} not in {cfg.path}")
        self.cfg = cfg
        self.buses = {}
        self.muxes = {}
        self.units = []
        self.where = {}
        for model in models:
            dev = cfg.device(model)
            slot_map = state.slot_map(model)
            for slot in SLOTS:
                spec = dev.unit(slot_map[slot])
                bspec = cfg.bus(slot, dev.role)
                if bspec.i2c not in self.buses:
                    self.buses[bspec.i2c] = bus_factory(bspec.i2c)
                    if bspec.mux is not None:
                        self.muxes[bspec.i2c] = Mux(self.buses[bspec.i2c], bspec.mux)
                bus = self.buses[bspec.i2c] if bspec.mux is None else MuxedBus(self.muxes[bspec.i2c], dev.channel)
                driver = DRIVERS[model](bus, spec.address, dev.settings, clock)
                unit = Unit(model, spec.id, spec.label, slot, driver, bus, dev.phase_s)
                self.units.append(unit)
                self.where[spec.id] = {"slot": slot, "i2c": bspec.i2c, "mux": bspec.mux, "channel": dev.channel, "address": spec.address}

    def close(self):
        for bus in self.buses.values():
            close = getattr(bus, "close", None)
            if close:
                close()


def check_muxes(rig):
    problems = []
    for i2c, mux in rig.muxes.items():
        where = f"/dev/i2c-{i2c}: PCA9548 at {mux.addr:#04x}"
        if not mux.bus.probe(mux.addr):
            problems.append(f"{where} does not answer (power? Vlogic switch? SDA/SCL swapped?)")
            continue
        try:
            mux.select(0)
            if mux.control() != 0x01:
                problems.append(f"{where} does not keep its channel selection")
        except OSError as e:
            problems.append(f"{where}: {e}")
        mux.invalidate()
    return problems


def prepare(rig, state, allow_missing):
    """Probe, configure and identify every unit; ({unit_id: info}, [problems])."""
    infos, problems = {}, []
    for u in rig.units:
        dev = rig.cfg.device(u.model)
        other = dev.unit(3 - u.label)
        info = {"model": u.model, "label": u.label, "period_s": u.driver.period_s, "phase_s": dev.phase_s, **rig.where[u.unit_id]}
        infos[u.unit_id] = info
        where = f"{u.unit_id} (slot {u.slot}, /dev/i2c-{info['i2c']}" + ("" if u.bus is rig.buses[info["i2c"]] else f" ch{info['channel']}") + f", {u.driver.address:#04x})"
        try:
            if not u.driver.probe():
                hint = ""
                if other.address != u.driver.address and type(u.driver)(u.bus, other.address, dev.settings, u.driver.clock).probe():
                    hint = f": {other.id}'s address {other.address:#04x} answers there instead (swapped boards? run `swap {u.model}` or fix the wiring)"
                raise SetupError(f"not found or wrong chip{hint}")
            info["config"] = u.driver.configure()
            identity = u.driver.identity()
            info["identity"] = identity
            info["identity_check"] = state.check_identity(u.unit_id, identity, [other.id])
            info["calibration"] = u.driver.calibration()
        except Exception as e:  # every unit's problem is reported, a driver bug included
            u.bus.invalidate()
            info["problem"] = f"{type(e).__name__}: {e}"
            if isinstance(e, IdentityError) or not allow_missing:
                problems.append(f"{where}: {e}")
            else:
                u.needs_configure = True
    return infos, problems


class Session:
    def __init__(self, cfg, label, models=None, data_dir=None, allow_missing=False, clock=None, bus_factory=SMBus2Bus, compress=gzip_in_background, cpu_temp_path=CPU_TEMP, out=print,
                 end_unix=None, on_logging=None, power=None):
        self.cfg = cfg
        self.label = label
        self.models = list(models or cfg.models)
        self.data_dir = os.path.expanduser(data_dir or cfg.data_dir)
        self.allow_missing = allow_missing
        self.clock = clock or Clock()
        self.bus_factory = bus_factory
        self.compress = compress
        self.cpu_temp_path = cpu_temp_path
        self.out = out
        self.end_wall_ns = None if end_unix is None else int(end_unix * 1e9)  # the session's end, checked on the wall clock too
        self.on_logging = on_logging  # called with the run id once every bus is logging
        self.power = power or Power()
        self.stop = threading.Event()
        self.reason = None
        self.lock = threading.Lock()
        self.latest = {}  # sensor -> its last status row, for the heartbeat
        self.undervoltage_total = 0
        self.run_id = self.run_dir = None
        self.missing = []

    def request_stop(self, reason):
        with self.lock:
            if self.reason is None:
                self.reason = reason
        self.stop.set()

    def run(self, duration_s=None):
        os.makedirs(self.data_dir, exist_ok=True)
        with RunLock(self.data_dir):
            state = State.load(self.data_dir)
            closed = recover.close_out(self.data_dir, self.label, state, self.compress)
            if closed:
                self.out(f"closed out {len(closed)} run(s) that ended without a stop row: {', '.join(closed)}")
            rig = Rig(self.cfg, state, self.models, self.clock, self.bus_factory)
            try:
                return self._run(rig, state, duration_s, closed)
            finally:
                rig.close()

    @staticmethod
    def previous_run(state, label, now_ns):
        """The session's last run before this one, when it ended and the gap since (None if first)."""
        runs = [r for r in state.data["runs"] if r.get("session") == label]
        if not runs:
            return None
        last = runs[-1]
        ended = last.get("stopped") or last.get("last_row")
        gap = None if ended is None else round(now_ns / 1e9 - datetime.datetime.fromisoformat(ended).timestamp(), 3)
        return {"run": last["run"], "reason": last.get("reason"), "ended": ended, "gap_s": gap}

    def _run(self, rig, state, duration_s, closed):
        problems = check_muxes(rig)
        if problems:
            raise SetupError("\n".join(problems))
        infos, problems = prepare(rig, state, self.allow_missing)
        if problems:
            identity = any(i.get("problem", "").startswith(IdentityError.__name__) for i in infos.values())
            raise (IdentityRefused if identity else SetupError)("refusing to log:\n  " + "\n  ".join(problems))
        self.missing = sorted(k for k, i in infos.items() if "problem" in i)

        now_ns = self.clock.time_ns()
        stamp = datetime.datetime.fromtimestamp(now_ns / 1e9).strftime("%Y%m%d-%H%M%S")
        run_id, n = stamp, 1
        while os.path.exists(os.path.join(self.data_dir, self.label, run_id)):  # a restart within the second
            n += 1
            run_id = f"{stamp}-{n}"
        run_dir = os.path.join(self.data_dir, self.label, run_id)
        os.makedirs(run_dir)
        self.run_id, self.run_dir = run_id, run_dir
        with open(os.path.join(run_dir, "config.toml"), "w", encoding="utf-8") as f:
            f.write(self.cfg.text)
        maps = {m: state.slot_map(m) for m in self.models}
        swaps = {}
        for m in self.models:
            change = state.swapped_since_last_run(m)
            if change:
                swaps[m] = change
        meta = {
            "session": self.label,
            "run": run_id,
            "started": iso(now_ns),
            "session_end": None if self.end_wall_ns is None else iso(self.end_wall_ns),
            "version": __version__,
            "code_hash": code_hash(),
            "config_path": self.cfg.path,
            "config_sha256": hashlib.sha256(self.cfg.text.encode()).hexdigest(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "host": platform.node(),
            "boot_id": boot_id(),
            "uptime_s": uptime_s(),
            "ntp_synchronized": ntp_status(),
            "previous_run": self.previous_run(state, self.label, now_ns),
            "closed_out": closed,
            "models": self.models,
            "slot_map": maps,
            "swapped_since_last_run": swaps,
            "units": infos,
        }
        self.write_meta(run_dir, meta)

        tb = TimeBase(self.clock)
        writer = Writer(run_dir, self.clock, self.cfg.rotate_s, int(self.cfg.min_free_gb * 1e9), self.request_stop, sync_s=self.cfg.sync_s, compress=self.compress)
        writer.start()
        workers = []
        try:
            self._log(rig, state, infos, swaps, maps, meta, run_id, tb, writer, workers, duration_s)
        except BaseException as e:  # Ctrl-C without the CLI's handler, or a bug here: tear down all the same
            self.request_stop(f"{type(e).__name__} on the main thread: {e}")
            raise
        finally:
            self._teardown(workers, writer, tb, meta, run_dir, state, run_id)
        return meta

    def _log(self, rig, state, infos, swaps, maps, meta, run_id, tb, writer, workers, duration_s):
        t = self.clock.monotonic_ns()
        start = {k: meta[k] for k in ("session", "run", "version", "code_hash", "config_sha256", "ntp_synchronized", "boot_id", "uptime_s", "previous_run", "closed_out", "session_end")}
        writer.put(SYSTEM, tb.row(t, SYSTEM, 0, "", "start", payload(start), "start", ""))
        for u in rig.units:
            info = infos[u.unit_id]
            cfg_row = {k: info.get(k) for k in ("config", "identity", "identity_check", "address", "i2c", "mux", "channel", "period_s", "phase_s", "problem")}
            writer.put(u.model, tb.row(t, u.unit_id, u.label, "", "config", payload(cfg_row), "config", u.slot))
            for name, value in info.get("calibration") or []:
                writer.put(u.model, tb.row(t, u.unit_id, u.label, value, name, "", "calibration", u.slot))
            if u.model in swaps:
                old, new = swaps[u.model]
                writer.put(u.model, tb.row(t, u.unit_id, u.label, "", "swap", payload({"old_map": old, "new_map": new}), "swap", u.slot))

        state.begin_run({"session": self.label, "run": run_id, "started": meta["started"], "models": self.models}, maps, {k: v.get("identity") for k, v in infos.items()})
        state.save()

        start_ns = self.clock.monotonic_ns() + int(START_DELAY_S * 1e9)
        groups = {}
        for u in rig.units:
            groups.setdefault(rig.where[u.unit_id]["i2c"], []).append(u)
        def identify(unit, identity):  # a unit configured mid-run (--allow-missing) is checked too
            return state.check_identity(unit.unit_id, identity, [self.cfg.device(unit.model).unit(3 - unit.label).id])

        def sink(model, row):  # the writer's queue, keeping each unit's and bus's last status row
            if row[6] == "status":
                self.latest[row[1]] = row
            writer.put(model, row)

        for i2c, units in sorted(groups.items()):
            workers.append(BusWorker(str(i2c), units, sink, tb, self.clock, self.stop, self.cfg.status_interval_s, start_ns, identify=identify))
        for w in workers:
            w.start()
        self.out(f"logging {len(rig.units)} units on {len(workers)} bus(es) -> {writer.run_dir}")
        if self.on_logging:
            self.on_logging(run_id)

        end_ns = None if duration_s is None else start_ns + int(duration_s * 1e9)
        status_ns = int(self.cfg.status_interval_s * 1e9)
        next_house = start_ns + status_ns + status_ns // 20  # just after the workers' status rows, which the heartbeat carries
        while not self.stop.is_set():
            now = self.clock.monotonic_ns()
            if (end_ns is not None and now >= end_ns) or (self.end_wall_ns is not None and self.clock.time_ns() >= self.end_wall_ns):
                self.request_stop("duration")
                break
            if now >= next_house:
                self.housekeeping(writer, tb)
                next_house = now + status_ns
                continue
            wake = min(next_house, now + int(POWER_POLL_S * 1e9), next_house if end_ns is None else end_ns)
            if self.clock.wait(self.stop, (wake - now) / 1e9):
                break
            self.poll_power(writer, tb)

    def _teardown(self, workers, writer, tb, meta, run_dir, state, run_id):
        self.stop.set()
        for w in workers:
            w.join(JOIN_TIMEOUT_S)
        failed = [f"bus {w.name}: {type(w.failure).__name__}: {w.failure}" for w in workers if w.failure is not None]
        failed += [f"bus {w.name}: still running after {JOIN_TIMEOUT_S:g} s (hung transaction?)" for w in workers if w.thread.is_alive()]
        if failed:  # never hidden behind "duration" or "signal"
            with self.lock:
                msg = "worker failed: " + "; ".join(failed)
                self.reason = f"{self.reason}; {msg}" if self.reason else msg
        self.request_stop("signal")  # no-op if a reason is already set
        t = self.clock.monotonic_ns()
        writer.put(SYSTEM, tb.row(t, SYSTEM, 0, "", "stop", payload({"reason": self.reason}), "stop", ""))
        writer.close()
        meta.update(stopped=iso(self.clock.time_ns()), reason=self.reason, rows=writer.rows, writer_failure=None if writer.failure is None else repr(writer.failure))
        self.write_meta(run_dir, meta)
        state.end_run(run_id, stopped=meta["stopped"], reason=self.reason)
        state.save()
        self.out(f"stopped ({self.reason}); rows: {sum(writer.rows.values())}")

    def poll_power(self, writer, tb):
        state = self.power.poll_alarm()
        if state is not None:  # every change of the kernel's under-voltage alarm, to the second
            writer.put(SYSTEM, tb.row(self.clock.monotonic_ns(), SYSTEM, 0, state, "undervoltage", "", "status", ""))

    def housekeeping(self, writer, tb):
        mono = self.clock.monotonic_ns()

        def put(value, rail, val="", event="status"):
            writer.put(SYSTEM, tb.row(mono, SYSTEM, 0, value, rail, val, event, ""))

        drift_ms = ((self.clock.time_ns() - tb.wall0) - (mono - tb.mono0)) / 1e6
        put(round(drift_ms, 3), "wall_minus_mono_ms", event="clock")
        temp = read_cpu_temp(self.cpu_temp_path)
        if temp is not None:
            put(temp, "cpu_temperature_C")
        throttled = self.power.throttled()
        if throttled is not None:
            put(throttled, "throttled", payload({"hex": f"{throttled:#x}", "flags": decode_throttled(throttled)}))
        ext5v = self.power.ext5v()
        if ext5v is not None:
            put(ext5v, "ext5v_V")
        events = self.power.take_events()
        self.undervoltage_total += events
        if self.power.alarm_path is not None:
            put(events, "undervoltage_events")
        ntp = ntp_status()
        put({"yes": 1, "no": 0}.get(ntp, ""), "ntp_synchronized", ntp)
        free_gb = round(shutil.disk_usage(self.data_dir).free / 1e9, 3)
        put(free_gb, "disk_free_GB")
        queued = writer.queue.qsize()
        put(queued, "writer_queue")
        sync_ms = round(writer.take_sync_max_ms(), 3)
        put(sync_ms, "sync_max_ms")

        units, buses = {}, {}
        for sensor, row in dict(self.latest).items():
            if sensor.startswith("BUS-"):
                buses[sensor] = row[3]
            else:
                units[sensor] = {"slot": row[9], **json.loads(row[5])}
        wall = self.clock.time_ns()
        write_json(os.path.join(self.data_dir, HEARTBEAT), {
            "session": self.label,
            "run": self.run_id,
            "run_dir": self.run_dir,
            "pid": os.getpid(),
            "boot_id": boot_id(),
            "updated": iso(wall),
            "updated_unix": wall / 1e9,
            "status_interval_s": self.cfg.status_interval_s,
            "missing_at_start": self.missing,
            "units": units,
            "buses": buses,
            "power": {"throttled": None if throttled is None else f"{throttled:#x}", "flags": [] if throttled is None else decode_throttled(throttled),
                      "ext5v_V": ext5v, "undervoltage_events": self.undervoltage_total, "undervoltage_now": self.power.alarm},
            "cpu_temperature_C": temp,
            "ntp_synchronized": ntp,
            "disk_free_GB": free_gb,
            "rows": sum(dict(writer.rows).values()),
            "part": writer.part,
            "writer_queue": queued,
            "sync_max_ms": sync_ms,
        })

    @staticmethod
    def write_meta(run_dir, meta):
        write_json(os.path.join(run_dir, "run.json"), meta)
