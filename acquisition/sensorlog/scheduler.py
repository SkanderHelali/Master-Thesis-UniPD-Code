"""One cooperative scheduler thread per physical I²C bus.

Each unit on the bus has a due time. The worker sleeps until the earliest one, resumes that
unit's `measure()` generator for one step (a few transactions), and puts it back with its next
due time: the end of that step plus the delay it yielded, or, when the cycle is complete, the
next point of its grid. A unit's grid is `start + phase + k * period_s`, with `start` shared by
every worker, so the two units of a pair, on their two buses, are triggered together and the
remaining skew is what the per-read timestamps record. The phase is the model's `phase_s` from the
config, plus half a period in slot B for `INTERLEAVE` drivers. Cycles only ever start on grid points: an overrun skips to the next one
and a retry waits for one, so the pair keeps its phase relation for the whole session. Units due
at the same instant on one bus are taken in random order, so none is systematically first.

A failed step is logged as an `error` row and retried with exponential back-off; after
`REINIT_AFTER` consecutive failures the driver is configured again (and a new `config` row
written). Nothing a single chip does stops the bus; an exception in the worker itself stops the
whole session, because a dead thread would silently lose half the rig.
"""

import heapq
import random
import threading
import traceback

from .driver import SensorError
from .rows import SYSTEM, payload

REINIT_AFTER = 5
BACKOFF_MIN_S = 0.1
BACKOFF_MAX_S = 30.0


class Unit:
    """One unit in one slot, as the scheduler sees it."""

    def __init__(self, model, unit_id, label, slot, driver, bus, phase_s=0.0):
        self.model = model
        self.unit_id = unit_id
        self.label = label
        self.slot = slot
        self.driver = driver
        self.bus = bus
        self.period_ns = int(driver.period_s * 1e9)
        self.phase_ns = int(phase_s * 1e9)
        self.grid0 = 0
        self.gen = None
        self.due = 0
        self.cycle_due = 0
        self.needs_configure = False
        self.consecutive = 0
        self.reset_counters()

    def reset_counters(self):
        self.samples = self.errors = self.overruns = self.reinits = 0
        self.max_late_ns = 0

    def next_grid(self, not_before):
        """The first grid point at or after `not_before` (any time, for a self-paced driver)."""
        if self.period_ns == 0:
            return not_before
        k = -(-(not_before - self.grid0) // self.period_ns)
        return self.grid0 + k * self.period_ns


class BusWorker:
    def __init__(self, name, units, sink, timebase, clock, stop, status_interval_s, start_ns, seed=None, identify=None):
        self.name = name
        self.identify = identify  # identify(unit, identity) -> check result; raises on a wrong board
        self.units = list(units)
        self.slots = "".join(sorted({u.slot for u in self.units}))
        self.sink = sink
        self.timebase = timebase
        self.clock = clock
        self.stop = stop
        self.status_ns = int(status_interval_s * 1e9)
        self.start_ns = start_ns
        self.rng = random.Random(seed)
        self.seq = 0
        self.busy_ns = 0
        self.failure = None
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self.run, name=f"bus-{self.name}", daemon=True)
        self.thread.start()

    def join(self, timeout=None):
        self.thread.join(timeout)

    def run(self):
        try:
            self.loop()
        except BaseException as e:
            self.failure = e
            self.stop.set()
        finally:
            self.close()

    def row(self, unit, t_ns, measurement, rail, val, event):
        return self.timebase.row(t_ns, unit.unit_id, unit.label, measurement, rail, val, event, unit.slot)

    def push(self, heap, unit):
        self.seq += 1
        heapq.heappush(heap, (unit.due, self.rng.random(), self.seq, unit))

    def loop(self):
        heap = []
        for u in self.units:
            phase = u.phase_ns + (u.period_ns // 2 if u.driver.INTERLEAVE and u.slot == "B" else 0)
            u.grid0 = u.due = self.start_ns + phase
            if u.needs_configure:  # missing at session start: try to configure right away
                u.due = self.start_ns
            self.push(heap, u)
        next_status = self.start_ns + self.status_ns
        last_status = self.start_ns
        while not self.stop.is_set():
            now = self.clock.monotonic_ns()
            if now >= next_status:
                self.emit_status(now, now - last_status)
                last_status = now
                next_status = now + self.status_ns
                continue
            wake = min(heap[0][0], next_status)
            if wake > now:
                if self.clock.wait(self.stop, (wake - now) / 1e9):
                    break
                continue
            unit = heapq.heappop(heap)[-1]
            self.step(unit)
            self.push(heap, unit)

    def step(self, u):
        t0 = self.clock.monotonic_ns()
        u.max_late_ns = max(u.max_late_ns, t0 - u.due)
        try:
            if u.needs_configure:
                cfg = u.driver.configure()
                identity = u.driver.identity()
                check = self.identify(u, identity) if self.identify else None
                u.needs_configure = False
                u.consecutive = 0
                u.reinits += 1
                self.sink(u.model, self.row(u, t0, "", "config", payload({"config": cfg, "identity": identity, "identity_check": check, "reinit": True}), "config"))
                for name, value in u.driver.calibration():
                    self.sink(u.model, self.row(u, t0, value, name, "", "calibration"))
                u.due = u.next_grid(self.clock.monotonic_ns())
                return
            if u.gen is None:
                u.cycle_due = u.due
                result = u.driver.measure(t0)
                if isinstance(result, list):
                    self.finish(u, result, t0)
                    return
                u.gen = result
                delay = next(u.gen)
            else:
                delay = u.gen.send(t0)
            u.due = self.clock.monotonic_ns() + int(delay * 1e9)
        except StopIteration as done:
            u.gen = None
            self.finish(u, done.value or [], t0)
        except Exception as e:
            u.gen = None
            self.fail(u, e, t0)
        finally:
            self.busy_ns += self.clock.monotonic_ns() - t0

    def finish(self, u, readings, t0):
        u.consecutive = 0
        for r in readings:
            t = t0 if r.t_ns is None else r.t_ns
            self.sink(u.model, self.row(u, t, r.value, r.rail, "" if r.raw is None else r.raw, r.event))
            if r.event == "sample":
                u.samples += 1
        now = self.clock.monotonic_ns()
        nxt = u.cycle_due + u.period_ns
        if nxt < now and u.period_ns > 0:
            u.overruns += 1
        u.due = u.next_grid(max(nxt, now))

    def fail(self, u, e, t0):
        u.errors += 1
        u.consecutive += 1
        u.bus.invalidate()
        info = {"type": type(e).__name__, "msg": str(e), "consecutive": u.consecutive}
        if isinstance(e, OSError) and e.errno is not None:
            info["errno"] = e.errno
        if not isinstance(e, (OSError, SensorError)):
            info["trace"] = traceback.format_exc(limit=4)
        self.sink(u.model, self.row(u, t0, "", type(e).__name__, payload(info), "error"))
        if u.consecutive >= REINIT_AFTER:
            u.needs_configure = True
        backoff = min(BACKOFF_MAX_S, BACKOFF_MIN_S * 2 ** min(u.consecutive - 1, 16))  # bounded: a board gone for days
        u.due = u.next_grid(self.clock.monotonic_ns() + int(backoff * 1e9))

    def emit_status(self, now, elapsed_ns):
        for u in self.units:
            info = {
                "samples": u.samples,
                "errors": u.errors,
                "overruns": u.overruns,
                "reinits": u.reinits,
                "max_late_ms": round(u.max_late_ns / 1e6, 3),
                "consecutive_errors": u.consecutive,
            }
            self.sink(u.model, self.row(u, now, u.samples, "status", payload(info), "status"))
            u.reset_counters()
        busy = self.busy_ns / elapsed_ns
        self.sink(SYSTEM, self.timebase.row(now, f"BUS-{self.name}", 0, round(busy, 4), "bus_busy", payload({"units": len(self.units)}), "status", self.slots))
        self.busy_ns = 0

    def close(self):
        for u in self.units:
            try:
                if u.gen is not None:
                    gen, u.gen = u.gen, None
                    gen.close()  # runs the generator's own clean-up, which may touch a failing bus
                u.driver.shutdown()
            except Exception as e:
                u.bus.invalidate()
                info = {"type": type(e).__name__, "msg": str(e), "during": "shutdown"}
                self.sink(u.model, self.row(u, self.clock.monotonic_ns(), "", type(e).__name__, payload(info), "error"))
