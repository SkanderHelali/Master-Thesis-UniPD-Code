"""Bring-up scan: what answers where, against what the config expects.

Walks every bus the selected models use and, behind a mux, every channel, listing the addresses
that acknowledge a one-byte read (`i2cdetect -r`). Then probes each expected unit with its driver
(ID register, not just an ACK) and, for a unit that is missing, every other address its chip can
be strapped to, so "MLX90393 answers at 0x0C, not 0x18" is a line in the output rather than a
guess. Nothing is configured: the only writes are mux selections and what a `probe()` needs.
"""

from .bus import MuxedBus
from .clock import Clock
from .drivers import DRIVERS
from .session import Rig

FIRST, LAST = 0x08, 0x77


def scan(cfg, state, models=None, bus_factory=None, clock=None, out=print):
    """Print the scan; return the number of problems (0 = every expected unit answered)."""
    kwargs = {} if bus_factory is None else {"bus_factory": bus_factory}
    rig = Rig(cfg, state, list(models or cfg.models), clock or Clock(), **kwargs)
    try:
        return _scan(cfg, rig, out)
    finally:
        rig.close()


def _segments(rig):
    """(i2c, channel or None) -> the bus object seen from there."""
    segments = {}
    for i2c, bus in rig.buses.items():
        mux = rig.muxes.get(i2c)
        if mux is None:
            segments[(i2c, None)] = bus
        else:
            for ch in range(8):
                segments[(i2c, ch)] = MuxedBus(mux, ch)
    return segments


def _scan(cfg, rig, out):
    problems = 0
    for i2c, mux in rig.muxes.items():
        if not mux.bus.probe(mux.addr):
            out(f"/dev/i2c-{i2c}: PROBLEM: no PCA9548 at {mux.addr:#04x}; skipping its channels")
            problems += 1
    segments = {k: v for k, v in _segments(rig).items() if k[1] is None or rig.buses[k[0]].probe(rig.muxes[k[0]].addr)}

    found = {}
    for (i2c, ch), bus in sorted(segments.items(), key=lambda kv: (kv[0][0], -1 if kv[0][1] is None else kv[0][1])):
        skip = rig.muxes[i2c].addr if i2c in rig.muxes else None
        try:
            if ch is not None:
                rig.muxes[i2c].select(ch)  # explicitly: probe() would read a failed select as "nothing here"
            found[(i2c, ch)] = {a for a in range(FIRST, LAST + 1) if a != skip and bus.probe(a)}
        except OSError as e:  # a selection that fails: the whole segment is unreadable
            out(f"/dev/i2c-{i2c}{'' if ch is None else f' ch{ch}'}: PROBLEM: {e}")
            problems += 1
            bus.invalidate()
            found[(i2c, ch)] = set()
            continue
        listed = " ".join(f"{a:#04x}" for a in sorted(found[(i2c, ch)])) or "-"
        out(f"/dev/i2c-{i2c}{'' if ch is None else f' ch{ch}'}: {listed}")

    out("")
    accounted = {k: set() for k in found}
    for u in rig.units:
        w = rig.where[u.unit_id]
        key = (w["i2c"], w["channel"])
        if key not in found:
            continue  # its mux is missing, already reported
        accounted[key].add(u.driver.address)
        cls = DRIVERS[u.model]
        place = f"slot {u.slot} /dev/i2c-{w['i2c']}" + ("" if w["channel"] is None else f" ch{w['channel']}")
        if u.driver.probe():
            accounted[key].update(cls.ALIASES)  # the chip answers there too (the TSL2591 at 0x28)
            out(f"OK       {u.unit_id:<12} {place} at {u.driver.address:#04x}")
            continue
        problems += 1
        acked = u.driver.address in found[key]
        dev = cfg.device(u.model)
        alt = [a for a in cls.ADDRESSES if a != u.driver.address and a in found[key] and cls(u.bus, a, dev.settings, u.driver.clock).probe()]
        accounted[key].update(alt)
        if alt:
            msg = f"answers at {', '.join(f'{a:#04x}' for a in alt)} instead: fix 'address' in the config (or the strap)"
        elif acked:
            msg = "something ACKs there but the ID check fails: another chip at that address?"
        else:
            msg = "nothing answers"
        out(f"PROBLEM  {u.unit_id:<12} {place} at {u.driver.address:#04x}: {msg}")
    for key, addrs in sorted(found.items(), key=lambda kv: (kv[0][0], -1 if kv[0][1] is None else kv[0][1])):
        extra = sorted(addrs - accounted[key])
        if extra:
            out(f"note     /dev/i2c-{key[0]}{'' if key[1] is None else f' ch{key[1]}'}: unexpected {' '.join(f'{a:#04x}' for a in extra)}")
    for mux in rig.muxes.values():
        if mux.current is not None:
            mux.disable()
    out(f"\n{problems} problem(s)" if problems else "\nall expected units answer")
    return problems

