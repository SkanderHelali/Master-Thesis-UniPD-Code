"""Bench summary of one run directory: rates, gaps, errors, pair skew.

Reads every part, plain or gzipped, with the csv module, so it runs on the Pi. Meant for dry runs
and spot checks; the analysis proper happens on the laptop. "Skew" is, for each slot-A sample of a
rail, the time to the nearest slot-B sample of the same model and rail: for host-triggered chips
it is the pair's trigger skew, for INTERLEAVE chips it sits near half a period by design, and for
free-running chips it only says how the two oscillators drift against each other.

On a session directory (the runs of one label) it lists the runs instead: start, end (the stop
row, or the last row found on the card for a run a power cut ended), why each ended, and the gap
before each, which is how a resumed session shows its interruptions.
"""

import bisect
import csv
import datetime
import glob
import gzip
import json
import os
from array import array
from collections import Counter, defaultdict
from statistics import median

from .durable import read_json

GAP_FACTOR = 3.0


def part_files(run_dir):
    """Every part in model/part order; a plain .csv wins over a .csv.gz left by an interrupted gzip."""
    paths = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "*_p[0-9][0-9][0-9][0-9].csv*"))):
        if not path.endswith((".csv", ".csv.gz")):
            continue  # a compression's .gz.tmp
        paths.setdefault(path[:-3] if path.endswith(".gz") else path, path)  # "x.csv" sorts before "x.csv.gz"
    return [paths[k] for k in sorted(paths)]


def read_rows(run_dir):
    for path in part_files(run_dir):
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", newline="", encoding="utf-8") as f:
            yield from csv.DictReader(f)


def percentile(sorted_values, q):
    return sorted_values[min(len(sorted_values) - 1, int(q * len(sorted_values)))]


def summarize(run_dir):
    times = defaultdict(lambda: array("q"))
    model_of, slot_of = {}, {}
    errors = defaultdict(Counter)
    reinits, overruns = Counter(), Counter()
    busy = defaultdict(list)
    stop = start = None
    throttled, volts, undervoltage = None, [], 0
    for r in read_rows(run_dir):
        unit, event = r["sensor"], r["event"]
        if event == "status" and unit == "SYSTEM":
            rail, value = r["rail"], r["measurement"]
            if rail == "throttled":
                throttled = (throttled or 0) | int(value)
            elif rail == "ext5v_V":
                volts.append(float(value))
            elif rail == "undervoltage" and value == "1":
                undervoltage += 1
        elif event == "sample":
            times[(unit, r["rail"])].append(int(r["mcu_millis"]))
            slot_of[unit] = r["slot"]
            model_of[unit] = unit.rsplit("-", 1)[0]  # pair key: "LIS3DH-1" -> "LIS3DH"
        elif event == "config":
            if json.loads(r["val"]).get("reinit"):
                reinits[unit] += 1
        elif event == "error":
            errors[unit][r["rail"]] += 1
        elif event == "status" and unit.startswith("BUS-"):
            busy[unit].append(float(r["measurement"]))
        elif event == "status" and r["rail"] == "status":
            overruns[unit] += json.loads(r["val"])["overruns"]
        elif event == "stop":
            stop = json.loads(r["val"]).get("reason")
        elif event == "start":
            start = json.loads(r["val"])

    channels = []
    for (unit, rail), ts in sorted(times.items()):
        t = sorted(ts)
        steps = [b - a for a, b in zip(t, t[1:])]
        typical = median(steps) if steps else 0
        span_s = (t[-1] - t[0]) / 1e9
        channels.append({
            "unit": unit,
            "slot": slot_of[unit],
            "rail": rail,
            "n": len(t),
            "rate_hz": (len(t) - 1) / span_s if span_s > 0 else 0.0,
            "max_gap_s": max(steps) / 1e9 if steps else 0.0,
            "gaps": sum(1 for s in steps if s > GAP_FACTOR * typical),
        })

    skews = []
    by_rail = defaultdict(dict)
    for (unit, rail), ts in times.items():
        by_rail[(model_of[unit], rail)][slot_of[unit]] = sorted(ts)
    for (model, rail), slots in sorted(by_rail.items()):
        if "A" not in slots or "B" not in slots:
            continue
        a, b = slots["A"], slots["B"]
        d = []
        for t in a:
            i = bisect.bisect_left(b, t)
            d.append(min(abs(t - b[j]) for j in (i - 1, i) if 0 <= j < len(b)))
        d.sort()
        skews.append({"model": model, "rail": rail, "median_ms": median(d) / 1e6, "p95_ms": percentile(d, 0.95) / 1e6, "max_ms": d[-1] / 1e6})

    return {
        "channels": channels,
        "skews": skews,
        "errors": {u: dict(c) for u, c in sorted(errors.items())},
        "reinits": dict(reinits),
        "overruns": {u: n for u, n in overruns.items() if n},
        "bus_busy": {b: {"mean": sum(v) / len(v), "max": max(v)} for b, v in sorted(busy.items())},
        "stop_reason": stop,
        "previous_run": None if start is None else start.get("previous_run"),
        "power": {"throttled_any": None if throttled is None else f"{throttled:#x}", "undervoltage_events": undervoltage,
                  "ext5v_min_V": min(volts, default=None), "ext5v_max_V": max(volts, default=None)},
    }


def format_report(s):
    lines = [f"{'unit':<12} {'slot':<4} {'rail':<22} {'n':>9} {'rate Hz':>9} {'max gap s':>10} {'gaps':>5}"]
    for c in s["channels"]:
        lines.append(f"{c['unit']:<12} {c['slot']:<4} {c['rail']:<22} {c['n']:>9} {c['rate_hz']:>9.3f} {c['max_gap_s']:>10.3f} {c['gaps']:>5}")
    lines.append("")
    lines.append(f"{'pair skew':<12} {'rail':<22} {'median ms':>10} {'p95 ms':>10} {'max ms':>10}")
    for k in s["skews"]:
        lines.append(f"{k['model']:<12} {k['rail']:<22} {k['median_ms']:>10.3f} {k['p95_ms']:>10.3f} {k['max_ms']:>10.3f}")
    lines.append("")
    for bus, b in s["bus_busy"].items():
        lines.append(f"{bus}: busy {b['mean']:.1%} mean, {b['max']:.1%} max")
    for unit, c in s["errors"].items():
        lines.append(f"errors {unit}: " + ", ".join(f"{k} x{v}" for k, v in sorted(c.items())))
    for unit, n in sorted(s["reinits"].items()):
        lines.append(f"re-initialised {unit}: {n}x")
    for unit, n in sorted(s["overruns"].items()):
        lines.append(f"overruns {unit}: {n}")
    p = s["power"]
    if p["throttled_any"] is not None or p["ext5v_min_V"] is not None or p["undervoltage_events"]:
        lines.append(f"power: throttle flags seen {p['throttled_any']}, under-voltage events {p['undervoltage_events']}, "
                     f"5 V input {p['ext5v_min_V']}-{p['ext5v_max_V']} V")
    prev = s["previous_run"]
    if prev:
        lines.append(f"previous run of the session: {prev['run']} ({prev['reason']}), ended {prev['ended']}, gap {prev['gap_s']} s")
    lines.append(f"stopped: {s['stop_reason']}")
    return "\n".join(lines)


def _time(text):
    return None if text is None else datetime.datetime.fromisoformat(text).timestamp()


def session_runs(session_dir):
    """The runs of one session in start order: [{run, started, ended, reason, rows, gap_s}]."""
    runs = []
    names = sorted(os.listdir(session_dir)) if os.path.isdir(session_dir) else []
    for name in names:
        if not os.path.isdir(os.path.join(session_dir, name)):
            continue
        meta = read_json(os.path.join(session_dir, name, "run.json")) or {}
        rows = meta.get("rows")
        runs.append({"run": name, "started": meta.get("started"), "ended": meta.get("stopped") or meta.get("last_row"),
                     "reason": meta.get("reason"), "rows": sum(rows.values()) if isinstance(rows, dict) else None, "gap_s": None})
    runs.sort(key=lambda x: (x["started"] or "", x["run"]))
    for prev, cur in zip(runs, runs[1:]):
        if prev["ended"] and cur["started"]:
            cur["gap_s"] = round(_time(cur["started"]) - _time(prev["ended"]), 3)
    return runs


def format_session(runs):
    lines = [f"{'run':<20} {'started':<30} {'ended':<30} {'gap s':>8}  reason"]
    for x in runs:
        gap = "" if x["gap_s"] is None else f"{x['gap_s']:.1f}"
        lines.append(f"{x['run']:<20} {x['started'] or '-':<30} {x['ended'] or '(running)':<30} {gap:>8}  {x['reason'] or ''}")
    return "\n".join(lines)
