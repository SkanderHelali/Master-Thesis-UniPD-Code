"""Close out the runs of a session that ended without a stop row: a power cut, a crash, a kill -9.

Such a run has no `reason` in its `run.json`. Before the next run of the same session starts
(under the logger's lock, so never a live run), each of its run directories is put in order:

- `*.gz.tmp` left by an interrupted compression are deleted (the plain part is still there);
- a part present both plain and gzipped (the cut fell between the `.gz` rename and the plain
  part's deletion) keeps the `.gz` only if it decompresses, CRC intact, to exactly the plain
  part's size, else the plain part (an empty `.gz` reads as a valid empty stream: not enough);
- the plain parts, which the cut caught while they were written, are cut back to their last
  complete line (`dropped_tail_bytes`), NUL bytes inside are counted (`nul_bytes`), and empty
  ones are deleted; then they are compressed like any closed part, by one compressor (a part it
  leaves plain is listed in `compress_failed`);
- `run.json` gets `reason: "unclean: ..."`, `last_row` (the newest row on the card, the best
  estimate of when the data stopped) and `recovered` (what was done to which file), and the
  campaign state records the same, so the gap before the next run is in the record.
"""

import csv
import gzip
import os
import re
import zlib

from .compress import TMP_SUFFIX
from .durable import read_json, write_json
from .rows import iso

UNCLEAN = "unclean: no stop row (power cut, crash or kill)"
PART = re.compile(r"(?P<model>.+)_p(?P<n>\d{4})\.csv(?P<gz>\.gz)?")
CHUNK = 1 << 20
TAIL = 1 << 16  # a row is under 1 kB, a config row with its JSON payload a few kB


def gzip_matches(path, size):
    """True if the file decompresses to the end, CRC intact, to exactly `size` bytes."""
    total = 0
    try:
        with gzip.open(path, "rb") as f:
            for chunk in iter(lambda: f.read(CHUNK), b""):
                total += len(chunk)
    except (OSError, EOFError, zlib.error):
        return False
    return total == size


def repair_tail(path):
    """Cut a plain part back to its last newline; {dropped_tail_bytes, nul_bytes}."""
    with open(path, "r+b") as f:
        size = f.seek(0, os.SEEK_END)
        keep, pos = 0, size
        while pos > 0:
            start = max(0, pos - CHUNK)
            f.seek(start)
            i = f.read(pos - start).rfind(b"\n")
            if i >= 0:
                keep = start + i + 1
                break
            pos = start
        if keep < size:
            f.truncate(keep)
            f.flush()
            os.fsync(f.fileno())
        f.seek(0)
        nul = 0
        for chunk in iter(lambda: f.read(CHUNK), b""):
            nul += chunk.count(b"\0")
    return {"dropped_tail_bytes": size - keep, "nul_bytes": nul}


def last_line(path):
    """The last line of a part. A plain part is read from its tail, so a cut late in an hour does
    not cost a pass over every 0.8 GB part before the next run starts; a gzipped one is streamed."""
    if not path.endswith(".gz"):
        with open(path, "rb") as f:
            size = f.seek(0, os.SEEK_END)
            f.seek(max(0, size - TAIL))
            lines = f.read().splitlines()
        if size <= TAIL or len(lines) > 1:  # else the last line is longer than the tail: stream it
            return lines[-1].decode("utf-8", "replace") if lines else None
    last = None
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", newline="", encoding="utf-8", errors="replace") as f:
        for last in f:
            pass
    return last


def last_ts_ms(path):
    """The `ts` of the last row of a part (plain or gzipped), or None if it holds no row."""
    try:
        last = last_line(path)
    except (OSError, EOFError, zlib.error):
        return None
    if last is None:
        return None
    try:
        return int(next(csv.reader([last]))[0])
    except (ValueError, IndexError, csv.Error):
        return None  # the header, or a line the cut garbled


def recover_run(run_dir, compress):
    """Put one dead run's files in order (see the module docstring); the `recovered` record."""
    removed, parts, plain = [], {}, []
    names = sorted(os.listdir(run_dir))
    for name in names:
        if name.endswith(TMP_SUFFIX) or name == "run.json.tmp":
            os.remove(os.path.join(run_dir, name))
            removed.append(name)
    for name in names:
        m = PART.fullmatch(name)
        if not m or m.group("gz"):
            continue
        path = os.path.join(run_dir, name)
        if os.path.exists(path + ".gz"):
            if gzip_matches(path + ".gz", os.path.getsize(path)):
                os.remove(path)
                removed.append(name)
                continue
            os.remove(path + ".gz")
            removed.append(name + ".gz")
        info = repair_tail(path)
        if os.path.getsize(path) == 0:
            os.remove(path)
            removed.append(name)
            continue
        parts[name] = info
        plain.append(path)
    # the newest row is in some model's highest part; read before anything is compressed
    newest = {}
    for name in os.listdir(run_dir):
        m = PART.fullmatch(name)
        if m and int(m.group("n")) >= newest.get(m.group("model"), (-1, ""))[0]:
            newest[m.group("model")] = (int(m.group("n")), name)
    last = [t for t in (last_ts_ms(os.path.join(run_dir, name)) for _, name in newest.values()) if t is not None]
    if plain:  # one compressor for them all, as at a rotation; what it leaves plain has failed
        compress(*plain).wait()
    failed = [p for p in plain if os.path.exists(p)]
    record = {"parts": parts, "removed": removed}
    if failed:
        record["compress_failed"] = [os.path.basename(p) for p in failed]
    return record, (max(last) if last else None)


def close_out(data_dir, label, state, compress):
    """Recover every dead run of session `label`; their run ids. Saves the state if any."""
    session_dir = os.path.join(data_dir, label)
    closed = []
    if not os.path.isdir(session_dir):
        return closed
    for run_id in sorted(os.listdir(session_dir)):
        run_dir = os.path.join(session_dir, run_id)
        meta_path = os.path.join(run_dir, "run.json")
        if not os.path.isdir(run_dir):
            continue
        meta = read_json(meta_path)
        if meta is not None and "reason" in meta:
            continue
        record, last_ms = recover_run(run_dir, compress)
        meta = meta or {"session": label, "run": run_id, "note": "run.json missing or unreadable"}
        last_row = None if last_ms is None else iso(last_ms * 1_000_000)
        meta.update(stopped=None, reason=UNCLEAN, last_row=last_row, recovered=record)
        write_json(meta_path, meta)
        state.end_run(run_id, reason=UNCLEAN, last_row=last_row)
        closed.append(run_id)
    if closed:
        state.save()
    return closed
