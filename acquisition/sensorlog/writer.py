"""The one writer thread: rows from every bus into one CSV per model, in timed parts.

Each model's file holds both units (the pairing is the data; never one file per unit), plus
`SYSTEM` for session and bus rows. A part is plain CSV while it is being written, so a crash
leaves a readable file. Every `sync_s` the open parts are flushed and fdatasync'd, so a power cut
loses the last few seconds rather than the half minute the kernel would hold back. Every
`rotate_s` the parts are closed (fsync'd) and handed, all of them, to one niced
`sensorlog.compress` process, which compresses them one after another and deletes a plain part
only once its `.gz` is on the card, and a new part begins. One process, not one per part: 19
started at once left 23-156 ms gaps on the fast models and the CPU up to 13 °C over its median
at every rotation. Below
`min_free_bytes` on the data disk the writer asks the session to stop instead of letting the Pi
fill its root file system.
"""

import csv
import os
import queue
import shutil
import subprocess
import sys
import threading

from .rows import COLUMNS

_STOP = object()


PACKAGE_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def gzip_in_background(*paths):
    return subprocess.Popen(["nice", "-n", "19", sys.executable, "-m", "sensorlog.compress", *paths], cwd=PACKAGE_PARENT)


class Writer:
    def __init__(self, run_dir, clock, rotate_s, min_free_bytes, on_stop, sync_s=5.0, check_s=60.0, compress=gzip_in_background, poll_s=0.5):
        self.run_dir = run_dir
        self.clock = clock
        self.rotate_ns = int(rotate_s * 1e9)
        self.min_free_bytes = min_free_bytes
        self.on_stop = on_stop
        self.sync_ns = int(sync_s * 1e9)
        self.sync_max_ns = 0
        self.check_ns = int(check_s * 1e9)
        self.compress = compress
        self.poll_s = poll_s
        self.queue = queue.SimpleQueue()
        self.files = {}
        self.part = 0
        self.rows = {}
        self.jobs = []
        self.failure = None
        self.disk_low = False
        self.thread = None

    def put(self, model, row):
        self.queue.put((model, row))

    def start(self):
        self.thread = threading.Thread(target=self.run, name="writer", daemon=True)
        self.thread.start()

    def close(self):
        """Write everything queued so far, close and compress the last parts."""
        if self.thread is None:
            return
        self.queue.put(_STOP)
        self.thread.join()
        for job, _ in self.jobs:
            job.wait()
        self.reap()

    def reap(self):
        """Collect finished compressors (no zombies over a 24 h run) and report failures."""
        running = []
        for job, paths in self.jobs:
            code = job.poll()
            if code is None:
                running.append((job, paths))
            elif code != 0:  # 1: it named each failed part; killed: the parts it had not reached
                names = ", ".join(os.path.basename(p) for p in paths)
                print(f"[writer] compress exited {code} for {names}; any still plain stay uncompressed", file=sys.stderr)
        self.jobs = running

    def path(self, model):
        return os.path.join(self.run_dir, f"{model}_p{self.part:04d}.csv")

    def run(self):
        try:
            self.loop()
        except BaseException as e:
            self.fail(e)
        try:
            self.close_part(compress=self.failure is None)
        except OSError as e:
            self.fail(e)

    def fail(self, e):
        if self.failure is None:
            self.failure = e
            self.on_stop(f"writer failed: {type(e).__name__}: {e}")

    def loop(self):
        now = self.clock.monotonic_ns()
        part_end = now + self.rotate_ns
        next_sync = now + self.sync_ns
        next_check = now
        while True:
            try:
                item = self.queue.get(timeout=self.poll_s)
            except queue.Empty:
                item = None
            if item is _STOP:
                return
            if item is not None:
                self.write(*item)
            now = self.clock.monotonic_ns()
            if now >= part_end:
                self.close_part()
                self.part += 1
                part_end = now + self.rotate_ns
            if now >= next_sync:
                self.sync()
                next_sync = now + self.sync_ns
            if now >= next_check:
                self.check_disk()
                next_check = now + self.check_ns

    def sync(self):
        t0 = self.clock.monotonic_ns()
        for f, _ in self.files.values():
            f.flush()
            os.fdatasync(f.fileno())
        self.sync_max_ns = max(self.sync_max_ns, self.clock.monotonic_ns() - t0)

    def take_sync_max_ms(self):
        """The slowest sync since the last call (read by the session's status rows)."""
        worst, self.sync_max_ns = self.sync_max_ns, 0
        return worst / 1e6

    def write(self, model, row):
        if model not in self.files:
            f = open(self.path(model), "w", newline="", encoding="utf-8")
            w = csv.writer(f)
            w.writerow(COLUMNS)
            self.files[model] = (f, w)
        self.files[model][1].writerow(row)
        self.rows[model] = self.rows.get(model, 0) + 1

    def close_part(self, compress=True):
        """Close every open part; one file failing (disk full) never leaves the others open."""
        self.reap()
        files, self.files = self.files, {}
        errors, closed = [], []
        for f, _ in files.values():
            try:
                f.flush()
                os.fsync(f.fileno())
                f.close()
            except OSError as e:
                errors.append(e)
                try:
                    f.close()
                except OSError:
                    pass  # its buffered rows are lost with the disk; the descriptor is released
                continue
            closed.append(f.name)
        if compress and closed:
            self.jobs.append((self.compress(*closed), closed))
        if errors:
            raise errors[0]

    def check_disk(self):
        free = shutil.disk_usage(self.run_dir).free
        if free < self.min_free_bytes and not self.disk_low:
            self.disk_low = True
            self.on_stop(f"disk nearly full: {free / 1e9:.2f} GB free")
