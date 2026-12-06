"""Gzip a closed part so that a power cut at any moment leaves the data whole.

`gzip -f part.csv` deletes the plain file as soon as it has written `part.csv.gz`, before the
compressed data is on the card: a cut in the next half minute can leave an empty `.gz` and no
`.csv`, an hour of data gone. Here the order is: compress into `part.csv.gz.tmp`, fsync it,
rename it to `part.csv.gz`, fsync the directory, and only then delete `part.csv`. Whatever a cut
interrupts, one complete copy remains (`recover.py` cleans up the rest).

Run as `nice -n 19 python3 -m sensorlog.compress PART...` by the writer, in its own process so the
compression never competes with the bus threads for the interpreter: one process per rotation for
all its parts, one after another, so a rotation busies one core rather than starting 19
interpreters on four.
"""

import gzip
import os
import shutil
import sys

from .durable import fsync_dir

LEVEL = 6  # gzip's own default; Python's is 9, several times slower for a few per cent
CHUNK = 1 << 20
TMP_SUFFIX = ".gz.tmp"


def compress(path):
    tmp = path + TMP_SUFFIX
    with open(path, "rb") as src, open(tmp, "wb") as raw:
        with gzip.GzipFile(filename=os.path.basename(path), mode="wb", compresslevel=LEVEL, fileobj=raw) as gz:
            shutil.copyfileobj(src, gz, CHUNK)
        raw.flush()
        os.fsync(raw.fileno())
    os.replace(tmp, path + ".gz")
    directory = os.path.dirname(os.path.abspath(path))
    fsync_dir(directory)
    os.remove(path)
    fsync_dir(directory)


def main(argv=None):
    failed = 0
    for path in sys.argv[1:] if argv is None else argv:
        try:
            compress(path)
        except OSError as e:
            print(f"[compress] {path}: {e}; the part stays uncompressed", file=sys.stderr)
            try:
                os.remove(path + TMP_SUFFIX)
            except OSError:
                pass
            failed = 1
    return failed


if __name__ == "__main__":
    sys.exit(main())
