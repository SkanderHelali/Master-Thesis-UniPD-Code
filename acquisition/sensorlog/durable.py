"""Writes that survive a power cut: the Pi has no battery and its supply is not trusted.

A file replaced with `os.replace` alone can come back empty after a cut (ext4 commits the rename
before the new file's data). Every
small file the logger rewrites goes through `write_json`: a temporary file, fsync, rename, fsync
of the directory. A reader still gets either the old or the new content, never a mix.
"""

import json
import os


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path, obj, indent=1):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, sort_keys=True, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fsync_dir(os.path.dirname(os.path.abspath(path)))


def read_json(path):
    """The parsed file, or None if it is missing, empty or torn."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None
