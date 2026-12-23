"""
A run parsed once is not parsed again.

A long NPT trajectory takes a while to read and a moment to load once it is a
'.d2d.npz' (see `writers.saved`). `cached_parse` is `parse` with that in
between: the first read of a large file also writes the result next to it, in
a hidden folder, and every later read with the same files and the same options
loads that instead::

    run = cached_parse("cp2k", "trajectory", {"pos": "npt-pos-1.xyz"}, step=10)

    npt-pos-1.xyz
    .d2d_cache/npt-pos-1.xyz.3f9a1c07b2e4.d2d.npz

What a cached read stands for is in its name: a digest of the code, the data
structure, every file with its size and modification time, and every option.
A file written again, a different stride, units left native - each is another
name, so a stale copy is never what is loaded. Copies older than the file they
were read from are deleted when a new one is written, and the '.d2d_cache'
folder can be deleted at any time.

Small files are read as they are: under `MIN_SIZE` the parse is quick and a
copy of it is only clutter. A folder that cannot be written to is read as it
is too, and so is anything the saved format does not hold.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .base_parser import parse
from ..writers import save
from ..writers.saved import SUFFIX, VERSION

# Raised when what a copy holds changes, so that older copies are read again
# from the files: 2 - per-frame energy and stress are kept (they were dropped)
REVISION = 2

FOLDER = ".d2d_cache"
MIN_SIZE = 2_000_000            # bytes of source below which nothing is cached


def cached_parse(software: str, structure: str, files: dict, *,
                 cache: bool = True, refresh: bool = False, **options):
    """
    `parse(software, structure, files, **options)`, through the cache.

    cache
        False reads the files as they are and writes nothing.
    refresh
        Read the files again even when a cached copy is there, and replace it.

    The run read is marked with where it came from: `metadata['cache']` is
    the cached file it was loaded from or written to, when there is one.
    """
    path = cache_path(software, structure, files, options) if cache else None
    if path is not None and path.is_file() and not refresh:
        try:
            data = parse("d2d", structure, {"file": path})
        except (OSError, ValueError, KeyError):
            data = None                      # unreadable: read the source
        if data is not None:
            _mark(data, path, "loaded")
            return data

    data = parse(software, structure, files, **options)
    if path is not None:
        written = _write(data, path)
        if written:
            _mark(data, path, "written")
            _forget_stale(path, Path(next(p for p in files.values() if p)))
    return data


def cache_path(software: str, structure: str, files: dict,
               options: dict) -> Path | None:
    """
    Where the cached copy of this read is, or would be; None when it is not
    worth one (small files, a saved run already, a missing file).
    """
    if software.strip().lower() == "d2d":
        return None                          # already the fast format
    paths = [Path(path) for path in files.values() if path]
    if not paths or not all(path.is_file() for path in paths):
        return None
    if sum(path.stat().st_size for path in paths) < MIN_SIZE:
        return None

    first = paths[0]
    key = {
        "software": software.strip().lower(),
        "structure": structure,
        "files": {role: _stamp(Path(path)) for role, path in sorted(files.items())
                  if path},
        "options": options,
        "format": VERSION,
        "revision": REVISION,
    }
    digest = hashlib.sha1(
        json.dumps(key, sort_keys=True, default=str).encode()
    ).hexdigest()[:12]
    return first.parent / FOLDER / f"{first.name}.{digest}{SUFFIX}"


def _stamp(path: Path) -> list:
    """What says a file is still the one that was read: where, size, time."""
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def _write(data, path: Path) -> bool:
    """Write the cached copy, quietly giving up where it cannot be written."""
    try:
        path.parent.mkdir(exist_ok=True)
        partial = path.with_name(path.name + f".{os.getpid()}.part")
        written = save(data, partial)
        # `save` may add the suffix itself; whatever it wrote is moved in
        # whole, so a read never meets a half-written copy
        Path(written).replace(path)
        return True
    except (OSError, TypeError, ValueError, KeyError):
        for stray in path.parent.glob(path.name + ".*.part*"):
            try:
                stray.unlink()
            except OSError:
                pass
        return False


def _forget_stale(kept: Path, source: Path) -> None:
    """
    Delete the copies of `source` written before it last changed: their
    names stand for a file that is not there any more, so none can be hit.
    """
    try:
        changed = source.stat().st_mtime_ns
        for other in kept.parent.glob(f"{source.name}.*{SUFFIX}"):
            if other != kept and other.stat().st_mtime_ns < changed:
                other.unlink()
    except OSError:
        pass


def _mark(data, path: Path, how: str) -> None:
    metadata = getattr(data, "metadata", None)
    if isinstance(metadata, dict):
        metadata["cache"] = str(path)
        metadata["cache_status"] = how
