"""
Tests for the cache: a large file is parsed once, and a stale copy is never
what comes back.
"""
import os

import numpy as np
import pytest

from d2d.parsers import cache as cache_module
from d2d.parsers.cache import FOLDER, cache_path, cached_parse


@pytest.fixture
def xyz(tmp_path, monkeypatch):
    """A trajectory, with the size threshold lowered so that it counts as large."""
    monkeypatch.setattr(cache_module, "MIN_SIZE", 100)
    rng = np.random.default_rng(0)
    a = 8.0
    lines = []
    for t in range(20):
        lines.append(f"5\nLattice=\"{a} 0 0 0 {a} 0 0 0 {a}\" time={t * 0.5}")
        lines += [f"Pb {x:.5f} {y:.5f} {z:.5f}" for x, y, z in rng.random((5, 3)) * a]
    path = tmp_path / "run.xyz"
    path.write_text("\n".join(lines) + "\n")
    return path


def read(path, **options):
    return cached_parse("xyz", "trajectory", {"xyz": path}, **options)


def test_the_second_read_loads_the_copy_and_it_is_the_same_run(xyz):
    first, second = read(xyz), read(xyz)
    assert first.metadata["cache_status"] == "written"
    assert second.metadata["cache_status"] == "loaded"
    assert np.array_equal(first.positions, second.positions)
    assert [f.info for f in first] == [f.info for f in second]
    assert (xyz.parent / FOLDER).is_dir()


def test_another_stride_is_another_copy(xyz):
    read(xyz)
    strided = read(xyz, step=5)
    assert len(strided) == 4 and strided.metadata["cache_status"] == "written"
    assert read(xyz, step=5).metadata["cache_status"] == "loaded"


def test_a_file_written_again_is_read_again_and_the_old_copy_goes(xyz):
    read(xyz)
    old = cache_path("xyz", "trajectory", {"xyz": xyz}, {})
    stat = xyz.stat()
    os.utime(xyz, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    assert read(xyz).metadata["cache_status"] == "written"
    assert not old.exists()


def test_refresh_and_no_cache_read_the_source(xyz):
    read(xyz)
    assert read(xyz, refresh=True).metadata["cache_status"] == "written"
    assert "cache_status" not in read(xyz, cache=False).metadata


def test_a_small_file_is_not_cached(xyz, monkeypatch):
    monkeypatch.setattr(cache_module, "MIN_SIZE", 10**9)
    assert "cache_status" not in read(xyz).metadata
    assert not (xyz.parent / FOLDER).exists()


def test_a_folder_that_cannot_be_written_is_read_as_it_is(xyz, monkeypatch):
    def refuse(*args, **kwargs):
        raise PermissionError("read-only")
    monkeypatch.setattr(cache_module, "save", refuse)
    run = read(xyz)
    assert len(run) == 20 and "cache_status" not in run.metadata


def test_parse_itself_goes_through_the_cache_when_asked(xyz):
    from d2d.parsers import parse

    assert "cache_status" not in parse("xyz", "trajectory", {"xyz": xyz}).metadata
    first = parse("xyz", "trajectory", {"xyz": xyz}, cache=True)
    second = parse("xyz", "trajectory", {"xyz": xyz}, cache=True)
    assert first.metadata["cache_status"] == "written"
    assert second.metadata["cache_status"] == "loaded"
    # the same read through cached_parse hits the same copy
    assert read(xyz).metadata["cache_status"] == "loaded"
    again = parse("xyz", "trajectory", {"xyz": xyz}, cache=True, refresh=True)
    assert again.metadata["cache_status"] == "written"
