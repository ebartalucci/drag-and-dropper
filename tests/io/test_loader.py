"""
Tests for the code-detection/dispatch layer (d2d.io.loader). These need no
calculation data on disk - they only check the dispatch contract that lets
d2d.plotters stay code-agnostic: known codes route to the matching parser,
unimplemented ones fail clearly instead of importing something wrong.
"""
import os
from pathlib import Path

import numpy as np
import pytest

import d2d.parsers.vasp as vasp_module
from d2d.io import detect_code, load_electronic_structure


def test_detect_code_from_vasprun_xml(tmp_path):
    (tmp_path / "vasprun.xml").write_text("<xml/>")
    assert detect_code(tmp_path) == "vasp"


def test_detect_code_from_file_itself(tmp_path):
    vasprun = tmp_path / "vasprun.xml"
    vasprun.write_text("<xml/>")
    assert detect_code(vasprun) == "vasp"


def test_detect_code_raises_when_unrecognized(tmp_path):
    (tmp_path / "some_random_file.txt").write_text("nothing recognizable here")
    with pytest.raises(ValueError, match="Could not detect"):
        detect_code(tmp_path)


@pytest.mark.parametrize("code", ["cp2k", "qe", "lammps"])
def test_load_electronic_structure_not_yet_implemented(tmp_path, code):
    """cp2k/qe/lammps parsers are stubs today - dispatch should say so clearly,
    not raise an AttributeError/ImportError from deep inside the stub module."""
    with pytest.raises(NotImplementedError, match=code):
        load_electronic_structure(tmp_path, code=code)


def test_load_electronic_structure_unknown_code(tmp_path):
    with pytest.raises(ValueError, match="Unknown code"):
        load_electronic_structure(tmp_path, code="not_a_real_code")


def _stub_vasprun(tmp_path, monkeypatch, make_electronic_structure):
    """A fake vasprun.xml plus a monkeypatched vasp.read_bands, so caching can
    be tested without a real (slow, code-specific) parse."""
    es = make_electronic_structure()
    calls = {"n": 0}

    def fake_read_bands(path):
        calls["n"] += 1
        return es

    monkeypatch.setattr(vasp_module, "read_bands", fake_read_bands)
    vasprun = tmp_path / "vasprun.xml"
    vasprun.write_text("<xml/>")
    return vasprun, calls, es


def test_cache_writes_once_and_is_reused(tmp_path, monkeypatch, make_electronic_structure):
    vasprun, calls, es = _stub_vasprun(tmp_path, monkeypatch, make_electronic_structure)

    es1 = load_electronic_structure(vasprun, cache=True)
    assert calls["n"] == 1
    cache_path = tmp_path / "vasprun.xml.d2d.json"
    assert cache_path.exists()

    es2 = load_electronic_structure(vasprun, cache=True)
    assert calls["n"] == 1  # served from cache, not re-parsed
    np.testing.assert_allclose(es2.band_structure.eigenvalues, es1.band_structure.eigenvalues)


def test_cache_ignored_without_cache_flag(tmp_path, monkeypatch, make_electronic_structure):
    vasprun, calls, es = _stub_vasprun(tmp_path, monkeypatch, make_electronic_structure)

    load_electronic_structure(vasprun)
    load_electronic_structure(vasprun)
    assert calls["n"] == 2  # cache=False (default) -> always re-parses
    assert not (tmp_path / "vasprun.xml.d2d.json").exists()


def test_cache_invalidated_by_newer_source(tmp_path, monkeypatch, make_electronic_structure):
    vasprun, calls, es = _stub_vasprun(tmp_path, monkeypatch, make_electronic_structure)

    load_electronic_structure(vasprun, cache=True)
    assert calls["n"] == 1

    cache_path = tmp_path / "vasprun.xml.d2d.json"
    future = cache_path.stat().st_mtime + 10
    os.utime(vasprun, (future, future))  # simulate the calc being rerun

    load_electronic_structure(vasprun, cache=True)
    assert calls["n"] == 2  # source newer than cache -> re-parsed, cache refreshed
