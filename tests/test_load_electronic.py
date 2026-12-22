"""
`workflows.detect.load_electronic`: a path in, an ElectronicStructure out.

It replaced the old d2d.io loader. What it must do: find the run in a folder
or take the file it is given, read a '.d2d.json' as it stands, say clearly
when nothing reads, and cache only when asked.
"""
import numpy as np
import pytest

import d2d.parsers.vasp as vasp_module
from d2d.parsers import base_parser
from d2d.workflows.detect import load_electronic
from d2d.writers.common import write_electronic_structure


@pytest.fixture
def vasprun(tmp_path, monkeypatch, make_electronic_structure):
    """A placeholder vasprun.xml whose parse is counted instead of done."""
    es = make_electronic_structure()
    calls = {"n": 0}

    def fake(vasprun, *, convert_units=True):
        calls["n"] += 1
        return es

    monkeypatch.setattr(vasp_module, "electronic", fake)
    monkeypatch.setitem(base_parser.PARSERS, ("vasp", "electronic"), fake)
    path = tmp_path / "vasprun.xml"
    path.write_text("<xml/>")
    return path, calls, es


def test_a_folder_is_read_through_the_parser_that_fits(vasprun):
    path, calls, es = vasprun
    assert load_electronic(path.parent) is es
    assert calls["n"] == 1


def test_the_file_itself_can_be_named(vasprun):
    path, calls, es = vasprun
    assert load_electronic(path) is es


def test_a_file_named_oddly_is_read_when_the_code_is_given(vasprun):
    path, calls, es = vasprun
    odd = path.with_name("bands_run.xml")
    path.rename(odd)
    with pytest.raises(LookupError):
        load_electronic(odd)
    assert load_electronic(odd, code="vasp") is es


def test_nothing_readable_says_so(tmp_path):
    (tmp_path / "notes.txt").write_text("nothing here")
    with pytest.raises(LookupError, match="band structure"):
        load_electronic(tmp_path)


def test_a_missing_path_says_so(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_electronic(tmp_path / "nowhere")


def test_cache_writes_once_and_is_reused(vasprun):
    path, calls, es = vasprun
    first = load_electronic(path, cache=True)
    assert (path.parent / "vasprun.xml.d2d.json").is_file()
    second = load_electronic(path, cache=True)
    assert calls["n"] == 1
    np.testing.assert_allclose(second.band_structure.eigenvalues,
                               first.band_structure.eigenvalues)


def test_nothing_is_cached_unless_asked(vasprun):
    path, calls, es = vasprun
    load_electronic(path)
    load_electronic(path)
    assert calls["n"] == 2
    assert not list(path.parent.glob("*.d2d.json"))


def test_a_saved_d2d_json_is_read_as_it_stands(tmp_path, make_electronic_structure):
    es = make_electronic_structure()
    saved = tmp_path / "bands.d2d.json"
    write_electronic_structure(es, saved)
    back = load_electronic(saved)
    np.testing.assert_allclose(back.band_structure.eigenvalues,
                               es.band_structure.eigenvalues)
