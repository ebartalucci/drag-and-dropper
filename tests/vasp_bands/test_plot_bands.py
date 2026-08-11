"""
Band-structure plotting tests.

The synthetic-data tests below (using the make_electronic_structure fixture
from tests/conftest.py) need nothing external and always run. The VASP-file
tests are skipped unless you drop a vasprun.xml into this folder, or point
at one elsewhere:

    VASPRUN_PATH=/path/to/vasprun.xml pytest tests/vasp_bands -v -s
"""
import os
from pathlib import Path

import pytest

from d2d.plotters.bandstructure import build_bandstructure_figure, plot_bandstructure

VASPRUN_PATH = Path(os.environ.get("VASPRUN_PATH", Path(__file__).parent / "vasprun.xml"))


@pytest.mark.parametrize("spin_polarized", [False, True])
def test_build_bandstructure_figure_static(make_electronic_structure, spin_polarized):
    es = make_electronic_structure(spin_polarized)
    fig = build_bandstructure_figure(es, backend="static")
    assert fig is not None
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_build_bandstructure_figure_interactive(make_electronic_structure):
    pytest.importorskip("plotly")
    es = make_electronic_structure(spin_polarized=True)
    fig = build_bandstructure_figure(es, backend="interactive", theme={"band_up": "seagreen"})
    assert fig is not None


def test_plot_bandstructure_accepts_parsed_object(make_electronic_structure, tmp_path):
    """The convenience wrapper should also take an already-parsed structure directly."""
    es = make_electronic_structure()
    out_file = tmp_path / "bands.png"
    fig = plot_bandstructure(es, output_file=out_file, backend="static", show=False)
    assert out_file.exists()
    import matplotlib.pyplot as plt
    plt.close(fig)


@pytest.mark.skipif(not VASPRUN_PATH.exists(), reason=f"no vasprun.xml at {VASPRUN_PATH}")
def test_plot_bandstructure_static_from_path(tmp_path):
    out_file = tmp_path / "bands.png"
    plot_bandstructure(VASPRUN_PATH, output_file=out_file, backend="static",
                        theme={"band_up": "seagreen"}, show=False, cache=True)
    assert out_file.exists()
    cache_file = VASPRUN_PATH.with_name(VASPRUN_PATH.name + ".d2d.json")
    assert cache_file.exists()


@pytest.mark.skipif(not VASPRUN_PATH.exists(), reason=f"no vasprun.xml at {VASPRUN_PATH}")
def test_plot_bandstructure_interactive_from_path(tmp_path):
    pytest.importorskip("plotly")
    out_file = tmp_path / "bands.html"
    plot_bandstructure(VASPRUN_PATH, output_file=out_file, backend="interactive",
                        show=False, cache=True)
    assert out_file.exists()
