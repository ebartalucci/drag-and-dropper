"""
Round-trip tests for d2d's common serialization format (d2d/writers/common.py).
Uses the synthetic make_electronic_structure fixture from tests/conftest.py -
no real calculation output needed.
"""
import numpy as np
import pytest

from d2d.core.electronic import SpinType
from d2d.io import load_electronic_structure
from d2d.plotters.bandstructure import build_bandstructure_figure
from d2d.writers.common import read_electronic_structure, write_electronic_structure


@pytest.mark.parametrize("spin_polarized", [False, True])
def test_round_trip_preserves_band_structure(make_electronic_structure, tmp_path, spin_polarized):
    es = make_electronic_structure(spin_polarized)
    out_file = tmp_path / "bands.d2d.json"

    write_electronic_structure(es, out_file)
    es2 = read_electronic_structure(out_file)

    assert es2.spin_type == es.spin_type
    assert es2.fermi_level == pytest.approx(es.fermi_level)
    np.testing.assert_allclose(es2.band_structure.eigenvalues, es.band_structure.eigenvalues)
    np.testing.assert_allclose(es2.band_structure.k_distances, es.band_structure.k_distances)
    assert es2.band_structure.tick_labels == es.band_structure.tick_labels
    # int keys must survive the JSON round-trip (JSON object keys are always strings)
    assert es2.band_structure.k_labels == es.band_structure.k_labels
    assert all(isinstance(k, int) for k in es2.band_structure.k_labels)


def test_round_trip_is_pluggable_into_plotting(make_electronic_structure, tmp_path):
    """The whole point: a plotted-from .d2d.json figure should build without
    any code-specific parser being involved."""
    es = make_electronic_structure(spin_polarized=True)
    out_file = tmp_path / "bands.d2d.json"
    write_electronic_structure(es, out_file)

    es2 = read_electronic_structure(out_file)
    fig = build_bandstructure_figure(es2, backend="static")
    assert fig is not None
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_auto_detected_via_io_loader(make_electronic_structure, tmp_path):
    """d2d.io.load_electronic_structure should recognize *.d2d.json automatically."""
    es = make_electronic_structure()
    out_file = tmp_path / "bands.d2d.json"
    write_electronic_structure(es, out_file)

    es2 = load_electronic_structure(out_file)  # no code= given - auto-detected
    assert es2.spin_type == SpinType.NONSPINPOLARIZED
    np.testing.assert_allclose(es2.band_structure.eigenvalues, es.band_structure.eigenvalues)
