"""
The spin-coloured band path (build_bandstructure_figure(color_by=...)): a
noncollinear run with spin_projections draws each band coloured by Sx/Sy/Sz and
adds a colorbar; a run without projections falls back to plain black bands.
"""
import numpy as np
import pytest

pytest.importorskip("matplotlib")
import matplotlib
matplotlib.use("Agg")

from d2d.core.electronic import BandStructure, ElectronicStructure, SpinType
from d2d.core.structure import Structure
from d2d.plotters.bandstructure import build_bandstructure_figure


def _soc_run(nk=20, nb=4):
    x = np.linspace(0, 1, nk)
    eig = np.stack([np.sin(x * np.pi * (b + 1)) + b for b in range(nb)], axis=1)[None]
    proj = np.zeros((nk, nb, 3))
    proj[:, :, 2] = np.cos(x * np.pi)[:, None]        # a varying Sz to colour by
    bs = BandStructure(
        k_points=np.zeros((nk, 3)), eigenvalues=eig, spin_projections=proj,
        fermi_level=0.0, k_distances=x, path_mask=np.ones(nk, dtype=bool),
    )
    return ElectronicStructure(
        structure=Structure(), energy=0.0, fermi_level=0.0,
        spin_type=SpinType.NONCOLLINEAR, band_structure=bs,
    )


def test_color_by_adds_a_colorbar():
    fig = build_bandstructure_figure(_soc_run(), color_by="sz", elim=(-2, 5))
    assert len(fig.get_axes()) >= 2         # main axis + colorbar


def test_plain_when_no_projections():
    es = _soc_run()
    es.band_structure.spin_projections = None
    fig = build_bandstructure_figure(es, color_by="sz", elim=(-2, 5))
    assert len(fig.get_axes()) == 1         # no colorbar; fell back to plain


def test_no_color_by_is_plain():
    fig = build_bandstructure_figure(_soc_run(), elim=(-2, 5))
    assert len(fig.get_axes()) == 1
