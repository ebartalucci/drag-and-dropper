"""Shared fixtures for tests that need an in-memory ElectronicStructure
without parsing any real calculation output."""
import numpy as np
import pytest

from d2d.core.electronic import BandStructure, ElectronicStructure, SpinType
from d2d.core.structure import Structure


@pytest.fixture
def make_electronic_structure():
    """Factory fixture: make_electronic_structure(spin_polarized=False) -> ElectronicStructure."""

    def _make(spin_polarized=False):
        nk, nb = 40, 6
        recip_lattice = np.eye(3)
        k_points = np.zeros((nk, 3))
        k_points[:, 0] = np.linspace(0, 1, nk)
        weights = np.zeros(nk)

        nspin = 2 if spin_polarized else 1
        x = np.linspace(0, 1, nk)
        eigenvalues = np.stack([
            np.array([np.sin(x * np.pi * (ib + 1)) + ib for ib in range(nb)]).T
            for _ in range(nspin)
        ])
        if spin_polarized:
            eigenvalues[1] -= 0.3

        bs = BandStructure(
            k_points=k_points, eigenvalues=eigenvalues, weights=weights,
            fermi_level=0.5, k_labels={0: "G", nk // 2: "X", nk - 1: "M"},
        )
        mask = bs.build_kpath(recip_lattice)
        bs.build_label_positions(bs.k_labels, mask, bs.k_distances)

        structure = Structure(species=["Si"], positions=np.zeros((1, 3)), cell=np.eye(3),
                               pbc=(True, True, True), reciprocal_lattice=recip_lattice)
        return ElectronicStructure(
            structure=structure, energy=0.0, fermi_level=0.5,
            spin_type=SpinType.SPINPOLARIZED if spin_polarized else SpinType.NONSPINPOLARIZED,
            band_structure=bs,
        )

    return _make
