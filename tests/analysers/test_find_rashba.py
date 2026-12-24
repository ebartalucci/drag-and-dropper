"""
find_rashba: the search for where a band structure is Rashba split, on model
bands whose split is known, and on look-alikes that are not split at all.

The path is Γ -> Z -> Γ' (two segments). The conduction pair is degenerate at
Γ and splits linearly away from it, E = E0 + a k^2 -/+ alpha |k|; a valence
pair below does the same upside down.
"""
import numpy as np
import pytest

from d2d.analysers.rashba import HBAR2_OVER_2ME, NOT_A_SPLIT, find_rashba
from d2d.core.electronic import BandStructure, ElectronicStructure, SpinType

A_C, ALPHA_C, M_C = HBAR2_OVER_2ME / 0.25, 0.8, 0.25      # conduction
A_V, ALPHA_V, M_V = HBAR2_OVER_2ME / 0.5, 0.3, 0.5        # valence (hole)


def model(split=True, nk=41, kmax=0.4):
    """Bands along Γ->Z (k from 0 to kmax) then back Z->Γ, in one run."""
    k = np.r_[np.linspace(0, kmax, nk), np.linspace(kmax, 0, nk)]
    dist = np.r_[np.linspace(0, kmax, nk), kmax + np.linspace(0, kmax, nk)]
    if split:
        c_lo = 1.5 + A_C * k ** 2 - ALPHA_C * k
        c_hi = 1.5 + A_C * k ** 2 + ALPHA_C * k
        v_lo = -A_V * k ** 2 - ALPHA_V * k
        v_hi = -A_V * k ** 2 + ALPHA_V * k
    else:                                    # degenerate, minimum off Γ
        c_lo = c_hi = 1.5 + A_C * (k - 0.05) ** 2
        v_lo = v_hi = -A_V * k ** 2
    eig = np.stack([v_lo - 2.0, v_lo, v_hi, c_lo, c_hi, c_hi + 2.0], axis=1)
    eig = np.sort(eig, axis=1)[None]                       # (1, 2nk, 6)
    points = np.zeros((2 * nk, 3))
    points[:, 2] = k
    bs = BandStructure(k_points=points, eigenvalues=eig, weights=np.zeros(2 * nk),
                       k_distances=dist, path_mask=np.ones(2 * nk, bool),
                       segment_breaks=[0, nk],
                       k_labels={0: "Γ", nk - 1: "Z", nk: "Z", 2 * nk - 1: "Γ"},
                       fermi_level=0.6)
    return ElectronicStructure(structure=None, energy=None, band_structure=bs, fermi_level=0.6,
                               spin_type=SpinType.NONCOLLINEAR)


def test_it_finds_both_edges_split_from_gamma_and_gets_the_numbers():
    found = find_rashba(model())
    cbm, vbm = found.best("cbm"), found.best("vbm")

    assert cbm.hs_label == "Γ" and cbm.toward_label == "Z"
    assert cbm.split.alpha_R == pytest.approx(ALPHA_C, rel=1e-3)
    assert abs(cbm.split.k0) == pytest.approx(ALPHA_C / (2 * A_C), rel=1e-3)
    assert cbm.split.eff_mass == pytest.approx(M_C, rel=1e-3)
    assert not cbm.flags

    assert vbm.split.alpha_R == pytest.approx(ALPHA_V, rel=1e-3)
    assert vbm.split.eff_mass == pytest.approx(M_V, rel=1e-3)      # hole mass
    # the same Γ reached from the other segment, going back toward Z
    cuts = {c.cut for c in found.candidates if c.split is not None}
    assert "Γ→Z" in cuts


def test_a_degenerate_band_with_its_minimum_off_gamma_is_not_called_a_split():
    found = find_rashba(model(split=False))
    assert found.best("cbm") is None
    dipped = [c for c in found.candidates if c.edge == "cbm" and c.split is not None]
    assert dipped and all(NOT_A_SPLIT in c.flags for c in dipped)


def test_without_spin_orbit_there_is_nothing_to_look_for():
    es = model()
    es.spin_type = SpinType.NONSPINPOLARIZED
    with pytest.raises(ValueError, match="spin-orbit"):
        find_rashba(es)


def test_the_table_and_summary_say_what_was_found():
    found = find_rashba(model())
    rows = found.table()
    assert {"edge", "cut", "alpha_R", "E_R_meV", "flags"} <= set(rows[0])
    assert "Γ→Z" in found.summary()
