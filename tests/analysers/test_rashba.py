"""
Tests for d2d.analysers.rashba against a synthetic band structure with a Rashba
split of *known* alpha_R, k0, E_R and m*, so the fit can be checked exactly.

The model, along a signed k-axis through a high-symmetry point at k=0:

    lower band  E_-(k) = a k^2 - alpha |k| + E0   (sombrero: minima at +/-k0)
    upper band  E_+(k) = a k^2 + alpha |k| + E0   (single minimum at k=0)

with a = hbar^2/2m*. On either one-sided arm |k| = +/-k, so each arm is an
exact parabola and the fit must recover the inputs to machine precision. Only
the lower band dips on a given side; the upper band is monotonic there.
"""
import numpy as np
import pytest

from d2d.core.electronic import BandStructure, ChiralDescriptors
from d2d.analysers.rashba import (
    HBAR2_OVER_2ME, rashba_split, to_chiral_descriptors,
)


def make_rashba_bands(alpha=1.0, m_star=0.5, E0=1.5, kmax=0.2, nk=41):
    """A BandStructure whose spin channel 0 holds the two-band Rashba model."""
    a = HBAR2_OVER_2ME / m_star
    kk = np.linspace(-kmax, kmax, nk)          # signed k through the HS point
    lower = a * kk ** 2 - alpha * np.abs(kk) + E0
    upper = a * kk ** 2 + alpha * np.abs(kk) + E0
    eig = np.stack([lower, upper], axis=1)[None, :, :]   # (1, nk, 2)

    k_points = np.zeros((nk, 3))
    k_points[:, 0] = kk
    hs = nk // 2                               # the k=0 point
    bs = BandStructure(
        k_points=k_points, eigenvalues=eig, weights=np.zeros(nk),
        k_distances=kk - kk.min(),             # cumulative 0..2*kmax, 1/A
        k_labels={hs: "G"}, fermi_level=0.0,
    )
    # analytic answers
    k0 = alpha / (2 * a)
    E_R = alpha ** 2 / (4 * a)
    return bs, hs, dict(alpha=alpha, k0=k0, E_R=E_R, eff_mass=m_star, E0=E0)


def test_recovers_known_rashba_parameters_positive_direction():
    bs, hs, ref = make_rashba_bands()
    fit = rashba_split(bs, (0, 1), hs_kindex=hs, toward_kindex=len(bs.k_points) - 1,
                       window=0.15)

    lower, upper = fit.branches
    assert lower.has_extremum
    assert lower.alpha_R == pytest.approx(ref["alpha"], rel=1e-4)
    assert lower.k0 == pytest.approx(ref["k0"], rel=1e-4)      # +k side -> positive
    assert lower.E_R == pytest.approx(ref["E_R"], rel=1e-4)
    assert lower.eff_mass == pytest.approx(ref["eff_mass"], rel=1e-4)
    assert lower.rms_residual < 1e-9                            # exact parabola

    # the upper band only rises on the +k side: no minimum to report
    assert not upper.has_extremum
    assert upper.alpha_R == 0.0

    assert fit.rashba is lower
    assert fit.hs_label == "G"


def test_direction_sign_flips_k0_but_not_alpha():
    bs, hs, ref = make_rashba_bands()
    fit = rashba_split(bs, (0, 1), hs_kindex=hs, toward_kindex=0, window=0.15)

    lower, upper = fit.branches
    assert lower.has_extremum
    assert lower.k0 == pytest.approx(-ref["k0"], rel=1e-4)     # -k side -> negative
    assert lower.alpha_R == pytest.approx(ref["alpha"], rel=1e-4)
    assert lower.E_R == pytest.approx(ref["E_R"], rel=1e-4)
    assert not upper.has_extremum


def test_to_chiral_descriptors_fills_the_core_fields():
    bs, hs, ref = make_rashba_bands()
    fit = rashba_split(bs, (0, 1), hs_kindex=hs, toward_kindex=len(bs.k_points) - 1,
                       window=0.15)

    d = to_chiral_descriptors(fit, band_edge="cbm")
    assert isinstance(d, ChiralDescriptors)
    assert d.rashba_coeff_cbm == pytest.approx(ref["alpha"], rel=1e-4)
    assert d.k_rashba_cbm == pytest.approx(ref["k0"], rel=1e-4)
    assert d.rashba_coeff_vbm is None                          # untouched edge
    assert d.metadata["rashba"]["cbm"]["E_R"] == pytest.approx(ref["E_R"], rel=1e-4)


def test_window_too_small_is_a_clear_error():
    bs, hs, _ = make_rashba_bands()
    with pytest.raises(ValueError, match="within window"):
        rashba_split(bs, (0, 1), hs_kindex=hs, toward_kindex=len(bs.k_points) - 1,
                     window=1e-4)


def test_respects_path_mask_for_mixed_kpoints():
    # real runs interleave non-path (self-consistent) k-points; k_distances is
    # built on the path subset only, so the analyser must mask eigenvalues to it.
    bs, hs, ref = make_rashba_bands()
    nk = bs.eigenvalues.shape[1]
    junk = np.full((1, 3, 2), 99.0)                 # points that must be ignored
    bs.eigenvalues = np.concatenate([bs.eigenvalues, junk], axis=1)
    bs.path_mask = np.array([True] * nk + [False] * 3)

    fit = rashba_split(bs, (0, 1), hs_kindex=hs, toward_kindex=nk - 1, window=0.15)
    assert fit.branches[0].alpha_R == pytest.approx(ref["alpha"], rel=1e-4)
    assert fit.branches[0].rms_residual < 1e-9


def test_single_band_index_is_accepted():
    bs, hs, ref = make_rashba_bands()
    fit = rashba_split(bs, 0, hs_kindex=hs, toward_kindex=len(bs.k_points) - 1,
                       window=0.15)
    assert len(fit.branches) == 1
    assert fit.branches[0].alpha_R == pytest.approx(ref["alpha"], rel=1e-4)


def test_a_valence_pair_rises_to_its_maxima_and_is_fitted_as_vbm():
    """The VBM split mirrors the CBM one: the same numbers, with E -> -E."""
    bs, hs, ref = make_rashba_bands()
    bs.eigenvalues = -bs.eigenvalues[:, :, ::-1]      # upper branch is now the split one
    fit = rashba_split(bs, (0, 1), hs_kindex=hs, toward_kindex=len(bs.k_points) - 1,
                       window=0.15, band_edge="vbm")

    split = fit.rashba
    assert split is not None and split.band_index == 1
    assert split.alpha_R == pytest.approx(ref["alpha"], rel=1e-4)
    assert split.k0 == pytest.approx(ref["k0"], rel=1e-4)
    assert split.E_R == pytest.approx(ref["E_R"], rel=1e-4)
    assert split.eff_mass == pytest.approx(ref["eff_mass"], rel=1e-4)   # hole mass

    d = to_chiral_descriptors(fit, "vbm")
    assert d.rashba_coeff_vbm == pytest.approx(ref["alpha"], rel=1e-4)

    # read as a conduction pair it has no minimum to report
    assert rashba_split(bs, (0, 1), hs_kindex=hs, toward_kindex=len(bs.k_points) - 1,
                        window=0.15).rashba is None
