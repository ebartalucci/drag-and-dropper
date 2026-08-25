"""
Tests for d2d.analysers.spin_texture against a synthetic 2D Rashba gas, whose
constant-energy contours and spin are known analytically:

    bands   E_±(k) = a|k|^2 ± α|k|          (a = hbar^2/2m*)
    spin    in-plane, tangential to |k|, S_z = 0
            branch 0:  0.5 * (ky, -kx)/|k|   branch 1: the opposite

So a cut of branch 1 at energy E0 = a r0^2 + α r0 must land on the circle
|k| = r0, with the spin perpendicular to k and out-of-plane component zero.
"""
import numpy as np
import pytest

from d2d.core.electronic import BandStructure
from d2d.analysers.spin_texture import spin_texture

A = 7.6199642        # hbar^2/2m* for m* = 0.5 m_e, in eV*A^2
ALPHA = 1.0          # eV*A


def make_rashba_mesh(kmax=0.20, n=81):
    """A BandStructure carrying a 2D Rashba gas on a kx-ky mesh (Cartesian k)."""
    axis = np.linspace(-kmax, kmax, n)
    KX, KY = np.meshgrid(axis, axis)
    kx, ky = KX.ravel(), KY.ravel()
    kmag = np.hypot(kx, ky)
    safe = np.where(kmag == 0, 1.0, kmag)          # avoid 0/0 at the origin

    lower = A * kmag ** 2 - ALPHA * kmag
    upper = A * kmag ** 2 + ALPHA * kmag
    eig = np.stack([lower, upper], axis=1)[None]    # (1, Nk, 2)

    # tangential in-plane spin, magnitude 0.5, opposite on the two branches
    tang = np.stack([ky / safe, -kx / safe, np.zeros_like(kx)], axis=1)  # (Nk, 3)
    proj = np.stack([0.5 * tang, -0.5 * tang], axis=1)                   # (Nk, 2, 3)

    k_points = np.stack([kx, ky, np.zeros_like(kx)], axis=1)
    bs = BandStructure(k_points=k_points, eigenvalues=eig,
                       spin_projections=proj, fermi_level=0.0)
    return bs


def test_cut_lands_on_the_expected_circle_with_tangential_spin():
    bs = make_rashba_mesh()
    r0 = 0.12
    E0 = A * r0 ** 2 + ALPHA * r0        # energy of branch 1 at radius r0

    sl = spin_texture(bs, band_index=1, energy=E0, width=0.02)
    assert sl.n_points > 0

    radii = np.hypot(sl.kx, sl.ky)
    assert np.mean(radii) == pytest.approx(r0, abs=0.02)   # on the circle
    assert np.allclose(sl.sz, 0.0)                          # in-plane spin only

    # spin is perpendicular to k (tangential winding) and of magnitude ~0.5
    dot = sl.kx * sl.sx + sl.ky * sl.sy
    assert np.max(np.abs(dot) / (radii * 0.5)) < 0.05
    assert np.allclose(np.hypot(sl.sx, sl.sy), 0.5, atol=1e-6)


def test_all_bands_returns_more_points_than_one():
    bs = make_rashba_mesh()
    r0 = 0.12
    E0 = A * r0 ** 2 + ALPHA * r0

    one = spin_texture(bs, band_index=1, energy=E0, width=0.02)
    both = spin_texture(bs, band_index=None, energy=E0, width=0.02)
    assert both.n_points >= one.n_points


def test_recip_lattice_scales_the_k_axis():
    bs = make_rashba_mesh()
    r0, scale = 0.12, 2.0
    E0 = A * r0 ** 2 + ALPHA * r0

    plain = spin_texture(bs, band_index=1, energy=E0, width=0.02)
    scaled = spin_texture(bs, band_index=1, energy=E0, width=0.02,
                          recip_lattice=np.eye(3) * scale)
    assert np.mean(np.hypot(scaled.kx, scaled.ky)) == pytest.approx(
        scale * np.mean(np.hypot(plain.kx, plain.ky)), rel=1e-6)


def test_missing_spin_projections_is_a_clear_error():
    bs = make_rashba_mesh()
    bs.spin_projections = None
    with pytest.raises(ValueError, match="no spin_projections"):
        spin_texture(bs, band_index=1, energy=0.0)
