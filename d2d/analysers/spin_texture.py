"""
Analyser: 2D spin texture

A constant-energy cut through a spin-orbit band structure on a 2D k-mesh: where
in the (kx, ky) plane a band sits at a chosen energy, and which way the spin
points there. The picture is the Rashba/Dresselhaus fingerprint - loops around
the high-symmetry point with the in-plane spin winding tangentially::

    sl = spin_texture(bands, band_index=None, energy=0.0, width=0.02,
                      recip_lattice=es.structure.reciprocal_lattice)
    # sl.kx, sl.ky, sl.sx, sl.sy, sl.sz -> straight into a scatter/quiver

It is the 2D generalisation of `analysers.rashba`: that fit is one radial slice
of this, and the anisotropy it cannot see (circular vs. petal-shaped loops) is
exactly what a texture shows.

The extraction is the simple "shell": every mesh k-point whose band energy is
within `width` of the target energy, coloured/arrowed by its spin. No contour
tracing, no interpolation, no extra dependencies - and it is what a dense mesh
plot looks like. It needs a band structure carrying `spin_projections`
(Nk, Nband, 3), i.e. a noncollinear run read with its PROCAR (see
d2d.parsers.vasp.read_procar).

Nothing here draws: `plotters.spin_texture` scatters what this returns.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SpinTextureSlice:
    """The k-points on one constant-energy shell and the spin at each."""
    kx: np.ndarray            # (M,) in-plane momentum, 1/A (or k_points units)
    ky: np.ndarray            # (M,)
    sx: np.ndarray            # (M,) <Sx> in-plane spin component
    sy: np.ndarray            # (M,) <Sy>
    sz: np.ndarray            # (M,) <Sz> out-of-plane, the usual colour
    energy: float             # the cut energy, relative to E_F (eV)
    band_index: int | None    # the band cut, or None for "any band"

    @property
    def n_points(self) -> int:
        return len(self.kx)


def spin_texture(bands, band_index=None, energy=0.0, width=0.02, spin=0,
                 recip_lattice=None, plane=(0, 1)) -> SpinTextureSlice:
    """
    Constant-energy spin texture from a band structure with spin projections.

    Parameters
    ----------
    bands        : core BandStructure with `spin_projections` (Nk, Nband, 3) set
                   - i.e. a noncollinear run whose PROCAR was read.
    band_index   : which band to cut; None takes any band within the window
                   (a full constant-energy surface, several pockets at once).
    energy       : cut energy relative to the Fermi level, in eV.
    width        : half-thickness of the energy shell, in eV. A point is kept
                   when |E(k) - E_F - energy| <= width.
    spin         : spin channel of `eigenvalues` (0 for SOC).
    recip_lattice: (3,3) rows = reciprocal vectors in 1/A. When given, fractional
                   k_points are converted to Cartesian so kx/ky come out in 1/A;
                   omit if k_points are already Cartesian.
    plane        : which two Cartesian axes are the in-plane (kx, ky), default
                   (0, 1) = the kz = const plane.

    Returns
    -------
    SpinTextureSlice with one entry per mesh point on the shell.
    """
    if bands.spin_projections is None:
        raise ValueError(
            "this band structure has no spin_projections - a 2D spin texture "
            "needs a noncollinear (SOC) run read together with its PROCAR "
            "(see d2d.parsers.vasp.read_procar).")

    k = np.asarray(bands.k_points, dtype=float)
    if recip_lattice is not None:
        k = k @ np.asarray(recip_lattice, dtype=float)   # fractional -> Cartesian 1/A

    efermi = bands.fermi_level or 0.0
    eig = bands.eigenvalues[spin]                          # (Nk, Nband)
    projections = np.asarray(bands.spin_projections)       # (Nk, Nband, 3)

    if band_index is None:
        keep = np.abs(eig - efermi - energy) <= width      # (Nk, Nband)
        kidx, bidx = np.nonzero(keep)
    else:
        col = np.abs(eig[:, band_index] - efermi - energy) <= width
        kidx = np.nonzero(col)[0]
        bidx = np.full(kidx.shape, band_index)

    px, py = plane
    sp = projections[kidx, bidx]                            # (M, 3)
    return SpinTextureSlice(
        kx=k[kidx, px], ky=k[kidx, py],
        sx=sp[:, 0], sy=sp[:, 1], sz=sp[:, 2],
        energy=float(energy), band_index=band_index,
    )
