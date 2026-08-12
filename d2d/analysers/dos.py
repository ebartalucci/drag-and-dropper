"""
Analyser: density-of-states smearing

The one bit of maths behind a DOS curve: turning a code's discrete (energy,
weight) contributions - CP2K's .pdos eigenvalues, say - into the smooth curve a
plot actually draws, by dropping a normalised Gaussian at each energy and
summing them::

    grid, smeared = gaussian_smear(energies, weights, width=0.2)

Code-agnostic: it takes plain arrays, not any core dataclass, so anything that
can produce (energies, weights) can use it. Works per spin channel.

Nothing here draws: `plotters.dos` calls this and plots what it returns.
"""
from __future__ import annotations

import numpy as np


def gaussian_smear(energies, weights, width=0.2, npts=2000, grid=None):
    """
    Gaussian-broaden discrete (energy, weight) contributions onto a smooth grid.

    A delta at each energy, of unit area and dispersion `width`, scaled by its
    weight and summed - the standard smeared DOS, after Juan Garcia's
    get-smearing-pdos.py (CP2K). Works per spin channel: `weights` shaped (N,)
    returns (npts,), shaped (Nspin, N) returns (Nspin, npts).

    Parameters
    ----------
    energies : (N,) eigenvalue/grid energies in eV
    weights  : (N,) or (Nspin, N) the DOS weight at each energy
    width    : Gaussian dispersion in eV
    npts     : points in the output grid (ignored if `grid` is given)
    grid     : explicit output energy grid, else linspace over the input range

    Returns
    -------
    (grid, smeared) with grid shaped (npts,) and smeared matching `weights` rank.
    """
    energies = np.asarray(energies, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if grid is None:
        grid = np.linspace(energies.min(), energies.max(), npts)
    # (npts, N) normalised Gaussians, one column per input energy
    delta = np.exp(-((grid[:, None] - energies[None, :]) / width) ** 2)
    delta /= np.sqrt(np.pi) * width
    smeared = weights @ delta.T          # (...,N) @ (N,npts) -> (...,npts)
    return grid, smeared
