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

# how many grid points are broadened at a time. A Gaussian at every eigenvalue,
# at every grid point, is one big matrix - a CP2K run of 15 000 eigenvalues on a
# 4 000-point grid is half a gigabyte of it - so the grid is walked in blocks.
_BLOCK = 512


def gaussian_smear(energies, weights, width=0.2, npts=2000, grid=None, cutoff=6.0):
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
    grid     : explicit output energy grid, ascending. Pass the window that is
               actually drawn: a run's eigenvalues reach hundreds of eV above
               the Fermi level, and spreading a fixed number of points over all
               of them leaves the few eV around it too coarse to see.
    cutoff   : how far, in widths, an eigenvalue still counts at a grid point.
               A Gaussian is dead by six of them (e^-36); ignoring the rest is
               what keeps a 15 000-eigenvalue run quick.

    Returns
    -------
    (grid, smeared) with grid shaped (npts,) and smeared matching `weights` rank.
    """
    if not width > 0:
        raise ValueError(f"smearing width must be above zero, got {width}")
    energies = np.asarray(energies, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if grid is None:
        grid = np.linspace(energies.min(), energies.max(), npts)
    grid = np.asarray(grid, dtype=float)

    # sorted energies let each block of the grid take the slice of eigenvalues
    # that reaches it, and nothing else
    order = np.argsort(energies)
    energies, weights = energies[order], weights[..., order]

    smeared = np.zeros(weights.shape[:-1] + grid.shape)
    reach = cutoff * width
    for start in range(0, len(grid), _BLOCK):
        block = grid[start:start + _BLOCK]
        lo = np.searchsorted(energies, block[0] - reach, side="left")
        hi = np.searchsorted(energies, block[-1] + reach, side="right")
        if hi <= lo:
            continue                          # nothing near this stretch
        # (block, N) normalised Gaussians, one column per eigenvalue in reach
        delta = np.exp(-((block[:, None] - energies[None, lo:hi]) / width) ** 2)
        delta /= np.sqrt(np.pi) * width
        smeared[..., start:start + _BLOCK] = weights[..., lo:hi] @ delta.T
    return grid, smeared
