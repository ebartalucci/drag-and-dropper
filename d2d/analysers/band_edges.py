"""
Analyser: band edges

VBM, CBM, band gap, smallest direct gap and where they sit, off a core
BandStructure and nothing else::

    edges = band_edges(es.band_structure, n_electrons=es.n_electrons,
                       spin_type=es.spin_type)
    es.vbm, es.cbm = edges.vbm, edges.cbm
    print(edges.summary())

Occupied states are taken from the occupations when the BandStructure has them
(occupation above half its maximum; works for ISPIN 1/2 and SOC alike), else
from the electron count: the lowest NELECT states for a noncollinear run, the
lowest NELECT/2 bands per k-point otherwise.

On an SCF mesh the edges are only as good as the mesh: an edge between mesh
points (a Rashba-shifted minimum, a zone-boundary point the mesh misses) makes
the gap an upper bound. A line-mode bands run, or a denser mesh, refines it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from d2d.core.electronic import BandStructure, SpinType

DIRECT_TOL = 1e-3   # eV: a gap within this of the smallest direct gap is called direct


@dataclass
class BandEdges:
    vbm: float              # eV, same zero as the eigenvalues
    cbm: float
    gap: float              # cbm - vbm, 0 for a metal
    direct_gap: float       # min over k of (lowest empty - highest filled), eV
    k_vbm: np.ndarray       # fractional k of the VBM
    k_cbm: np.ndarray
    k_direct: np.ndarray    # fractional k of the smallest direct gap
    i_vbm: int              # k-point indices
    i_cbm: int
    kind: str               # "direct", "indirect" or "metal"
    source: str             # "occupations" or "electron count"

    def summary(self) -> str:
        fk = lambda k: "(" + ", ".join(f"{x:.3f}" for x in k) + ")"
        return (f"VBM {self.vbm:.4f} eV at k {fk(self.k_vbm)}\n"
                f"CBM {self.cbm:.4f} eV at k {fk(self.k_cbm)}\n"
                f"gap {self.gap:.4f} eV ({self.kind}), smallest direct gap "
                f"{self.direct_gap:.4f} eV at k {fk(self.k_direct)}  [{self.source}]")


def _occupied(bands: BandStructure, n_electrons, spin_type) -> tuple[np.ndarray, str]:
    E = bands.eigenvalues
    if bands.occupations is not None and np.nanmax(bands.occupations) > 0:
        O = bands.occupations
        return O > 0.5 * np.nanmax(O), "occupations"
    if n_electrons is None:
        raise ValueError("no occupations: pass n_electrons")
    if spin_type == SpinType.SPINPOLARIZED or E.shape[0] == 2:
        raise ValueError("spin-polarised run without occupations: channel filling unknown")
    per_band = 1 if spin_type == SpinType.NONCOLLINEAR else 2
    n_occ = int(round(n_electrons / per_band))
    occ = np.zeros(E.shape, bool)
    occ[..., :n_occ] = True                   # eigenvalues sorted per k-point
    return occ, "electron count"


def band_edges(bands: BandStructure, n_electrons: float | None = None,
               spin_type: SpinType | None = None) -> BandEdges:
    """Band edges of `bands` (all k-points, all spin channels together)."""
    E = np.asarray(bands.eigenvalues, float)          # (Nspin, Nk, Nb)
    occ, source = _occupied(bands, n_electrons, spin_type)
    vbm_k = E.max(axis=(0, 2), where=occ, initial=-np.inf)    # per k-point
    cbm_k = E.min(axis=(0, 2), where=~occ, initial=np.inf)
    iv, ic = int(np.argmax(vbm_k)), int(np.argmin(cbm_k))
    vbm, cbm = float(vbm_k[iv]), float(cbm_k[ic])
    gap = max(0.0, cbm - vbm)
    d = cbm_k - vbm_k
    idir = int(np.argmin(d))
    direct = max(0.0, float(d[idir]))
    kind = "metal" if gap == 0 else "direct" if direct - gap < DIRECT_TOL else "indirect"
    k = np.asarray(bands.k_points, float)
    return BandEdges(vbm=vbm, cbm=cbm, gap=gap, direct_gap=direct,
                     k_vbm=k[iv], k_cbm=k[ic], k_direct=k[idir],
                     i_vbm=iv, i_cbm=ic, kind=kind, source=source)
