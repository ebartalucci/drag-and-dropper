"""
Analyser: Rashba spin splitting

Rashba coupling splits an otherwise spin-degenerate band into two branches that
are degenerate at a high-symmetry (time-reversal-invariant) point and drift
apart moving away from it - the lower branch dipping into a minimum offset from
that point. This measures that split off a core BandStructure and nothing else::

    fit = rashba_split(bands, band_indices=(n, n+1),
                       hs_kindex=i_gamma, toward_kindex=i_z, window=0.125)
    print(fit.summary())
    descriptors = to_chiral_descriptors(fit, band_edge="cbm")

For each branch it fits a parabola  E = a k^2 + b k + c  to the eigenvalues in a
small window along one cut through the high-symmetry point, and reads off the
three numbers everyone quotes:

    k0       the momentum offset of the branch minimum from the HS point (1/A),
             from the parabola vertex  -b/2a
    E_R      the Rashba energy, E(HS) - E(minimum) (eV)
    alpha_R  the Rashba parameter, 2 E_R / |k0| (eV*A) - the linear-in-k slope

and the effective mass m*/m_e from the curvature a = hbar^2/2m*. The fit is
one-directional: only the branch that actually dips on the chosen side has an
in-window minimum, so `has_extremum` flags which branch carries the split, and
`rms_residual` is reported so a parabola that does not describe the data (an
avoided crossing, say) is visible rather than silently mis-fit.

Everything is code-agnostic: it takes plain band eigenvalues and a k-axis, not
any parser's output, so VASP/CP2K/QE all feed the same function. Directional
by construction - a single cut gives alpha_R *along that direction*; separating
Rashba from Dresselhaus needs several cuts and a k.p fit, a later addition.

Nothing here draws: a `plotters.bandstructure` overlay consumes what this returns.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from d2d.core.electronic import BandStructure, ChiralDescriptors

# hbar^2 / 2 m_e in eV * Angstrom^2: the constant that turns a parabola's
# curvature into an effective mass. With a = hbar^2/2m* [eV A^2] fitted from the
# band, m*/m_e = HBAR2_OVER_2ME / a. Keeps hbar out of the code entirely.
HBAR2_OVER_2ME = 3.8099821  # eV * A^2


@dataclass
class BranchFit:
    """What the parabola fit made of one band along one cut."""
    band_index: int
    k0: float             # vertex offset from the HS point, 1/A (signed; 0 if none)
    E_R: float            # Rashba energy, eV, >= 0 (0 when no in-window extremum)
    alpha_R: float        # 2 E_R / |k0|, eV*A (0 when no in-window extremum)
    eff_mass: float       # m*/m_e from the curvature (nan if it curves the wrong way
                          # for the band edge: down for a CBM, up for a VBM; for a
                          # VBM it is the hole mass, positive)
    has_extremum: bool    # whether the vertex falls on the fitted arm
    rms_residual: float   # eV, how well the parabola describes the data
    n_points: int         # points used in the fit
    poly: tuple           # (a, b, c) of a k^2 + b k + c, for reproducibility


@dataclass
class RashbaFit:
    """The Rashba split at one high-symmetry point, one direction, all branches."""
    hs_kindex: int
    hs_label: str | None
    toward_kindex: int
    window: float
    E_cross: float                        # degeneracy energy at the HS point, eV
    branches: list = field(default_factory=list)   # list[BranchFit]

    @property
    def rashba(self) -> "BranchFit | None":
        """The branch that actually dips (largest in-window E_R), or None."""
        dipping = [b for b in self.branches if b.has_extremum]
        return max(dipping, key=lambda b: b.E_R) if dipping else None

    def summary(self) -> str:
        where = self.hs_label or f"k#{self.hs_kindex}"
        npts = self.branches[0].n_points if self.branches else 0
        lines = [f"Rashba fit around {where} toward k#{self.toward_kindex} "
                 f"(window {self.window:.3f} 1/A, {npts} pts):"]
        for b in self.branches:
            if b.has_extremum:
                lines.append(
                    f"  band {b.band_index}: alpha_R={b.alpha_R:.3f} eV*A  "
                    f"k0={b.k0:+.4f} 1/A  E_R={b.E_R * 1e3:.1f} meV  "
                    f"m*={b.eff_mass:.3f} m_e  rms={b.rms_residual * 1e3:.2f} meV")
            else:
                lines.append(
                    f"  band {b.band_index}: no extremum in window (monotonic here) "
                    f"rms={b.rms_residual * 1e3:.2f} meV")
        return "\n".join(lines)


def _k_axis(bands: BandStructure) -> np.ndarray:
    """Cumulative distance along the k-path in 1/A.

    Prefers `bands.k_distances` (already built for plotting, correct units); if
    it is not set, falls back to the cumulative norm of consecutive `k_points`,
    which is only in 1/A if those points are Cartesian - pass a band structure
    whose k_distances are built (see BandStructure.build_kpath) for real data.
    """
    if bands.k_distances is not None:
        return np.asarray(bands.k_distances, dtype=float)
    k = np.asarray(bands.k_points, dtype=float)
    step = np.linalg.norm(np.diff(k, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(step)])


def _arm_indices(kdist, hs, toward, window, segment_breaks):
    """Indices from `hs` toward `toward`, out to `window`, not crossing a break."""
    sign = 1 if toward >= hs else -1
    breaks = set(segment_breaks or [])
    n = len(kdist)
    idxs = []
    i = hs
    while 0 <= i < n:
        if abs(kdist[i] - kdist[hs]) > window:
            break
        idxs.append(i)
        # a break starts a new k-path direction: going forward, stop before
        # stepping onto one; going backward, stop on leaving one
        if (sign > 0 and i + 1 in breaks) or (sign < 0 and i in breaks):
            break
        i += sign
    return sorted(idxs)


def _fit_branch(k, E, band_index, arm_sign, window, E_cross, curve=1):
    """
    Fit E = a k^2 + b k + c on one arm and read off the Rashba numbers.

    `curve` is +1 for a conduction band (the split branch dips to a minimum
    below the crossing) and -1 for a valence band (it rises to a maximum above
    it); a vertex counts only when the band curves that way.
    """
    a, b, c = (float(v) for v in np.polyfit(k, E, 2))
    resid = E - (a * k ** 2 + b * k + c)
    rms = float(np.sqrt(np.mean(resid ** 2)))

    vertex_k = -b / (2 * a) if a != 0 else float("nan")
    # the vertex is a real, usable extremum only if the band curves the way its
    # edge does and the vertex sits on the arm we fitted (same side as the
    # cut, within the window)
    has_extremum = bool(a * curve > 0 and 0.0 < vertex_k * arm_sign <= window)

    if has_extremum:
        E_vertex = c - b * b / (4 * a)
        E_R = float((E_cross - E_vertex) * curve)
        k0 = float(vertex_k)
        alpha_R = 2 * E_R / abs(k0) if k0 != 0 else 0.0
    else:
        E_R, k0, alpha_R = 0.0, 0.0, 0.0

    eff_mass = float(HBAR2_OVER_2ME / (a * curve)) if a * curve > 0 else float("nan")
    return BranchFit(
        band_index=band_index, k0=k0, E_R=E_R, alpha_R=alpha_R,
        eff_mass=eff_mass, has_extremum=has_extremum, rms_residual=rms,
        n_points=len(k), poly=(a, b, c),
    )


def rashba_split(bands: BandStructure, band_indices, hs_kindex: int,
                 toward_kindex: int, window: float = 0.125,
                 spin: int = 0, band_edge: str = "cbm") -> RashbaFit:
    """
    Fit the Rashba split of a band pair along one cut through a HS point.

    Parameters
    ----------
    bands         : core BandStructure (SOC/noncollinear: the two spin-split
                    branches are two consecutive bands in spin channel `spin`).
    band_indices  : the branch band indices, e.g. (n, n+1); a single int fits one.
    hs_kindex     : k-point index of the high-symmetry (degeneracy) point.
    toward_kindex : any k-point index on the side to fit toward (sets the cut
                    direction, e.g. the Z index for a Gamma->Z fit).
    window        : half-width of the fit window along the cut, in 1/A.
    spin          : spin channel of `eigenvalues` to read (0 for SOC).
    band_edge     : 'cbm' (the branch dips to a minimum, the default) or 'vbm'
                    (it rises to a maximum; E_R and the hole mass come out
                    positive).

    Returns
    -------
    RashbaFit with one BranchFit per band; `.rashba` is the dipping branch.
    """
    if isinstance(band_indices, (int, np.integer)):
        band_indices = (int(band_indices),)
    curve = {"cbm": 1, "vbm": -1}.get(str(band_edge).lower())
    if curve is None:
        raise ValueError("band_edge must be 'cbm' or 'vbm'")

    kdist = _k_axis(bands)
    on_path = (np.flatnonzero(np.asarray(bands.path_mask))
               if bands.path_mask is not None else np.arange(len(kdist)))
    start = hs_kindex
    breaks = set(bands.segment_breaks or [])
    if toward_kindex < hs_kindex and hs_kindex in breaks and hs_kindex > 0:
        # the HS point opens a segment and the cut goes back: when the point
        # before it is the same k-point (a line-mode corner, written twice),
        # the backward arm runs from there, along the segment that ends here
        points = np.asarray(bands.k_points)[on_path]
        if np.allclose(points[hs_kindex], points[hs_kindex - 1], atol=1e-6):
            start = hs_kindex - 1
    idxs = _arm_indices(kdist, start, toward_kindex, window, bands.segment_breaks)
    if len(idxs) < 3:
        raise ValueError(
            f"only {len(idxs)} k-point(s) within window={window} 1/A of "
            f"k#{hs_kindex}; a parabola needs >=3. Widen `window` or check the "
            f"hs_kindex/toward_kindex indices.")

    k = kdist[idxs] - kdist[hs_kindex]
    arm_sign = 1 if toward_kindex >= hs_kindex else -1

    # the k-axis (k_distances) is built on the band-path k-points only, so the
    # eigenvalues must be masked to the same set for indices to line up - the
    # exact arrays the plotter draws, so a click on the plot maps straight here.
    eig = bands.eigenvalues
    if bands.path_mask is not None:
        eig = eig[:, np.asarray(bands.path_mask), :]
    if eig.shape[1] != len(kdist):
        raise ValueError(
            f"k-axis has {len(kdist)} points but eigenvalues have {eig.shape[1]} "
            "along the path; build_kpath()/build_label_positions() must have run "
            "so k_distances and path_mask agree.")

    branches = [
        _fit_branch(k, eig[spin, idxs, bi], bi, arm_sign, window,
                    E_cross=float(eig[spin, hs_kindex, bi]), curve=curve)
        for bi in band_indices
    ]
    # k_labels are keyed by the run's own k-point index, the fit by the
    # index along the path; they differ in a hybrid run, whose path follows
    # the weighted mesh
    label = None
    if bands.k_labels:
        label = (bands.k_labels.get(int(on_path[hs_kindex]))
                 or bands.k_labels.get(int(on_path[start])))
    E_cross = float(np.mean([eig[spin, hs_kindex, bi] for bi in band_indices]))
    return RashbaFit(hs_kindex, label, toward_kindex, float(window), E_cross, branches)


def to_chiral_descriptors(fit: RashbaFit, band_edge: str = "cbm",
                          descriptors: "ChiralDescriptors | None" = None
                          ) -> ChiralDescriptors:
    """
    Write a fit's Rashba numbers into a core ChiralDescriptors.

    Fills `rashba_coeff_<edge>` / `k_rashba_<edge>` from the dipping branch, and
    stashes E_R, effective mass and the fit residual in `metadata['rashba']`.
    Pass an existing `descriptors` to fill both band edges into the same object.
    """
    d = descriptors or ChiralDescriptors()
    r = fit.rashba
    if r is None:
        return d
    if band_edge == "cbm":
        d.rashba_coeff_cbm, d.k_rashba_cbm = r.alpha_R, r.k0
    elif band_edge == "vbm":
        d.rashba_coeff_vbm, d.k_rashba_vbm = r.alpha_R, r.k0
    else:
        raise ValueError("band_edge must be 'cbm' or 'vbm'")
    d.metadata.setdefault("rashba", {})[band_edge] = {
        "band_index": r.band_index, "E_R": r.E_R, "eff_mass": r.eff_mass,
        "rms_residual": r.rms_residual, "hs_label": fit.hs_label,
        "window": fit.window,
    }
    return d
