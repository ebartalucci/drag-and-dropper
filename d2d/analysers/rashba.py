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

or, without saying where, let `find_rashba` look at every high-symmetry point
and direction of the path at both band edges::

    found = find_rashba(electronic_structure)
    print(found.summary())                 # every split, flagged where doubtful
    best = found.best("cbm")               # .cut 'Γ→Z', .split.alpha_R, ...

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


# --- finding where to fit ----------------------------------------------------
#
# A Rashba split lives where spin-degenerate bands (Kramers degeneracy, so a
# time-reversal-invariant point - Gamma, X, Z, ... - in an SOC run) start to
# separate, at a band edge. So: go to every high-symmetry point of the path,
# take the bands at the edge that are degenerate there - a pair, or a quartet
# when the cell holds two symmetry-related layers and every branch is itself
# doubled - and fit each direction out of it with a window sized from the dip
# the data shows. A cut is a split only if the branches part: some dip, the
# others do not. Branches that all dip together are a band minimum off the
# point, not a spin split, and are flagged as such.
# Every cut is kept: in a chiral (non-centrosymmetric) cell the split depends
# on the direction - Rashba and Dresselhaus terms mix - and that anisotropy is
# worth having, not averaging away.

@dataclass
class RashbaCandidate:
    """One cut the search fitted: a point, a direction, a band edge."""
    edge: str                 # 'cbm' or 'vbm'
    hs_label: str             # where the pair is degenerate, e.g. 'Γ'
    toward_label: str         # the next labelled point that way, e.g. 'Z'
    hs_kindex: int            # index along the path (as rashba_split takes it)
    toward_kindex: int
    band_indices: tuple
    from_edge: float          # eV, how far the crossing lies from the band edge
    fit: RashbaFit
    flags: list = field(default_factory=list)   # why to look twice at it

    @property
    def split(self) -> "BranchFit | None":
        return self.fit.rashba

    @property
    def cut(self) -> str:
        return f"{self.hs_label}→{self.toward_label}"


@dataclass
class RashbaSearch:
    """Every cut `find_rashba` fitted, the largest split first per edge."""
    candidates: list = field(default_factory=list)   # list[RashbaCandidate]
    edges: dict = field(default_factory=dict)        # {'vbm': eV, 'cbm': eV}
    edge_bands: dict = field(default_factory=dict)   # {'cbm': n, 'vbm': n - 1}

    def best(self, edge: str = "cbm") -> "RashbaCandidate | None":
        """The largest clean split at `edge`, or None if there is none."""
        found = [c for c in self.candidates
                 if c.edge == edge and c.split is not None and not c.flags]
        found = found or [c for c in self.candidates
                          if c.edge == edge and c.split is not None
                          and NOT_A_SPLIT not in c.flags]
        return max(found, key=lambda c: c.split.E_R) if found else None

    def table(self) -> list[dict]:
        """One plain row per cut, for a DataFrame or a CSV."""
        rows = []
        for c in self.candidates:
            s = c.split
            rows.append({
                "edge": c.edge, "cut": c.cut, "bands": c.band_indices,
                "alpha_R": s.alpha_R if s else 0.0,
                "k0": s.k0 if s else 0.0,
                "E_R_meV": s.E_R * 1e3 if s else 0.0,
                "m_eff": s.eff_mass if s else float("nan"),
                "rms_meV": s.rms_residual * 1e3 if s else float("nan"),
                "window": c.fit.window, "from_edge_eV": c.from_edge,
                "flags": ", ".join(c.flags),
            })
        return rows

    def summary(self, everything: bool = False) -> str:
        """A table of the splits found; `everything` adds the cuts with none."""
        shown = [c for c in self.candidates if everything or c.split is not None]
        lines = [f"{'edge':4} {'cut':8} {'alpha_R':>8} {'k0':>8} {'E_R':>7} "
                 f"{'m*':>6}  flags",
                 f"{'':4} {'':8} {'eV·Å':>8} {'1/Å':>8} {'meV':>7} {'m_e':>6}"]
        for c in shown:
            s = c.split
            if s is None:
                lines.append(f"{c.edge:4} {c.cut:8} {'no split':>8}"
                             f"{'':26}  {', '.join(c.flags)}")
                continue
            lines.append(f"{c.edge:4} {c.cut:8} {s.alpha_R:8.3f} {s.k0:+8.4f} "
                         f"{s.E_R * 1e3:7.1f} {s.eff_mass:6.3f}  {', '.join(c.flags)}")
        hidden = len(self.candidates) - len(shown)
        if hidden:
            lines.append(f"({hidden} more cut(s) with no split: summary(everything=True))")
        return "\n".join(lines)


def find_rashba(source, *, n_electrons: float | None = None,
                spin_type=None, edges=("cbm", "vbm"),
                max_window: float = 0.3, degeneracy: float = 0.01,
                near_edge: float = 0.3, spin: int = 0) -> RashbaSearch:
    """
    Find and fit the Rashba splits of a band structure, without being told where.

    Parameters
    ----------
    source      : an ElectronicStructure (its electron count, spin type and
                  Fermi level are used) or a BandStructure. It must be an SOC /
                  noncollinear run: without spin-orbit coupling there is no
                  spin split to find.
    n_electrons : to place the gap when the run has no occupations and no
                  Fermi level.
    edges       : which band edges to look at.
    max_window  : the widest a fit may reach along a cut, 1/A.
    degeneracy  : how close (eV) bands must lie at a point to count as one
                  degenerate multiplet there (Kramers pairs are exact; the
                  default also takes in the few-meV splitting between layers).
    near_edge   : how far (eV) from the band edge a crossing may lie and
                  still be called that edge's split.

    Returns
    -------
    RashbaSearch: every point x direction x edge fitted (`.summary()`,
    `.table()`), and `.best('cbm')` / `.best('vbm')` for the largest clean
    split at each edge.
    """
    bands = getattr(source, "band_structure", source)
    if bands is None:
        raise ValueError("this run has no band structure to look for a Rashba split in")
    if not isinstance(bands, BandStructure):
        raise TypeError("find_rashba takes an ElectronicStructure or a BandStructure")
    n_electrons = n_electrons if n_electrons is not None else getattr(source, "n_electrons", None)
    spin_type = spin_type if spin_type is not None else getattr(source, "spin_type", None)
    fermi = getattr(source, "fermi_level", None)
    fermi = fermi if fermi is not None else bands.fermi_level

    from d2d.core.electronic import SpinType
    if spin_type is not None and spin_type != SpinType.NONCOLLINEAR:
        raise ValueError(
            f"a Rashba split needs a spin-orbit (noncollinear) run; this one is "
            f"{getattr(spin_type, 'name', spin_type)}")

    kdist = _k_axis(bands)
    eig = np.asarray(bands.eigenvalues, dtype=float)
    on_path = (np.flatnonzero(np.asarray(bands.path_mask))
               if bands.path_mask is not None else np.arange(eig.shape[1]))
    eig = eig[:, on_path, :][spin]                              # (Nk_path, Nb)
    if eig.shape[0] != len(kdist):
        raise ValueError("k-axis and eigenvalues disagree; build the k-path first")
    points = np.asarray(bands.k_points, dtype=float)[on_path]
    breaks = set(bands.segment_breaks or [0])
    n_k = len(kdist)

    # the gap: the first band whose top lies above the middle of it
    middle = _gap_middle(bands, n_electrons, spin_type, fermi)
    n_occ = int(np.sum(eig.max(axis=0) < middle))
    if n_occ == 0 or n_occ >= eig.shape[1]:
        raise ValueError("could not place the gap among these bands")
    edge_energy = {"vbm": float(eig[:, n_occ - 1].max()),
                   "cbm": float(eig[:, n_occ].min())}
    edge_band = {"cbm": n_occ, "vbm": n_occ - 1}
    curve = {"cbm": 1, "vbm": -1}

    labels = _path_labels(bands, on_path, breaks, n_k)
    search = RashbaSearch(edges=edge_energy,
                          edge_bands={e: edge_band[e] for e in edges})

    for edge in edges:
        for p in sorted(labels):
            pair = _multiplet(eig[p], edge_band[edge], curve[edge], degeneracy)
            if len(pair) < 2:
                continue                         # nothing degenerate to split
            E_cross = float(eig[p, list(pair)].mean())
            from_edge = abs(E_cross - edge_energy[edge])
            if from_edge > near_edge:
                continue
            for step in (1, -1):
                # forward needs the next point on the same segment; backward
                # leaves from a point that does not open a segment
                if step > 0 and (p + 1 >= n_k or p + 1 in breaks):
                    continue
                if step < 0 and (p - 1 < 0 or p in breaks):
                    continue
                arm = _arm_indices(kdist, p, p + step, max_window, breaks)
                window, flags = _window_from_dip(kdist, eig, arm, p, pair,
                                                 curve[edge], max_window)
                if window is None:
                    continue                     # neither branch moves that way
                try:
                    fit = rashba_split(bands, pair, p, p + step, window=window,
                                       spin=spin, band_edge=edge)
                except ValueError:
                    continue
                split = fit.rashba
                if split is not None and not _parts(eig, kdist, arm, p, fit,
                                                    split, curve[edge]):
                    flags.append(NOT_A_SPLIT)
                if split is not None:
                    if abs(split.k0) > 0.9 * window:
                        flags.append("vertex at window edge")
                    if split.rms_residual > 0.25 * max(split.E_R, 1e-6):
                        flags.append("poor parabola")
                    if split.n_points < 5:
                        flags.append("few k-points")
                    if split.E_R < 1e-3:
                        flags.append("E_R below 1 meV")
                search.candidates.append(RashbaCandidate(
                    edge=edge, hs_label=labels[p],
                    toward_label=_next_label(labels, p, step, n_k, breaks),
                    hs_kindex=p, toward_kindex=p + step, band_indices=pair,
                    from_edge=from_edge, fit=fit, flags=flags))

    search.candidates.sort(key=lambda c: (c.edge != "cbm",
                                          -(c.split.E_R if c.split else -1.0)))
    return search


NOT_A_SPLIT = "branches do not part"


def _parts(eig, kdist, arm, p, fit, split, curve) -> bool:
    """
    Whether the branches actually part along the cut, as a spin split does.

    Two branches E0 + a k^2 -/+ alpha k are 2 alpha k0 = 4 E_R apart at the
    vertex. A band whose minimum merely sits off the point - every branch
    dipping together, or a flat band drifting a few meV - does not part; this
    asks for 70% of that opening beyond what the branches had at the point
    (on (R-MBA)2PbI4 the real splits open by 0.86-1.2 x 4 E_R, the spurious
    ones by 0.5 or less).
    """
    others = [b.band_index for b in fit.branches
              if not b.has_extremum or b.E_R < 0.5 * split.E_R]
    if not others:
        return False
    target = kdist[p] + split.k0
    i = min(arm, key=lambda j: abs(kdist[j] - target))
    def gap(j):                    # how far the others sit beyond the dipping one
        return min((eig[j, o] - eig[j, split.band_index]) * curve for o in others)
    return gap(i) - gap(p) >= 0.7 * 4 * split.E_R


def _multiplet(energies, first, away, degeneracy) -> tuple:
    """
    The bands degenerate with band `first` at one k-point, going `away` from
    the gap (+1 up for a CBM, -1 down for a VBM): (n, n+1, ...) in order.
    """
    found = [first]
    band = first + away
    while 0 <= band < len(energies) and abs(energies[band] - energies[first]) <= degeneracy:
        found.append(band)
        band += away
    return tuple(sorted(found))


def _gap_middle(bands, n_electrons, spin_type, fermi) -> float:
    """An energy inside the gap: from the band edges, else the Fermi level."""
    from d2d.analysers.band_edges import band_edges
    try:
        found = band_edges(bands, n_electrons=n_electrons, spin_type=spin_type)
        if found.gap > 0:
            return 0.5 * (found.vbm + found.cbm)
    except ValueError:
        pass
    if fermi is not None:
        return float(fermi)
    raise ValueError("no occupations, electron count or Fermi level to place "
                     "the gap with: pass n_electrons")


def _path_labels(bands, on_path, breaks, n_k) -> dict:
    """{path index: label} for the high-symmetry points along the path."""
    labels = {}
    for p, index in enumerate(on_path):
        name = (bands.k_labels or {}).get(int(index))
        if name:
            labels[p] = str(name)
    if not labels:          # no labels: the ends of the path's segments
        ends = set(breaks) | {b - 1 for b in breaks if b > 0} | {0, n_k - 1}
        labels = {p: f"k#{p}" for p in sorted(ends) if 0 <= p < n_k}
    return labels


def _next_label(labels, p, step, n_k, breaks) -> str:
    """The next labelled point from `p` going `step`, on the same segment."""
    i = p + step
    while 0 <= i < n_k:
        if i in labels:
            return labels[i]
        if (step > 0 and i + 1 in breaks) or (step < 0 and i in breaks):
            break
        i += step
    return f"k#{i - step}"


def _window_from_dip(kdist, eig, arm, p, pair, curve, max_window):
    """
    A fit window sized from the data: about twice as far out as the branch
    extremum lies, and never fewer than five points. None when neither branch
    moves toward an extremum along this arm.
    """
    flags = []
    if len(arm) < 3:
        return None, flags
    arm = arm if arm[0] == p else arm[::-1]          # start at the HS point
    far = np.abs(kdist[arm] - kdist[p])
    best, where = 0.0, None
    for band in pair:
        energies = eig[arm, band] * curve            # a VBM is a CBM upside down
        i = int(np.argmin(energies))
        depth = float(energies[0] - energies[i])
        if depth > best:
            best, where = depth, i
    if where is None or where == 0:
        return None, flags
    if where == len(arm) - 1:
        flags.append("extremum beyond max_window")
        return float(max_window), flags
    window = 2.0 * far[where]
    if len(arm) >= 5:
        window = max(window, float(far[min(4, len(arm) - 1)]))
    return float(min(window, max_window)), flags
