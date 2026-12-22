"""
Analyser: how the atoms of an MD run move.

    msd(run, "I")                    mean squared displacement of the iodides,
                                     and the diffusion coefficient it gives
    rdf(run, "Pb", "I")              radial distribution function g(r), and the
                                     running coordination number
    orientation(run)                 how the organic cations turn: the P1 and P2
                                     autocorrelation of their axes, how long
                                     they take to forget, where they point

All of them work on a Trajectory and nothing else, and all of them take a box
that changes from frame to frame (NPT): positions are unwrapped frame by frame
in the frame's own cell, and an RDF is normalised by each frame's own volume.

Time comes from the frames themselves (`info['time']`, fs, which a strided read
keeps right), else from `timestep`, the fs between two frames, else the frame
count stands in for it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.elements import guess_symbol

FS_A2_TO_CM2_S = 0.1          # 1 A^2/fs = 1e-16 cm^2 / 1e-15 s


# --- unwrapping ------------------------------------------------------------------


def unwrap(trajectory) -> np.ndarray:
    """
    Positions (F, N, 3) that do not jump when an atom crosses the box.

    Each step is the shortest displacement in the box of that frame, so a
    cell that grows or shrinks along the run is followed rather than assumed.
    Without a cell the positions are taken as they are.
    """
    positions = np.asarray(trajectory.positions, dtype=float)
    cells = _cells(trajectory)
    if cells is None:
        return positions.copy()
    out = np.empty_like(positions)
    out[0] = positions[0]
    for t in range(1, len(positions)):
        inverse = np.linalg.inv(cells[t])
        step = (positions[t] - positions[t - 1]) @ inverse
        step -= np.round(step)
        out[t] = out[t - 1] + step @ cells[t]
    return out


# --- mean squared displacement --------------------------------------------------------


@dataclass
class MSD:
    """The MSD of each selection against lag time, and what it gives."""

    lag: np.ndarray                 # (L,) fs, or frames without a time
    msd: dict                       # selection -> (L,) Angstrom^2
    diffusion: dict                 # selection -> D, cm^2/s
    fit: tuple                      # (first, last) lag of the linear fit
    time_unit: str = "fs"

    @property
    def summary(self) -> str:
        lines = [f"linear fit over {self.fit[0]:.4g}-{self.fit[1]:.4g} {self.time_unit}"]
        for name, d in self.diffusion.items():
            lines.append(f"D({name}) = {d:.3e} cm²/s" if self.time_unit == "fs"
                         else f"D({name}) = {d:.3e} Å²/frame / 6")
        return "\n".join(lines)


def msd(trajectory, select="all", *, timestep: float | None = None,
        max_lag: float = 0.5, fit=(0.1, 0.5), remove_drift: bool = True) -> MSD:
    """
    Mean squared displacement, averaged over every time origin.

    select
        Element(s) to follow, one curve each: 'I', ['I', 'Pb'], 'I Pb', or
        'all' for every atom together.
    max_lag
        Longest lag, as a fraction of the run: past half of it there are few
        origins left to average over.
    fit
        The stretch of lags, as fractions of the run, that the diffusion
        coefficient D = slope / 6 is fitted over.
    remove_drift
        Take out the motion of the whole system (its centre of mass, every
        atom weighted the same), which a thermostat lets wander.
    """
    unwrapped = unwrap(trajectory)
    if remove_drift:
        unwrapped = unwrapped - unwrapped.mean(axis=1, keepdims=True) \
            + unwrapped[:1].mean(axis=1, keepdims=True)
    time, unit = _time(trajectory, timestep)
    n_frames = len(unwrapped)
    lags = max(2, int(round(max_lag * n_frames)))
    dt = time[1] - time[0] if n_frames > 1 else 1.0

    curves, diffusion = {}, {}
    first, last = (max(1, int(fit[0] * n_frames)),
                   max(2, int(fit[1] * n_frames)))
    last = min(last, lags - 1)
    first = min(first, last - 1)
    for name, atoms in _selections(trajectory, select).items():
        curve = _msd_fft(unwrapped[:, atoms, :])[:lags]
        curves[name] = curve
        slope = np.polyfit(np.arange(first, last + 1) * dt,
                           curve[first:last + 1], 1)[0]
        diffusion[name] = slope / 6.0 * (FS_A2_TO_CM2_S if unit == "fs" else 1.0)
    return MSD(lag=np.arange(lags) * dt, msd=curves, diffusion=diffusion,
               fit=(first * dt, last * dt), time_unit=unit)


def _msd_fft(r: np.ndarray) -> np.ndarray:
    """
    <|r(t + tau) - r(t)|^2> over t and over atoms, for every tau, in
    O(F log F): the squared terms by a running sum, the cross term as an
    autocorrelation (Calandrini et al., nMoldyn).
    """
    n = len(r)
    squared = np.einsum("fad,fad->fa", r, r)                 # (F, A)
    total = 2.0 * squared.sum(axis=0)
    s1 = np.empty((n, r.shape[1]))
    for m in range(n):
        if m:              # the two end points a lag of m no longer reaches
            total = total - squared[m - 1] - squared[n - m]
        s1[m] = total / (n - m)
    s2 = np.zeros((n, r.shape[1]))
    for d in range(3):
        s2 += _autocorrelation(r[:, :, d])
    return (s1 - 2.0 * s2).mean(axis=1)


def _autocorrelation(x: np.ndarray) -> np.ndarray:
    """sum_t x(t) x(t + m) / (F - m), for every lag m, column by column."""
    n = len(x)
    size = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(x, n=size, axis=0)
    correlation = np.fft.irfft(spectrum * spectrum.conj(), n=size, axis=0)[:n]
    return correlation / (n - np.arange(n))[:, None]


# --- radial distribution function --------------------------------------------------------


@dataclass
class RDF:
    r: np.ndarray                   # (B,) bin centres, Angstrom
    g: np.ndarray                   # (B,)
    coordination: np.ndarray        # (B,) running coordination number
    pair: tuple

    def first_shell(self, width: float = 0.1) -> tuple[float, float]:
        """
        (r, n): where the first shell ends and how many b are in it.

        The end is the first minimum after the peak of g smoothed over `width` Å:
        the histogram of one or a few frames is mostly empty bins, and the first
        of them right after the peak is not where the shell ends.
        """
        step = float(self.r[1] - self.r[0]) if len(self.r) > 1 else 1.0
        sigma = max(width / step, 1e-9)
        half = int(np.ceil(4 * sigma))
        kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
        smooth = np.convolve(self.g, kernel / kernel.sum(), mode="same")
        peak = int(np.argmax(smooth))
        rising = np.nonzero(np.diff(smooth[peak:]) > 1e-12 * smooth[peak])[0]
        # the first bin after the peak where g starts to rise again (the end of
        # an empty gap, or the bottom of a dip); the whole range when it never does
        low = peak + int(rising[0]) if len(rising) else len(self.g) - 1
        return float(self.r[low]), float(self.coordination[low])

    @property
    def summary(self) -> str:
        a, b = self.pair
        peak = int(np.argmax(self.g))
        lines = [f"g_{a}{b}(r): first peak {self.g[peak]:.2f} at {self.r[peak]:.3f} Å"]
        if len(self.g) > 2:
            end, n = self.first_shell()
            lines.append(f"first shell to {end:.3f} Å: {n:.2f} {b} around each {a}")
        return "\n".join(lines)


def rdf(trajectory, a: str, b: str, *, r_max: float | None = None,
        bins: int = 200, every: int = 1) -> RDF:
    """
    g_ab(r), averaged over the frames, each normalised by its own volume.

    r_max
        Furthest distance; half the narrowest width of the box by default,
        past which the nearest image is no longer the only one in reach.
    every
        Use one frame in this many.
    """
    frames = list(trajectory.frames)[::max(1, int(every))]
    if not frames or frames[0].cell is None:
        raise ValueError("an RDF needs a box: these frames have no cell")
    symbols = _symbols(frames[0])
    first = _atoms_of(symbols, a)
    second = _atoms_of(symbols, b)
    if not len(first) or not len(second):
        raise ValueError(f"there is no {a if not len(first) else b} in this run")
    limit = min(_half_width(frame.cell) for frame in frames)
    r_max = limit if r_max is None else min(float(r_max), limit)
    edges = np.linspace(0.0, r_max, bins + 1)
    counts = np.zeros(bins)
    density = 0.0
    # an atom is never its own neighbour: pairs are dropped by index, which
    # is right whether the two selections are the same, overlap ('I' and
    # 'I Br') or are apart. Per reference atom that leaves the second set
    # less the atoms the two share, on average.
    shared = np.isin(first, second).sum()
    others = len(second) - shared / len(first)

    for frame in frames:
        cell = frame.cell
        inverse = np.linalg.inv(cell)
        positions = frame.positions
        for start in range(0, len(first), 512):
            chunk = first[start:start + 512]
            offsets = positions[second][None] - positions[chunk][:, None]
            fractional = offsets @ inverse
            offsets = (fractional - np.round(fractional)) @ cell
            distances = np.sqrt(np.einsum("ijk,ijk->ij", offsets, offsets))
            distances = distances[chunk[:, None] != second[None, :]]
            counts += np.histogram(distances, bins=edges)[0]
        density += others / abs(np.linalg.det(cell))

    density /= len(frames)
    shells = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    per_atom = counts / (len(frames) * len(first))
    g = per_atom / (density * shells)
    return RDF(r=0.5 * (edges[1:] + edges[:-1]), g=g,
               coordination=np.cumsum(per_atom), pair=(a, b))


# --- molecular orientation ---------------------------------------------------------------


@dataclass
class Orientation:
    """How the axes of the molecules turn along the run."""

    lag: np.ndarray                 # (L,) fs, or frames
    c1: np.ndarray                  # <u(0).u(t)>
    c2: np.ndarray                  # <P2(u(0).u(t))>
    tau1: float                     # exponential relaxation times, same unit
    tau2: float
    vectors: np.ndarray             # (F, M, 3) unit axes
    molecules: list                 # atom indices of each molecule
    kinds: list                     # what each molecule is ('MA', 'FA', ...)
    axis: str
    time_unit: str = "fs"

    @property
    def summary(self) -> str:
        counts: dict[str, int] = {}
        for kind in self.kinds:
            counts[kind] = counts.get(kind, 0) + 1
        what = ", ".join(f"{n} {kind}" for kind, n in counts.items())
        unit = self.time_unit
        return (f"{len(self.molecules)} molecules ({what}), axis: {self.axis}\n"
                f"tau1 = {self.tau1:.4g} {unit}   (P1, <u(0)·u(t)>)\n"
                f"tau2 = {self.tau2:.4g} {unit}   (P2)")


def find_molecules(structure, elements=("C", "N", "H", "O", "S"),
                   bond: float = 1.75):
    """
    The molecules made of `elements`: groups of atoms bonded within `bond`
    Angstrom (through the box), with what each one is ('MA' for CH3NH3,
    'FA' for CH(NH2)2, else its formula).
    """
    symbols = _symbols(structure)
    keep = {e.lower() for e in elements}
    atoms = np.array([i for i, s in enumerate(symbols) if s and s.lower() in keep])
    if not len(atoms):
        return [], []
    offsets = structure.positions[atoms][None] - structure.positions[atoms][:, None]
    if structure.cell is not None:
        fractional = offsets @ np.linalg.inv(structure.cell)
        offsets = (fractional - np.round(fractional)) @ structure.cell
    bonded = np.sqrt(np.einsum("ijk,ijk->ij", offsets, offsets)) <= bond

    seen, molecules = set(), []
    for start in range(len(atoms)):
        if start in seen:
            continue
        group, queue = [], [start]
        seen.add(start)
        while queue:
            i = queue.pop()
            group.append(i)
            for j in np.flatnonzero(bonded[i]):
                if j not in seen:
                    seen.add(int(j))
                    queue.append(int(j))
        molecules.append(sorted(int(atoms[i]) for i in group))
    kinds = [_kind([symbols[i] for i in m]) for m in molecules]
    return molecules, kinds


def orientation(trajectory, axis: str = "auto", *, timestep: float | None = None,
                max_lag: float = 0.5, molecules=None) -> Orientation:
    """
    The orientational autocorrelation of the molecules of a run.

    axis
        'auto': C->N for MA, N->N for FA, the longest axis otherwise;
        'normal': the normal to the plane of the heavy atoms (for FA, the
        plane of N-C-N); 'long': the longest axis of every molecule.
    molecules
        (indices, kinds) to use, as `find_molecules` gives them; found on the
        first frame by default, and followed by index after that.
    """
    frames = list(trajectory.frames)
    if molecules is None:
        molecules = find_molecules(frames[0])
    pairs = [(g, k) for g, k in zip(*molecules) if len(g) > 1]
    groups = [g for g, _ in pairs]
    kinds = [k for _, k in pairs]
    if not groups:
        raise ValueError("no molecule of more than one atom in this run")
    symbols = _symbols(frames[0])
    cells = _cells(trajectory)

    vectors = np.empty((len(frames), len(groups), 3))
    for t, frame in enumerate(frames):
        cell = None if cells is None else cells[t]
        for m, (group, kind) in enumerate(zip(groups, kinds)):
            vectors[t, m] = _axis(frame.positions[group], [symbols[i] for i in group],
                                  kind, axis, cell)
    # where an axis's sign is only a convention (a plane's normal, a long
    # axis) it is kept pointing the way it pointed the frame before; C->N
    # and N->N are directions of the molecule, and are left alone
    conventional = np.array([axis != "auto" or kind not in ("MA", "FA")
                             for kind in kinds])
    for t in range(1, len(frames)):
        flip = conventional & (np.einsum("md,md->m", vectors[t], vectors[t - 1]) < 0)
        vectors[t, flip] *= -1

    time, unit = _time(trajectory, timestep)
    lags = max(2, int(round(max_lag * len(frames))))
    dt = time[1] - time[0] if len(frames) > 1 else 1.0
    c1 = sum(_autocorrelation(vectors[:, :, d]) for d in range(3)).mean(axis=1)[:lags]
    products = [vectors[:, :, i] * vectors[:, :, j]
                for i in range(3) for j in range(3)]
    cos2 = sum(_autocorrelation(p) for p in products).mean(axis=1)[:lags]
    c2 = 1.5 * cos2 - 0.5
    lag = np.arange(lags) * dt
    return Orientation(lag=lag, c1=c1 / c1[0], c2=c2 / c2[0],
                       tau1=_relaxation(lag, c1 / c1[0]),
                       tau2=_relaxation(lag, c2 / c2[0]),
                       vectors=vectors, molecules=groups, kinds=kinds,
                       axis=axis, time_unit=unit)


def _axis(points, symbols, kind, how, cell):
    """One molecule's unit axis, its atoms put together across the box."""
    points = np.array(points, dtype=float)
    if cell is not None:                       # make the molecule whole
        inverse = np.linalg.inv(cell)
        for i in range(1, len(points)):
            step = (points[i] - points[0]) @ inverse
            points[i] = points[0] + (step - np.round(step)) @ cell
    heavy = [i for i, s in enumerate(symbols) if s and s.upper() != "H"] or \
        list(range(len(points)))
    lowered = [s.upper() if s else "" for s in symbols]
    if how == "auto" and kind == "MA":
        c, n = lowered.index("C"), lowered.index("N")
        vector = points[n] - points[c]
    elif how == "auto" and kind == "FA":
        n = [i for i, s in enumerate(lowered) if s == "N"]
        vector = points[n[1]] - points[n[0]]
    elif how == "normal" and len(heavy) >= 3:
        centred = points[heavy] - points[heavy].mean(axis=0)
        vector = np.linalg.svd(centred)[2][-1]
    else:                                      # the longest axis
        centred = points[heavy] - points[heavy].mean(axis=0)
        vector = np.linalg.svd(centred)[2][0] if len(heavy) > 1 else np.array([0, 0, 1.0])
    return vector / (np.linalg.norm(vector) or 1.0)


def _relaxation(lag, c) -> float:
    """
    The time of a single exponential fitted to C(t) while it is above 0.1;
    NaN when it never drops (the run is too short to say).
    """
    below = np.flatnonzero(c <= 0.1)
    end = below[0] if len(below) else len(c)      # the first decay only
    keep = np.zeros(len(c), bool)
    keep[1:end] = True
    if keep.sum() < 2:
        return float("nan")
    slope = np.polyfit(lag[keep], np.log(c[keep]), 1)[0]
    return float(-1.0 / slope) if slope < 0 else float("nan")


def orientation_angles(vectors: np.ndarray, reference=None):
    """
    (cos theta, phi) of every axis: theta from the reference's third axis,
    phi about it from its first. cos theta and phi are an equal-area map.
    """
    reference = np.eye(3) if reference is None else np.asarray(reference)
    v = vectors.reshape(-1, 3) @ reference.T
    return v[:, 2], np.degrees(np.arctan2(v[:, 1], v[:, 0]))


# --- helpers ---------------------------------------------------------------------


def _symbols(structure):
    if structure.species is not None:
        return [s if isinstance(s, str) else None for s in structure.species]
    return [guess_symbol(name) for name in (structure.labels or [])]


def _atoms_of(symbols, wanted) -> np.ndarray:
    names = {w.lower() for w in str(wanted).replace(",", " ").split()}
    if names == {"all"}:
        return np.arange(len(symbols))
    return np.array([i for i, s in enumerate(symbols)
                     if s and s.lower() in names], dtype=int)


def _selections(trajectory, select) -> dict:
    symbols = _symbols(trajectory.frames[0])
    if isinstance(select, str):
        select = select.replace(",", " ").split() or ["all"]
    found = {}
    for name in select:
        atoms = _atoms_of(symbols, name)
        if not len(atoms):
            raise ValueError(f"there is no {name} in this run")
        found[name] = atoms
    return found


def _cells(trajectory):
    cells = [frame.cell for frame in trajectory.frames]
    if any(cell is None for cell in cells):
        return None
    return np.asarray(cells, dtype=float)


def _time(trajectory, timestep):
    """The time of every frame and its unit: fs, or frames."""
    times = [frame.info.get("time") for frame in trajectory.frames]
    if all(t is not None for t in times) and len(set(times)) == len(times):
        times = np.asarray(times, dtype=float)
        return times - times[0], "fs"
    n = len(trajectory.frames)
    if timestep:
        return np.arange(n) * float(timestep), "fs"
    return np.arange(n, dtype=float), "frames"


def _half_width(cell) -> float:
    volume = abs(np.linalg.det(cell))
    return 0.5 * min(volume / np.linalg.norm(np.cross(cell[i], cell[j]))
                     for i, j in ((1, 2), (2, 0), (0, 1)))


def _kind(symbols) -> str:
    counts: dict[str, int] = {}
    for s in symbols:
        counts[s] = counts.get(s, 0) + 1
    if counts.get("C") == 1 and counts.get("N") == 1:
        return "MA"
    if counts.get("C") == 1 and counts.get("N") == 2:
        return "FA"
    return "".join(f"{e}{n if n > 1 else ''}" for e, n in sorted(counts.items()))
