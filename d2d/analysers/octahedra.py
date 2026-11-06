"""
Analyser: the octahedra of a metal-halide framework, in numbers.

Built on `coordination_polyhedra`: every metal and the halides around it,
then what a paper about a perovskite reports of them::

    found = framework_descriptors(trajectory)          # or one Structure
    found.series()["angle_variance"]                   # sigma^2, frame by frame
    found.frames[0].tilt                               # (m, 3) degrees
    found.frames[0].dimensionality                     # 3, 2, 1 or 0
    found.as_thermodynamics()                          # for the equilibration check

Per octahedron, in every frame:

    bond_length_distortion   Delta d = <((d_i - <d>) / <d>)^2>, dimensionless
    angle_variance           sigma^2 = sum_cis (theta - 90)^2 / 11, deg^2
    quadratic_elongation     <lambda> = <(d_i / d_0)^2>, d_0 the centre-corner
                             distance of the regular octahedron of the same
                             volume (Robinson, Gibbs & Ribbe, 1971)
    off_centering            how far the metal sits from the middle of its
                             halides, Angstrom
    octahedron_volume        Angstrom^3
    mean_bond                <M-X>, Angstrom
    tilt                     the rotation of the octahedron about each of the
                             three framework axes, degrees (see below)
    tilt_angle               its total rotation, degrees

and between octahedra:

    bridge angles            M-X-M at every corner two octahedra share, 180
                             for a straight link
    sharing                  how many links share a corner, an edge, a face
    dimensionality           how many independent directions the network of
                             shared halides runs through the crystal: 3 for a
                             3D perovskite, 2 for a layered one, 0 for
                             isolated octahedra
    layer_normal             for a 2D framework, the normal to its layers;
                             the tilt is then also split into the rotation
                             about it (in_plane_rotation) and the tilt out of
                             the plane (out_of_plane_tilt)

The tilts are rotations from a reference orientation, found from the
structure itself: the mean orientation of all its octahedra. Neighbouring
octahedra of a corner-sharing framework turn in opposite senses, so the mean
is the untilted parent and each octahedron's rotation from it is its tilt -
which works whatever the supercell, a 45-degree sqrt2 x sqrt2 one included.
The axes are then named after the cell vector each lies closest to, so a
tilt about 'c' is about the c axis. For a trajectory the reference of the
first frame is kept for all, so a tilt keeps its sign along the run.

Only octahedra (six corners) get a sigma^2, a lambda, a volume and a tilt; one
with a halide missing keeps its Delta d and off-centring, and NaN for the rest.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .polyhedra import DEFAULT_CUTOFF, coordination_polyhedra

# per-octahedron quantity -> (what it is called on a plot, its unit)
QUANTITIES = {
    "bond_length_distortion": ("Δd", ""),
    "angle_variance": ("σ²", "deg²"),
    "quadratic_elongation": ("⟨λ⟩", ""),
    "off_centering": ("off-centring", "Å"),
    "octahedron_volume": ("octahedron volume", "Å³"),
    "mean_bond": ("⟨M–X⟩", "Å"),
    "tilt_angle": ("tilt", "°"),
    "in_plane_rotation": ("in-plane rotation", "°"),
    "out_of_plane_tilt": ("out-of-plane tilt", "°"),
}
# per-frame quantity -> (label, unit), on top of the means of the above
FRAME_QUANTITIES = {
    "bridge_angle": ("M–X–M", "°"),
    "octahedral_fraction": ("six-fold fraction", ""),
    "dimensionality": ("dimensionality", ""),
}


@dataclass
class FrameDescriptors:
    """The octahedra of one frame, one entry per polyhedron found."""

    centers: np.ndarray                     # (m,) index of each metal
    n: np.ndarray                           # (m,) how many halides it has
    bond_length_distortion: np.ndarray
    angle_variance: np.ndarray
    quadratic_elongation: np.ndarray
    off_centering: np.ndarray
    octahedron_volume: np.ndarray
    mean_bond: np.ndarray
    tilt: np.ndarray                        # (m, 3) about the framework axes
    tilt_angle: np.ndarray
    links: list = field(default_factory=list)   # (i, j, shift, shared atoms)
    bridge_angles: np.ndarray = field(default_factory=lambda: np.zeros(0))
    sharing: dict = field(default_factory=dict)
    dimensionality: int = 0
    periodic: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    layer_normal: np.ndarray | None = None
    in_plane_rotation: np.ndarray | None = None
    out_of_plane_tilt: np.ndarray | None = None
    n_atoms: int = 0

    @property
    def m(self) -> int:
        return len(self.centers)

    def per_atom(self, name: str) -> np.ndarray:
        """`name` on the metal of each polyhedron, NaN on every other atom."""
        values = getattr(self, name)
        if values is None:
            raise KeyError(f"{name} is not worked out for this frame")
        out = np.full(self.n_atoms, np.nan)
        out[self.centers] = values
        return out


@dataclass
class FrameworkDescriptors:
    """The descriptors of every frame, and the axes the tilts are about."""

    frames: list[FrameDescriptors]
    axes: np.ndarray | None                 # (3, 3) rows: the framework axes
    axis_names: tuple = ("a", "b", "c")
    time: np.ndarray | None = None
    step: np.ndarray | None = None

    def series(self) -> dict[str, np.ndarray]:
        """Per-frame means: over the octahedra, or over the links."""
        out = {}
        for name in QUANTITIES:
            values = [getattr(f, name) for f in self.frames]
            if any(v is None for v in values):
                continue
            out[name] = np.array([_mean(v) for v in values])
        out["bridge_angle"] = np.array([_mean(f.bridge_angles) for f in self.frames])
        out["octahedral_fraction"] = np.array(
            [np.mean(f.n == 6) if f.m else np.nan for f in self.frames])
        out["dimensionality"] = np.array([f.dimensionality for f in self.frames],
                                         dtype=float)
        for k, axis in enumerate(self.axis_names):
            out[f"tilt_{axis}"] = np.array(
                [_mean(np.abs(f.tilt[:, k])) if f.m else np.nan for f in self.frames])
        return out

    def as_thermodynamics(self):
        """
        The per-frame series as a Thermodynamics: what the equilibration
        check, the side plot and the snapshot picker take, so a distortion or
        a tilt can be checked for having settled like a temperature can.
        """
        from ..core.thermodynamics import Thermodynamics

        series = self.series()
        units = {name: unit for name, (_, unit) in {**QUANTITIES,
                                                    **FRAME_QUANTITIES}.items()}
        units.update({f"tilt_{a}": "°" for a in self.axis_names})
        n = len(self.frames)
        return Thermodynamics(
            step=self.step if self.step is not None else np.arange(n),
            time=self.time,
            extra=series,
            units={name: units.get(name, "") for name in series},
            metadata={"source": "framework descriptors"},
        )

    @property
    def summary(self) -> str:
        """What a frame looks like, and how the run varies, in a few lines."""
        if not self.frames:
            return "no octahedra"
        first = self.frames[0]
        counts = ", ".join(f"{v} {k}" for k, v in first.sharing.items() if v)
        lines = [
            f"{first.m} polyhedra, {int(np.sum(first.n == 6))} of them octahedra",
            f"framework: {first.dimensionality}D"
            + (f", {counts}-sharing links" if counts else ", no shared halides"),
        ]
        series = self.series()
        for name in ("bond_length_distortion", "angle_variance",
                     "quadratic_elongation", "tilt_angle", "bridge_angle",
                     "off_centering"):
            values = series.get(name)
            if values is None or not np.isfinite(values).any():
                continue
            label, unit = {**QUANTITIES, **FRAME_QUANTITIES}[name]
            scale = 1e4 if name == "bond_length_distortion" else 1.0
            text = f"{np.nanmean(values) * scale:.4g}"
            if len(values) > 1:
                text += f" ± {np.nanstd(values) * scale:.2g}"
            unit = "×10⁻⁴" if scale != 1 else unit
            lines.append(f"{label:<14} {text} {unit}".rstrip())
        return "\n".join(lines)


def framework_descriptors(data, centers=None, vertices=None,
                          cutoff: float = DEFAULT_CUTOFF,
                          axes=None) -> FrameworkDescriptors:
    """
    The descriptors of a Structure, or of every frame of a Trajectory.

    centers, vertices, cutoff
        As `coordination_polyhedra` takes them: the metals and the halides by
        default, within 3.8 Angstrom.
    axes
        The reference the tilts are measured from, as three row vectors;
        None finds it from the structure (see the module docstring).
    """
    frames = list(data.frames) if hasattr(data, "frames") else [data]
    found, reference = [], None if axes is None else _orthonormal(np.asarray(axes, float))
    for structure in frames:
        polyhedra = coordination_polyhedra(structure, centers, vertices, cutoff)
        if reference is None:
            reference = _reference_axes(structure, polyhedra)
        found.append(_frame(structure, polyhedra, reference))

    names = ("a", "b", "c")
    return FrameworkDescriptors(
        frames=found, axes=reference, axis_names=names,
        time=_per_frame(frames, "time"), step=_per_frame(frames, "step"),
    )


# --- one frame ----------------------------------------------------------------


def _frame(structure, polyhedra, reference) -> FrameDescriptors:
    m = len(polyhedra)
    n = np.array([p.n for p in polyhedra], dtype=int)
    nan = np.full(m, np.nan)
    out = dict(
        bond_length_distortion=nan.copy(), angle_variance=nan.copy(),
        quadratic_elongation=nan.copy(), off_centering=nan.copy(),
        octahedron_volume=nan.copy(), mean_bond=nan.copy(),
        tilt=np.full((m, 3), np.nan), tilt_angle=nan.copy(),
    )
    for i, p in enumerate(polyhedra):                   # any coordination
        d = p.distances
        out["mean_bond"][i] = d.mean()
        out["bond_length_distortion"][i] = np.mean(((d - d.mean()) / d.mean()) ** 2)
        out["off_centering"][i] = np.linalg.norm(
            p.positions.mean(axis=0) - structure.positions[p.center])

    six = np.flatnonzero(n == 6)
    if len(six):
        rel = np.stack([polyhedra[i].positions - structure.positions[polyhedra[i].center]
                        for i in six])                  # (k, 6, 3)
        lengths = np.linalg.norm(rel, axis=2)
        units = rel / lengths[..., None]
        cos = np.einsum("kid,kjd->kij", units, units)
        iu = np.triu_indices(6, 1)
        angles = np.degrees(np.arccos(np.clip(cos[:, iu[0], iu[1]], -1, 1)))
        cis = np.sort(angles, axis=1)[:, :12]           # the 3 trans are ~180
        out["angle_variance"][six] = np.sum((cis - 90.0) ** 2, axis=1) / 11.0

        pairs = _trans_pairs(cos)                       # (k, 3, 2) or -1
        ok = (pairs >= 0).all(axis=(1, 2))
        volume = np.full(len(six), np.nan)
        volume[ok] = _octahedron_volumes(rel[ok], pairs[ok])
        out["octahedron_volume"][six] = volume
        d0 = np.cbrt(3.0 * volume / 4.0)                # regular octahedron
        out["quadratic_elongation"][six] = np.mean(
            (lengths / d0[:, None]) ** 2, axis=1)

        if reference is not None:
            tilt, total = _tilts(units, reference)
            out["tilt"][six] = tilt
            out["tilt_angle"][six] = total

    links, bridges, sharing, periodic = _connectivity(structure, polyhedra)
    frame = FrameDescriptors(
        centers=np.array([p.center for p in polyhedra], dtype=int), n=n,
        links=links, bridge_angles=bridges, sharing=sharing,
        dimensionality=int(len(periodic)), periodic=periodic,
        n_atoms=structure.n_atoms, **out,
    )
    if frame.dimensionality == 2 and structure.cell is not None:
        normal = np.cross(periodic[0], periodic[1])
        normal /= np.linalg.norm(normal)
        frame.layer_normal = normal
        if reference is not None:
            vectors = frame.tilt @ reference            # rotation vectors, xyz
            along = vectors @ normal
            frame.in_plane_rotation = np.abs(along)
            frame.out_of_plane_tilt = np.linalg.norm(
                vectors - along[:, None] * normal, axis=1)
    return frame


def _trans_pairs(cos: np.ndarray) -> np.ndarray:
    """
    For each octahedron, its three opposite pairs of corners, as indices;
    -1 where the corners do not pair up (an octahedron too far gone).
    """
    k = len(cos)
    partner = np.argmin(cos, axis=2)                    # (k, 6)
    pairs = np.full((k, 3, 2), -1, dtype=int)
    for i in range(k):
        seen, found = set(), []
        for a in range(6):
            b = partner[i, a]
            if partner[i, b] != a or cos[i, a, b] > -0.5:
                break
            if a not in seen:
                found.append((a, b))
                seen.update((a, b))
        if len(found) == 3:
            pairs[i] = found
    return pairs


def _octahedron_volumes(rel, pairs) -> np.ndarray:
    """Volumes from the 8 faces an octahedron's opposite pairs make."""
    middle = rel.mean(axis=1, keepdims=True)
    points = rel - middle
    total = np.zeros(len(rel))
    rows = np.arange(len(rel))
    for sa in (0, 1):
        for sb in (0, 1):
            for sc in (0, 1):
                a = points[rows, pairs[:, 0, sa]]
                b = points[rows, pairs[:, 1, sb]]
                c = points[rows, pairs[:, 2, sc]]
                total += np.abs(np.einsum("kd,kd->k", a, np.cross(b, c)))
    return total / 6.0


# --- tilts -----------------------------------------------------------------------


def _directions(units: np.ndarray, reference: np.ndarray):
    """
    Each octahedron's three axes, matched to the reference axes: (k, 3, 3),
    row m being the axis of the octahedron closest to reference axis m,
    pointing the same way. NaN where the corners cannot be matched.
    """
    ideal = np.vstack([reference, -reference])          # +a +b +c -a -b -c
    k = len(units)
    axes = np.full((k, 3, 3), np.nan)
    for i in range(k):
        dots = units[i] @ ideal.T                       # (6 corners, 6 ideal)
        taken_c, taken_i, match = set(), set(), {}
        for flat in np.argsort(-dots, axis=None):
            c, d = divmod(int(flat), 6)
            if c in taken_c or d in taken_i:
                continue
            match[d] = c
            taken_c.add(c)
            taken_i.add(d)
        if min(dots[match[d], d] for d in range(6)) < 0.5:   # > 60 degrees off
            continue
        for m in range(3):
            v = units[i, match[m]] - units[i, match[m + 3]]
            axes[i, m] = v / np.linalg.norm(v)
    return axes


def _tilts(units: np.ndarray, reference: np.ndarray):
    """The rotation of each octahedron from the reference, about its axes."""
    axes = _directions(units, reference)
    ok = np.flatnonzero(np.isfinite(axes).all(axis=(1, 2)))
    tilt = np.full((len(units), 3), np.nan)
    total = np.full(len(units), np.nan)
    if not len(ok):
        return tilt, total
    # R with R @ ref_m = axis_m, for every octahedron at once (Kabsch)
    u, _, vt = np.linalg.svd(np.swapaxes(axes[ok], 1, 2) @ reference)
    flip = np.sign(np.linalg.det(u @ vt))
    u[:, :, 2] *= np.where(flip == 0, 1, flip)[:, None]
    rotations = u @ vt
    vectors = np.stack([_rotation_vector(r) for r in rotations])
    tilt[ok] = np.degrees(vectors @ reference.T)
    total[ok] = np.degrees(np.linalg.norm(vectors, axis=1))
    return tilt, total


def _reference_axes(structure, polyhedra) -> np.ndarray | None:
    """
    The untilted orientation: the mean of every octahedron's own axes,
    matched to one another, and named after the cell vectors they are along.
    """
    rel = [p.positions - structure.positions[p.center]
           for p in polyhedra if p.n == 6]
    if not rel:
        return None
    units = np.stack(rel)
    units /= np.linalg.norm(units, axis=2, keepdims=True)
    cos = np.einsum("kid,kjd->kij", units, units)
    pairs = _trans_pairs(cos)
    ok = np.flatnonzero((pairs >= 0).all(axis=(1, 2)))
    if not len(ok):
        return None
    first = ok[0]
    start = np.array([units[first, a] - units[first, b] for a, b in pairs[first]])
    reference = _orthonormal(start)
    for _ in range(3):                                  # settle on the mean
        axes = _directions(units, reference)
        good = np.isfinite(axes).all(axis=(1, 2))
        if not good.any():
            break
        reference = _orthonormal(axes[good].sum(axis=0))

    if structure.cell is not None:                      # call them a, b, c
        cell = structure.cell / np.linalg.norm(structure.cell, axis=1, keepdims=True)
        order, used = [], set()
        for vector in cell:
            dots = np.abs(reference @ vector)
            best = next(i for i in np.argsort(-dots) if i not in used)
            used.add(best)
            order.append(best)
        reference = reference[order]
        signs = np.sign(np.einsum("ij,ij->i", reference, cell))
        reference *= np.where(signs == 0, 1, signs)[:, None]
        if np.linalg.det(reference) < 0:                # stay right-handed
            reference[2] *= -1
    return reference


def _orthonormal(matrix: np.ndarray) -> np.ndarray:
    """The rotation (det +1) closest to `matrix` (rows kept as rows)."""
    u, _, vt = np.linalg.svd(matrix)
    d = np.sign(np.linalg.det(u @ vt)) or 1.0
    return u @ np.diag([1.0, 1.0, d]) @ vt


def _rotation_vector(rotation: np.ndarray) -> np.ndarray:
    """Axis times angle (radians) of a rotation matrix acting on columns."""
    angle = np.arccos(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))
    if angle < 1e-9:
        return np.zeros(3)
    skew = np.array([rotation[2, 1] - rotation[1, 2],
                     rotation[0, 2] - rotation[2, 0],
                     rotation[1, 0] - rotation[0, 1]])
    if np.pi - angle < 1e-6:                            # half a turn
        axis = np.sqrt(np.clip((np.diag(rotation) + 1.0) / 2.0, 0, None))
        return axis * angle
    return skew / (2.0 * np.sin(angle)) * angle


# --- between octahedra -----------------------------------------------------------


def _connectivity(structure, polyhedra):
    """
    Which octahedra share halides, how many, and how far the network runs.

    Two polyhedra share an atom when the same halide is a corner of both; the
    copy of the second that meets the first is the one shifted by the cell
    vectors that take its corner onto the first's. Links are (i, j, shift,
    shared atoms), each once.
    """
    cell = structure.cell
    inverse = np.linalg.inv(cell) if cell is not None else None
    corners: dict[int, list] = {}
    for i, p in enumerate(polyhedra):
        for atom, position in zip(p.vertices, p.positions):
            corners.setdefault(atom, []).append((i, position))

    shared: dict[tuple, list] = {}
    for atom, holders in corners.items():
        for x in range(len(holders)):
            for y in range(x + 1, len(holders)):
                (i, pi), (j, pj) = holders[x], holders[y]
                shift = (np.round((pi - pj) @ inverse).astype(int)
                         if inverse is not None else np.zeros(3, int))
                if i == j and not shift.any():
                    continue                            # the same corner twice
                key = _link_key(i, j, shift)
                shared.setdefault(key, []).append((atom, pi, pj))

    links, arms = [], []
    sharing = {"corner": 0, "edge": 0, "face": 0}
    names = {1: "corner", 2: "edge", 3: "face"}
    for (i, j, shift), atoms in shared.items():
        links.append((i, j, np.array(shift), tuple(a for a, _, _ in atoms)))
        kind = names.get(len(atoms))
        if kind:
            sharing[kind] += 1
        if len(atoms) == 1:                             # a corner: M-X-M
            _, pi, pj = atoms[0]
            ci = structure.positions[polyhedra[i].center]
            cj = structure.positions[polyhedra[j].center] + (pi - pj)
            arms.append((ci - pi, cj - pi))
    if arms:
        u, v = np.array(arms).transpose(1, 0, 2)
        cos = np.einsum("kd,kd->k", u, v) / (np.linalg.norm(u, axis=1)
                                             * np.linalg.norm(v, axis=1))
        bridges = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    else:
        bridges = np.zeros(0)

    periodic = _periodic_directions(len(polyhedra), links, cell)
    return links, bridges, sharing, periodic


def _link_key(i, j, shift):
    """One key for the link i -> j + shift and for its reverse."""
    shift = tuple(int(s) for s in shift)
    if (j, tuple(-s for s in shift)) < (i, shift) if i == j else j < i:
        return (j, i, tuple(-s for s in shift))
    return (i, j, shift)


def _periodic_directions(m, links, cell) -> np.ndarray:
    """
    The independent lattice directions the network of links runs along.

    Every polyhedron is placed in the cell it is reached in, walking the
    links; a link that closes a loop onto another copy of a polyhedron
    already placed is a direction the network repeats along.
    """
    if cell is None or not links:
        return np.zeros((0, 3))
    neighbours: dict[int, list] = {}
    for i, j, shift, _ in links:
        neighbours.setdefault(i, []).append((j, shift))
        neighbours.setdefault(j, []).append((i, -shift))

    where: dict[int, np.ndarray] = {}
    loops = []
    for start in range(m):
        if start in where:
            continue
        where[start] = np.zeros(3, int)
        queue = [start]
        while queue:
            i = queue.pop()
            for j, shift in neighbours.get(i, []):
                # a shared corner sits at P_i = P_j + shift: i's copy at
                # where[i] meets the copy of j shifted by `shift` from it
                at = where[i] + shift
                if j not in where:
                    where[j] = at
                    queue.append(j)
                elif (at != where[j]).any():
                    loops.append(at - where[j])
    if not loops:
        return np.zeros((0, 3))
    loops = np.array(loops)
    rank = np.linalg.matrix_rank(loops.astype(float))
    basis, kept = [], np.zeros((0, 3))
    for vector in loops:                                # an independent set
        trial = np.vstack([kept, vector])
        if np.linalg.matrix_rank(trial.astype(float)) > len(kept):
            kept = trial
            basis.append(vector)
        if len(basis) == rank:
            break
    return np.array(basis, dtype=float) @ cell


# --- helpers ---------------------------------------------------------------------


def _mean(values) -> float:
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if len(finite) else np.nan


def _per_frame(frames, name):
    values = [frame.info.get(name) for frame in frames]
    if any(v is None for v in values):
        return None
    return np.asarray(values, dtype=float)
