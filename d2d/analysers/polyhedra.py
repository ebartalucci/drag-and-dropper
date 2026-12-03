"""
Analyser: coordination polyhedra

Which atoms sit around which: the halides around every metal of a
metal-halide framework, the PbI6 octahedra of a perovskite, the SnBr4
tetrahedra of a 0D salt, or any other centre and the ligands within a
distance of it::

    polyhedra = coordination_polyhedra(structure)            # metals and halides
    polyhedra = coordination_polyhedra(structure, centers=["Pb"],
                                       vertices=["I", "Br"], cutoff=3.6)
    for p in polyhedra:
        p.center, p.vertices, p.positions, p.n

A centre keeps whatever it has within `cutoff`, so an octahedron that lost a
halide (five, four left) is still found, as what it is. Nothing is completed
or idealised: this is what the structure holds.

With `nearest=6` a centre keeps instead its six closest vertices, however
long the bond, as long as they are within `cutoff` (then only a reach). That
is the octahedron of a strongly off-centred metal - Sn(II), Ge(II), whose
lone pair pushes one to three bonds past 4 Angstrom - which a fixed cutoff
cuts down to three or four corners. It is what the framework descriptors use.

With a cell the distances are taken across the boundaries, and the positions
of the vertices are those of the periodic image next to the centre, so a
polyhedron sitting on a face of the box comes out whole rather than split in
two. A structure with no cell is taken as it is.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.elements import guess_symbol

HALIDES = ("F", "Cl", "Br", "I")

# The metals a halide framework is usually built on: the B site of a halide
# perovskite and its lower-dimensional relatives, and the usual dopants.
METALS = ("Pb", "Sn", "Ge", "Bi", "Sb", "Ag", "Au", "In", "Tl", "Cu", "Mn",
          "Cd", "Zn", "Hg", "Ti", "Zr", "Hf", "Te", "Pd", "Pt", "Fe", "Co",
          "Ni", "Cr", "Eu", "Yb", "Ga", "Al", "Sc", "Y", "Nb", "Mo", "W")

DEFAULT_CUTOFF = 3.8      # Angstrom; Pb-I is ~3.2, the next halide is past 5
NEAREST_REACH = 6.0       # Angstrom; how far `nearest` looks: past the longest
                          # Sn-I of an off-centred octahedron (~5.3), short of
                          # the next halide of a perovskite (~7)


@dataclass
class Polyhedron:
    """One centre and the atoms around it."""

    center: int               # index of the centre atom
    vertices: list[int]       # indices of the atoms around it, nearest first
    positions: np.ndarray     # (n, 3) where they are, next to the centre
    distances: np.ndarray     # (n,) how far each one is, Angstrom

    @property
    def n(self) -> int:
        """The coordination number."""
        return len(self.vertices)


def coordination_polyhedra(
    structure,
    centers=None,
    vertices=None,
    cutoff: float = DEFAULT_CUTOFF,
    min_vertices: int = 3,
    nearest: int | None = None,
) -> list[Polyhedron]:
    """
    The polyhedra of `structure`: every centre and what is within `cutoff`.

    Parameters
    ----------
    structure
        A core Structure, with positions and something to name the atoms by.
    centers, vertices
        The elements at the centre and at the corners, as symbols ('Pb') or a
        list of them. None takes every metal of `METALS` and every halide the
        structure holds, which is a metal-halide framework.
    cutoff
        Largest centre-vertex distance, Angstrom.
    min_vertices
        Fewest vertices a polyhedron is kept with; three is the fewest that
        enclose anything.
    nearest
        Keep at most this many vertices per centre, the closest ones within
        `cutoff`; None keeps all within `cutoff`.
    """
    if structure.positions is None:
        raise ValueError("this structure has no positions to find polyhedra in")

    symbols = _symbols(structure)
    middle = _indices(symbols, centers, METALS)
    corner = _indices(symbols, vertices, HALIDES)
    if not len(middle) or not len(corner):
        return []

    positions = structure.positions
    cell = structure.cell
    inverse = np.linalg.inv(cell) if cell is not None else None
    # in a cell narrower than twice the cutoff one atom is a corner several
    # times over, through several images: the nearest image alone would give
    # the PbI3 of a cubic unit cell three iodides rather than six
    shifts = _images(cell, cutoff)
    corners = np.repeat(corner, len(shifts))

    found = []
    for start in range(0, len(middle), 256):      # a slab at a time, for memory
        chunk = middle[start:start + 256]
        offsets = positions[corner][None, :, :] - positions[chunk][:, None, :]
        if inverse is not None:                     # the nearest periodic image
            fractional = offsets @ inverse
            offsets = (fractional - np.round(fractional)) @ cell
            if len(shifts) > 1:                     # and the ones around it
                offsets = (offsets[:, :, None, :] + (shifts @ cell)[None, None]
                           ).reshape(len(chunk), -1, 3)
        lengths = np.sqrt(np.einsum("ijk,ijk->ij", offsets, offsets))

        # every (centre, vertex) pair within reach, centre by centre and
        # nearest first, then cut where the centre changes
        within = (lengths <= cutoff) & (lengths > 1e-8)
        rows, cols = np.nonzero(within)
        order = np.lexsort((lengths[rows, cols], rows))
        rows, cols = rows[order], cols[order]
        cuts = np.flatnonzero(np.diff(rows)) + 1
        for row_of, near in zip(np.split(rows, cuts), np.split(cols, cuts)):
            if len(near) < min_vertices:
                continue
            if nearest is not None:
                near = near[:nearest]
            row = row_of[0]
            center = int(chunk[row])
            found.append(Polyhedron(
                center=center,
                vertices=corners[near].tolist(),
                positions=positions[center] + offsets[row, near],
                distances=lengths[row, near],
            ))
    return found


def _images(cell, cutoff) -> np.ndarray:
    """
    The cell shifts to look through: the nearest image alone when the cell
    is at least twice the cutoff across, else every neighbouring one too.
    """
    if cell is None:
        return np.zeros((1, 3))
    volume = abs(np.linalg.det(cell))
    widths = [volume / np.linalg.norm(np.cross(cell[i], cell[j]))
              for i, j in ((1, 2), (2, 0), (0, 1))]
    if min(widths) >= 2 * cutoff:
        return np.zeros((1, 3))
    reach = [int(np.ceil(cutoff / width)) for width in widths]
    return np.array([(i, j, k)
                     for i in range(-reach[0], reach[0] + 1)
                     for j in range(-reach[1], reach[1] + 1)
                     for k in range(-reach[2], reach[2] + 1)], dtype=float)


def coordination_summary(polyhedra) -> dict[int, int]:
    """How many polyhedra there are of each coordination number."""
    counts: dict[int, int] = {}
    for polyhedron in polyhedra:
        counts[polyhedron.n] = counts.get(polyhedron.n, 0) + 1
    return dict(sorted(counts.items()))


def _symbols(structure) -> list[str | None]:
    """A chemical symbol per atom: the species, else what the names say."""
    if structure.species is not None:
        return [s if isinstance(s, str) else None for s in structure.species]
    names = structure.labels or []
    return [guess_symbol(name) for name in names] or [None] * structure.n_atoms


def _indices(symbols, wanted, default) -> np.ndarray:
    """The atoms whose element is one of `wanted` (or of `default`)."""
    if wanted is None:
        wanted = default
    elif isinstance(wanted, str):
        wanted = wanted.replace(",", " ").split()
    keep = {str(name).strip().lower() for name in wanted if str(name).strip()}
    return np.array([i for i, s in enumerate(symbols)
                     if s is not None and s.lower() in keep], dtype=int)


# --- the shape of a polyhedron ------------------------------------------


def hull_faces(points: np.ndarray):
    """
    The faces of the convex hull of a handful of points, as triangles.

    A polyhedron has a few corners, so every plane through three of them is
    tried at once: the ones with every other corner on the same side are
    faces. All the corners lying on one such plane make one face, which is
    then fanned into triangles, so a square face is two triangles, not four
    overlapping. Corners all in one plane (a square of four halides around
    its metal) are a flat polygon, given both ways round so that it shows
    from either side.

    Returns (triangles, edges): index triplets wound counter-clockwise seen
    from outside, and the pairs of corners each edge of a face joins.
    """
    n = len(points)
    if n < 3:
        return [], []
    size = np.linalg.norm(points - points.mean(axis=0), axis=1).max()
    # tight: a frame of a run is in general position, and a crystal
    # structure that is not puts its coplanar corners exactly in one plane
    tolerance = 1e-3 * size if size > 0 else 1e-6

    triplets = _triplets(n)
    a, b, c = (points[triplets[:, m]] for m in range(3))
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    real = lengths > 1e-3 * size * size                # not three in a line
    normals[real] /= lengths[real, None]
    side = normals @ points.T - np.einsum("ij,ij->i", normals, a)[:, None]
    above = (side > tolerance).any(axis=1)
    below = (side < -tolerance).any(axis=1)

    flat = real & ~above & ~below
    if flat.any():                                     # everything in a plane
        row = np.flatnonzero(flat)[0]
        return _flat(points, list(range(n)), normals[row])

    triangles, sides = [], {}
    seen = set()
    for row in np.flatnonzero(real & ~(above & below)):
        normal = -normals[row] if above[row] else normals[row]   # outwards
        on = np.flatnonzero(np.abs(side[row]) <= tolerance)
        key = on.tobytes()
        if key in seen:
            continue
        seen.add(key)
        if len(on) == 3:                               # the usual: a triangle
            i, j, k = triplets[row]
            ring = [i, j, k] if not above[row] else [i, k, j]
        else:
            ring = _around(points, on.tolist(), normal)
        ring = [int(i) for i in ring]
        triangles += [(ring[0], ring[m], ring[m + 1]) for m in range(1, len(ring) - 1)]
        for p, q in zip(ring, ring[1:] + ring[:1]):
            sides.setdefault((min(p, q), max(p, q)), []).append(normal)

    # an edge between two faces that are all but one plane - the diagonal of
    # a square face a frame of a run has bent a little - is not drawn
    edges = [edge for edge, normals in sides.items()
             if len(normals) != 2 or normals[0] @ normals[1] < 0.97]
    return triangles, sorted(edges)


_TRIPLETS: dict[int, np.ndarray] = {}


def _triplets(n: int) -> np.ndarray:
    """Every choice of three of `n` points, as rows of indices."""
    if n not in _TRIPLETS:
        from itertools import combinations
        _TRIPLETS[n] = np.array(list(combinations(range(n), 3)), dtype=int)
    return _TRIPLETS[n]


def _flat(points, on, normal):
    """A polygon in one plane, fanned both ways round."""
    if 0 in on and len(on) > 3:
        # the centre in the middle of its ligands is not on the outline
        ring = _around(points, [i for i in on if i != 0], normal)
    else:
        ring = _around(points, on, normal)
    if len(ring) < 3:
        return [], []
    front = [(ring[0], ring[m], ring[m + 1]) for m in range(1, len(ring) - 1)]
    back = [(a, c, b) for a, b, c in front]
    edges = sorted({tuple(sorted((a, b))) for a, b in zip(ring, ring[1:] + ring[:1])})
    return front + back, edges


def _around(points, on, normal) -> list[int]:
    """The points `on` one face, in turn round it, counter-clockwise about `normal`."""
    middle = points[on].mean(axis=0)
    first = points[on[0]] - middle
    if np.linalg.norm(first) < 1e-9 and len(on) > 1:
        first = points[on[1]] - middle
    first = first - (first @ normal) * normal
    first = first / (np.linalg.norm(first) or 1.0)
    second = np.cross(normal, first)
    angles = [np.arctan2((points[i] - middle) @ second, (points[i] - middle) @ first)
              for i in on]
    ring = [on[i] for i in np.argsort(angles)]
    # a point inside the outline (the centre, on a face of its own polyhedron)
    # is dropped: the face is the outline
    return [i for i in ring if not _inside(points, ring, i, normal)]


def _inside(points, ring, index, normal) -> bool:
    """Whether a point of a face lies inside the outline of the rest of it."""
    others = [i for i in ring if i != index]
    if len(others) < 3:
        return False
    p = points[index]
    for a, b in zip(others, others[1:] + others[:1]):
        if np.cross(points[b] - points[a], p - points[a]) @ normal < 1e-6:
            return False
    return True


def polyhedron_volume(points: np.ndarray) -> float:
    """
    The volume enclosed by a handful of points, Angstrom^3; 0 when flat.

    The convex hull's faces, each a tetrahedron with the middle of the points.
    """
    points = np.asarray(points, dtype=float)
    triangles, _ = hull_faces(points)
    if not triangles:
        return 0.0
    middle = points.mean(axis=0)
    total = 0.0
    for i, j, k in triangles:
        total += np.dot(points[i] - middle,
                        np.cross(points[j] - middle, points[k] - middle))
    # a flat polygon is given both ways round, so it adds up to nothing
    return abs(total) / 6.0
