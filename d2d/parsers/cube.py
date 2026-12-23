"""
Volumetric files, and the planar average band alignment is done with.

A Gaussian cube is a header and a very long list of numbers on a regular grid:
CP2K writes the electrostatic potential as one (`-v_hartree-1_0.cube`), and so,
in their own way, do most other codes. Nothing here is CP2K-specific - the
format belongs to no code, so it stands on its own, like the '.xyz' and '.pdb'
of `parsers.structures`::

    parse("cube", "potential", {"cube": "run-v_hartree-1_0.cube"})
    parse("cube", "structure", {"cube": "run-ELECTRON_DENSITY-1_0.cube"})

What band alignment needs out of a potential cube is one curve - the potential
averaged over the plane perpendicular to the surface normal - and the cube is
the expensive way to get it: a converged slab is tens of millions of grid
points, a few hundred megabytes of text. So the file is read in blocks and the
average accumulated as it goes, the full grid is thrown away unless it was
asked for (`keep_grid=True`), and the curve can be kept::

    pot = parse("cube", "potential", {"cube": "run-v_hartree-1_0.cube"})
    write_profile(pot, "run.dat")            # a few kB instead of a few hundred MB
    pot = parse("cube", "potential", {"cube": "run.dat"})      # instant, later

That '.dat' is the format of the plot_hartree_cube.py scripts this replaces, so
projections written by those are read here unchanged.

Everything comes out canonical: potentials in eV (a cube writes atomic units),
distances in Angstrom (a cube writes Bohr).
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np

from ..core.electronic import ElectrostaticPotential
from ..core.elements import symbol_of
from ..core.structure import Structure
from ..core.units import convert

# What these files are usually called, for whatever wants to find one on its
# own (see workflows.detect). Only a file that says it is a potential is
# offered as one - a density cube and an ELF cube read exactly the same way,
# and neither is anything to align bands with - but `parse` reads whichever
# cube it is handed, whatever the file is called.
FILES = {
    # (a VASP LOCPOT is not a cube - another layout, eV and A - so it is not
    # offered here; it needs a reader of its own)
    "potential": {"cube": ("*v_hartree*.cube", "*v_hartree*.dat")},
    "structure": {"cube": "*.cube"},
}

# How much of the data section is turned into numbers at a time. The blocks are
# whole lines and a whole number of planes, so the running average never has to
# remember more than one partial plane.
_BLOCK_BYTES = 8 << 20

# What a number looks like, for the files whose columns do not separate. A cube
# is written in Fortran's E13.5, which is exactly wide enough for '-1.23456E-99'
# and one character short of '-1.23456E-260': a value that small runs into the
# column before it, and there is no whitespace left to split on. Rare - a real
# potential is a few Hartree - and cheap to survive, since this is only reached
# once splitting on whitespace has already failed.
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?")

_AXES = {"a": 0, "b": 1, "c": 2, "x": 0, "y": 1, "z": 2}


def axis_index(axis: int | str) -> int:
    """The axis a caller named, as an index: 2, 'c' and 'z' are all the third."""
    if isinstance(axis, str):
        try:
            return _AXES[axis.strip().lower()]
        except KeyError:
            raise ValueError(
                f"{axis!r} is not an axis; use 0/1/2, 'a'/'b'/'c' or 'x'/'y'/'z'"
            ) from None
    index = int(axis)
    if index not in (0, 1, 2):
        raise ValueError(f"a cell has three axes, so axis={axis} is not one")
    return index


# ------------------------------------------------------------------- readers


def read_cube(path: str | Path, *, axis: int | str = 2,
              keep_grid: bool = False, convert_units: bool = True) -> dict:
    """
    Parse a Gaussian cube file.

    Parameters
    ----------
    path
        The '.cube' file.
    axis
        Which cell vector the profile runs along - the surface normal of a
        slab, which is 'c' (2) as good as always. The average is taken over
        the plane the other two vectors span.
    keep_grid
        Keep the full (nx, ny, nz) array as well as the profile. Off by
        default: it is the whole file in memory, and nothing but a
        three-dimensional plot needs it.
    convert_units
        True (default) gives eV and Angstrom; False leaves the file's own
        Hartree and Bohr.

    Returns
    -------
    dict with keys
        'comment'     : (str, str)  the two header lines
        'shape'       : (nx, ny, nz)
        'voxel'       : (3, 3)      one grid step per row
        'origin'      : (3,)        where the grid starts
        'cell'        : (3, 3)      shape[i] * voxel[i], rows = A, B, C
        'numbers'     : (natoms,)   atomic numbers
        'charges'     : (natoms,)   the nuclear charge column
        'positions'   : (natoms, 3)
        'axis'        : int         the axis 'profile' runs along
        'coordinates' : (N,)        distance along it
        'profile'     : (N,)        the planar average
        'grid'        : (nx,ny,nz) or None
        'units'       : {'energy': ..., 'length': ...} as they came out
    """
    path = Path(path)
    axis = axis_index(axis)

    with path.open("r") as handle:
        comment = (handle.readline().rstrip("\n"), handle.readline().rstrip("\n"))

        header = handle.readline().split()
        if not header:
            raise ValueError(f"{path} is not a cube file: it has no atom count.")
        natoms = int(header[0])
        origin = np.array([float(v) for v in header[1:4]])

        counts, voxel = [], []
        for _ in range(3):
            row = handle.readline().split()
            counts.append(int(row[0]))
            voxel.append([float(v) for v in row[1:4]])
        counts = np.array(counts)
        voxel = np.array(voxel)

        # A cube says its units through the sign of the counts: positive is
        # Bohr, negative is Angstrom. CP2K writes Bohr.
        length_unit = "Bohr" if counts[0] > 0 else "Angstrom"
        shape = tuple(abs(int(n)) for n in counts)

        numbers, charges, positions = [], [], []
        for _ in range(abs(natoms)):
            row = handle.readline().split()
            numbers.append(int(row[0]))
            charges.append(float(row[1]))
            positions.append([float(v) for v in row[2:5]])

        profile, grid = _read_values(handle, shape, axis, keep_grid, path)

    if convert_units:
        voxel = convert(voxel, length_unit, "length")
        origin = convert(origin, length_unit, "length")
        positions = convert(positions, length_unit, "length")
        profile = convert(profile, "Hartree", "energy")
        if grid is not None:
            grid = convert(grid, "Hartree", "energy")
        units = {"energy": "eV", "length": "Angstrom"}
    else:
        positions = np.asarray(positions, dtype=float).reshape(-1, 3)
        units = {"energy": "Hartree", "length": length_unit}

    cell = voxel * np.array(shape)[:, None]
    return {
        "comment": comment,
        "shape": shape,
        "voxel": voxel,
        "origin": origin,
        "cell": cell,
        "numbers": np.array(numbers, dtype=int),
        "charges": np.array(charges, dtype=float),
        "positions": positions,
        "axis": axis,
        "coordinates": _coordinates(cell, axis, shape[axis]),
        "profile": profile,
        "grid": grid,
        "units": units,
    }


def _floats(text: str, path: Path) -> np.ndarray:
    """The numbers in a stretch of a cube's data section."""
    # numpy stops at the first token it cannot read and only warns (a
    # DeprecationWarning, a ValueError in later versions): either way the
    # values that ran together, or a Fortran 'D' exponent, go to the regex
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            return np.fromstring(text, dtype=np.float64, sep=" ")
    except (ValueError, DeprecationWarning):
        found = _NUMBER.findall(text)
        if not found:
            raise ValueError(
                f"{path} has something in its data section that is not a "
                f"number: {text.strip()[:60]!r}"
            ) from None
        return np.array([value.replace("D", "E").replace("d", "e")
                         for value in found], dtype=np.float64)


def _read_values(handle, shape, axis, keep_grid, path):
    """
    The data section of an open cube, as (profile, grid or None).

    A cube writes its values with the first axis slowest and the third
    fastest, so the third axis is a running average over `shape[2]`-long
    strides and needs nothing held in memory but the totals. The other two
    axes need the values in place, so those keep the grid whether or not the
    caller wanted it, and hand it back only if they did.
    """
    n = int(np.prod(shape))
    if axis != 2 or keep_grid:
        values = _floats(handle.read(), path)
        if len(values) != n:
            raise ValueError(
                f"{path} declares a {shape[0]}x{shape[1]}x{shape[2]} grid "
                f"({n} values) but holds {len(values)}"
            )
        grid = values.reshape(shape)
        others = tuple(i for i in range(3) if i != axis)
        return grid.mean(axis=others), (grid if keep_grid else None)

    # the common case: average along the third axis, one block at a time
    nz = shape[2]
    totals = np.zeros(nz)
    leftover = np.zeros(0)
    seen = 0
    while True:
        chunk = handle.read(_BLOCK_BYTES)
        if not chunk:
            break
        chunk += handle.readline()          # never split a number in half
        values = _floats(chunk, path)
        if leftover.size:
            values = np.concatenate([leftover, values])
        whole = (len(values) // nz) * nz
        leftover = values[whole:]
        if whole:
            totals += values[:whole].reshape(-1, nz).sum(axis=0)
            seen += whole

    if leftover.size or seen != n:
        raise ValueError(
            f"{path} declares a {shape[0]}x{shape[1]}x{shape[2]} grid "
            f"({n} values) but holds {seen + leftover.size}"
        )
    return totals / (shape[0] * shape[1]), None


def read_profile(path: str | Path) -> dict:
    """
    Parse a planar-average '.dat', as `write_profile` and the plot_hartree_cube
    scripts write it: an atom count, the grid shape, the voxel diagonal in
    Bohr, and then the profile in eV, one value per line.

    Returns the same keys as `read_cube` that a profile can carry; 'grid',
    'positions' and the rest of the atoms are not in the file and are absent.
    """
    path = Path(path)
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    if len(lines) < 4:
        raise ValueError(f"{path} is too short to be a planar-average file.")

    natoms = int(float(lines[0].split()[0]))
    shape = tuple(int(v) for v in lines[1].split()[:3])
    diagonal = np.array([float(v) for v in lines[2].split()[:3]])
    profile = np.array([float(line.split()[0]) for line in lines[3:]])

    axis = 2
    if len(profile) != shape[axis]:
        # the scripts only ever wrote the third axis, but be honest about it
        matching = [i for i, n in enumerate(shape) if n == len(profile)]
        if not matching:
            raise ValueError(
                f"{path} holds {len(profile)} values, which is none of the "
                f"{shape} the grid it names has"
            )
        axis = matching[0]

    voxel = np.diag(convert(diagonal, "Bohr", "length"))
    cell = voxel * np.array(shape)[:, None]
    return {
        "comment": (path.name, "planar average"),
        "shape": shape,
        "voxel": voxel,
        "cell": cell,
        "natoms": natoms,
        "axis": axis,
        "coordinates": _coordinates(cell, axis, len(profile)),
        "profile": profile,           # the file is already in eV
        "grid": None,
        "units": {"energy": "eV", "length": "Angstrom"},
    }


def write_profile(potential: ElectrostaticPotential, path: str | Path) -> Path:
    """
    Write a potential's planar average out as a '.dat', so a cube parsed once
    need not be parsed again: a few kB against the file's few hundred MB.

    The format is the one `read_profile` and the plot_hartree_cube scripts
    read - the voxel diagonal in Bohr, the profile in eV.
    """
    path = Path(path)
    shape = potential.shape or (1, 1, potential.n_points)
    cell = potential.cell
    if cell is None:
        cell = np.diag([1.0, 1.0, potential.height])
    diagonal = np.diag(cell) / np.array(shape) / convert(1.0, "Bohr", "length")

    natoms = 0
    if potential.structure is not None and potential.structure.positions is not None:
        natoms = len(potential.structure.positions)

    lines = [f"{natoms:d}",
             "{:d} {:d} {:d}".format(*shape),
             "{: 10.7f} {: 10.7f} {: 10.7f}".format(*diagonal)]
    lines += ["{: 8.5f}".format(value) for value in potential.profile]
    path.write_text("\n".join(lines) + "\n")
    return path


# --------------------------------------------------------- core data structures


def potential(cube, *, axis: int | str = 2, keep_grid: bool = False,
              convert_units: bool = True, name: str | None = None
              ) -> ElectrostaticPotential:
    """
    Build an ElectrostaticPotential out of a volumetric file.

    Files
    -----
    cube
        A Gaussian '.cube' - a CP2K '-v_hartree-1_0.cube', say - or a '.dat'
        planar average `write_profile` left behind earlier.

    Options
    -------
    axis
        The surface normal, the axis the profile runs along: 'c' (2) unless
        the slab was built the other way up.
    keep_grid
        Keep the whole three-dimensional array too. Cube files only, and only
        worth it for a three-dimensional plot.
    name
        What to call this one in a plot; the file's stem by default.
    """
    path = Path(cube)
    if path.suffix.lower() == ".dat":
        raw = read_profile(path)
        if not convert_units:
            raise ValueError(
                f"{path} is a planar average, which is written in eV and "
                f"Angstrom already; there are no native units to keep"
            )
        structure = None
    else:
        raw = read_cube(path, axis=axis, keep_grid=keep_grid,
                        convert_units=convert_units)
        structure = _structure_of(raw, path)

    return ElectrostaticPotential(
        profile=raw["profile"],
        coordinates=raw["coordinates"],
        axis=raw["axis"],
        cell=raw["cell"],
        shape=raw["shape"],
        grid=raw["grid"],
        structure=structure,
        name=name if name is not None else path.stem,
        metadata={"source": str(path), "comment": raw["comment"],
                  "units": "canonical" if convert_units else "native"},
    )


def structure(cube, *, convert_units: bool = True) -> Structure:
    """
    Build a Structure out of the atoms a cube carries in its header.

    Files
    -----
    cube
        Any Gaussian '.cube'; only its header is read, so this is quick even
        on a file the potential parser has to walk end to end.
    """
    path = Path(cube)
    raw = read_cube(path, keep_grid=False, convert_units=convert_units)
    return _structure_of(raw, path)


def _structure_of(raw: dict, path: Path) -> Structure | None:
    """The atoms of a parsed cube, as a Structure; None when it carries none."""
    if len(raw["numbers"]) == 0:
        return None
    return Structure(
        species=[symbol_of(int(z)) for z in raw["numbers"]],
        positions=raw["positions"],
        cell=raw["cell"],
        pbc=(True, True, True),
        arrays={"nuclear_charge": raw["charges"],
                "atomic_number": raw["numbers"]},
        metadata={"source": str(path), "format": "cube",
                  "comment": raw["comment"]},
    )


def _coordinates(cell: np.ndarray, axis: int, n: int) -> np.ndarray:
    """
    Where each point of the profile sits along `axis`.

    The plane averaged over is the one the other two vectors span, so the
    distance the profile runs over is `axis`'s component along that plane's
    normal - the same length for a sheared cell as for an upright one.
    """
    others = [i for i in range(3) if i != axis]
    normal = np.cross(cell[others[0]], cell[others[1]])
    norm = np.linalg.norm(normal)
    height = abs(float(cell[axis] @ (normal / norm))) if norm else 0.0
    return np.arange(n) * (height / n)
