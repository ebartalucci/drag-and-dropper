"""
Entry point of the writing layer.

`save` is the mirror of `parse`: where that turns the files a code wrote into
a core data structure, this turns a core data structure into a file of our
own, which `parse("d2d", ...)` reads straight back::

    save(trajectory, "run.d2d.npz")
    save(thermo, project_folder)          # into <project>/.d2d/
    parse("d2d", "trajectory", {"file": "run.d2d.npz"})

Which writer runs is decided by what it is given, not by what it is told: a
Trajectory is written as a trajectory, and there is nothing to name. `write`
is there for the caller that would rather say it out loud.
"""
from __future__ import annotations

from pathlib import Path

from ..core.atomic_orbitals import AtomicOrbitals
from ..core.structure import Structure
from ..core.thermodynamics import Thermodynamics
from ..core.trajectory import Trajectory
from . import mlff, saved, structures

# core data structure -> the function that writes one. Adding a structure
# means writing that function and adding one line here, as in PARSERS.
WRITERS = {
    "structure": saved.structure,
    "trajectory": saved.trajectory,
    "thermodynamics": saved.thermodynamics,
    "atomic_orbitals": saved.atomic_orbitals,
}

# what a thing is -> what it is called. First match wins, so a subclass of one
# of these is written as the thing it is a kind of.
_KINDS = (
    (Trajectory, "trajectory"),
    (Structure, "structure"),
    (Thermodynamics, "thermodynamics"),
    (AtomicOrbitals, "atomic_orbitals"),
)


# file format -> what writes one, for the formats that are not ours. The '.d2d'
# archive holds any core data structure; these two hold a structure, and are
# how a snapshot leaves this library for another program.
ELSEWHERE = {
    "xyz": structures.write_xyz,
    "pdb": structures.write_pdb,
    # training sets: never picked from a file name (a '.xyz' stays an xyz),
    # only when asked for with format='mace' / 'deepmd'
    "mace": mlff.write_mace,
    "deepmd": mlff.write_deepmd,
}


def save(data, path, format: str | None = None) -> Path:
    """
    Write a core data structure out, and say where it went.

    Parameters
    ----------
    data
        A Structure, Trajectory, Thermodynamics or AtomicOrbitals.
    path
        Where to write it. A file is written where it is named; a folder is
        taken as a project to save into, and the run lands in its '.d2d'
        folder under the name of the file it came from.
    format
        'd2d' (the default), 'xyz', 'pdb', 'mace' or 'deepmd'. Worked out from the name when it
        is not said: 'frame.xyz' is an xyz, anything else the '.d2d.npz' that
        `parse("d2d", ...)` reads back.

    Returns
    -------
    The path actually written.
    """
    kind = (format or Path(path).suffix.lstrip(".")).strip().lower()
    if kind in ELSEWHERE:
        return ELSEWHERE[kind](data, path)
    if format and kind not in ("d2d", "npz"):
        raise ValueError(
            f"nothing writes a {format!r}; there is 'd2d', "
            f"{', '.join(repr(name) for name in ELSEWHERE)}"
        )
    return WRITERS[kind_of(data)](data, path)


def write(data, path, structure: str) -> Path:
    """
    Write `data` as `structure`, for a caller that would rather say which.

    `save` works this out on its own; this is for something holding a
    structure it built itself, of a type the registry does not know.
    """
    key = structure.strip().lower()
    if key not in WRITERS:
        raise LookupError(
            f"nothing writes a {structure!r}; there is a writer for "
            f"{', '.join(sorted(WRITERS))}"
        )
    return WRITERS[key](data, path)


def kind_of(data) -> str:
    """Which core data structure this is, by name."""
    for kind, name in _KINDS:
        if isinstance(data, kind):
            return name
    raise TypeError(
        f"a {type(data).__name__} is not a core data structure this can "
        f"write; it writes {', '.join(sorted(WRITERS))}"
    )


def available() -> list[str]:
    """The core data structures that can be written."""
    return sorted(WRITERS)
