"""
Carrying a LAMMPS run on: the restart point the last one wrote.

    runs = lammps_derive.same(deck)                    # what to do
    runs = continue_from(runs, "runs/01.equilibrate")  # where to start

The LAMMPS answer to the same question `inputs.continuation` answers for CP2K,
and a different answer on purpose.

Why not a frame
---------------
CP2K reads coordinates out of an '.xyz' or a '.pdb', so continuing a CP2K run
means taking a frame of its trajectory and writing it into the next folder.
LAMMPS does not: it reads a data file, and a data file is not coordinates but
the whole system - the atom types, the charges, the bonds, the box, the
molecule each atom is in. None of that is in the '.dcd' the run dumped, so a
frame written out of the trajectory would be a system with its chemistry
missing, and LAMMPS would either refuse it or, worse, read it as something
else.

What a finished run does leave behind is exactly the right thing: the
`write_data` at the end of it, which is the system as it stood when the run
stopped, in a file the next run reads with no conversion at all. So a
continuation here is a file, copied into the run folder and named in the
script. Nothing is converted, nothing is guessed, and the run folder holds the
system it will actually run.

Which file
----------
The newest of the folder's data and restart files, unless one is named. A
folder usually holds two - the one the run started from and the one it wrote -
and the newer is the one it wrote. Whichever it picks is said in the run's
notes and shown in the folder before anything is written, because 'the newest'
is a guess about somebody's filenames and should be visible as one.
"""
from __future__ import annotations

from pathlib import Path

from .derive import Attachment, Run, assign
from .lammps_derive import PATHS, RESTARTS


def continue_from(
    runs,
    source,
    *,
    positions=None,
    coord_key: str | None = None,
    **_rest,
) -> list[Run]:
    """
    Start these runs from the restart point a finished run wrote.

    Parameters
    ----------
    runs
        What to start - what a recipe made. Each is given the same file.
    source
        The finished run: its folder, or the data file itself.
    positions
        Which file of that folder to take, when it holds more than one worth
        taking. The same field the CP2K side uses to name a trajectory, which
        is why it is called that.
    coord_key
        Where the script says which file its system is in: `read_data` by
        default, or a '$variable' for a script that reaches it through one.

    Returns
    -------
    The runs, each holding the file and pointing at it by name.

    Anything else `plan` passes - which frame, what format to write it as - is
    taken and ignored: those are questions about a trajectory, and this reads
    a file rather than a trajectory.
    """
    found = restart_of(source, positions)
    if found is None:
        raise ValueError(
            f"there is nothing in {source} to start from: a finished LAMMPS "
            f"run leaves a data file behind, and this folder holds none. "
            f"Name the file itself if it is called something unexpected."
        )

    key = coord_key or PATHS["coord_file"]
    made = []
    for run in runs:
        one = run.copy()
        one.attach(Attachment(found.name, source=found,
                              note=f"the system, out of {_said(source)}"))
        _point(one, key, found.name)
        one.changes.append(f"starts from {found.name} of {_said(source)}")
        made.append(one)
    return made


def _point(run: Run, key: str, filename: str) -> None:
    """
    Name the file in the script, keeping the rest of what the command says.

    `read_data` carries options behind its file name - 'extra/bond/types 2' -
    and a run that lost those is a run that will not start, so the deck's own
    `point_at` is used where there is one and the general `assign` only for a
    variable or a deck that has no such thing.
    """
    if not key.startswith("$") and hasattr(run.deck, "point_at"):
        try:
            run.deck.point_at(key, filename)
        except (KeyError, ValueError) as exc:
            run.notes.append(f"{key}: {str(exc).splitlines()[0]}")
            return
        run.changes.append(f"{key} = {filename}")
        return

    assign(run.deck, key, filename, run.changes, run.notes)
    if key.startswith("$"):
        run.notes.append(
            f"the system is named through {key}; a '-var {key[1:]} ...' in the "
            f"run script would override it, so take that out or point "
            f"'{PATHS['coord_file']}' at the file instead"
        )


# --- which file -------------------------------------------------------------

def restart_of(source, named=None) -> Path | None:
    """
    The file a run folder is carried on from, or None when it holds none.

    A file given as `source`, or named as `named`, is taken as it is - naming
    one is the way to be sure. Otherwise the folder is looked through for the
    data and restart files LAMMPS writes and the newest is taken.
    """
    if named:
        path = Path(str(named)).expanduser()
        if path.is_file():
            return path
        folder = Path(str(source)).expanduser()
        beside = folder / path.name if folder.is_dir() else None
        if beside is not None and beside.is_file():
            return beside
        return None

    path = Path(str(source)).expanduser()
    if path.is_file():
        return path
    found = candidates(path)
    return found[0] if found else None


def candidates(folder) -> list[Path]:
    """
    Every restart point a folder holds, the likeliest first.

    Newest first within a kind, and the kinds in the order of `RESTARTS`: what
    `write_data` wrote is a whole system anyone can read, and a binary restart
    is the same thing in a form only LAMMPS can, so the first is offered
    first.
    """
    folder = Path(str(folder)).expanduser()
    if not folder.is_dir():
        return []

    found: list[Path] = []
    for rank, pattern in enumerate(RESTARTS):
        matched = [path for path in folder.glob(pattern)
                   if path.is_file() and path not in found]
        found += sorted(matched, key=lambda path: -_when(path))
    return found


def what_is_read(folder) -> str:
    """
    One line saying what a folder would be carried on from, for a window.

    'equil_struct.data, and 2 more' - the file that would be taken, and how
    many others were in the running, so that a folder holding both the system
    a run started from and the one it wrote says so before anything is
    written.
    """
    try:
        found = candidates(folder)
    except OSError:
        return ""
    if not found:
        return ""
    more = len(found) - 1
    return found[0].name + (f", and {more} more to choose from" if more else "")


def _when(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _said(source) -> str:
    """What to call the run something came out of, in a note."""
    path = Path(str(source))
    return path.name or str(path)
