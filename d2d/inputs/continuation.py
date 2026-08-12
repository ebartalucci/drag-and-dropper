"""
Carrying on from a run that has finished: its geometry into the next deck.

The other half of what this package does. `derive` says what the next run is -
a geometry optimisation, a single point - and this says where it starts from,
which after a dynamics is the structure the dynamics ended at::

    runs = derive.geo_opt(deck)                       # what to do
    runs = continue_from(runs, "runs/npt")            # where to start

The frame is written into the run folder as an '.xyz' or a '.pdb' and the
deck is pointed at it by name, so the folder holds the geometry it will use
and anyone can look at it before the job is queued. That is the whole of the
mechanism: no restart file to be stale, nothing that only CP2K can read, and
it works from a run of any code this library parses.

Which frame
-----------
The last one, usually - `which='last'`. A number takes that frame, a list
takes several (a run each), and 'average' asks the volume workflow for the
frames sitting at the run's average volume, which is what an NpT box should
be continued from rather than whichever structure it happened to stop on.

What is not carried
-------------------
The wavefunction, the thermostat, the step count. A continuation here starts
a new calculation from a geometry, which is what changing the run type means;
`derive.restart` is the one that carries a run on as itself.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from ..writers.structures import FORMATS, structure_text
from .derive import PATHS, Attachment, Run, apply, assign, level_name

# past the end of any trajectory: what counts the frames of a file without
# building a single one of them
_MANY = 10 ** 12

# The roles a parser gives the file the frames are in, best first. A '.cell'
# or a topology sits beside it and is not the thing to read frames from.
_POSITIONS = ("pos", "xyz", "pdb", "dcd", "mol2", "file")


def continue_from(
    runs,
    source,
    *,
    which="last",
    n: int = 1,
    name: str = "start",
    format: str = "xyz",
    coord_key: str | None = None,
    cell: bool = True,
    trajectory=None,
    positions=None,
) -> list[Run]:
    """
    Start these runs from a frame of a finished run.

    Parameters
    ----------
    runs
        What to start - what a recipe made. Each is given the geometry; a
        `which` naming several frames gives a run per frame.
    source
        The finished run: its folder, or the trajectory file itself.
    which, n
        Which frame: 'last', 'first', 'all', a frame number, a list of them,
        or 'average' for `n` frames at the average volume.
    name, format
        What the geometry is called in the run folder, and whether it is
        written as an 'xyz' or a 'pdb'.
    coord_key
        Where the deck says which file its coordinates are in. The usual
        &TOPOLOGY/COORD_FILE_NAME by default; a deck that reaches it through
        a variable takes '$PDBFILE' instead.
    cell
        Take the cell from the frame as well, when the frame has one and the
        deck gives its cell as &CELL/ABC. A deck whose cell comes from a file
        is left alone and told about in the run's notes.
    trajectory
        A run already parsed, when the reading is done elsewhere.
    positions
        Which file of that folder the frames come out of, when it holds more
        than one worth reading. The rest of the run is still read with it -
        see `frames_of`.

    Returns
    -------
    The runs, named for the frame they start from when there is more than one.
    """
    picked = frames_of(source, which, n=n, trajectory=trajectory,
                       positions=positions)
    if not picked:
        raise ValueError(f"no frame of {source} to start from")

    kind = (format or "xyz").strip().lower().lstrip(".")
    if kind not in FORMATS:
        raise ValueError(f"a frame is written as {' or '.join(FORMATS)}, "
                         f"not as {format!r}")
    filename = f"{Path(name).stem or 'start'}.{kind}"
    key = coord_key or PATHS["coord_file"]

    made = []
    for run in runs:
        for position, (number, frame) in enumerate(picked, start=1):
            made.append(_one(run, frame, number, position, len(picked),
                             filename, kind, key, cell, source))
    return made


def _one(run: Run, frame, number: int, position: int, total: int,
         filename: str, kind: str, key: str, cell: bool, source) -> Run:
    """One run, starting from one frame."""
    made = run.copy()
    if total > 1:
        made.name = "/".join(filter(None, [made.name,
                                           level_name(position, "frame", number)]))

    made.attach(Attachment(
        filename, text=structure_text(frame, kind),
        note=f"frame {number} of {Path(str(source)).name}",
    ))
    _assign_coordinates(made, key, filename, kind)
    if cell:
        _assign_cell(made, frame)
    made.changes.append(f"starts from frame {number} of {source}")
    return made


def _assign_coordinates(run: Run, key: str, filename: str, kind: str) -> None:
    """Point the deck at the geometry, and say which format it is in."""
    assign(run.deck, key, filename, run.changes, run.notes)
    # A deck told to read an xyz where it used to read a pdb reads nothing at
    # all unless it is told the format too.
    if not key.startswith("$"):
        apply(run.deck, PATHS["coord_format"], kind.upper(),
              run.changes, run.notes)


def _assign_cell(run: Run, frame) -> None:
    """
    Take the box the frame was in, when the deck spells its box out.

    Only when it does: a deck whose cell comes from a '.cell' file or from
    &CELL/A,B,C is saying where its box comes from, and writing an ABC beside
    that would be this library deciding which of the two CP2K should believe.
    """
    from ..core.structure import cell_parameters

    if getattr(frame, "cell", None) is None:
        return
    if PATHS["cell_abc"] not in run.deck:
        run.notes.append(
            "the frame's cell was not used: the deck has no &CELL/ABC to put "
            "it in, so its own cell is left as it is"
        )
        return

    a, b, c, alpha, beta, gamma = cell_parameters(frame.cell)
    apply(run.deck, PATHS["cell_abc"], f"{a:.8f} {b:.8f} {c:.8f}",
          run.changes, run.notes)
    if PATHS["cell_angles"] in run.deck:
        apply(run.deck, PATHS["cell_angles"],
              f"{alpha:.4f} {beta:.4f} {gamma:.4f}", run.changes, run.notes)


# --- which frames -----------------------------------------------------------

def frames_of(source, which="last", *, n: int = 1, trajectory=None,
              positions=None) -> list:
    """
    The frames a continuation starts from, as (frame number, Structure).

    A folder is read the way the rest of the library reads one - by asking
    `detect` what is in it and handing that to the code's own parser - so a
    frame comes back with everything the run said about it, including the box
    an NpT run keeps in a file of its own.

    `positions` names the file the frames themselves come out of, for a folder
    holding more than one worth reading. The rest of what `detect` found is
    kept, so naming the trajectory does not throw away the '.cell' beside it -
    which is the whole difference between continuing an NpT run in its own box
    and continuing it in the box the deck happened to say.

    Only the frames asked for are built. Taking the last frame of a long
    trajectory costs a pass over the file to count it and the parsing of one
    frame, rather than the memory to hold all of it.
    """
    if str(which).strip().lower() in ("average", "average_volume"):
        return _average(source, n)

    if trajectory is not None:
        wanted = _numbers(which, len(trajectory), n)
        return [(number, trajectory[number]) for number in wanted]

    source = Path(source).expanduser()
    if source.is_file():
        wanted = _numbers(which, count(source), n)
        return list(zip(wanted, _read(source, wanted)))

    candidate = _candidate(source)
    if positions:                   # a blank one is a field nobody filled in
        candidate = _reading(candidate, positions)
        if candidate is None:       # nothing of the folder to read it with
            wanted = _numbers(which, count(positions), n)
            return list(zip(wanted, _read(positions, wanted)))
    found = _positions_file(candidate)
    if found is None:                 # a saved run: read whole, or not at all
        run = candidate.load()
        wanted = _numbers(which, len(run), n)
        return [(number, run[number]) for number in wanted]

    wanted = _numbers(which, count(found), n)
    return [(number, _frame(candidate, number)) for number in wanted]


def count(path) -> int:
    """How many frames a file holds, without building any of them."""
    from ..parsers.structures import read_trajectory

    read = read_trajectory(path, start=_MANY)
    return int(read.metadata.get("n_frames_seen", 0))


def what_is_read(folder) -> str:
    """
    One line saying what a folder would be read as, for a window to show.

    'cp2k structure - npt-pos-1.xyz, npt-1.cell': the trajectory the frames
    come from and everything that is read with it. Empty when the folder holds
    nothing this library can read, which is the same as saying so.
    """
    try:
        return _candidate(Path(str(folder)).expanduser()).describe()
    except (LookupError, OSError):
        return ""


def trajectory_file(folder) -> Path | None:
    """
    The file a folder's frames are in, when there is one to read.

    Found by asking `detect` what the folder holds, so a CP2K '-pos-1.xyz', a
    LAMMPS '.dcd' and a plain '.pdb' are all found without anything here
    knowing their names.
    """
    try:
        return _positions_file(_candidate(Path(folder).expanduser()))
    except LookupError:
        return None


def _candidate(folder: Path):
    """What this folder can be read as, the best way first."""
    from ..workflows.detect import detect_one

    return detect_one(folder, "structure")


def _reading(candidate, path):
    """
    The same run, with the frames taken out of the file that was named.

    Everything else `detect` found is kept - the '.cell' of an NpT run, the
    topology a '.dcd' is meaningless without - because naming which of two
    trajectories to read says nothing about those. None when this way of
    reading the folder has no file of frames to replace, which is a saved run:
    then the named file is all there is to go on.
    """
    path = Path(str(path)).expanduser()
    for role in _POSITIONS:
        if role in candidate.files:
            taken = replace(candidate, files=dict(candidate.files))
            taken.files[role] = path
            return taken
    return None


def _positions_file(candidate) -> Path | None:
    """The file the frames themselves are in, when it is one that can be counted."""
    for role in _POSITIONS:
        path = candidate.files.get(role)
        if path is not None and Path(path).suffix.lower() in _READABLE:
            return Path(path)
    return None


def _frame(candidate, number: int):
    """One frame, built by the parser of the code that wrote it."""
    from ..parsers import parse

    return parse(candidate.software, "structure", candidate.files, index=number)


def _read(path, wanted: list):
    """The frames of one file, in a single pass over it."""
    from ..parsers.structures import read_trajectory

    if not wanted:
        return []
    first, last = min(wanted), max(wanted)
    read = read_trajectory(path, start=first, stop=last + 1)
    return [read[number - first] for number in wanted]


def _numbers(which, total: int, n: int) -> list[int]:
    """Which frames of a run of `total` frames are meant."""
    if total <= 0:
        raise ValueError("that run holds no frames to start from")

    if isinstance(which, (list, tuple, set)):
        return sorted({_number(one, total) for one in which})

    said = str(which).strip().lower()
    if said in ("last", "final", "end"):
        return [total - 1]
    if said in ("first", "start"):
        return [0]
    if said == "all":
        return list(range(total))
    if said == "every":                     # 'every' n-th frame
        return list(range(0, total, max(int(n), 1)))
    return [_number(which, total)]


def _number(value, total: int) -> int:
    """One frame number, counting from the end when it is negative."""
    try:
        number = int(str(value).strip())
    except ValueError:
        raise ValueError(
            f"{value!r} is not a frame: it is 'last', 'first', 'all', "
            f"'average', a frame number, or a list of them"
        ) from None

    if number < 0:
        number += total
    if not 0 <= number < total:
        raise ValueError(f"frame {value} is not in a run of {total} frames")
    return number


def _average(source, n: int) -> list:
    """The frames at the run's average volume, from the volume workflow."""
    from ..workflows.snapshots import average_volume_snapshots

    source = Path(source).expanduser()
    result = average_volume_snapshots(
        source if source.is_dir() else source.parent, n=n)
    numbers = result.values.get("frames") or list(range(len(result.frames)))
    return list(zip(numbers, result.frames))


# The formats that can be read a frame at a time. Anything else - a saved run
# of this library's own - is read whole by `_parsed`.
_READABLE = {".xyz", ".pdb", ".ent", ".mol2", ".dcd"}
