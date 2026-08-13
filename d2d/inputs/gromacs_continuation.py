"""
Carrying a GROMACS run on: the structure the last one ended on.

    runs = gromacs_derive.same(deck)                 # what to do
    runs = continue_from(runs, "runs/02.npt")        # where to start

The GROMACS answer to the question `inputs.continuation` answers for CP2K, and
the same answer `inputs.lammps_continuation` gives: a file, copied whole.

Why a file
----------
Because an '.mdp' names no structure. GROMACS is told what to run on the
grompp command line - `grompp -f md.mdp -c npt.gro -t npt.cpt -p topol.top` -
so there is nothing in the deck to point at, and writing a frame out of the
trajectory would put a file in the folder that nothing asks for.

What a finished run does leave is exactly what the next one is given: the
'.gro' it ended on, and the '.cpt' beside it. So a continuation here copies
both into the run folder, under the names they had, and the `grompp -c ... -t
...` already in somebody's launch script picks them up.

Both, when both are there
-------------------------
The '.gro' is the geometry and the '.cpt' is the state - the velocities, the
thermostat, the barostat, the step count. `grompp -t` is what carries the
second across, and an em → nvt → npt → md chain is that line four times. The
checkpoint that goes with the structure is the one whose name matches it,
because `mdrun -deffnm npt` writes 'npt.gro' and 'npt.cpt' together.

What is not carried
-------------------
Anything in the '.mdp'. `gen_vel`, `continuation` and `tinit` say what to do
with the state that arrives, and they are choices about the run rather than
about where it starts - so they are left as they are, and a file whose
`gen_vel` would throw the checkpoint's velocities away is said in the run's
notes rather than quietly changed.
"""
from __future__ import annotations

from pathlib import Path

from .derive import Attachment, Run, assign
from .gromacs_derive import CHECKPOINTS, PATHS, RESTARTS

# a '_prev.cpt' is the checkpoint before the last one, which mdrun keeps so
# that a crash mid-write leaves something readable. It is the older of two and
# is never the one meant when the other is there.
_OLDER = "_prev.cpt"


def continue_from(
    runs,
    source,
    *,
    positions=None,
    coord_key: str | None = None,
    **_rest,
) -> list[Run]:
    """
    Start these runs from the structure a finished run ended on.

    Parameters
    ----------
    runs
        What to start - what a recipe made. Each is given the same files.
    source
        The finished run: its folder, or the structure itself.
    positions
        Which file of that folder to take, when it holds more than one worth
        taking. The same field the CP2K side uses to name a trajectory.
    coord_key
        Where the deck says which file its system is in. Empty for GROMACS,
        because an '.mdp' does not say - so nothing is written into the deck
        unless a placeholder of your own is named here, and the run's notes
        say that the launcher names the file.

    Returns
    -------
    The runs, each holding the structure and, when there is one, the
    checkpoint that goes with it.

    Which frame, and what format to write it as, are taken and ignored: those
    are questions about a trajectory, and this copies a file.
    """
    found = structure_of(source, positions)
    if found is None:
        raise ValueError(
            f"there is nothing in {source} to start from: a finished GROMACS "
            f"run leaves a '.gro' behind, and this folder holds none. Name "
            f"the file itself if it is called something unexpected."
        )
    # a structure that was asked for by name takes only the checkpoint of its
    # own name: naming one means meaning that one, and pairing it with some
    # other run's state would start this geometry in a state that was never
    # its own
    state = checkpoint_of(found, or_newest=not positions)

    key = (coord_key or PATHS["coord_file"]).strip()
    made = []
    for run in runs:
        one = run.copy()
        one.attach(Attachment(found.name, source=found,
                              note=f"the system, out of {_said(source)}"))
        if state is not None:
            one.attach(Attachment(state.name, source=state,
                                  note="the state it stopped in"))
        _point(one, key, found, state)
        _warn_about_velocities(one, state)
        made.append(one)
    return made


def _point(run: Run, key: str, found: Path, state: Path | None) -> None:
    """
    Say in the run what has arrived, and how it gets used.

    An '.mdp' names no file, so with no key there is nothing to write and the
    note is the whole of what can be said - which is worth saying, because a
    folder holding a '.gro' that the launcher does not name is a folder that
    runs the old system without complaining.
    """
    took = found.name + (f" and {state.name}" if state is not None else "")
    run.changes.append(f"starts from {took}")

    if not key:
        run.notes.append(
            f"the .mdp names no structure, so the launch script is what picks "
            f"{found.name} up: 'grompp -c {found.name}"
            + (f" -t {state.name}" if state is not None else "")
            + "'. Check that the line in it says this file."
        )
        return
    assign(run.deck, key, found.name, run.changes, run.notes)


def _warn_about_velocities(run: Run, state: Path | None) -> None:
    """
    Say when the deck would throw away the state that has just been copied in.

    'gen_vel = yes' makes fresh velocities, which is right at the start of an
    equilibration and wrong after it: the checkpoint carried the thermostat
    and the barostat across and this discards them. It is said rather than
    changed, because which of the two is meant is a choice about the run.
    """
    if state is None:
        return
    try:
        said = str(run.deck.get(PATHS["gen_vel"], "")).strip().lower()
    except (KeyError, ValueError):
        return
    if said in ("yes", "true", "on"):
        run.notes.append(
            f"{PATHS['gen_vel']} = {said}, so velocities are made fresh and "
            f"{state.name}'s are thrown away. Set it to 'no' (and "
            f"{PATHS['continuation']} = yes) to carry the state on."
        )


# --- which files ------------------------------------------------------------

def structure_of(source, named=None) -> Path | None:
    """
    The structure a run folder is carried on from, or None when it holds none.

    A file given as `source`, or named as `named`, is taken as it is - naming
    one is the way to be sure. Otherwise the folder is looked through and the
    newest structure taken.
    """
    if named:
        path = Path(str(named)).expanduser()
        if path.is_file():
            return path
        folder = Path(str(source)).expanduser()
        beside = folder / path.name if folder.is_dir() else None
        return beside if beside is not None and beside.is_file() else None

    path = Path(str(source)).expanduser()
    if path.is_file():
        return path
    found = candidates(path)
    return found[0] if found else None


def checkpoint_of(structure: Path, or_newest: bool = True) -> Path | None:
    """
    The checkpoint that goes with a structure, when one is beside it.

    Its own name first - `mdrun -deffnm npt` writes 'npt.gro' and 'npt.cpt'
    together, and taking some other run's checkpoint would start the next run
    in a state that never belonged to this geometry.

    `or_newest` allows the newest in the folder when there is no such file,
    which is what the 'confout.gro' and 'state.cpt' of a run without -deffnm
    need. It is off for a structure somebody named, where the pairing is a
    guess and the naming said it should not be one.
    """
    structure = Path(structure)
    matching = structure.with_suffix(".cpt")
    if matching.is_file():
        return matching
    if not or_newest:
        return None

    found = [path for path in _matching(structure.parent, CHECKPOINTS)
             if not path.name.endswith(_OLDER)]
    return found[0] if found else None


def candidates(folder) -> list[Path]:
    """
    Every structure a folder holds, the likeliest first.

    'confout.gro' before anything else, because that is the name mdrun uses
    when it is not told another; then the rest, newest first, since a run
    leaves the file it wrote later than the one it was given.
    """
    return _matching(Path(str(folder)).expanduser(), RESTARTS)


def what_is_read(folder) -> str:
    """
    One line saying what a folder would be carried on from, for a window.

    'npt.gro + npt.cpt, and 2 more to choose from' - what would be taken, and
    how many others were in the running, so that a folder holding both the
    structure a run started from and the one it wrote says so before anything
    is written.
    """
    try:
        found = candidates(folder)
    except OSError:
        return ""
    if not found:
        return ""

    state = checkpoint_of(found[0])
    said = found[0].name + (f" + {state.name}" if state is not None else "")
    more = len(found) - 1
    return said + (f", and {more} more to choose from" if more else "")


def _matching(folder: Path, patterns) -> list[Path]:
    """The files of a folder matching these globs, in the order asked for."""
    if not folder.is_dir():
        return []

    found: list[Path] = []
    for pattern in patterns:
        matched = [path for path in folder.glob(pattern)
                   if path.is_file() and path not in found]
        found += sorted(matched, key=lambda path: -_when(path))
    return found


def _when(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _said(source) -> str:
    """What to call the run something came out of, in a note."""
    path = Path(str(source))
    return path.name or str(path)
