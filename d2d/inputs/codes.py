"""
The codes a deck can be written for, and what differs between them.

    code = codes.for_path("runs/300K/lammps.in")     # codes.CODES['lammps']
    deck = code.deck.read("runs/300K/lammps.in")
    runs = series.plan(deck, recipe="same", vary=axes, **code.plans())

Everything in this package that a code decides - which class reads its decks,
what its files are called, which recipes it has, where its saved blocks live,
how one of its runs is carried on from a finished one, which of its lines a
copy of somebody's run should not keep - is on one `Code` object, and there is
one of those per code. That is the whole point: the
Inputs tab is a form over `series.plan`, and a form that asks 'what is
different about this code?' in twenty places is a form that grows a third
branch the day a third code arrives.

Nothing here is a capability list or a plugin system. It is the constants the
window used to hold as module-level tuples, moved to where the code that owns
them is, so that adding a code is adding a file and one entry below.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import continuation, cp2k, derive, gromacs, gromacs_continuation
from . import gromacs_derive, lammps, lammps_continuation
from . import lammps_derive, launch, motion


@dataclass(frozen=True)
class Fix:
    """
    One line of a run that has to go, and how to comment it out.

    A deck and a launcher written for one folder carry a little of that folder
    with them: a sed that fills a template in, a section that restarts off a
    file which is not there. Copied into forty new folders those lines are
    wrong in all of them, and the answer is always the same - comment them
    out, leave them readable, change nothing else.

    Which lines those are is the code's business, so they are here rather than
    in the window: `where` says whether it is the deck or the launcher, and
    `do` is a function of that one thing - (deck) -> how many lines went, or
    (script text) -> the text and how many. A window shows a button per fix of
    whichever code is open and knows nothing else about them.
    """

    key: str
    label: str                      # what the button says
    hint: str                       # what it does, at length
    where: str                      # 'deck' or 'launcher'
    do: Callable
    done: str = ""                  # what a run says was done to it


@dataclass(frozen=True)
class Code:
    """One code: how its decks are read, named, changed and carried on."""

    key: str
    label: str

    # --- the deck itself
    deck: type                      # the Input class; `.read`, `.new`, `.from_text`
    paths: dict                     # the handful of places the recipes write to
    called: str = "main template"   # what one is called, in a sentence
    variables_called: str = "variables"

    # --- what its files look like, for a tree to filter and a click to open
    patterns: tuple = ()            # QDir name filters: ('*.inp', '*.inc')
    suffixes: tuple = ()            # the suffixes that make a file one
    prefixes: tuple = ()            # ... or the way its name starts: 'in.'
    file_filter: str = "All files (*)"     # for a file dialog

    # --- what the next runs are
    recipes: dict = field(default_factory=dict)
    offered: tuple = ()             # the ones the window puts in front of somebody
    make: Callable | None = None    # (recipe, deck, **options) -> [Run]

    # --- where a run starts, when it starts from one that has finished
    start: Callable | None = None   # (runs, source, **how) -> [Run]
    what_is_read: Callable | None = None    # (folder) -> one line about it
    starts_from: str = "frame"      # 'frame' of a trajectory, or a 'file'
    start_label: str = "Frames out of"
    start_hint: str = ""
    start_filter: str = "All files (*)"     # for a file dialog
    start_file_hint: str = ""

    # --- the blocks somebody keeps and includes again
    blocks: motion.Blocks = field(default_factory=motion.Blocks)
    block_of: Callable | None = None        # (deck) -> the text worth keeping
    block_option: str = ""          # which recipe option names one
    block_label: str = "block"

    # --- what a form shows before anything has been typed into it
    series_examples: str = ""
    system_variables: tuple = ()

    # --- the files one file drags along, when this code has such a thing
    brings_along: Callable | None = None     # (path) -> [Path]

    # --- what the launch script fills the deck in with, for a code whose
    # launchers do that: LAMMPS' '-var myfile system.data'
    launcher_variables: Callable | None = None   # (script text) -> {name: value}

    # --- the lines of somebody's deck or launcher that a copy of it should
    # not keep; a window offers one button each. See `Fix`.
    fixes: tuple = ()

    def launcher_values(self, text: str) -> dict:
        """
        What a launch script hands this code's decks, {name: value}.

        A LAMMPS script is templated by its run script - 'read_data ${myfile}'
        here, '-var myfile system.data' there - so a deck read on its own is
        waiting on values that are sitting in the file beside it. Codes whose
        launchers say nothing to the deck answer with nothing.
        """
        if self.launcher_variables is None or not text:
            return {}
        return self.launcher_variables(text)

    def extras_of(self, path) -> list:
        """
        What else has to go in the run folder when this file does.

        A GROMACS '.top' '#include's its position restraints, and a folder
        holding the topology without them is a folder grompp stops on. Most
        codes have no such thing and answer with nothing.
        """
        if self.brings_along is None:
            return []
        try:
            return list(self.brings_along(path))
        except OSError:
            return []

    def plans(self) -> dict:
        """The `series.plan` arguments that are this code's, as kwargs."""
        return {"make": self.make, "start": self.start,
                "launcher_variables": self.launcher_variables}

    def new(self, project: str = "project"):
        """An empty deck of this code's, to build on."""
        return self.deck.new(project=project)

    def recognises(self, path) -> bool:
        """
        Whether a file is one of this code's decks, by what it is called.

        By its name rather than by reading it: this is asked of every file in
        a tree as it is drawn, and a deck is named the way its code names one
        far more reliably than a half-written one can be recognised from its
        contents.
        """
        name = Path(str(path)).name
        return (name.lower().endswith(self.suffixes)
                or name.lower().startswith(self.prefixes))

    def coord_key(self) -> str:
        """Where this code's decks say which file the system is in."""
        return self.paths.get("coord_file", "")


# --- what a CP2K deck and its launcher carry over from the folder they were
# written in, and should not ------------------------------------------------

def _no_template_filling(text: str) -> tuple[str, int]:
    """A launcher that no longer seds a template into the deck it runs."""
    return launch.comment_calls(text, "fill_template")


def _no_ext_restart(deck) -> int:
    """A deck that no longer carries on off somebody else's .restart."""
    return deck.comment_out("EXT_RESTART")


CP2K_FIXES = (
    Fix(
        key="fill_template",
        label="Comment out fill_template",
        hint="the launcher fills its deck in on the way past - a sed from "
             "'energy.inp' into 'energy_run.inp' - and these folders already "
             "hold the finished deck. Left in, the call overwrites what was "
             "made here and the job stops on a template that was never copied "
             "in.\n\nThe lines that call it are commented out; the function "
             "itself, and everything else in the script, is left as it was "
             "written.",
        where="launcher",
        do=_no_template_filling,
        done="the fill_template calls commented out",
    ),
    Fix(
        key="ext_restart",
        label="Comment out &EXT_RESTART",
        hint="&EXT_RESTART carries a run on where it stopped, off the "
             "'.restart' the last one wrote - a file these folders have no "
             "copy of. A new run made out of the same deck is not that run, "
             "and restarting one is a job for the folder it is already in.\n\n"
             "The section is commented out rather than taken out, so it can "
             "be turned back on by hand. The wavefunction restart is left "
             "alone: picking the density up from a run next door saves the "
             "SCF and says nothing about where the geometry came from.",
        where="deck",
        do=_no_ext_restart,
        done="&EXT_RESTART commented out",
    ),
)


CP2K = Code(
    key="cp2k",
    label="CP2K",
    deck=cp2k.Input,
    paths=derive.PATHS,
    called="main template",
    variables_called="@SET variables",
    patterns=("*.inp", "*.inc", "*.restart"),
    suffixes=(".inp", ".inc", ".restart"),
    file_filter="CP2K input (*.inp *.inc *.restart);;All files (*)",
    recipes=derive.RECIPES,
    offered=("same", "run_type"),
    make=derive.make,
    start=continuation.continue_from,
    what_is_read=continuation.what_is_read,
    starts_from="frame",
    start_label="Frames out of",
    start_hint="the geometry a previous run ended at, written into the new "
               "folder and read by the new deck - dynamics into an "
               "optimisation, an optimisation into a single point",
    start_filter="Structures (*.xyz *.pdb *.ent *.mol2 *.dcd);;All files (*)",
    start_file_hint=
        "the file the geometry is taken out of, when the folder holds more "
        "than one worth reading: a trajectory to take a frame of, or the "
        "single structure a single point starts on. What is taken is written "
        "into every run folder and the deck pointed at it."
        "\n\nWith a folder named above, this only says which of its files the "
        "frames come from - the rest of the run is still read with it. On its "
        "own, it is all that is read."
        "\n\nA file that is not a structure - a topology, a wavefunction - is "
        "not this: add it under 'What goes in every run folder' and it is "
        "copied in untouched.",
    blocks=motion.MOTION,
    block_of=motion.block_of,
    block_option="motion",
    block_label="motion from",
    series_examples="\n".join([
        "MOTION/MD/TEMPERATURE = 300, 400, 500",
        "$PW_CUTOFF = 300, 400, 500, 600",
        "@file $PDBFILE = a.pdb, b.pdb",
    ]),
    system_variables=("PDBFILE", "COORD", "STRUCTURE", "XYZFILE", "SYSTEM"),
    fixes=CP2K_FIXES,
)

LAMMPS = Code(
    key="lammps",
    label="LAMMPS",
    deck=lammps.Input,
    paths=lammps_derive.PATHS,
    called="script",
    variables_called="variables",
    # 'in.setup' and 'in.FAPbI3' are as much a LAMMPS input as 'lammps.in' is,
    # so the name is matched from either end
    patterns=("*.in", "in.*", "*.lmp", "*.lammps"),
    suffixes=(".in", ".lmp", ".lammps"),
    prefixes=("in.",),
    file_filter="LAMMPS input (*.in in.* *.lmp);;All files (*)",
    recipes=lammps_derive.RECIPES,
    offered=("same", "swap_include"),
    make=lammps_derive.make,
    start=lammps_continuation.continue_from,
    what_is_read=lammps_continuation.what_is_read,
    starts_from="file",
    start_label="Carry on from",
    start_hint="the system the previous run wrote when it finished - its "
               "'write_data' file - copied into the new folder and read by "
               "the new script. A LAMMPS data file is the whole system, "
               "chemistry and box included, which is why it is taken whole "
               "rather than as a frame of the trajectory",
    start_filter="LAMMPS data (*.data *.lmp *.restart restart.*);;"
                 "All files (*)",
    start_file_hint=
        "which file of that folder to carry on from, when it holds more than "
        "one worth taking - which it usually does, because the system a run "
        "started from is sitting there beside the one it wrote. Left blank, "
        "the newest is taken and the run's notes say which."
        "\n\nIt is a data file or a restart, not a trajectory: LAMMPS reads a "
        "whole system - the atom types, the charges, the bonds, the box - and "
        "a frame of a '.dcd' holds none of that."
        "\n\nA file that is not the system - a force field, a potential - is "
        "not this: add it under 'What goes in every run folder' and it is "
        "copied in untouched.",
    blocks=motion.Blocks("lammps", (".in", ".inc", ".lmp"), saved=".in"),
    block_of=lammps_derive.block_of,
    block_option="block",
    block_label="block",
    series_examples="\n".join([
        "$temp = 300, 400, 500",
        "timestep[${dt}] = 0.5, 0.25",
        "@file read_data = alpha.data, delta.data",
    ]),
    system_variables=lammps_derive.SYSTEM_VARIABLES,
    launcher_variables=lammps_derive.launcher_variables,
)

GROMACS = Code(
    key="gromacs",
    label="GROMACS",
    deck=gromacs.Input,
    paths=gromacs_derive.PATHS,
    called="mdp",
    variables_called="define flags, and what is waiting",
    patterns=("*.mdp",),
    suffixes=(".mdp",),
    file_filter="GROMACS parameters (*.mdp);;All files (*)",
    recipes=gromacs_derive.RECIPES,
    offered=("same", "run_type"),
    make=gromacs_derive.make,
    start=gromacs_continuation.continue_from,
    what_is_read=gromacs_continuation.what_is_read,
    starts_from="file",
    start_label="Carry on from",
    start_hint="the structure the previous run ended on, and the checkpoint "
               "beside it, copied into the new folder. An .mdp names no "
               "system - grompp does, in the launch script - so what lands "
               "here is picked up by the 'grompp -c … -t …' line in it",
    start_filter="GROMACS structures (*.gro *.pdb *.cpt *.g96);;All files (*)",
    start_file_hint=
        "which file of that folder to carry on from, when it holds more than "
        "one worth taking - which it usually does, because the structure a "
        "run started from is sitting there beside the one it ended on. Left "
        "blank, the newest is taken and the run's notes say which."
        "\n\nThe checkpoint of the same name comes with it, because that is "
        "what carries the velocities, the thermostat and the step count "
        "across."
        "\n\nA file that is not the system - a topology, an index - is not "
        "this: add it under 'What goes in every run folder', where a '.top' "
        "brings the '.itp's it includes along.",
    blocks=motion.Blocks("gromacs", (".mdp",), saved=".mdp"),
    block_of=gromacs_derive.block_of,
    block_option="settings",
    block_label="settings from",
    series_examples="\n".join([
        "ref_t = 300, 310, 320",
        "nsteps = 500000, 5000000",
        "@file = systems/a.gro, systems/b.gro",
    ]),
    # an .mdp has no name for its system, so there is no variable to guess at;
    # what would be one is a placeholder somebody's own script fills in
    system_variables=(),
    brings_along=gromacs_derive.brings_along,
)

CODES = {code.key: code for code in (CP2K, LAMMPS, GROMACS)}

DEFAULT = "cp2k"


def get(key) -> Code:
    """One code by name; `CODES` is what there is."""
    try:
        return CODES[str(key).strip().lower()]
    except KeyError:
        raise KeyError(f"no code called {key!r}; there is "
                       f"{', '.join(CODES)}") from None


def for_path(path) -> Code | None:
    """
    Which code's deck a file is, or None when it is nobody's.

    What lets one click in a file tree open a CP2K deck as a CP2K deck and a
    LAMMPS script as a LAMMPS script, without anybody having to say first
    which of them they are looking for.
    """
    for code in CODES.values():
        if code.recognises(path):
            return code
    return None


def patterns() -> list[str]:
    """Every code's deck names at once, for a tree showing all of them."""
    found: list[str] = []
    for code in CODES.values():
        found += [pattern for pattern in code.patterns if pattern not in found]
    return found
