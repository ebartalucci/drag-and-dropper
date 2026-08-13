"""
Input decks: what a run is asked to do, as against what it produced.

The other half of `d2d.parsers`. Where that reads what a code wrote, this
reads and writes what a code is given - the deck that is edited to make the
next run out of the last one::

    from d2d.inputs import cp2k

    deck = cp2k.Input.read("energy.inp")
    deck["GLOBAL/RUN_TYPE"] = "ENERGY"
    deck.write("runs/sp/energy.inp")

Nothing here validates or knows any keywords: a deck is text with a shape,
and what the words in it mean belongs to the code that reads it. That is what
lets a deck written for another CP2K version, half-filled by somebody's
launcher, or split across .inc files be read at all.

Making a set of runs out of one deck
------------------------------------
    cp2k          the deck itself: read it, change one thing, write it back
    derive        what the next run is - a single point, a geometry
                  optimisation, dynamics - as recipes over a deck
    series        the same run several times over, a folder per thing varied
    continuation  where a run starts: a frame of one that has finished
    launch        the script that queues it, copied in beside the deck -
                  and read, because half of a templated deck lives in it
    motion        the &MOTION blocks somebody keeps, named and used again

`series.plan` is all of them at once, which is what the window drives::

    runs = series.plan(deck,
                       recipe="geo_opt",
                       start_from="runs/npt", which="last",
                       vary="MOTION/MD/TEMPERATURE = 300, 400, 500",
                       script="energy.bash")
    for run in runs:
        run.write("runs")

More than one code
------------------
The middle of that pipeline - what varies, the files that go in every folder,
the launcher, the folders themselves - is the same work whichever code wrote
the deck. Only the two ends differ, so only the two ends are per code::

    lammps                 the script itself, read the same way a deck is
    lammps_derive          what the next LAMMPS run is
    lammps_continuation    where it starts: the system the last one wrote
    gromacs                the '.mdp', read the same way again
    gromacs_derive         what the next GROMACS run is
    gromacs_continuation   where it starts: the structure and the checkpoint
    codes                  the pair of them per code, and everything else
                           that differs - down to which lines of somebody's
                           deck and launcher a copy should not keep - on one
                           object each

    code = codes.get("lammps")
    deck = code.deck.read("equil/lammps.in")
    runs = series.plan(deck, vary="$temp = 300, 400", **code.plans())
"""
from . import (codes, continuation, cp2k, derive, gromacs,
               gromacs_continuation, gromacs_derive, lammps,
               lammps_continuation, lammps_derive, launch, motion, series)
from .codes import CODES, Code, Fix
from .continuation import continue_from, frames_of
from .cp2k import Input
from .derive import RECIPES, Attachment, Recipe, Run, available, make, transforms
from .errors import AmbiguousPath, InputError
from .series import Axis, attach_files, expand, parse_axes, plan, tidy, to_axes

__all__ = [
    "cp2k", "derive", "series", "continuation", "launch", "motion",
    "lammps", "lammps_derive", "lammps_continuation",
    "gromacs", "gromacs_derive", "gromacs_continuation", "codes",
    "Input", "InputError", "AmbiguousPath", "Code", "CODES", "Fix",
    "make", "available", "transforms", "RECIPES", "Recipe", "Run", "Attachment",
    "Axis", "parse_axes", "to_axes", "expand", "plan", "attach_files", "tidy",
    "continue_from", "frames_of",
]
