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
    launch        the script that queues it, copied in beside the deck
    motion        the &MOTION blocks somebody keeps, named and used again

`series.plan` is all of them at once, which is what the window drives::

    runs = series.plan(deck,
                       recipe="geo_opt",
                       start_from="runs/npt", which="last",
                       vary="MOTION/MD/TEMPERATURE = 300, 400, 500",
                       script="energy.bash")
    for run in runs:
        run.write("runs")
"""
from . import continuation, cp2k, derive, launch, motion, series
from .continuation import continue_from, frames_of
from .cp2k import AmbiguousPath, Input, InputError
from .derive import RECIPES, Attachment, Recipe, Run, available, make, transforms
from .series import Axis, attach_files, expand, parse_axes, plan, to_axes

__all__ = [
    "cp2k", "derive", "series", "continuation", "launch", "motion",
    "Input", "InputError", "AmbiguousPath",
    "make", "available", "transforms", "RECIPES", "Recipe", "Run", "Attachment",
    "Axis", "parse_axes", "to_axes", "expand", "plan", "attach_files",
    "continue_from", "frames_of",
]
