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
"""
from . import cp2k, derive
from .cp2k import AmbiguousPath, Input, InputError
from .derive import RECIPES, Recipe, Run, available, make

__all__ = [
    "cp2k", "derive", "Input", "InputError", "AmbiguousPath",
    "make", "available", "RECIPES", "Recipe", "Run",
]
