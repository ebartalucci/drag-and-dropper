"""
What goes wrong reading or changing a deck, whichever code wrote it.

Two of them, here rather than in one code's reader, so that anything holding a
deck - a workflow, the Inputs tab - catches one kind of error and does not
have to know first whether it is holding a CP2K deck or a LAMMPS script.
"""
from __future__ import annotations


class InputError(ValueError):
    """A deck that could not be read, or a change that could not be made."""


class AmbiguousPath(InputError):
    """
    A path that is in the deck more than once.

    Which is not a mistake - the same keyword under both halves of a CP2K
    @IF/@ELSE, or three `fix` commands in a LAMMPS script, is the ordinary way
    of writing one - so it is refused rather than guessed at, and the message
    says where each one is.
    """
