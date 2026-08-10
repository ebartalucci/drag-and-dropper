"""
Parsers.

Two layers:

    readers  read_ener, read_xvg, read_thermo, read_xyz, read_pdb, ... one per
             file format, returning the columns in the units the code wrote
             (plain dicts) or, for the structure formats, frames
    parsers  thermodynamics(...), trajectory(...), structure(...), one per
             (code, core data structure), mapping what a reader read onto the
             fields of that structure, in canonical units

and `parse`, which picks the parser for a (software, data structure) pair and
hands it the files it was given. See base_parser for the call.

The readers stay importable for anyone who wants the raw numbers.
"""
from .base_parser import (
    PARSERS,
    available,
    file_patterns,
    file_roles,
    parse,
)

__all__ = ["parse", "available", "file_roles", "file_patterns", "PARSERS"]
