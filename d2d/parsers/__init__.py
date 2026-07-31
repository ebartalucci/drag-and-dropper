"""
Parsers.

Two layers:

    readers  read_ener, read_xvg, read_thermo, ...  one per file format,
             returning plain dicts of the columns in the units the code wrote
    parsers  thermodynamics(...), one per (code, core data structure), mapping
             a reader's dict onto the fields of that structure

and `parse`, which picks the parser for a (software, data structure) pair and
hands it the files it was given. See base_parser for the call.

The readers stay importable for anyone who wants the raw numbers.
"""
from .base_parser import PARSERS, available, file_roles, parse

__all__ = ["parse", "available", "file_roles", "PARSERS"]
