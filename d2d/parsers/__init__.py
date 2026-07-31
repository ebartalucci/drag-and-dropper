"""
Parsers.

Three layers, each importing only the one below it:

    readers   read_ener, read_xvg, read_thermo, ...  one per file format,
              returning plain dicts in the units the code wrote them in
    builders  registered with @register, turning a reader's dict into a core
              data structure, converting units on the way
    dispatch  parse(), which picks the builder for a (software, structure)

Only `parse` is meant to be used from outside; the readers stay available for
anyone who wants the raw numbers.
"""
from .base_parser import available, expand, parse

__all__ = ["parse", "available", "expand"]
