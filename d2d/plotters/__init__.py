"""
Plotters.

They work off the core data structures, never off a file, so one plotter
serves every code the parsers support.
"""
from .thermodynamics import plot_thermo

__all__ = ["plot_thermo"]
