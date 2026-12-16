"""
Core component:
Units

Author: Ettore Bartalucci, Evan Vasey, Alice Piantavigna
Affiliation: EPFL Lausanne

Description:
The core Units dataclass allocates all the information
to define code-specific unit conversions and standard values.

Everything stored in a core data structure is expressed in the canonical unit
of its dimension, listed in CANONICAL below. Conversion happens exactly once,
in the parser builders, and never again: anything downstream (analysers,
plotters, writers) can assume canonical units without asking.
"""
from __future__ import annotations

import warnings

import numpy as np


# Canonical unit of every physical dimension used by the core data structures.
CANONICAL = {
    "energy": "eV",
    "time": "fs",
    "temperature": "K",
    "pressure": "bar",
    "length": "Angstrom",
    "volume": "Angstrom^3",
    "density": "g/cm^3",
    "velocity": "Angstrom/fs",
}

# unit -> (dimension, factor onto the canonical unit of that dimension)
_UNITS = {
    # ENERGIES
    "ev": ("energy", 1.0),
    "hartree": ("energy", 27.211386245988),
    "ry": ("energy", 13.605693122994),
    "rydberg": ("energy", 13.605693122994),
    "kcal/mol": ("energy", 0.043364104),
    "kj/mol": ("energy", 0.010364270),
    "j": ("energy", 6.241509074e18),
    # TIMES
    "fs": ("time", 1.0),
    "ps": ("time", 1.0e3),
    "ns": ("time", 1.0e6),
    "s": ("time", 1.0e15),
    # TEMPERATURES
    "k": ("temperature", 1.0),
    # PRESSURES
    "bar": ("pressure", 1.0),
    "atm": ("pressure", 1.01325),
    "pa": ("pressure", 1.0e-5),
    "kpa": ("pressure", 1.0e-2),
    "mpa": ("pressure", 10.0),
    "gpa": ("pressure", 1.0e4),
    # LENGTHS
    "angstrom": ("length", 1.0),
    "a": ("length", 1.0),
    "nm": ("length", 10.0),
    "bohr": ("length", 0.529177210903),
    "m": ("length", 1.0e10),
    # VOLUMES
    "angstrom^3": ("volume", 1.0),
    "a^3": ("volume", 1.0),
    "nm^3": ("volume", 1.0e3),
    "bohr^3": ("volume", 0.148184711),
    "m^3": ("volume", 1.0e30),
    # DENSITIES
    "g/cm^3": ("density", 1.0),
    "kg/m^3": ("density", 1.0e-3),
    # VELOCITIES
    "angstrom/fs": ("velocity", 1.0),
    "a/fs": ("velocity", 1.0),
    "angstrom/ps": ("velocity", 1.0e-3),
    "a/ps": ("velocity", 1.0e-3),
    "m/s": ("velocity", 1.0e-5),
    # bohr per atomic unit of time (2.4188843265857e-2 fs): CP2K's default
    "bohr/au_t": ("velocity", 0.529177210903 / 2.4188843265857e-2),
    "bohr*au_t^-1": ("velocity", 0.529177210903 / 2.4188843265857e-2),
}

# FORCES, FREQUENCIES, and the property-specific units (dipoles, NMR,
# phonons, ecc) go here as the corresponding core structures are filled in.


def canonical_unit(dimension: str | None) -> str:
    """The unit every core data structure uses for `dimension` ('' if none)."""
    return CANONICAL.get(dimension, "")


def convert(values, unit: str | None, dimension: str | None = None) -> np.ndarray:
    """
    Convert `values` from `unit` to the canonical unit of its dimension.

    Parameters
    ----------
    values
        Scalar or array to convert.
    unit
        Unit the values are currently in. An empty unit means 'unitless'
        (the LAMMPS 'lj' style, for instance) and the values pass through.
    dimension
        Dimension the caller expects, e.g. 'energy'. When given, a unit
        belonging to another dimension raises instead of silently producing
        a wrong conversion.

    Returns
    -------
    np.ndarray
        The converted values, always float.
    """
    values = np.asarray(values, dtype=float)
    if not unit:
        return values

    key = unit.strip().lower().replace("**", "^").replace(" ", "")
    if key not in _UNITS:
        warnings.warn(f"Unknown unit {unit!r}; values left unconverted.", stacklevel=2)
        return values

    found, factor = _UNITS[key]
    if dimension is not None and found != dimension:
        raise ValueError(
            f"{unit!r} is a {found} unit, but a {dimension} unit was expected"
        )
    return values * factor
