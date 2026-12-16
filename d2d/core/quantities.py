"""
Core component:
Quantities

Author: Ettore Bartalucci, Evan Vasey, Alice Piantavigna
Affiliation: EPFL Lausanne

Description:
The canonical names of the physical quantities the core data structures hold,
their dimension, and the aliases users and codes are allowed to call them by.

This is the vocabulary shared by parsers and plotters: a parser builder maps
its code-specific column names onto these, a plotter asks for these, and
neither one needs to know about the other.
"""
from __future__ import annotations


# Canonical field of Thermodynamics -> physical dimension (None = plain number)
THERMO_FIELDS = {
    "step": None,
    "time": "time",
    "temperature": "temperature",
    "pressure": "pressure",
    "volume": "volume",
    "density": "density",
    "potential": "energy",
    "kinetic": "energy",
    "total": "energy",
    "conserved": "energy",
}

# Canonical field -> human readable name, used to label plot axes
LABELS = {
    "step": "Step",
    "time": "Time",
    "temperature": "Temperature",
    "pressure": "Pressure",
    "volume": "Volume",
    "density": "Density",
    "potential": "Potential energy",
    "kinetic": "Kinetic energy",
    "total": "Total energy",
    "conserved": "Conserved quantity",
}

# What users (and codes) may write instead of the canonical name. Keys are
# normalised: lowercase, with '_' and '-' turned into spaces.
_ALIASES = {
    "pe": "potential",
    "epot": "potential",
    "e pot": "potential",
    "potential energy": "potential",
    "energy": "potential",
    "ke": "kinetic",
    "ekin": "kinetic",
    "kinetic energy": "kinetic",
    "etot": "total",
    "etotal": "total",
    "e tot": "total",
    "total energy": "total",
    "cons": "conserved",
    "cons qty": "conserved",
    "conserved quantity": "conserved",
    "conserved energy": "conserved",
    "temp": "temperature",
    "t": "temperature",
    "press": "pressure",
    "p": "pressure",
    "vol": "volume",
    "v": "volume",
    "rho": "density",
}


def canonical_name(name: str) -> str:
    """
    Resolve a user-facing quantity name onto its canonical name.

    Unknown names come back normalised but otherwise untouched, so they can
    still match a code-specific column kept in Thermodynamics.extra.
    """
    key = name.strip().lower().replace("_", " ").replace("-", " ")
    return _ALIASES.get(key, key)


def dimension_of(name: str) -> str | None:
    """The physical dimension of a canonical field, None if it has none."""
    return THERMO_FIELDS.get(name)


def label_of(name: str) -> str:
    """Human readable name of a quantity, falling back to the name itself."""
    return LABELS.get(name, name)
