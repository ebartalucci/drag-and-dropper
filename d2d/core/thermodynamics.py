"""
Core component:
Thermodynamics

Author: Ettore Bartalucci, Evan Vasey, Alice Piantavigna
Affiliation: EPFL Lausanne

Description:
The core Thermodynamics dataclass allocates all the information
to define thermodynamic properties, such as temperature, pressure ecc.

It holds one time series per quantity, always in canonical units (see
core.units), whatever code the numbers came from. Quantities a code prints
that have no canonical field of their own are kept in `extra` under their
native name, so nothing read from the file is ever thrown away.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .quantities import THERMO_FIELDS, canonical_name, label_of
from .units import canonical_unit, convert


@dataclass
class Thermodynamics:
    step: np.ndarray | None = None         # MD step index
    time: np.ndarray | None = None         # simulation time, fs

    temperature: np.ndarray | None = None  # K
    pressure: np.ndarray | None = None     # bar
    volume: np.ndarray | None = None       # Angstrom^3
    density: np.ndarray | None = None      # g/cm^3

    potential: np.ndarray | None = None    # eV
    kinetic: np.ndarray | None = None      # eV
    total: np.ndarray | None = None        # eV
    conserved: np.ndarray | None = None    # eV, conserved quantity of the thermostat

    extra: dict[str, np.ndarray] = field(default_factory=dict)  # code-specific columns
    units: dict[str, str] = field(default_factory=dict)         # quantity -> unit
    metadata: dict = field(default_factory=dict)                # source file, code, ecc

    # check post initialization
    def __post_init__(self):
        lengths = set()
        for name in THERMO_FIELDS:
            values = getattr(self, name)
            if values is None:
                continue
            values = np.asarray(values)
            setattr(self, name, values)
            lengths.add(len(values))
            self.units.setdefault(name, canonical_unit(THERMO_FIELDS[name]))

        for name, values in self.extra.items():
            self.extra[name] = np.asarray(values)
            lengths.add(len(self.extra[name]))

        if len(lengths) > 1:
            raise ValueError(
                f"all series must have the same length, got {sorted(lengths)}"
            )

    @classmethod
    def from_series(
        cls,
        series: dict[str, np.ndarray],
        table: dict[str, tuple[str | None, str | None]],
        units: dict[str, str],
        metadata: dict | None = None,
        convert_units: bool = True,
    ) -> "Thermodynamics":
        """
        Build from the named columns a parser read out of a file.

        This is what a parser calls: it says which of its columns is which
        canonical quantity and in what unit, and gets back a filled
        Thermodynamics.

        Parameters
        ----------
        series
            Column name as the code writes it -> 1D array of values.
        table
            Column name -> (canonical field or None, dimension or None).
            A column mapped to None lands in `extra` under its own name; a
            column missing from the table is treated as (None, None).
        units
            Dimension -> unit the code writes it in, e.g. {'energy': 'Hartree'}.
            A dimension left out, or given an empty unit, is not converted.
        metadata
            Copied onto the returned object.
        convert_units
            True (default) converts every column to the canonical unit of its
            dimension. False keeps the code's own numbers, and `.units` then
            records the code's own units.
        """
        fields, extra, out_units = {}, {}, {}

        for name, values in series.items():
            target, dimension = table.get(name, (None, None))
            unit = (units.get(dimension) or "") if dimension else ""

            if unit and convert_units:
                values = convert(values, unit, dimension)
                unit = canonical_unit(dimension)
            else:
                values = np.asarray(values)

            if target is None:
                extra[name] = values
            else:
                fields[target] = values
            out_units[target or name] = unit

        metadata = dict(metadata or {})
        metadata["units"] = "canonical" if convert_units else "native"

        return cls(**fields, extra=extra, units=out_units, metadata=metadata)

    def __len__(self):
        for name in self.available():
            return len(self.get(name))
        return 0

    @property
    def n_frames(self):
        return len(self)

    def available(self) -> list[str]:
        """Canonical quantities that are set, then the code-specific ones."""
        present = [n for n in THERMO_FIELDS if getattr(self, n) is not None]
        return present + sorted(self.extra)

    def has(self, name: str) -> bool:
        """Whether `name` can be plotted, under any of its aliases."""
        key = canonical_name(name)
        if key in THERMO_FIELDS:
            return getattr(self, key) is not None
        return name in self.extra or key in self.extra

    def get(self, name: str) -> np.ndarray:
        """
        The series for `name`, given as a canonical name, an alias, or the
        column name the code itself used.
        """
        key = canonical_name(name)
        if key in THERMO_FIELDS and getattr(self, key) is not None:
            return getattr(self, key)
        for candidate in (name, key):
            if candidate in self.extra:
                return self.extra[candidate]
        raise KeyError(
            f"{name!r} is not available here; this run has: "
            f"{', '.join(self.available())}"
        )

    def unit_of(self, name: str) -> str:
        """The unit of a series, '' when it has none."""
        key = canonical_name(name)
        return self.units.get(key, self.units.get(name, ""))

    def label(self, name: str) -> str:
        """Axis label for a series, e.g. 'Potential energy (eV)'."""
        key = canonical_name(name)
        unit = self.unit_of(name)
        text = label_of(key if key in THERMO_FIELDS else name)
        return f"{text} ({unit})" if unit else text
