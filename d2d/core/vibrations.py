"""
Core component:
VibrationalSpectrum

Author: Ettore Bartalucci, Evan Vasey, Alice Piantavigna
Affiliation: EPFL Lausanne

Description:
The core VibrationalSpectrum dataclass holds a vibrational density of states:
how many vibrational states sit at each frequency, for the whole system and
for each element on its own.

It does not care where the spectrum came from. One computed from the
velocities of an MD run (analysers.vibrations.vdos) fills `vacf` as well, the
velocity autocorrelation it was transformed from; a harmonic phonon DOS from a
phonopy or DFPT calculation fills only the spectrum. Either way, nothing is
expected: a spectrum with no partial, or a partial with no total, is fine.

Frequencies are in cm^-1, the spectra in states per cm^-1, and the time lags
of the autocorrelation in fs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

# 1 cm^-1 expressed in other units of frequency or energy
FREQUENCY_UNITS = {
    "cm-1": 1.0,
    "THz": 0.0299792458,
    "meV": 0.12398419843,
}


@dataclass
class VibrationalSpectrum:
    frequency: np.ndarray | None = None  # (W,) cm^-1
    total: np.ndarray | None = None      # (W,) states / cm^-1, whole system
    partial: dict[str, np.ndarray] = field(default_factory=dict)  # element -> (W,)

    lag: np.ndarray | None = None        # (L,) fs, lags of the autocorrelation
    vacf: dict[str, np.ndarray] = field(default_factory=dict)  # 'total' or element -> (L,)

    metadata: dict = field(default_factory=dict)  # source, method, window, label, ecc

    # check post initialization
    def __post_init__(self):
        for name in ("frequency", "total", "lag"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, np.asarray(value, dtype=float))
        self.partial = {k: np.asarray(v, dtype=float) for k, v in self.partial.items()}
        self.vacf = {k: np.asarray(v, dtype=float) for k, v in self.vacf.items()}

        if self.frequency is not None:
            for name, values in self.curves().items():
                if len(values) != len(self.frequency):
                    raise ValueError(
                        f"the {name} spectrum has {len(values)} points for "
                        f"{len(self.frequency)} frequencies"
                    )

    @property
    def elements(self) -> list[str]:
        return list(self.partial)

    @property
    def label(self) -> str | None:
        """What the spectrum is called in a legend: metadata['label']."""
        return self.metadata.get("label")

    def curves(self) -> dict[str, np.ndarray]:
        """Every spectrum held, 'total' first, then each element."""
        found = {"total": self.total} if self.total is not None else {}
        found.update(self.partial)
        return found

    def get(self, name: str = "total") -> np.ndarray | None:
        """The total spectrum, or the partial one of an element."""
        return self.total if name == "total" else self.partial.get(name)

    def frequency_in(self, unit: str = "cm-1") -> np.ndarray:
        """The frequency axis in cm-1, THz or meV."""
        if unit not in FREQUENCY_UNITS:
            raise ValueError(f"no unit {unit!r}; there is {', '.join(FREQUENCY_UNITS)}")
        return self.frequency * FREQUENCY_UNITS[unit]
