"""
Core component:
AtomicOrbitals

Author: Ettore Bartalucci, Evan Vasey, Alice Piantavigna
Affiliation: EPFL Lausanne

Description:
The core AtomicOrbitals dataclass holds the molecular orbitals of a
calculation as the basis set writes them: one coefficient per atomic orbital
per MO, the energy and occupation of every MO, and which atom and which basis
function each row of the coefficients belongs to.

Nothing is required, as everywhere else in the core. A CP2K run gives the
coefficients from its wavefunction restart, the AO labels from a printed AO
matrix and the geometry from the structure file it was run on; a code that
gives only the eigenvalues is still an AtomicOrbitals, and asking one for what
it does not have gives None rather than an error.

Energies are in eV (see core.units). Coefficients are as the code wrote them,
which is what the basis makes of them; what is comparable between codes is
what comes out of them, the weight of an atom in an orbital::

    orbitals.weights(orbitals.homo())     # (n_atoms,), summing to 1

That weight is SCPA - the square of each coefficient, normalised over the
orbital - which needs no overlap matrix and so works off a restart file alone.
It is what `plot_orbital` paints the atoms with.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .structure import Structure

# The shell an atomic orbital belongs to, from the name a code writes for it:
# '2s' -> 's', '3py' -> 'p', '4d-2' -> 'd', '5f+3' -> 'f'.
SHELLS = ("s", "p", "d", "f", "g", "h")


@dataclass
class AtomicOrbitals:
    coefficients: np.ndarray | None = None  # (n_spin, n_ao, n_mo)
    eigenvalues: np.ndarray | None = None   # (n_spin, n_mo), eV
    occupations: np.ndarray | None = None   # (n_spin, n_mo), electrons per MO

    ao_atom: np.ndarray | None = None       # (n_ao,) atom of each row, 0-based
    ao_label: list[str] | None = None       # (n_ao,) '2s', '3py', '4d-2', ...
    ao_species: list[str] | None = None     # (n_ao,) element of each row

    structure: Structure | None = None      # where the atoms are

    arrays: dict = field(default_factory=dict)   # any other per-MO quantity
    info: dict = field(default_factory=dict)     # any other per-run quantity
    metadata: dict = field(default_factory=dict) # source files, code, ecc

    # check post initialization
    def __post_init__(self):
        self.coefficients = _spins(self.coefficients, 3)
        self.eigenvalues = _spins(self.eigenvalues, 2)
        self.occupations = _spins(self.occupations, 2)

        if self.ao_atom is not None:
            self.ao_atom = np.asarray(self.ao_atom, dtype=int).ravel()
        for name in ("ao_label", "ao_species"):
            if getattr(self, name) is not None:
                setattr(self, name, list(getattr(self, name)))

        for name, values in self._per_ao().items():
            if len(values) != self.n_ao:
                raise ValueError(
                    f"{name} has {len(values)} entries but there are "
                    f"{self.n_ao} atomic orbitals"
                )

        if self.coefficients is not None and self.eigenvalues is not None:
            if self.eigenvalues.shape[1] != self.n_mo:
                raise ValueError(
                    f"there are {self.eigenvalues.shape[1]} eigenvalues but "
                    f"{self.n_mo} orbitals"
                )

    def __len__(self):
        return self.n_mo

    @property
    def n_spin(self) -> int:
        """1 for a closed-shell run, 2 once alpha and beta go their own way."""
        for values in (self.coefficients, self.eigenvalues, self.occupations):
            if values is not None:
                return len(values)
        return 0

    @property
    def n_mo(self) -> int:
        if self.coefficients is not None:
            return self.coefficients.shape[2]
        if self.eigenvalues is not None:
            return self.eigenvalues.shape[1]
        return 0

    @property
    def n_ao(self) -> int:
        if self.coefficients is not None:
            return self.coefficients.shape[1]
        for values in (self.ao_atom, self.ao_label, self.ao_species):
            if values is not None:
                return len(values)
        return 0

    @property
    def n_atoms(self) -> int:
        """Atoms the orbitals are spread over, from the AO labels or the run."""
        if self.ao_atom is not None and len(self.ao_atom):
            return int(self.ao_atom.max()) + 1
        return self.structure.n_atoms if self.structure is not None else 0

    def homo(self, spin: int = 0) -> int | None:
        """
        The highest orbital holding an electron, 0-based; None without any.

        Taken from the occupations rather than from anything a file says about
        it: with smeared occupations the two disagree, and what is occupied is
        what the occupations say.
        """
        if self.occupations is None:
            return None
        filled = np.nonzero(self.occupations[spin] > 0.5)[0]
        return int(filled[-1]) if filled.size else None

    def lumo(self, spin: int = 0) -> int | None:
        """The lowest empty orbital, 0-based; None when every one is full."""
        homo = self.homo(spin)
        if homo is None:
            return 0 if self.n_mo else None
        return homo + 1 if homo + 1 < self.n_mo else None

    def energy(self, mo: int, spin: int = 0) -> float | None:
        """The energy of one orbital in eV."""
        if self.eigenvalues is None:
            return None
        return float(self.eigenvalues[spin][mo])

    def occupation(self, mo: int, spin: int = 0) -> float | None:
        if self.occupations is None:
            return None
        return float(self.occupations[spin][mo])

    def index(self, mo, spin: int = 0) -> int:
        """
        An orbital, however it is named: a number, or where it is.

            index(141)         141, counting from 0
            index('homo')      the highest occupied
            index('lumo+2')    two above the lowest empty
            index('homo-1')    the one below the highest occupied
            index(-1)          the last, as anywhere in Python
        """
        if not isinstance(mo, str):
            number = int(mo)
            return number + self.n_mo if number < 0 else number

        text = mo.strip().lower().replace(" ", "")
        for name, where in (("homo", self.homo(spin)), ("lumo", self.lumo(spin))):
            if not text.startswith(name):
                continue
            if where is None:
                raise LookupError(
                    f"there is no {name.upper()} here: nothing says which "
                    f"orbitals are occupied"
                )
            offset = text[len(name):]
            return where + (int(offset) if offset else 0)

        raise ValueError(
            f"an orbital is a number, 'homo', 'lumo', or one of those with an "
            f"offset such as 'homo-1'; got {mo!r}"
        )

    def label(self, mo: int, spin: int = 0) -> str:
        """What to call an orbital in a legend: 'MO 141 (HOMO)', 'MO 143'."""
        homo, lumo = self.homo(spin), self.lumo(spin)
        name = ""
        if homo is not None and mo <= homo:
            name = "HOMO" + (f"-{homo - mo}" if mo < homo else "")
        elif lumo is not None and mo >= lumo:
            name = "LUMO" + (f"+{mo - lumo}" if mo > lumo else "")
        return f"MO {mo}" + (f" ({name})" if name else "")

    def weights(self, mo, spin: int = 0) -> np.ndarray:
        """
        How much of one orbital sits on each atom: (n_atoms,), summing to 1.

        The SCPA weight: every coefficient squared, normalised over the
        orbital, then added up per atom. It needs no overlap matrix, which is
        why a wavefunction restart on its own is enough.
        """
        return self._sum_by(self.ao_weights(mo, spin), self.ao_atom,
                            self.n_atoms)

    def ao_weights(self, mo, spin: int = 0) -> np.ndarray:
        """The same weight per atomic orbital rather than per atom: (n_ao,)."""
        if self.coefficients is None:
            raise LookupError(
                "there are no coefficients here, so nothing says how an "
                "orbital is spread over the atoms"
            )
        column = self.coefficients[spin][:, self.index(mo, spin)]
        squared = column ** 2
        total = squared.sum()
        return squared / total if total else squared

    def shell_weights(self, mo, spin: int = 0) -> dict[str, np.ndarray]:
        """
        The weight of each atom split by shell: {'s': (n_atoms,), 'p': ...}.

        Only the shells the basis actually has are there, which is what makes
        'this orbital is the p system of that ring' readable at a glance.
        """
        if self.ao_label is None:
            raise LookupError(
                "the atomic orbitals are not named here, so they cannot be "
                "grouped into shells"
            )
        weights = self.ao_weights(mo, spin)
        shells = np.array([shell_of(name) for name in self.ao_label])

        found = {}
        for shell in SHELLS:
            rows = shells == shell
            if rows.any():
                found[shell] = self._sum_by(weights[rows],
                                            self.ao_atom[rows], self.n_atoms)
        return found

    def available(self) -> list[str]:
        """Everything this object holds, by name."""
        named = [name for name in ("coefficients", "eigenvalues", "occupations",
                                   "ao_atom", "ao_label", "ao_species",
                                   "structure")
                 if getattr(self, name) is not None]
        return named + sorted(self.arrays) + sorted(self.info)

    def get(self, name: str, default=None):
        """Whatever is held under `name`, `default` when nothing is."""
        value = getattr(self, name, None)
        if value is not None and name in self.available():
            return value
        if name in self.arrays:
            return self.arrays[name]
        return self.info.get(name, default)

    def describe(self) -> str:
        """One line about the run, for a title or a status bar."""
        parts = [f"{self.n_mo} orbitals", f"{self.n_ao} AOs",
                 f"{self.n_atoms} atoms"]
        if self.n_spin > 1:
            parts.append("open shell")
        return ", ".join(parts)

    @staticmethod
    def _sum_by(values, owner, count: int) -> np.ndarray:
        """Add `values` up into `count` bins, by who owns each of them."""
        if owner is None:
            raise LookupError(
                "nothing says which atom each atomic orbital belongs to"
            )
        totals = np.zeros(count)
        np.add.at(totals, owner, values)
        return totals

    def _per_ao(self) -> dict:
        """Everything that has to have one entry per atomic orbital."""
        return {name: getattr(self, name)
                for name in ("ao_atom", "ao_label", "ao_species")
                if getattr(self, name) is not None}


def shell_of(name: str) -> str:
    """
    The shell an atomic orbital belongs to: '3py' -> 'p', '4d-2' -> 'd'.

    Whatever a code writes, the shell is the first letter that is one; a name
    that has none comes back as 'other', so nothing is ever dropped silently.
    """
    for letter in str(name).lower():
        if letter in SHELLS:
            return letter
    return "other"


def _spins(values, dimensions: int) -> np.ndarray | None:
    """
    An array with its spin axis first, whether or not the caller gave one.

    A closed-shell run has one spin channel and a code says so by leaving the
    axis out; everything downstream is spared the difference.
    """
    if values is None:
        return None
    values = np.asarray(values, dtype=float)
    if values.ndim == dimensions - 1:
        values = values[np.newaxis]
    if values.ndim != dimensions:
        raise ValueError(
            f"expected {dimensions - 1} or {dimensions} dimensions, got "
            f"shape {values.shape}"
        )
    return values
