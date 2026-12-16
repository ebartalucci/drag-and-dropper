"""
Core component:
Structure

Author: Ettore Bartalucci, Evan Vasey, Alice Piantavigna
Affiliation: EPFL Lausanne

Description:
The core Structure dataclass holds one snapshot of a system: where the atoms
are, and whatever else the file that produced it happened to say about them.

Nothing is required. A .xyz gives symbols and positions, a .pdb adds a cell
and residues, a LAMMPS .dcd gives positions alone, a Bader ACF.dat gives
positions and charges but no symbols at all; all of them are Structures, and
asking one for something it does not have gives None rather than an error.

Everything named is in the canonical unit of its dimension (see core.units):
positions and cell in Angstrom, energy in eV, forces in eV/Angstrom.
Positions are cartesian; `fractional` converts on the way out, and
`from_fractional` on the way in.

Per-atom quantities a code prints that have no field of their own live in
`arrays` under their own name (residue names, occupancies, Bader volumes...),
per-frame ones in `info` (the step and time of an MD frame, a comment line),
so nothing read from a file is ever thrown away.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .elements import guess_symbol


@dataclass
class Structure:
    species: list[str] | None = None    # ['H', 'C', ...], chemical symbols
    positions: np.ndarray | None = None # (N, 3) cartesian, Angstrom
    labels: list[str] | None = None     # atom names as the file writes them
    cell: np.ndarray | None = None      # (3, 3) Angstrom, rows = A, B, C
    pbc: tuple[bool, bool, bool] = (False, False, False)  # periodicity in a, b, c
    reciprocal_lattice: np.ndarray | None = None   # (3,3), rows = reciprocal vectors in 1/Å

    charge: float = 0.0                 # total charge of the system; the
                                        # per-atom ones are arrays['charge']
    multiplicity: int = 1               # spin multiplicity (2S+1)
    chiral: bool = False                # whether the structure is chiral or not
    space_group: str | None = None      # space group symbol, e.g. 'P1', 'Fm-3m', etc.

    energy: float | None = None         # total energy of the structure, in eV
    forces: np.ndarray | None = None    # (N, 3) forces on each atom, in eV/Angstrom
    stress: np.ndarray | None = None    # (3, 3) stress tensor, in GPa

    bonds: np.ndarray | None = None     # (M, 2) indices of bonded atoms, 0-based
    bond_orders: list[str] | None = None  # (M,) '1', '2', '3', 'ar', 'am', ...

    arrays: dict = field(default_factory=dict)   # any other per-atom quantity
    info: dict = field(default_factory=dict)     # any other per-frame quantity
    metadata: dict = field(default_factory=dict) # source file, code, ecc

    # check post initialization
    def __post_init__(self):
        if self.positions is not None:
            self.positions = np.asarray(self.positions, dtype=float).reshape(-1, 3)
        if self.forces is not None:
            self.forces = np.asarray(self.forces, dtype=float).reshape(-1, 3)
        if self.species is not None:
            self.species = list(self.species)
        if self.labels is not None:
            self.labels = list(self.labels)
        if self.bonds is not None:
            self.bonds = np.asarray(self.bonds, dtype=int).reshape(-1, 2)

        self.cell = as_cell(self.cell)
        if isinstance(self.pbc, bool):
            self.pbc = (self.pbc,) * 3
        else:
            self.pbc = tuple(bool(p) for p in self.pbc)

        self.arrays = {name: np.asarray(values)
                       for name, values in self.arrays.items()}

        n = self.n_atoms
        for name, values in self._per_atom().items():
            if len(values) != n:
                raise ValueError(
                    f"{name} has {len(values)} entries but the structure has "
                    f"{n} atoms"
                )

    @classmethod
    def from_fractional(
        cls, fractional, cell, species=None, pbc=True, **kwargs
    ) -> "Structure":
        """
        A Structure from positions given as fractions of the cell vectors.

        Codes that write direct coordinates (VASP, a CP2K restart, a .cif) go
        through here; `positions` then holds the cartesian equivalent, as
        everywhere else in the library.
        """
        cell = as_cell(cell)
        positions = np.asarray(fractional, dtype=float).reshape(-1, 3) @ cell
        return cls(species=species, positions=positions, cell=cell, pbc=pbc,
                   **kwargs)

    @classmethod
    def from_ase(cls, atoms) -> "Structure":
        """One ase.Atoms as a Structure; see parsers.ase_io."""
        from ..parsers.ase_io import structure_from_ase
        return structure_from_ase(atoms)

    def __len__(self):
        return self.n_atoms

    @property
    def n_atoms(self) -> int:
        """How many atoms this structure has, 0 when it holds none."""
        for values in (self.positions, self.species, self.labels):
            if values is not None:
                return len(values)
        for values in self.arrays.values():
            return len(values)
        return 0

    @property
    def volume(self) -> float | None:
        """Cell volume in Angstrom^3, None without a cell."""
        if self.cell is None:
            return None
        return abs(float(np.linalg.det(self.cell)))

    @property
    def fractional(self) -> np.ndarray | None:
        """Positions as fractions of the cell vectors, None without a cell."""
        if self.cell is None or self.positions is None:
            return None
        return self.positions @ np.linalg.inv(self.cell)

    @property
    def formula(self) -> str:
        """Chemical formula, 'C2H6O', '' when the species are not known."""
        if not self.species:
            return ""
        counts: dict[str, int] = {}
        for name in self.species:
            counts[name] = counts.get(name, 0) + 1
        return "".join(f"{name}{n if n > 1 else ''}"
                       for name, n in sorted(counts.items()))

    def cell_parameters(self) -> tuple[float, ...] | None:
        """(a, b, c, alpha, beta, gamma) in Angstrom and degrees, or None."""
        return None if self.cell is None else cell_parameters(self.cell)

    def available(self) -> list[str]:
        """Everything this structure holds, by name."""
        named = [name for name in _FIELDS if getattr(self, name) is not None]
        return named + sorted(self.arrays) + sorted(self.info)

    def has(self, name: str) -> bool:
        """Whether `name` is there, under a field or a name a file gave it."""
        return self.get(name) is not None

    def get(self, name: str, default=None):
        """
        Whatever the structure holds under `name`, `default` when it holds
        nothing: a field ('positions', 'energy'), a per-atom array ('charge',
        'residue_name'), or a per-frame value of `info` ('step', 'time').
        """
        if name in _FIELDS:
            value = getattr(self, name)
            return default if value is None else value
        if name in self.arrays:
            return self.arrays[name]
        return self.info.get(name, default)

    def set_array(self, name: str, values) -> None:
        """Add a per-atom quantity, checked against the number of atoms."""
        values = np.asarray(values)
        if self.n_atoms and len(values) != self.n_atoms:
            raise ValueError(
                f"{name} has {len(values)} entries but the structure has "
                f"{self.n_atoms} atoms"
            )
        self.arrays[name] = values

    def guess_species(self) -> list[str | None]:
        """
        The chemical symbols the atom names stand for, without touching
        `species`: what a .pdb or a LAMMPS file leaves to be worked out.
        """
        names = self.labels or self.species or []
        return [guess_symbol(name) for name in names]

    def _per_atom(self) -> dict:
        """Everything that has to have one entry per atom."""
        found = {name: getattr(self, name)
                 for name in ("positions", "species", "labels", "forces")
                 if getattr(self, name) is not None}
        found.update(self.arrays)
        return found


# Fields a `get` may reach, i.e. everything but the bookkeeping dicts.
_FIELDS = (
    "species", "positions", "labels", "cell", "reciprocal_lattice",
    "energy", "forces", "stress", "bonds", "bond_orders", "space_group",
)


def as_cell(cell) -> np.ndarray | None:
    """
    A (3, 3) lattice matrix, rows = A, B, C, from what a file gives.

    Accepts the matrix itself, the three lengths of an orthorhombic cell, or
    the six parameters (a, b, c, alpha, beta, gamma) a .pdb CRYST1 or a .dcd
    box record carries. None passes through, for a system without a cell.
    """
    if cell is None:
        return None

    cell = np.asarray(cell, dtype=float)
    if cell.shape == (3, 3):
        return cell
    if cell.shape == (3,):
        return np.diag(cell)
    if cell.shape == (6,):
        return cell_from_parameters(*cell)
    if cell.shape == (9,):
        return cell.reshape(3, 3)
    raise ValueError(
        f"a cell is a (3,3) matrix, 3 lengths or 6 parameters, got shape "
        f"{cell.shape}"
    )


def cell_from_parameters(a, b, c, alpha=90.0, beta=90.0, gamma=90.0) -> np.ndarray:
    """
    Lattice matrix from lengths (Angstrom) and angles (degrees).

    The usual convention: A along x, B in the xy plane, C making up the rest.
    alpha is between B and C, beta between A and C, gamma between A and B.
    """
    cos_alpha, cos_beta = np.cos(np.radians([alpha, beta]))
    cos_gamma, sin_gamma = np.cos(np.radians(gamma)), np.sin(np.radians(gamma))

    cx = cos_beta
    cy = (cos_alpha - cos_beta * cos_gamma) / sin_gamma
    cz = np.sqrt(max(1.0 - cx * cx - cy * cy, 0.0))

    return np.array([
        [a, 0.0, 0.0],
        [b * cos_gamma, b * sin_gamma, 0.0],
        [c * cx, c * cy, c * cz],
    ])


def cell_parameters(cell) -> tuple[float, ...]:
    """(a, b, c, alpha, beta, gamma) in Angstrom and degrees from a lattice."""
    cell = as_cell(cell)
    lengths = np.linalg.norm(cell, axis=1)

    angles = []
    for i, j in ((1, 2), (0, 2), (0, 1)):      # alpha, beta, gamma
        cosine = cell[i] @ cell[j] / (lengths[i] * lengths[j])
        angles.append(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))

    return (*lengths, *angles)
