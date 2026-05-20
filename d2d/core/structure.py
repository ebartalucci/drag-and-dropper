"""
Core component: 
Structure

Author: Ettore Bartalucci
Affiliation: EPFL Lausanne

Description:
The core Structure dataclass allocates all the information
to define a structure, such as atomic positions, lattice ecc.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

@dataclass
class Structure:
    species: list[str]                  # ['H', 'C', ...]
    positions: np.ndarray               # (N, 3) in Angstrom
    cell: np.ndarray | None = None      # (3, 3) in Angstrom, default None for non-periodic systems
    pbc: tuple[bool, bool, bool] = (False, False, False)  # periodic boundary conditions in x, y, z
    reciprocal_lattice: np.ndarray | None = None   # (3,3), rows = reciprocal vectors in 1/Å

    charge: int = 0                     # total charge of the system
    multiplicity: int = 1               # spin multiplicity (2S+1)
    chiral: bool = False                # whether the structure is chiral or not
    space_group: str | None = None      # space group symbol, e.g. 'P1', 'Fm-3m', etc.

    energy: float | None = None          # total energy of the structure, in eV
    forces: np.ndarray | None = None     # (N, 3) forces on each atom, in eV/Angstrom
    stress: np.ndarray | None = None     # (3, 3) stress tensor, in GPa

    metadata: dict = field(default_factory=dict) # additional metadata, catch extra stuff

    # check post initialization 
    def __post_init__(self):
        self.positions = np.asarray(self.positions, dtype=float)
        
        if self.cell is not None:
            self.cell = np.asarray(self.cell, dtype=float)
            
        if len(self.species) != len(self.positions):
            raise ValueError(
                f"species ({len(self.species)}) and positions "
                f"({len(self.positions)}) must have the same length"
            )    

    @property
    def n_atoms(self):
        return len(self.species)

    @property
    def to_cartesian(self):
        if self.cell is None or not any(self.pbc):
            return self.positions
        else:
            return (self.positions.T @ self.cell).T # matrix multiplication

    @property
    def to_fractional(self):
        if self.cell is None or not any(self.pbc):
            return self.positions
        else:
            return (self.positions.T @ np.linalg.inv(self.cell)).T

    # continue here for conversion functions