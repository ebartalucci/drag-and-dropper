"""
Core component: 
Electronic

Author: Ettore Bartalucci
Affiliation: EPFL Lausanne

Description:
The core Electronic dataclass allocates all the information
to define electronic properties, such as energy bands, density of states ecc.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .structure import Structure

@dataclass
class ElectronicStructure:

    structure: Structure                        # structure associated to Electronic properties

    energy: float                               # total energy in eV
    fermi_level: float | None = None            # Fermi energy in eV
    homo: float | None = None                   # HOMO level for gas phase DFT
    lumo: float | None = None                   # LUMO level for gas phase DFT
    vbm: float | None = None                    # VBM level for periodic DFT
    cbm: float | None = None                    # CBM level for periodic DFT
    n_electrons: int | None = None
    n_bands: int | None = None
    k_points: int | None = None

    converged: bool                             # whether the electronic structure is converged

    nmr_shieldings: np.ndarray | None = None    # NMR shielding tensors per nucleus, (N, 3) 
    dipole_moments: np.ndarray | None = None    # Dipole moment vectors (N, 3)

    band_structure: "BandStructure | None" = None
    dos: "DensityOfStates | None" = None

    properties: dict = field(default_factory=dict) # additional properties to catch on the fly
    metadata: dict = field(default_factory=dict) # additional metadata, e.g.functional, basis set ecc

    # here some code


@dataclass
class BandStructure:
    
    k_points: np.ndarray                     # (Nk, 3) 
    eigenvalues: np.ndarray                  # (Nspin, Nk, Nband)
    weights: np.ndarray | None = None        # (Nk, )
    occupations: np.ndarray | None = None    # (Nspin, Nk, N_bands)
    fermi_level: float | None = None         # Fermi energy in eV
    labels: dict[int, str] | None = None     # k-point index → high-symmetry label, e.g. {0: "Γ", 10: "X"}

    @property
    def n_spins(self) -> int:
        return self.eigenvalues.shape[0]
    
    @property
    def n_kpoints(self) -> int:
        return self.eigenvalues.shape[1]
    
    @property
    def n_bands(self) -> int:
        return self.eigenvalues.shape[2]
        

@dataclass
class DensityOfStates:
    energies: np.ndarray                    # (N_dos,) in eV
    total: np.ndarray                       # (Nspin, N_dos) density of states in states/eV
    projected: dict                         # (Nspin, N_dos) projected partial DOS 
    fermi_energy: float | None      

    @property
    def n_spin(self) -> int:
        return self.total.shape[0]
    
    def shift_to_fermi(self) -> "DensityOfStates":
        if self.fermi_energy is None:
            raise ValueError('Fermi energy not set')
        return DensityOfStates(
            energies=self.energies - self.fermi_energy,
            total=self.total.copy(),
            projected={k: v.copy() for k, v in self.projected.items()},
            fermi_energy=0.0,
        ) 