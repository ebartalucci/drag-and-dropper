"""
Core component: 
Electronic

Author: Ettore Bartalucci, Evan Vasey, Alice Piantavigna
Affiliation: EPFL Lausanne

Description:
The core Electronic dataclass allocates all the information
to define electronic properties, such as energy bands, density of states ecc.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from enum import Enum, auto

import logging
log = logging.getLogger(__name__)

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
    spin_type: "SpinType | None" = None         # Define calculation type, colinear, noncolinear, SOC

    converged: bool      | None = None          # whether the electronic structure is converged

    nmr_shieldings: np.ndarray | None = None    # NMR shielding tensors per nucleus, (N, 3) 
    dipole_moments: np.ndarray | None = None    # Dipole moment vectors (N, 3)

    band_structure: "BandStructure | None" = None
    dos: "DensityOfStates | None" = None
    potential: "ElectrostaticPotential | None" = None   # planar-averaged electrostatic potential

    chiral_descriptors: "ChiralDescriptors | None" = None

    properties: dict = field(default_factory=dict) # additional properties to catch on the fly
    metadata: dict = field(default_factory=dict) # additional metadata, e.g.functional, basis set ecc


class SpinType(Enum):
    NONSPINPOLARIZED = auto()
    SPINPOLARIZED = auto()
    NONCOLLINEAR = auto()

@dataclass
class ChiralDescriptors:
    rashba_coeff_cbm: float | None = None      # Rashba spin splitting for CBM 
    rashba_coeff_vbm: float | None = None      # Rashba spin splitting for VBM 
    k_rashba_cbm: float | None = None          # k-space offset for CBM Rashba splitting
    k_rashba_vbm: float | None = None          # k-space offset for VBM Rashba splitting

    octahedral_tilt_angle: float | None = None   # Octahedral tilt angle, in degrees
    bond_angle_variance: float | None = None     # Variance of bond angles, as a measure of distortion
    bond_length_distortion: float | None = None  # Delta d, intra-octahedral, dimensionless
    bridge_angle: float | None = None            # beta, equatorial M-X-M angle, in degrees
    delta_beta: float | None = None              # |beta_1 - beta_2| over trans bridges, degrees
    delta_beta_in: float | None = None           # the same on beta projected in the layer plane
    delta_beta_out: float | None = None          # the same on beta projected out of it
    delta_beta_static: float | None = None       # Delta beta of the run-averaged angles (no thermal floor)
    #.... future implementation

    metadata: dict = field(default_factory=dict) # additional metadata

@dataclass
class BandStructure:
    k_points: np.ndarray                     # (Nk, 3)
    eigenvalues: np.ndarray                  # (Nspin, Nk, Nband)
    weights: np.ndarray | None = None        # (Nk, )
    occupations: np.ndarray | None = None    # (Nspin, Nk, N_bands)
    spin_projections: np.ndarray | None = None  # (Nk, N_bands, 3): <Sx>,<Sy>,<Sz>
                                             # per k-point and band, for SOC runs
                                             # (e.g. a VASP PROCAR); None otherwise
    fermi_level: float | None = None         # Fermi energy in eV
    k_distances: np.ndarray  | None = None   # (Nk, ) distance along the k-path in reciprocal space
    k_labels: dict[int, str] | None = None   # k-point index → high-symmetry label, e.g. {0: "Γ", 10: "X"}

    segment_breaks: list[int] = field(default_factory=list) # indices where the k-path segments break, for plotting
    path_mask: np.ndarray | None = None      # (Nk, ) boolean, True for k-points on the plotted band path
    tick_positions: list[float] = field(default_factory=list) # x positions of high-symmetry ticks
    tick_labels: list[str] = field(default_factory=list)      # labels for tick_positions

    @property
    def n_spins(self) -> int:
        return self.eigenvalues.shape[0]
    
    @property
    def n_kpoints(self) -> int:
        return self.eigenvalues.shape[1]
    
    @property
    def n_bands(self) -> int:
        return self.eigenvalues.shape[2]
    
    @property
    def shift_to_fermi(self) -> "BandStructure":
        if self.fermi_level is None:
            raise ValueError('Fermi energy not set, band structure will not be shifted')
        return BandStructure(
            k_points=self.k_points.copy(),
            eigenvalues=self.eigenvalues - self.fermi_level,
            weights=self.weights.copy() if self.weights is not None else None,
            occupations=self.occupations.copy() if self.occupations is not None else None,
            fermi_level=0.0,
            k_labels=self.k_labels.copy() if self.k_labels is not None else None,
        )


    def build_kpath(self, recip_lattice: np.ndarray) -> tuple[np.ndarray, list[int]]:
        """
        Select zero-weight k-points and compute their cumulative Cartesian distance
        along the path.

        Cartesian reciprocal coords: k_cart = k_frac @ recip_lattice
        (recip_lattice rows = reciprocal vectors)
        reciprocal lattice comes from core/structure.py and is passed through from
        core/electronic.py -> @class:ElectronicStructure

        Returns
        -------
        mask       : boolean array over all k-points
        seg_breaks : list of k-path indices that start a new segment (jump in path)
        """
        mask = self.weights == 0.0
        if not np.any(mask):
            # No zero-weight kpoints → assume all are band-structure kpoints
            log.warning("No zero-weight k-points found; using all k-points.")
            mask = np.ones(len(self.weights), dtype=bool)

        kpts_sel  = self.k_points[mask]                        # (Nk0, 3)
        kpts_cart = kpts_sel @ recip_lattice                     # (Nk0, 3)

        dists = np.zeros(len(kpts_cart))
        seg_breaks = [0]

        for i in range(1, len(kpts_cart)):
            step = np.linalg.norm(kpts_cart[i] - kpts_cart[i - 1])
            dists[i] = dists[i - 1] + step
            # A segment break occurs when the step is much larger than typical,
            # or zero (same point repeated = line-mode boundary)
            if step < 1e-8:
                seg_breaks.append(i)

        self.k_distances = dists   # store on self
        self.segment_breaks = seg_breaks # store on self for later use in plotting
        self.path_mask = mask     # store on self for later use in plotting
        return mask    # caller only needs this


    def build_label_positions(self, k_labels, mask, kpath_dist):
        """
        Map high-symmetry labels (global k-index, label) onto kpath_dist positions.
        Merge consecutive labels at the same position into "X|Y".

        Returns
        -------
        tick_positions : list of floats
        tick_labels    : list of strings
        """
        # Convert global indices to zero-weight indices
        global_to_local = {}
        local_idx = 0
        for gi, m in enumerate(mask):
            if m:
                global_to_local[gi] = local_idx
                local_idx += 1

        raw = {}   # dist → label
        for gi, lbl in k_labels.items():
            if gi in global_to_local:
                li   = global_to_local[gi]
                dist = kpath_dist[li]
                if dist in raw:
                    raw[dist] = raw[dist] + "|" + lbl
                else:
                    raw[dist] = lbl

        if not raw:
            return [], []

        tick_positions = sorted(raw.keys())
        tick_labels    = [raw[p] for p in tick_positions]
        self.tick_positions = tick_positions   # store on self for later use in plotting
        self.tick_labels    = tick_labels
        return tick_positions, tick_labels


@dataclass
class DensityOfStates:
    energies: np.ndarray                    # (N_dos,) in eV
    total: np.ndarray                       # (Nspin, N_dos) density of states in states/eV
    projected: dict                         # (Nspin, N_dos) projected partial DOS 
    fermi_energy: float | None = None       # Fermi energy in eV      

    @property
    def n_spin(self) -> int:
        return self.total.shape[0]
    
    def shift_to_fermi(self) -> "DensityOfStates":
        if self.fermi_energy is None:
            raise ValueError('Fermi energy not set, DOS will not be shifted')
        return DensityOfStates(
            energies=self.energies - self.fermi_energy,
            total=self.total.copy(),
            projected={k: v.copy() for k, v in self.projected.items()},
            fermi_energy=0.0,
        ) 

@dataclass
class ElectrostaticPotential:
    """
    The electrostatic potential of a calculation on its real-space grid, and
    the planar average that band alignment is actually done with.

    A code writes this as a volumetric file - a CP2K `-v_hartree-1_0.cube`, a
    VASP LOCPOT - and what the alignment needs out of it is one curve: the
    potential averaged over the plane perpendicular to the surface normal,
    against the distance along that normal. That curve is `profile`, and it is
    always here; the full three-dimensional `grid` is only kept when it was
    asked for, because a converged slab is tens of millions of points.

    Everything is canonical: `profile` in eV, `coordinates` in Angstrom.
    """

    profile: np.ndarray                     # (N,) planar-averaged potential, eV
    coordinates: np.ndarray                 # (N,) distance along `axis`, Angstrom
    axis: int = 2                           # cell vector the profile runs along
    cell: np.ndarray | None = None          # (3, 3) Angstrom, rows = A, B, C
    shape: tuple | None = None              # (nx, ny, nz) of the original grid
    grid: np.ndarray | None = None          # (nx, ny, nz) potential in eV, when kept
    structure: Structure | None = None      # the atoms the volumetric file carried
    name: str = ""                          # what to call this one in a plot
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.profile = np.asarray(self.profile, dtype=float).ravel()
        self.coordinates = np.asarray(self.coordinates, dtype=float).ravel()
        if len(self.profile) != len(self.coordinates):
            raise ValueError(
                f"the profile has {len(self.profile)} points and the "
                f"coordinates {len(self.coordinates)}; they describe the "
                f"same curve and must be the same length"
            )
        if self.cell is not None:
            self.cell = np.asarray(self.cell, dtype=float).reshape(3, 3)
        if self.shape is not None:
            self.shape = tuple(int(n) for n in self.shape)

    @property
    def n_points(self) -> int:
        return len(self.profile)

    @property
    def spacing(self) -> float:
        """Distance between two neighbouring points of the profile, Angstrom."""
        return self.height / self.n_points

    @property
    def height(self) -> float:
        """
        How far the cell reaches along the profile, Angstrom.

        The averaging plane is the one spanned by the two *other* cell vectors,
        so the distance the profile runs over is the component of `axis`'s own
        vector along the normal to that plane - the interlayer spacing, not the
        length of the vector, which for a sheared cell is longer.
        """
        if self.cell is not None:
            others = [i for i in range(3) if i != self.axis]
            normal = np.cross(self.cell[others[0]], self.cell[others[1]])
            norm = np.linalg.norm(normal)
            if norm > 0:
                return abs(float(self.cell[self.axis] @ (normal / norm)))
        # no cell: the coordinates are all there is, and they stop one step
        # short of the far edge because the grid is periodic
        if self.n_points < 2:
            return float(self.coordinates[-1]) if self.n_points else 0.0
        step = float(self.coordinates[1] - self.coordinates[0])
        return float(self.coordinates[-1] - self.coordinates[0]) + step

    def planar_average(self, axis: int | None = None) -> "ElectrostaticPotential":
        """
        The same potential averaged along another axis, from the kept `grid`.

        Raises if the grid was not kept - re-read the volumetric file with the
        axis you want instead, which is cheaper than keeping it.
        """
        axis = self.axis if axis is None else int(axis)
        if self.grid is None:
            raise ValueError(
                "the full grid was not kept, so the average can only be taken "
                "along the axis it was read with; read the file again with "
                f"axis={axis} (or keep_grid=True)"
            )
        others = tuple(i for i in range(3) if i != axis)
        profile = self.grid.mean(axis=others)
        moved = ElectrostaticPotential(
            profile=profile,
            coordinates=np.zeros(len(profile)),
            axis=axis, cell=self.cell, shape=self.shape, grid=self.grid,
            structure=self.structure, name=self.name,
            metadata=dict(self.metadata),
        )
        moved.coordinates = np.arange(len(profile)) * moved.spacing
        return moved

    def shifted(self, delta: float) -> "ElectrostaticPotential":
        """The same potential moved by `delta` eV, as an alignment moves one."""
        return ElectrostaticPotential(
            profile=self.profile + float(delta),
            coordinates=self.coordinates.copy(),
            axis=self.axis,
            cell=None if self.cell is None else self.cell.copy(),
            shape=self.shape,
            grid=None if self.grid is None else self.grid + float(delta),
            structure=self.structure,
            name=self.name,
            metadata={**self.metadata, "shifted_by": float(delta)},
        )
