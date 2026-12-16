"""
Core component:
Trajectory

Author: Ettore Bartalucci, Evan Vasey, Alice Piantavigna
Affiliation: EPFL Lausanne

Description:
The core Trajectory dataclass is a sequence of Structures: one snapshot per
frame of an MD run, a geometry optimisation, a NEB path, or a plain multi-model
file.

It is a sequence and nothing more, so it behaves like one::

    len(traj)        how many frames
    traj[0]          a Structure
    traj[10:20:2]    another Trajectory
    for frame in traj: ...

A frame holds whatever its file gave it (see core.structure), so a Trajectory
expects nothing either. What it adds is the frame axis: `get` collects one
quantity across every frame, `positions` and `cells` stack the ones that are
always there, and `set_cells` attaches a box read from a separate file, which
is how a CP2K '.cell' file meets the '-pos-1.xyz' it belongs to.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .structure import Structure, as_cell


@dataclass
class Trajectory:
    frames: list[Structure] = field(default_factory=list)  # one per snapshot
    metadata: dict = field(default_factory=dict)  # source file, code, ecc

    # check post initialization
    def __post_init__(self):
        self.frames = list(self.frames)
        for i, frame in enumerate(self.frames):
            if not isinstance(frame, Structure):
                raise TypeError(
                    f"a Trajectory is made of Structures, frame {i} is a "
                    f"{type(frame).__name__}"
                )

    @classmethod
    def from_ase(cls, frames) -> "Trajectory":
        """A list of ase.Atoms (or one) as a Trajectory; see parsers.ase_io."""
        from ..parsers.ase_io import trajectory_from_ase
        return trajectory_from_ase(frames)

    def __len__(self):
        return len(self.frames)

    def __iter__(self):
        return iter(self.frames)

    def __getitem__(self, index):
        """A frame by index, or a Trajectory by slice."""
        if isinstance(index, slice):
            return Trajectory(self.frames[index], dict(self.metadata))
        return self.frames[index]

    @property
    def n_frames(self) -> int:
        return len(self.frames)

    @property
    def n_atoms(self) -> int:
        """Atoms in the first frame, 0 when there is no frame."""
        return self.frames[0].n_atoms if self.frames else 0

    @property
    def species(self) -> list[str] | None:
        """The species of the first frame; they rarely change along a run."""
        return self.frames[0].species if self.frames else None

    @property
    def positions(self) -> np.ndarray:
        """(n_frames, n_atoms, 3) in Angstrom."""
        return self._stack("positions")

    @property
    def cells(self) -> np.ndarray:
        """(n_frames, 3, 3) in Angstrom; raises when a frame has no cell."""
        return self._stack("cell")

    def append(self, frame: Structure) -> None:
        self.frames.append(frame)

    def has(self, name: str) -> bool:
        """Whether every frame holds `name`."""
        return bool(self.frames) and all(
            frame.get(name) is not None for frame in self.frames
        )

    def available(self) -> list[str]:
        """Everything every frame holds, so everything `get` can return."""
        if not self.frames:
            return []
        names = [n for n in self.frames[0].available() if self.has(n)]
        return names

    def get(self, name: str) -> np.ndarray:
        """
        One quantity across the run, frame axis first.

        Anything a frame holds: a field ('positions', 'energy'), a per-atom
        array ('charge'), or a per-frame value ('step', 'time').
        """
        values = [frame.get(name) for frame in self.frames]
        missing = [i for i, value in enumerate(values) if value is None]
        if missing or not values:
            raise KeyError(
                f"{name!r} is not in {'every' if values else 'any'} frame of "
                f"this trajectory; it has: {', '.join(self.available())}"
            )
        try:
            return np.array(values)
        except ValueError:  # frames of different sizes
            return np.array(values, dtype=object)

    def set_cells(self, cells, pbc=True) -> None:
        """
        Attach a box to every frame, from a file that carries the cell alone.

        `cells` is one cell for the whole run, or one per frame: a (3,3)
        matrix, three lengths or six parameters, as `core.structure.as_cell`
        takes them, or an array of one of those per frame.

        A (3,3) array is the one shape both readings fit; it is taken for a
        single lattice matrix, so a cell per frame is best given as (N,3,3).
        """
        cells = np.asarray(cells, dtype=float)
        one_cell = cells.ndim == 1 or cells.shape == (3, 3)

        if not one_cell and len(cells) != len(self.frames):
            raise ValueError(
                f"got {len(cells)} cells for {len(self.frames)} frames"
            )

        for i, frame in enumerate(self.frames):
            frame.cell = as_cell(cells if one_cell else cells[i])
            frame.pbc = (pbc,) * 3 if isinstance(pbc, bool) else tuple(pbc)

    def _stack(self, name: str) -> np.ndarray:
        values = [frame.get(name) for frame in self.frames]
        if not values or any(value is None for value in values):
            raise KeyError(f"not every frame of this trajectory has a {name}")
        return np.stack(values)
