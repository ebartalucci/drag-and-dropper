"""
Bridge to ASE: its Atoms in and out of the core data structures, and every
file format ASE reads (its .traj, extxyz, LAMMPS dumps, ...) through it::

    structure_from_ase(atoms)                  # -> Structure
    trajectory_from_ase(list_of_atoms)         # -> Trajectory
    read_ase("md.traj", step=10)               # -> Trajectory
    read_ase("dump.lammpstrj", format="lammps-dump-text")

    parse("ase", "trajectory", {"file": "md.traj"})

ASE is optional: it is imported when one of these is called, not before.

What is carried over: symbols, positions, cell and periodicity, atoms.info
(so a 'time' or 'step' there reaches the per-frame series), the per-atom
arrays other than numbers and positions, and the energy, forces and stress a
calculator attached to the frame holds. Lengths stay in Angstrom and energies
in eV; the stress goes from ASE's eV/Angstrom^3 (Voigt order) to a 3x3 in GPa,
with ASE's sign kept.
"""
from __future__ import annotations

import numpy as np

from ..core.structure import Structure
from ..core.trajectory import Trajectory

EV_PER_A3_IN_GPA = 160.21766208

# what the files of this 'code' are called, for anything detecting a run
FILES = {
    "structure": {"file": ("*.traj",)},
    "trajectory": {"file": ("*.traj",)},
}


def structure_from_ase(atoms) -> Structure:
    """One ase.Atoms as a Structure."""
    pbc = tuple(bool(p) for p in atoms.pbc)
    cell = np.array(atoms.cell, dtype=float)
    has_cell = any(pbc) or np.abs(cell).sum() > 0
    arrays = {name: np.array(values) for name, values in atoms.arrays.items()
              if name not in ("numbers", "positions")}
    energy, forces, stress = _calculated(atoms)
    return Structure(
        species=atoms.get_chemical_symbols(),
        positions=np.array(atoms.positions, dtype=float),
        cell=cell if has_cell else None,
        pbc=pbc,
        energy=energy, forces=forces, stress=stress,
        arrays=arrays,
        info=dict(atoms.info),
        metadata={"source": "ase"},
    )


def trajectory_from_ase(frames) -> Trajectory:
    """A list of ase.Atoms (or one) as a Trajectory."""
    if not isinstance(frames, (list, tuple)):
        frames = [frames] if hasattr(frames, "positions") else list(frames)
    return Trajectory([structure_from_ase(a) for a in frames],
                      metadata={"source": "ase"})


def read_ase(path, *, start: int = 0, stop: int | None = None, step: int = 1,
             format: str | None = None, **options) -> Trajectory:
    """
    Every frame ASE reads from `path` (between start and stop, every step-th)
    as a Trajectory. `format` and any other option go to ase.io.read as they
    are, e.g. specorder=[...] for a LAMMPS dump that numbers its species.
    """
    from ase.io import read

    stop_ = "" if stop is None else stop
    frames = read(str(path), index=f"{start}:{stop_}:{step}", format=format,
                  **options)
    trajectory = trajectory_from_ase(frames)
    trajectory.metadata["source"] = str(path)
    return trajectory


# --- parsers, for `parse("ase", ...)` ---------------------------------------------


def ase_trajectory(file, *, convert_units: bool = True, start: int = 0,
                   stop: int | None = None, step: int = 1) -> Trajectory:
    """Build a Trajectory out of any file ASE reads."""
    return read_ase(file, start=start, stop=stop, step=step)


def ase_structure(file, *, convert_units: bool = True, index: int = -1) -> Structure:
    """Build a Structure out of one frame (the last by default) of a file ASE reads."""
    from ase.io import read

    return structure_from_ase(read(str(file), index=index))


def _calculated(atoms):
    """Energy, forces, stress (GPa, 3x3) of the attached calculator, None if absent."""
    calc = atoms.calc
    if calc is None:
        return None, None, None
    results = getattr(calc, "results", {}) or {}
    energy = results.get("energy")
    forces = results.get("forces")
    stress = results.get("stress")
    if stress is not None:
        stress = np.asarray(stress, dtype=float)
        if stress.shape == (6,):
            xx, yy, zz, yz, xz, xy = stress
            stress = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        stress = stress * EV_PER_A3_IN_GPA
    return (float(energy) if energy is not None else None,
            np.asarray(forces, dtype=float) if forces is not None else None,
            stress)
