"""
Machine-learned force-field data: MACE's extended xyz and DeePMD's npy sets.

Both are the same thing written twice: frames with an energy, forces and,
for periodic cells, a stress - the labels a potential is trained on, or the
predictions it makes. They come back as a Trajectory whose frames carry them
in `energy`, `forces` and `stress`, so every analyser works on them as it does
on an AIMD run::

    parse("mace",   "trajectory", {"xyz": "train.xyz"})
    parse("mace",   "trajectory", {"xyz": "test_eval.xyz"}, labels="MACE_")
    parse("deepmd", "trajectory", {"types": "dp/train/t0000_C6H18N2.Pb-I/type.raw"})

MACE
    An extended xyz in which the labels sit under a prefix: 'REF_energy',
    'REF_forces', 'REF_stress' for the training data, 'MACE_energy', ...
    for what `mace_eval_configs` writes. `labels` picks the prefix; left
    out, the first of REF_, MACE_ and none that the file has is taken. The
    quantities under the other prefixes stay in `info` and `arrays`, so a
    file holding both reference and prediction keeps both. A stress may be
    nine numbers, six (Voigt) or ASE's '_JSON [[...]]'.

DeePMD
    A system folder: 'type.raw' (one type index per atom), 'type_map.raw'
    (the element of each index) and one or more 'set.*' folders holding
    'coord.npy' and 'box.npy' and, when labelled, 'energy.npy', 'force.npy'
    and 'virial.npy'. The virial is DeePMD's -V * stress (eV), so the stress
    is -virial / V, as ASE would hold it.

Units: Angstrom and eV stay as they are; the stress becomes GPa, keeping
ASE's sign, exactly as `parsers.ase_io` does. The way back out is
`writers.mlff`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core.structure import Structure
from ..core.trajectory import Trajectory
from .structures import read_xyz

EV_PER_A3_IN_GPA = 160.21766208

PREFIXES = ("REF_", "MACE_", "")

# what the files are called, for anything detecting a run (see workflows.detect)
FILES = {
    "mace": {
        "structure": {"xyz": ("*.extxyz", "train*.xyz", "valid*.xyz",
                              "test*.xyz", "*_eval*.xyz")},
        "trajectory": {"xyz": ("*.extxyz", "train*.xyz", "valid*.xyz",
                               "test*.xyz", "*_eval*.xyz")},
    },
    "deepmd": {
        "structure": {"types": ("type.raw",)},
        "trajectory": {"types": ("type.raw",)},
    },
}


# --- MACE extended xyz -------------------------------------------------------


def read_mace(path, *, labels: str | None = None, start: int = 0,
              stop: int | None = None, step: int = 1) -> Trajectory:
    """
    Every frame of a MACE extended xyz, with the labels under `labels`.

    `labels` is the prefix of the quantities to put in energy, forces and
    stress ('REF_', 'MACE_', or '' for plain 'energy'/'forces'); None takes
    the first of those the first frame has.
    """
    run = read_xyz(path, start=start, stop=stop, step=step)
    prefix = labels if labels is not None else _prefix_of(run)

    for frame in run:
        _apply_labels(frame, prefix)

    run.metadata.update({"code": "MACE", "labels": prefix})
    return run


def _prefix_of(run: Trajectory) -> str:
    """The first prefix the first frame has an energy or forces under."""
    if not len(run):
        return ""
    first = run[0]
    for prefix in PREFIXES:
        if (f"{prefix}energy" in first.info
                or f"{prefix}forces" in first.arrays
                or (prefix == "" and (first.energy is not None
                                      or first.forces is not None))):
            return prefix
    return ""


def _apply_labels(frame: Structure, prefix: str) -> None:
    """Move the `prefix` energy, forces and stress into their own fields."""
    if prefix:
        energy = frame.info.pop(f"{prefix}energy", None)
        if energy is not None:
            frame.energy = float(energy)
        forces = frame.arrays.pop(f"{prefix}forces", None)
        if forces is not None:
            frame.forces = np.asarray(forces, dtype=float).reshape(-1, 3)
    stress = frame.info.pop(f"{prefix}stress", None)
    if stress is not None:
        frame.stress = stress_tensor(stress) * EV_PER_A3_IN_GPA
    virial = frame.info.pop(f"{prefix}virial", None)
    if virial is not None and frame.stress is None and frame.cell is not None:
        volume = abs(np.linalg.det(np.asarray(frame.cell, dtype=float)))
        frame.stress = -stress_tensor(virial) / volume * EV_PER_A3_IN_GPA


def stress_tensor(value) -> np.ndarray:
    """
    A 3x3 out of whatever an extended xyz holds: nine numbers, six in Voigt
    order (xx yy zz yz xz xy), a 3x3, or ASE's '_JSON [[...]]' string.
    """
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("_JSON"):
            value = json.loads(text[len("_JSON"):])
        else:
            value = [float(v) for v in text.replace(",", " ").split()]
    array = np.asarray(value, dtype=float).ravel()
    if array.size == 9:
        return array.reshape(3, 3)
    if array.size == 6:
        xx, yy, zz, yz, xz, xy = array
        return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    raise ValueError(f"a stress is 6 or 9 numbers, not {array.size}")


# --- DeePMD npy system -------------------------------------------------------


def read_deepmd(system, *, start: int = 0, stop: int | None = None,
                step: int = 1) -> Trajectory:
    """
    Every frame of a DeePMD system folder (all its 'set.*' in order).

    `system` is the folder holding 'type.raw', or 'type.raw' itself.
    """
    folder = Path(system)
    if folder.is_file():
        folder = folder.parent
    types = np.loadtxt(folder / "type.raw", dtype=int, ndmin=1)
    type_map = folder / "type_map.raw"
    if type_map.is_file():
        names = type_map.read_text().split()
        species = [names[t] for t in types]
    else:
        species = [f"X{t}" for t in types]          # no map: a placeholder each
    n_atoms = len(types)

    sets = sorted(folder.glob("set.*"))
    if not sets:
        raise FileNotFoundError(f"{folder} holds no set.* folder")

    frames, index = [], 0
    for set_dir in sets:
        data = {name: _load(set_dir, name)
                for name in ("coord", "box", "energy", "force", "virial")}
        if data["coord"] is None:
            raise FileNotFoundError(f"{set_dir} has no coord.npy")
        for row in range(len(data["coord"])):
            if stop is not None and index >= stop:
                break
            if index >= start and (index - start) % step == 0:
                frames.append(_deepmd_frame(data, row, species, n_atoms,
                                            set_dir, index))
            index += 1

    return Trajectory(frames, {"source": str(folder), "code": "DeePMD",
                               "file_type": "deepmd", "n_frames_in_file": index})


def _load(folder: Path, name: str):
    path = folder / f"{name}.npy"
    return np.load(path) if path.is_file() else None


def _deepmd_frame(data, row, species, n_atoms, set_dir, index) -> Structure:
    cell = None if data["box"] is None else data["box"][row].reshape(3, 3)
    stress = None
    if data["virial"] is not None and cell is not None:
        volume = abs(np.linalg.det(cell))
        stress = -data["virial"][row].reshape(3, 3) / volume * EV_PER_A3_IN_GPA
    return Structure(
        species=list(species),
        positions=data["coord"][row].reshape(n_atoms, 3).astype(float),
        cell=cell,
        pbc=(True, True, True) if cell is not None else (False, False, False),
        energy=None if data["energy"] is None else float(data["energy"][row]),
        forces=None if data["force"] is None
        else data["force"][row].reshape(n_atoms, 3).astype(float),
        stress=stress,
        metadata={"source": str(set_dir), "file_type": "deepmd", "frame": index},
    )


# --- parsers, for `parse("mace" | "deepmd", ...)` -----------------------------


def mace_trajectory(xyz, *, convert_units: bool = True, labels: str | None = None,
                    start: int = 0, stop: int | None = None,
                    step: int = 1) -> Trajectory:
    """A Trajectory out of a MACE extended xyz (training data or predictions)."""
    return read_mace(xyz, labels=labels, start=start, stop=stop, step=step)


def mace_structure(xyz, *, convert_units: bool = True, labels: str | None = None,
                   index: int = -1) -> Structure:
    """One frame (the last by default) of a MACE extended xyz."""
    return read_mace(xyz, labels=labels)[index]


def deepmd_trajectory(types, *, convert_units: bool = True, start: int = 0,
                      stop: int | None = None, step: int = 1) -> Trajectory:
    """A Trajectory out of a DeePMD system, named by its 'type.raw'."""
    return read_deepmd(types, start=start, stop=stop, step=step)


def deepmd_structure(types, *, convert_units: bool = True,
                     index: int = -1) -> Structure:
    """One frame (the last by default) of a DeePMD system, named by its 'type.raw'."""
    return read_deepmd(types)[index]
