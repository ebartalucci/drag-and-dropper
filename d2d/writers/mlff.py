"""
Training sets for machine-learned force fields: MACE extended xyz, DeePMD npy.

The mirror of `parsers.mlff`: frames that carry an energy, forces and a
stress (an AIMD run read by any parser, a relaxation, ...) written as the
data a potential is trained on::

    write_mace(run, "train.xyz")                       # REF_energy, REF_forces, REF_stress
    write_mace(run, "train.xyz", info={"system": "MBA2PbI4"})
    write_deepmd(run, "dp/train/MBA2PbI4", type_map=["Pb", "I", "C", "N", "H"])

Frames with no energy, or no forces, are not training data; they are
refused rather than written with a hole, unless `require=False`.

Units follow what each code expects: Angstrom and eV, and a stress in eV/A^3
with ASE's sign for MACE (d2d holds it in GPa) or a virial -V * stress in eV
for DeePMD.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core.structure import Structure
from ..core.trajectory import Trajectory

EV_PER_A3_IN_GPA = 160.21766208


def _frames(data) -> list[Structure]:
    if isinstance(data, Structure):
        return [data]
    if isinstance(data, Trajectory):
        return list(data)
    return [frame for run in data for frame in _frames(run)]


def _check(frames, require: bool) -> None:
    if not frames:
        raise ValueError("nothing to write: no frames")
    if not require:
        return
    for index, frame in enumerate(frames):
        missing = [name for name in ("energy", "forces")
                   if getattr(frame, name) is None]
        if frame.species is None or frame.positions is None:
            missing.append("species/positions")
        if missing:
            raise ValueError(
                f"frame {index} has no {', '.join(missing)}: not training data "
                "(pass require=False to write it anyway)"
            )


# --- MACE ----------------------------------------------------------------------


def write_mace(data, path, *, prefix: str = "REF_", info: dict | None = None,
               keep_info: bool = True, require: bool = True,
               append: bool = False) -> Path:
    """
    Write frames as a MACE extended xyz and say where it went.

    data
        A Trajectory, a Structure, or a list of either (frames of several
        runs written into one file).
    prefix
        What the labels are called: 'REF_' gives REF_energy, REF_forces and
        REF_stress, which is what `mace_run_train --energy_key REF_energy
        --forces_key REF_forces --stress_key REF_stress` reads.
    info
        Extra per-frame values written on every frame (e.g. a 'system' or
        'config_type' tag), on top of each frame's own `info` when
        `keep_info` is True.
    append
        Add to the end of an existing file instead of replacing it.
    """
    frames = _frames(data)
    _check(frames, require)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    for frame in frames:
        lines.extend(_mace_frame(frame, prefix, info or {}, keep_info))
    with open(path, "a" if append else "w") as handle:
        handle.write("\n".join(lines) + "\n")
    return path


def _mace_frame(frame: Structure, prefix: str, extra: dict, keep_info: bool):
    n = len(frame.species)
    columns = ["species:S:1", "pos:R:3"]
    if frame.forces is not None:
        columns.append(f"{prefix}forces:R:3")

    header = []
    if frame.cell is not None:
        lattice = " ".join(f"{v:.10f}" for v in np.asarray(frame.cell).ravel())
        header.append(f'Lattice="{lattice}"')
    header.append("Properties=" + ":".join(columns))
    if frame.energy is not None:
        header.append(f"{prefix}energy={frame.energy:.10f}")
    if frame.stress is not None:
        stress = np.asarray(frame.stress, dtype=float) / EV_PER_A3_IN_GPA
        header.append(f'{prefix}stress="'
                      + " ".join(f"{v:.10e}" for v in stress.ravel()) + '"')

    values = {}
    if keep_info:
        values.update({k: v for k, v in frame.info.items()
                       if not str(k).lower() in ("energy", "stress", "virial")})
    values.update(extra)
    for key, value in values.items():
        header.append(f"{key}={_xyz_value(value)}")
    pbc = frame.pbc if frame.cell is not None else (False, False, False)
    header.append('pbc="' + " ".join("T" if p else "F" for p in pbc) + '"')

    rows = [str(n), " ".join(header)]
    positions = np.asarray(frame.positions, dtype=float)
    forces = None if frame.forces is None else np.asarray(frame.forces, dtype=float)
    for i, symbol in enumerate(frame.species):
        row = f"{symbol:<3s}" + "".join(f" {x:16.10f}" for x in positions[i])
        if forces is not None:
            row += "".join(f" {f:16.10f}" for f in forces[i])
        rows.append(row)
    return rows


def _xyz_value(value) -> str:
    if isinstance(value, bool):
        return "T" if value else "F"
    if isinstance(value, (int, float, np.integer, np.floating)):
        return repr(value.item() if hasattr(value, "item") else value)
    if isinstance(value, (list, tuple, np.ndarray)):
        return '"' + " ".join(str(v) for v in np.asarray(value).ravel()) + '"'
    text = str(value)
    return f'"{text}"' if any(c in text for c in ' ="') else text


# --- DeePMD --------------------------------------------------------------------


def write_deepmd(data, folder, *, type_map: list[str] | None = None,
                 set_size: int = 5000, require: bool = True) -> Path:
    """
    Write frames as a DeePMD system folder and say where it went.

    Every frame must have the same atoms in the same order, which is what a
    DeePMD system is; runs of different compositions go into folders of
    their own.

    type_map
        The element of each type index, shared by every system of a training
        set (DeePMD wants the same map throughout). Left out, the elements of
        the frames in order of first appearance.
    set_size
        Frames per 'set.*' folder.
    """
    frames = _frames(data)
    _check(frames, require)
    species = list(frames[0].species)
    for index, frame in enumerate(frames):
        if list(frame.species) != species:
            raise ValueError(f"frame {index} has other atoms than frame 0: "
                             "one DeePMD system holds one composition")
    if type_map is None:
        type_map = list(dict.fromkeys(species))
    unknown = sorted(set(species) - set(type_map))
    if unknown:
        raise ValueError(f"type_map has no {', '.join(unknown)}")

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("set.*"):
        if any(old.iterdir()):
            raise FileExistsError(f"{folder} already holds {old.name}; "
                                  "write into an empty folder")
    (folder / "type_map.raw").write_text("\n".join(type_map) + "\n")
    (folder / "type.raw").write_text(
        "\n".join(str(type_map.index(s)) for s in species) + "\n")

    periodic = all(frame.cell is not None for frame in frames)
    for number, first in enumerate(range(0, len(frames), set_size)):
        chunk = frames[first:first + set_size]
        set_dir = folder / f"set.{number:03d}"
        set_dir.mkdir(exist_ok=True)
        np.save(set_dir / "coord.npy",
                np.array([np.asarray(f.positions, float).ravel() for f in chunk]))
        if periodic:
            np.save(set_dir / "box.npy",
                    np.array([np.asarray(f.cell, float).ravel() for f in chunk]))
        if all(f.energy is not None for f in chunk):
            np.save(set_dir / "energy.npy", np.array([f.energy for f in chunk]))
        if all(f.forces is not None for f in chunk):
            np.save(set_dir / "force.npy",
                    np.array([np.asarray(f.forces, float).ravel() for f in chunk]))
        if periodic and all(f.stress is not None for f in chunk):
            np.save(set_dir / "virial.npy", np.array([_virial(f) for f in chunk]))
    if not periodic:
        (folder / "nopbc").write_text("")
    return folder


def _virial(frame: Structure) -> np.ndarray:
    """DeePMD's virial: -V * stress, in eV, from the stress held in GPa."""
    volume = abs(np.linalg.det(np.asarray(frame.cell, dtype=float)))
    stress = np.asarray(frame.stress, dtype=float) / EV_PER_A3_IN_GPA
    return (-volume * stress).ravel()
