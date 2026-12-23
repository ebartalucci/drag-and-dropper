"""
Writers of the '.d2d.npz' file, one per core data structure.

A saved file is a core data structure as it stands, so that a run parsed once
does not have to be parsed again: a 100 MB '-pos-1.xyz' becomes a file that
loads in a moment, and a project that needs the same run in five places reads
it five times for nothing.

It is a numpy archive, which needs nothing but numpy to read or write. Every
array goes in as an array under its own name, and everything that is not one -
the flexible dicts, the scalars, which structure this is - goes in as one JSON
entry, so a file can be looked at with `numpy.load` alone::

    run.d2d.npz
      __d2d__          {"structure": "trajectory", "version": 1, ...}
      positions        float64 (2011, 2592, 3)
      cells            float64 (2011, 3, 3)
      species          <U2     (2592,)
      info/step        int64   (2011,)

Names are flat and use '/' to say where a value belongs: 'arrays/charge' is a
per-atom array, 'info/step' a per-frame one, 'structure/positions' the geometry
a set of orbitals is drawn on.

Every writer here takes the object and the path, and is called through
`writers.save`, which picks the one for what it is given.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..core.atomic_orbitals import AtomicOrbitals
from ..core.structure import Structure
from ..core.thermodynamics import Thermodynamics
from ..core.trajectory import Trajectory

# What a reader can expect to understand. Raise it when a change would stop an
# older d2d from reading a newer file; `parsers.saved` refuses what it is too
# old for rather than reading it wrong.
VERSION = 1

SUFFIX = ".d2d.npz"

# Fields of Structure that are arrays, and the ones that are plain values.
_STRUCTURE_ARRAYS = ("species", "positions", "labels", "cell",
                     "reciprocal_lattice", "forces", "stress", "bonds",
                     "bond_orders")
_STRUCTURE_VALUES = ("pbc", "charge", "multiplicity", "chiral", "space_group",
                     "energy")

_THERMO_ARRAYS = ("step", "time", "temperature", "pressure", "volume",
                  "density", "potential", "kinetic", "total", "conserved")

_ORBITAL_ARRAYS = ("coefficients", "eigenvalues", "occupations", "ao_atom",
                   "ao_label", "ao_species")


def structure(data: Structure, path) -> Path:
    """Write one Structure: its fields, its arrays and what a file said."""
    return _write("structure", _structure_of(data, ""), data.metadata, path)


def trajectory(data: Trajectory, path) -> Path:
    """
    Write a Trajectory, stacked along the frame axis where it can be.

    A run whose frames are the same size, of the same atoms, holding the same
    quantities - which is what an MD run is - goes in as one array per
    quantity with the frames first, which is both the smallest and the fastest
    thing to read back. Anything else (a mol2 of two different molecules, a
    run whose cell appears halfway through) goes in frame by frame instead,
    and the header says which of the two it is.
    """
    stacked = _stack(data)
    if stacked is not None:
        return _write("trajectory", stacked, data.metadata, path,
                      n_frames=len(data), frames="stacked")

    values = {}
    for index, frame in enumerate(data.frames):
        values.update(_structure_of(frame, f"frames/{index}/"))
    return _write("trajectory", values, data.metadata, path,
                  n_frames=len(data), frames="one by one")


def thermodynamics(data: Thermodynamics, path) -> Path:
    """Write a Thermodynamics: every series it holds, and its units."""
    values = {name: getattr(data, name) for name in _THERMO_ARRAYS
              if getattr(data, name) is not None}
    values.update({f"extra/{name}": series
                   for name, series in data.extra.items()})

    return _write("thermodynamics", values, data.metadata, path,
                  units=data.units)


def atomic_orbitals(data: AtomicOrbitals, path) -> Path:
    """
    Write an AtomicOrbitals, the geometry it belongs to along with it.

    The coefficients are what makes this worth saving: reading them back out
    of a numpy archive is immediate, where the wavefunction restart they came
    from has to be walked record by record.
    """
    values = {name: getattr(data, name) for name in _ORBITAL_ARRAYS
              if getattr(data, name) is not None}
    values.update({f"arrays/{name}": array
                   for name, array in data.arrays.items()})
    if data.structure is not None:
        values.update(_structure_of(data.structure, "structure/"))

    return _write("atomic_orbitals", values, data.metadata, path,
                  info=data.info, has_structure=data.structure is not None)


# --- what each structure is made of ----------------------------------------


def _structure_of(data: Structure, prefix: str) -> dict:
    """
    One Structure as named arrays, under `prefix`.

    The prefix is what lets a Structure be written inside something else: on
    its own it is 'positions', inside a trajectory 'frames/3/positions', and
    inside a set of orbitals 'structure/positions'.
    """
    values = {prefix + name: getattr(data, name) for name in _STRUCTURE_ARRAYS
              if getattr(data, name) is not None}
    values.update({f"{prefix}arrays/{name}": array
                   for name, array in data.arrays.items()})

    plain = {name: getattr(data, name) for name in _STRUCTURE_VALUES}
    values[prefix + "__values__"] = _json({
        **plain,
        "info": data.info,
        "metadata": data.metadata if prefix else {},
    })
    return values


def _stack(data: Trajectory) -> dict | None:
    """
    A whole run as one array per quantity, or None when its frames differ.

    Frames have to hold the same atoms, the same quantities and the same
    number of values for stacking to mean anything; the moment they do not,
    the run is written frame by frame instead.
    """
    if not data.frames:
        return {}

    first = data.frames[0]
    names = set(first.arrays)
    for frame in data.frames:
        if frame.n_atoms != first.n_atoms or set(frame.arrays) != names:
            return None
        if frame.species != first.species or frame.labels != first.labels:
            return None
        if (frame.positions is None) != (first.positions is None):
            return None
        if (frame.cell is None) != (first.cell is None):
            return None

    values = {}
    for name in ("species", "labels", "bonds", "bond_orders"):
        if getattr(first, name) is not None:
            values[name] = np.asarray(getattr(first, name))

    for name in ("positions", "cell", "forces"):
        if all(getattr(frame, name) is not None for frame in data.frames):
            values[_PLURAL.get(name, name)] = np.stack(
                [getattr(frame, name) for frame in data.frames]
            )

    # per-frame energy and stress: an energy missing from a frame is NaN
    energies = [frame.energy for frame in data.frames]
    if any(energy is not None for energy in energies):
        values["energies"] = np.array(
            [np.nan if energy is None else float(energy) for energy in energies])
    for name in ("stress", "reciprocal_lattice"):
        if all(getattr(frame, name) is not None for frame in data.frames):
            values[_PLURAL.get(name, name)] = np.stack(
                [np.asarray(getattr(frame, name), dtype=float)
                 for frame in data.frames])

    for name in names:
        values[f"arrays/{name}"] = np.stack(
            [frame.arrays[name] for frame in data.frames]
        )

    for key in sorted(set(first.info)):
        if all(key in frame.info for frame in data.frames):
            column = np.array([frame.info[key] for frame in data.frames])
            if column.dtype != object:
                values[f"info/{key}"] = column

    values["__values__"] = _json({
        "pbc": first.pbc,
        "chiral": first.chiral,
        "charge": first.charge,
        "multiplicity": first.multiplicity,
        "space_group": first.space_group,
        "frame_metadata": [frame.metadata for frame in data.frames],
    })
    return values


# 'cell' is one per frame, so a run of them is 'cells'.
_PLURAL = {"cell": "cells", "stress": "stresses",
           "reciprocal_lattice": "reciprocal_lattices"}


# --- writing them out ------------------------------------------------------


def _write(kind: str, values: dict, metadata: dict, path, **header) -> Path:
    """
    Put the arrays and the header in a '.d2d.npz' at `path`.

    A path naming a folder is taken as a project to save into rather than as
    a file: the run lands in its '.d2d' folder, under the name of the file it
    was read from, which is where a project keeps what it has already parsed.
    """
    path = _as_file(path, metadata, kind)
    path.parent.mkdir(parents=True, exist_ok=True)

    arrays = {name: np.asarray(value) for name, value in values.items()
              if not isinstance(value, str)}
    arrays.update({name: np.array(value) for name, value in values.items()
                   if isinstance(value, str)})
    arrays["__d2d__"] = np.array(_json({
        "format": "d2d",
        "version": VERSION,
        "structure": kind,
        "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metadata": metadata,
        **header,
    }))

    np.savez_compressed(path, **arrays)
    return path


def _as_file(path, metadata: dict, kind: str) -> Path:
    """The file to write: the one named, or one named after the run inside it."""
    path = Path(path)
    if path.is_dir():
        source = Path(metadata.get("source", "")).name
        name = source.split(".")[0] if source else kind
        return path / ".d2d" / f"{name}{SUFFIX}"

    # numpy adds '.npz' to anything that has not got it; say the whole name
    # here instead, so that what is asked for is what appears
    return path if path.name.endswith(".npz") else path.with_name(
        path.name + (SUFFIX if not path.suffix else ".npz")
    )


def _json(value) -> str:
    """A dict as JSON, with whatever numpy left in it turned into numbers."""
    return json.dumps(value, default=_plain)


def _plain(value):
    """What json cannot write by itself: numpy scalars, arrays, tuples, Paths."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (set, tuple)):
        return list(value)
    return str(value)
