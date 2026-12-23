"""
Reader of the '.d2d.npz' files the writing layer produces.

A run parsed once can be saved (see d2d.writers) and read back here, which is
what makes a big run bearable to work with: a CP2K '-pos-1.xyz' of 100 MB
takes seconds to parse and a moment to load, and a wavefunction restart walked
record by record becomes an array read straight off disk.

One reader, `read_saved`, opens the archive and says what is in it; one
builder per core data structure puts it back together. They take the file in
the 'file' role, as every other parser takes its files::

    parse("d2d", "trajectory",       {"file": "run.d2d.npz"})
    parse("d2d", "atomic_orbitals",  {"file": "orbitals.d2d.npz"})

The file says which structure it holds, so asking for the wrong one is an
error naming the right one rather than something odd further down.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core.atomic_orbitals import AtomicOrbitals
from ..core.structure import Structure
from ..core.thermodynamics import Thermodynamics
from ..core.trajectory import Trajectory
from ..writers.saved import VERSION


# Where a run this library saved is kept: the project's own folder first, as
# `writers.save` puts it there, then anything named that way beside the run.
FILES = {
    "structure": {"file": (".d2d/*.d2d.npz", "*.d2d.npz")},
    "trajectory": {"file": (".d2d/*.d2d.npz", "*.d2d.npz")},
    "thermodynamics": {"file": (".d2d/*.d2d.npz", "*.d2d.npz")},
    "atomic_orbitals": {"file": (".d2d/*.d2d.npz", "*.d2d.npz")},
}


def read_saved(path: str | Path) -> dict:
    """
    Open a '.d2d.npz' and give back what it holds.

    Returns
    -------
    dict with keys
        'header' : dict   what was written about the file: which structure it
                          holds, when it was written, the run's metadata
        'values' : dict   name -> array, exactly as they went in
        'metadata': dict  of the run itself
    """
    path = Path(path)
    try:
        archive = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as error:
        raise ValueError(
            f"{path} cannot be read as a saved data structure: {error}"
        ) from None

    with archive:
        if "__d2d__" not in archive.files:
            raise ValueError(
                f"{path} is a numpy archive but not one d2d wrote; it holds "
                f"{', '.join(archive.files[:6])}"
            )
        header = json.loads(str(archive["__d2d__"]))
        values = {name: archive[name] for name in archive.files
                  if name != "__d2d__"}

    version = header.get("version", 0)
    if version > VERSION:
        raise ValueError(
            f"{path} was written by a newer d2d (file version {version}, this "
            f"one reads up to {VERSION}); update d2d to read it"
        )

    return {"header": header, "values": values,
            "metadata": header.get("metadata", {})}


# --- core data structures -------------------------------------------------


def structure(file, *, convert_units: bool = True) -> Structure:
    """
    Read a Structure back from the file it was saved to.

    `convert_units` is taken and ignored: what was saved is already in the
    canonical units, since that is what a core data structure holds.
    """
    saved = _opened(file, "structure")
    return _structure_from(saved["values"], "", saved["metadata"])


def trajectory(file, *, convert_units: bool = True) -> Trajectory:
    """Read a Trajectory back, however its frames were written."""
    saved = _opened(file, "trajectory")
    values, header = saved["values"], saved["header"]

    if header.get("frames") == "stacked":
        frames = _unstack(values, header)
    else:
        frames = [
            _structure_from(values, f"frames/{index}/", {})
            for index in range(header.get("n_frames", 0))
        ]
    return Trajectory(frames, dict(saved["metadata"]))


def thermodynamics(file, *, convert_units: bool = True) -> Thermodynamics:
    """Read a Thermodynamics back, with the units it was saved with."""
    saved = _opened(file, "thermodynamics")
    values = saved["values"]

    series = {name: array for name, array in values.items()
              if "/" not in name and not name.startswith("__")}
    extra = {name.split("/", 1)[1]: array for name, array in values.items()
             if name.startswith("extra/")}

    return Thermodynamics(
        **series,
        extra=extra,
        units=dict(saved["header"].get("units", {})),
        metadata=dict(saved["metadata"]),
    )


def atomic_orbitals(file, *, convert_units: bool = True) -> AtomicOrbitals:
    """Read an AtomicOrbitals back, with the geometry saved alongside it."""
    saved = _opened(file, "atomic_orbitals")
    values, header = saved["values"], saved["header"]

    fields = {name: values[name]
              for name in ("coefficients", "eigenvalues", "occupations",
                           "ao_atom", "ao_label", "ao_species")
              if name in values}
    for name in ("ao_label", "ao_species"):
        if name in fields:
            fields[name] = [str(item) for item in fields[name]]

    return AtomicOrbitals(
        **fields,
        structure=(_structure_from(values, "structure/", {})
                   if header.get("has_structure") else None),
        arrays={name.split("/", 1)[1]: array for name, array in values.items()
                if name.startswith("arrays/")},
        info=dict(header.get("info", {})),
        metadata=dict(saved["metadata"]),
    )


# --- putting the pieces back together --------------------------------------


def _opened(file, wanted: str) -> dict:
    """The file, once it is known to hold what is being asked of it."""
    saved = read_saved(file)
    held = saved["header"].get("structure")

    if held != wanted:
        raise LookupError(
            f"{file} holds a {held}, not a {wanted}; read it with "
            f"parse('d2d', {held!r}, {{'file': ...}})"
        )
    return saved


def _structure_from(values: dict, prefix: str, metadata: dict) -> Structure:
    """One Structure out of the arrays written under `prefix`."""
    plain = json.loads(str(values[prefix + "__values__"])) \
        if prefix + "__values__" in values else {}

    fields = {}
    for name in ("species", "positions", "labels", "cell",
                 "reciprocal_lattice", "forces", "stress", "bonds",
                 "bond_orders"):
        if prefix + name in values:
            fields[name] = values[prefix + name]
    for name in ("species", "labels", "bond_orders"):
        if name in fields:
            fields[name] = [str(item) for item in fields[name]]

    arrays = {name.split("arrays/", 1)[1]: array
              for name, array in values.items()
              if name.startswith(prefix + "arrays/")}

    return Structure(
        **fields,
        arrays=arrays,
        info=plain.get("info", {}),
        metadata=dict(plain.get("metadata") or metadata),
        **{name: plain[name] for name in
           ("pbc", "charge", "multiplicity", "chiral", "space_group", "energy")
           if plain.get(name) is not None},
    )


def _unstack(values: dict, header: dict) -> list[Structure]:
    """
    The frames of a run written along one frame axis.

    Everything of the run as a whole - the species, the bonds, the cell when
    it never moves - is put back on every frame, and everything with a frame
    axis is handed out a row at a time.
    """
    plain = json.loads(str(values["__values__"])) if "__values__" in values else {}
    n_frames = header.get("n_frames", 0)
    per_frame_metadata = plain.get("frame_metadata") or [{}] * n_frames

    shared = {name: values[name]
              for name in ("species", "labels", "bonds", "bond_orders")
              if name in values}
    for name in ("species", "labels", "bond_orders"):
        if name in shared:
            shared[name] = [str(item) for item in shared[name]]

    arrays = {name.split("arrays/", 1)[1]: array
              for name, array in values.items() if name.startswith("arrays/")}
    info = {name.split("info/", 1)[1]: array
            for name, array in values.items() if name.startswith("info/")}

    frames = []
    for index in range(n_frames):
        frame = dict(shared)
        for name, saved_as in (("positions", "positions"), ("cell", "cells"),
                               ("forces", "forces"), ("stress", "stresses"),
                               ("reciprocal_lattice", "reciprocal_lattices")):
            if saved_as in values:
                frame[name] = values[saved_as][index]
        if "energies" in values and np.isfinite(values["energies"][index]):
            frame["energy"] = float(values["energies"][index])

        frames.append(Structure(
            **frame,
            arrays={name: array[index] for name, array in arrays.items()},
            info={name: _scalar(column[index]) for name, column in info.items()},
            metadata=dict(per_frame_metadata[index]),
            **{name: plain[name] for name in
               ("pbc", "chiral", "charge", "multiplicity", "space_group")
               if plain.get(name) is not None},
        ))
    return frames


def _scalar(value):
    """A numpy value as the plain number or string a frame was given."""
    return value.item() if isinstance(value, np.generic) else value
