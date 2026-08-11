"""
Writer for d2d's own common intermediate format.

Code-specific outputs (vasprun.xml, ...) can be large and slow to re-parse
every time you want to replot or re-analyse a calculation. This module
serializes any d2d.core.electronic dataclass tree (ElectronicStructure and
everything hanging off it) to a single JSON file, so the expensive parse
only has to happen once:

    from d2d.parsers.vasp import read_bands
    from d2d.writers.common import write_electronic_structure

    es = read_bands("vasprun.xml")
    write_electronic_structure(es, "bands.d2d.json")

From then on, anything that accepts a calculation path - including the
plotters - can read the .d2d.json file directly instead of the original
code output, with no code-specific parser involved:

    from d2d.io import load_electronic_structure
    es2 = load_electronic_structure("bands.d2d.json")   # auto-detected by name
    plot_bandstructure(es2, ...)

The `.d2d.json` suffix is what d2d.io.loader.detect_code() looks for; if you
name the file differently, pass code="common" explicitly wherever a path is
accepted.
"""
from __future__ import annotations

import dataclasses
import enum
import json
from pathlib import Path

import numpy as np

from d2d.core.electronic import (
    BandStructure,
    ChiralDescriptors,
    DensityOfStates,
    ElectronicStructure,
    SpinType,
)
from d2d.core.structure import Structure

# Dataclasses / enums this format knows how to reconstruct, keyed by the
# "__type__"/"__enum__" tag written alongside their serialized fields.
# Extend these when core/electronic.py grows new dataclasses or enums.
_KNOWN_DATACLASSES = {
    cls.__name__: cls
    for cls in (ElectronicStructure, BandStructure, Structure, DensityOfStates, ChiralDescriptors)
}
_KNOWN_ENUMS = {cls.__name__: cls for cls in (SpinType,)}


def _encode(value):
    if dataclasses.is_dataclass(value):
        return {
            "__type__": type(value).__name__,
            **{f.name: _encode(getattr(value, f.name)) for f in dataclasses.fields(value)},
        }
    if isinstance(value, enum.Enum):
        return {"__enum__": type(value).__name__, "value": value.name}
    if isinstance(value, np.ndarray):
        return {"__ndarray__": True, "dtype": str(value.dtype), "data": value.tolist()}
    if isinstance(value, dict):
        # JSON object keys must be strings; e.g. BandStructure.k_labels uses int keys
        return {"__dict__": True, "items": [[k, _encode(v)] for k, v in value.items()]}
    if isinstance(value, (list, tuple)):
        return [_encode(v) for v in value]
    return value  # already JSON-native: str, float, int, bool, None


def _decode(value):
    if isinstance(value, dict):
        if "__type__" in value:
            cls = _KNOWN_DATACLASSES[value["__type__"]]
            fields = {k: _decode(v) for k, v in value.items() if k != "__type__"}
            return cls(**fields)
        if "__enum__" in value:
            return _KNOWN_ENUMS[value["__enum__"]][value["value"]]
        if "__ndarray__" in value:
            return np.array(value["data"], dtype=value["dtype"])
        if "__dict__" in value:
            return {k: _decode(v) for k, v in value["items"]}
        return {k: _decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode(v) for v in value]
    return value


def write_electronic_structure(structure: ElectronicStructure, path) -> None:
    """Serialize an ElectronicStructure (with its BandStructure/Structure/...) to JSON."""
    Path(path).write_text(json.dumps(_encode(structure)))


def read_electronic_structure(path) -> ElectronicStructure:
    """Read back a file written by write_electronic_structure()."""
    data = json.loads(Path(path).read_text())
    return _decode(data)


# Alias matching the parser contract (read_bands(path) -> ElectronicStructure)
# so d2d.io.load_electronic_structure's dispatch works for this format too.
read_bands = read_electronic_structure
