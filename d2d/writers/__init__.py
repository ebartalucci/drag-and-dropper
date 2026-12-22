"""
Writers.

They write a core data structure out as it stands, so that what was parsed
once can be read back in a moment instead of being parsed again: the mirror of
the parsing layer, and its file format is the one `parse("d2d", ...)` reads.

    save(trajectory, "run.d2d.npz")       what it is decides how it is written
    save(frame, "snapshot.xyz")           the format follows the name
    write_frames(frames, "snapshots")     a file per frame, named after it
    write_mace(run, "train.xyz")          a training set for MACE
    write_deepmd(run, "dp/train/sys")     ... or for DeePMD
    available()                           what can be written

A writer per core data structure lives in saved.py, for coming back to this
library; structures.py writes the formats every other program reads, for
leaving it, and mlff.py the training sets of machine-learned potentials.
base_writer holds the registry, exactly as base_parser does for
the readers.
"""
from .base_writer import WRITERS, available, kind_of, save, write
from .common import read_electronic_structure, write_electronic_structure
from .mlff import write_deepmd, write_mace
from .structures import (
    pdb_text,
    structure_text,
    write_frames,
    write_pdb,
    write_xyz,
    xyz_text,
)

__all__ = [
    "save", "write", "available", "kind_of", "WRITERS",
    "write_frames", "write_xyz", "write_pdb",
    "structure_text", "xyz_text", "pdb_text",
    "read_electronic_structure", "write_electronic_structure",
    "write_mace", "write_deepmd",
]
