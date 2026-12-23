"""
Writers of the structure formats every other program reads: '.xyz' and '.pdb'.

The saved '.d2d.npz' of saved.py is for coming back to this library; these are
for leaving it - a snapshot to start another calculation from, a frame to look
at in VMD, a structure to send someone::

    write_xyz(structure, "frame.xyz")
    write_pdb(structure, "frame.pdb")
    write_frames(frames, "snapshots", format="xyz", indices=[512, 1204])

`write_frames` is the one a workflow calls: it writes a file per frame, named
after the run and the frame it came from - 'snapshots_frame0512.xyz' - or all
of them into one file when that is what is wanted, since both formats hold
more than one structure.

What is written is what `parsers.structures` reads: an xyz carries its cell in
the comment line the way an extended xyz does, so a frame written here and read
back is the frame that went in.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core.structure import Structure, cell_from_parameters, cell_parameters

FORMATS = ("xyz", "pdb")

# how a frame is named among its fellows: 'snapshots_frame0512.xyz'
FRAME = "{name}_frame{index}{suffix}"


def xyz_text(structure: Structure, comment: str | None = None) -> str:
    """
    One structure as the text of an '.xyz', without writing it anywhere.

    For whoever holds a file before it is a file: a run being previewed, a
    frame going into an archive, a snapshot handed to another process.
    """
    return _xyz_of(structure, comment)


def pdb_text(structure: Structure, comment: str | None = None) -> str:
    """One structure as the text of a '.pdb'; `xyz_text` for the other format."""
    return _pdb_of(structure, comment) + "END\n"


def structure_text(structure: Structure, format: str = "xyz",
                   comment: str | None = None) -> str:
    """One structure as the text of whichever of the formats is asked for."""
    kind = (format or "xyz").strip().lower().lstrip(".")
    if kind not in FORMATS:
        raise ValueError(
            f"a structure is written as {' or '.join(FORMATS)}, not as {format!r}"
        )
    return xyz_text(structure, comment) if kind == "xyz" else \
        pdb_text(structure, comment)


def write_xyz(structure: Structure, path, comment: str | None = None) -> Path:
    """
    Write one structure as an '.xyz'.

    The comment line carries the cell as 'Lattice="..."' and whatever the
    frame knows about itself (its step, its time), in the extended xyz way
    that this library and most others read.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(xyz_text(structure, comment), encoding="utf-8")
    return path


def write_pdb(structure: Structure, path, comment: str | None = None) -> Path:
    """
    Write one structure as a '.pdb'.

    A CRYST1 line when there is a cell, one ATOM record per atom in the
    columns the standard puts them in, and CONECT records when the structure
    knows its bonds.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(pdb_text(structure, comment), encoding="utf-8")
    return path


def write_frames(
    frames,
    path,
    *,
    format: str = "xyz",
    indices=None,
    one_file: bool = False,
    name: str | None = None,
) -> list[Path]:
    """
    Write a set of frames out, one file each or all in one.

    Parameters
    ----------
    frames
        The structures to write: a Trajectory, or a list of Structures.
    path
        Where they go. A folder puts them in it under `name`; anything else is
        taken as the base name, so 'runs/snapshots' gives
        'runs/snapshots_frame0512.xyz'.
    format
        'xyz' or 'pdb'.
    indices
        What to call each frame - the frame of the run it came from, which is
        what makes the name worth reading. Counted from 0 by default.
    one_file
        Put every frame in a single file instead of one file each. Both
        formats hold several: an xyz simply follows one with the next, a pdb
        wraps each in MODEL / ENDMDL.
    name
        The base name, when `path` is a folder. 'snapshots' by default.

    Returns
    -------
    The files written, in order.
    """
    frames = list(frames)
    if not frames:
        raise ValueError("there are no frames to write")

    kind = (format or "xyz").strip().lower().lstrip(".")
    if kind not in FORMATS:
        raise ValueError(
            f"a frame is written as {' or '.join(FORMATS)}, not as {format!r}"
        )

    indices = list(range(len(frames))) if indices is None else list(indices)
    if len(indices) != len(frames):
        raise ValueError(
            f"{len(frames)} frames were given {len(indices)} numbers to be "
            f"named by"
        )

    base = _base(path, name)
    base.parent.mkdir(parents=True, exist_ok=True)

    if one_file:
        return [_one_file(frames, indices, base, kind)]

    width = max(len(str(max(indices))), 3)
    written = []
    for frame, index in zip(frames, indices):
        where = base.with_name(FRAME.format(
            name=base.name, index=str(index).zfill(width), suffix=f".{kind}"
        ))
        written.append(
            write_xyz(frame, where, _comment(frame, index)) if kind == "xyz"
            else write_pdb(frame, where, _comment(frame, index))
        )
    return written


# --- what each format looks like -------------------------------------------


def _xyz_of(structure: Structure, comment: str | None) -> str:
    """One structure as the text of an xyz file."""
    symbols = _symbols(structure)
    positions = _positions(structure)

    lines = [str(len(positions)), comment or _comment(structure, None)]
    lines += [f"{symbol:<4}{x:>15.8f}{y:>15.8f}{z:>15.8f}"
              for symbol, (x, y, z) in zip(symbols, positions)]
    return "\n".join(lines) + "\n"


def _pdb_of(structure: Structure, comment: str | None) -> str:
    """One structure as the text of a pdb file, without its END."""
    symbols = _symbols(structure)
    positions = _positions(structure)
    labels = structure.labels or symbols
    residues = structure.get("residue_name")
    residue_ids = structure.get("residue_id")

    lines = []
    if comment:
        lines.append(f"REMARK    {comment}"[:80])
    if structure.cell is not None:
        a, b, c, alpha, beta, gamma = cell_parameters(structure.cell)
        # a reader rebuilds the cell from CRYST1 in the standard orientation
        # (a along x, b in the xy plane): the atoms go out in that frame too,
        # or a cell written any other way (a VASP primitive cell, say) comes
        # back with every atom in the wrong place
        standard = cell_from_parameters(a, b, c, alpha, beta, gamma)
        cell = np.asarray(structure.cell, dtype=float)
        if not np.allclose(cell, standard, atol=1e-6):
            positions = np.asarray(positions, dtype=float) @ np.linalg.inv(cell) @ standard
        lines.append(
            f"CRYST1{a:9.3f}{b:9.3f}{c:9.3f}"
            f"{alpha:7.2f}{beta:7.2f}{gamma:7.2f} "
            f"{structure.space_group or 'P 1':<11}{1:>4}"
        )

    for atom, (x, y, z) in enumerate(positions):
        residue = str(residues[atom])[:3] if residues is not None else "UNL"
        number = (str(residue_ids[atom])[:4] if residue_ids is not None
                  else "1")
        lines.append(
            f"ATOM  {atom + 1:>5} {_atom_name(labels[atom]):<4} "
            f"{residue:>3} X{number:>5}   "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{0.0:6.2f}          "
            f"{symbols[atom]:>2}"
        )

    lines += _conect(structure)
    return "\n".join(lines) + "\n"


def _conect(structure: Structure) -> list[str]:
    """The bonds of a structure as CONECT records, when it knows any."""
    if structure.bonds is None or not len(structure.bonds):
        return []

    neighbours: dict[int, list[int]] = {}
    for one, other in structure.bonds:
        neighbours.setdefault(int(one), []).append(int(other) + 1)
        neighbours.setdefault(int(other), []).append(int(one) + 1)

    lines = []
    for atom in sorted(neighbours):
        bonded = sorted(neighbours[atom])
        # a CONECT record holds four; a busier atom takes another line
        for start in range(0, len(bonded), 4):
            row = "".join(f"{other:>5}" for other in bonded[start:start + 4])
            lines.append(f"CONECT{atom + 1:>5}{row}")
    return lines


def _one_file(frames, indices, base: Path, kind: str) -> Path:
    """Every frame in one file: an xyz after another, a pdb as models."""
    path = base.with_suffix(f".{kind}")
    if kind == "xyz":
        text = "".join(_xyz_of(frame, _comment(frame, index))
                       for frame, index in zip(frames, indices))
    else:
        text = ""
        for model, (frame, index) in enumerate(zip(frames, indices), start=1):
            text += (f"MODEL     {model:>4}\n"
                     + _pdb_of(frame, _comment(frame, index))
                     + "ENDMDL\n")
        text += "END\n"

    path.write_text(text, encoding="utf-8")
    return path


# --- the small print -------------------------------------------------------


def _symbols(structure: Structure) -> list[str]:
    """A chemical symbol per atom, 'X' where the file named none."""
    if structure.species is not None:
        return [str(name) for name in structure.species]

    guessed = structure.guess_species() if structure.labels else []
    return [name or "X" for name in guessed] or ["X"] * structure.n_atoms


def _positions(structure: Structure) -> np.ndarray:
    if structure.positions is None:
        raise ValueError("this structure has no positions to write")
    return structure.positions


def _atom_name(label) -> str:
    """An atom name as a pdb writes it, which is four columns at most."""
    return str(label)[:4]


def _comment(structure: Structure, index: int | None) -> str:
    """
    What a frame says about itself, for the line a format keeps for it.

    The cell as an extended xyz writes it, then the frame it came from and
    whatever it knew - its step, its time - so that the file can be read back
    and still say where it is from.
    """
    parts = []
    if structure.cell is not None:
        lattice = " ".join(f"{value:.8f}" for value in structure.cell.ravel())
        parts.append(f'Lattice="{lattice}"')
        parts.append("Properties=species:S:1:pos:R:3")

    if index is not None:
        parts.append(f"frame={index}")
    for name in ("step", "time"):
        value = structure.info.get(name)
        if value is not None:
            parts.append(f"{name}={value}")
    if structure.energy is not None:
        parts.append(f"energy={structure.energy}")

    return " ".join(parts)


def _base(path, name: str | None) -> Path:
    """The name every file written is built from."""
    path = Path(path)
    if path.is_dir():
        return path / (name or "snapshots")
    return path.with_suffix("") if path.suffix else path
