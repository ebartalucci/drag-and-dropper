"""
Parsers for the plain structure file formats, the ones no single code owns.

Readers, each taking the exact path of one file and returning a Trajectory,
of one frame when the file holds one structure:

    read_xyz   -- .xyz, plain or extended (Lattice=..., Properties=...),
                  including the comment line CP2K writes
    read_pdb   -- .pdb, one frame per MODEL or per END
    read_mol2  -- .mol2 (Tripos), one frame per @<TRIPOS>MOLECULE
    read_dcd   -- .dcd, the binary trajectory of CHARMM, NAMD and LAMMPS;
                  positions and box only, so the atoms are named by an
                  optional topology file

and, on top of them:

    read_trajectory -- any of the four, picked by the file extension
    read_structure  -- one frame of any of the four

Every reader takes `start`, `stop` and `step` to read part of a run: a frame
that is not wanted is walked over rather than parsed, which is what makes a
multi-GB .dcd or .xyz usable::

    read_dcd("out.dcd", topology="system.pdb", step=10)   # every 10th frame

Lengths are in Angstrom in all four formats, which is what the core data
structures use, so nothing is converted on the way in.

Core data structures, called through `parsers.parse`::

    parse("xyz",  "trajectory", {"xyz": "run-pos-1.xyz"})
    parse("pdb",  "structure",  {"pdb": "system.pdb"})
    parse("mol2", "structure",  {"mol2": "ligand.mol2"})
    parse("dcd",  "trajectory", {"dcd": "out.dcd", "topology": "system.pdb"})
"""
from __future__ import annotations

from pathlib import Path
import re
import struct
import warnings

import numpy as np

from ..core.elements import guess_symbol, symbol
from ..core.structure import Structure, cell_from_parameters
from ..core.trajectory import Trajectory


# What these formats are called, for whatever wants to find one on its own
# (see workflows.detect). Keyed by format first, since this module holds
# several of them; see cp2k.FILES for how the patterns are read.
FILES = {
    "xyz": {"structure": {"xyz": "*.xyz"}, "trajectory": {"xyz": "*.xyz"}},
    "pdb": {"structure": {"pdb": "*.pdb"}, "trajectory": {"pdb": "*.pdb"}},
    "mol2": {"structure": {"mol2": "*.mol2"}, "trajectory": {"mol2": "*.mol2"}},
    "dcd": {"structure": {"dcd": "*.dcd", "topology": ("*.pdb", "*.data")},
            "trajectory": {"dcd": "*.dcd", "topology": ("*.pdb", "*.data")}},
}


# --- .xyz -----------------------------------------------------------------

# 'key=value' of an extended xyz comment, and 'key = value,' of a CP2K one
_KEY_VALUE = re.compile(r"""([A-Za-z_][\w-]*)\s*=\s*("[^"]*"|'[^']*'|[^\s,]+)""")

# Column names of a 'Properties=' spec -> where they go in a Structure
_XYZ_COLUMNS = {
    "species": "species",
    "symbol": "species",
    "symbols": "species",
    "pos": "positions",
    "positions": "positions",
    "force": "forces",
    "forces": "forces",
    "vel": "velocities",
    "velo": "velocities",
    "velocities": "velocities",
    "charge": "charge",
    "charges": "charge",
}

# What an extended xyz comment calls a per-frame quantity -> our name, keyed
# in lowercase. 'i' and 'E' are CP2K's: ' i = 10, time = 5.0, E = -4268.18'.
# Its 'E' stays 'E' because it is in Hartree, whereas the 'energy=' of an
# extended xyz is in eV, which is what a Structure holds; the CP2K parser
# converts it.
_XYZ_INFO = {"i": "step", "step": "step", "time": "time", "energy": "energy",
             "e": "E"}


def read_xyz(path, start: int = 0, stop: int | None = None, step: int = 1) -> Trajectory:
    """
    Parse an '.xyz' file, plain or extended.

    A frame is 'number of atoms', a comment line, then one line per atom. The
    comment is read as far as it says anything: an extended xyz 'Lattice="..."'
    becomes the cell, 'Properties=...' names the columns, and any other
    'key=value' lands in `info`, which covers the line CP2K writes above every
    frame of a '-pos-1.xyz'.

    Without a 'Properties=' spec the columns are the usual symbol, x, y, z;
    anything past the fourth column is kept as `arrays['extra']`.

    Parameters
    ----------
    path
        Path to the '.xyz' file.
    start, stop, step
        Frames to read, as a slice of the file: from `start`, up to but not
        including `stop`, every `step`th one.

    Returns
    -------
    Trajectory
    """
    path = Path(path)
    frames = []

    with open(path) as handle:
        index = 0
        while True:
            header = handle.readline()
            if not header:
                break
            if not header.strip():
                continue

            try:
                n_atoms = int(header.split()[0])
            except ValueError:
                raise ValueError(
                    f"{path}: this is not an xyz file. Frame {index} should "
                    f"start with the number of atoms, and starts with "
                    f"{header.strip()[:60]!r}.{_suggestion(path)}"
                ) from None

            comment = handle.readline()
            block = [handle.readline() for _ in range(n_atoms)]

            if stop is not None and index >= stop:
                break
            if _wanted(index, start, step):
                if len(block) < n_atoms or (block and not block[-1]):
                    raise ValueError(
                        f"{path}: frame {index} announces {n_atoms} atoms but "
                        f"the file ends before them"
                    )
                frames.append(_xyz_frame(block, comment, path, index))
            index += 1

    return Trajectory(frames, _metadata(path, "xyz", index, len(frames)))


def _xyz_frame(block, comment: str, path: Path, index: int) -> Structure:
    """One frame of an xyz file, from its atom lines and its comment."""
    cell, properties, info = _xyz_comment(comment)
    rows = [line.split() for line in block]

    fields: dict = {"arrays": {}}
    column = 0
    for name, kind, count in properties:
        values = _xyz_column(rows, column, count, kind, path, index)
        column += count

        target = _XYZ_COLUMNS.get(name.lower(), name)
        if target == "species":
            fields["species"] = [symbol(v) or v for v in values[:, 0]]
        elif target in ("positions", "forces"):
            fields[target] = values.astype(float)
        else:
            fields["arrays"][target] = values if count > 1 else values[:, 0]

    if rows and column < len(rows[0]):     # columns nobody named
        extra = _xyz_column(rows, column, len(rows[0]) - column, "R", path, index)
        fields["arrays"]["extra"] = extra

    energy = info.pop("energy", None)
    periodic = info.pop("pbc", None)
    return Structure(
        cell=cell,
        pbc=cell is not None if periodic is None else _xyz_pbc(periodic),
        energy=energy,
        info=info,
        metadata={"source": str(path), "file_type": "xyz", "frame": index},
        **fields,
    )


def _xyz_comment(comment: str) -> tuple[np.ndarray | None, list, dict]:
    """
    (cell, column spec, per-frame values) out of an xyz comment line.

    Anything the line says as 'key=value' or 'key = value' is kept; what it
    does not say is left out, so a plain xyz comes back with no cell and the
    default columns.
    """
    cell, info = None, {}
    properties = [("species", "S", 1), ("pos", "R", 3)]

    for key, raw in _KEY_VALUE.findall(comment or ""):
        value = raw.strip("\"'").strip().rstrip(",")
        name = key.lower()

        if name == "lattice":
            numbers = [float(v) for v in value.split()]
            if len(numbers) == 9:
                cell = np.array(numbers).reshape(3, 3)
        elif name == "properties":
            properties = _xyz_properties(value)
        else:
            info[_XYZ_INFO.get(name, key)] = _number(value)

    if (comment or "").strip() and not info and not _KEY_VALUE.search(comment):
        info["comment"] = comment.strip()

    return cell, properties, info


def _xyz_properties(spec: str) -> list[tuple[str, str, int]]:
    """
    The columns of an extended xyz, from 'species:S:1:pos:R:3:forces:R:3'.

    Each triplet is a name, a type ('S' text, 'R' real, 'I' integer,
    'L' logical) and how many columns it takes.
    """
    parts = spec.split(":")
    if len(parts) % 3:
        raise ValueError(f"malformed xyz Properties spec: {spec!r}")
    return [(parts[i], parts[i + 1].upper(), int(parts[i + 2]))
            for i in range(0, len(parts), 3)]


def _xyz_pbc(value) -> tuple | bool:
    """The 'pbc="T T F"' of an extended xyz comment."""
    flags = [word.upper().startswith("T") for word in str(value).split()]
    return tuple(flags) if len(flags) == 3 else bool(flags and flags[0])


def _xyz_column(rows, first: int, count: int, kind: str, path: Path, index: int):
    """`count` columns of an xyz frame, starting at `first`, as an (N, count) array."""
    if not rows:                       # a frame of no atoms
        return np.empty((0, count), dtype=str if kind == "S" else float)

    try:
        chunk = [row[first:first + count] for row in rows]
        if any(len(values) != count for values in chunk):
            raise IndexError
    except IndexError:
        raise ValueError(
            f"{path}: frame {index} has fewer columns than its Properties "
            f"spec asks for"
        ) from None

    if kind == "S":
        return np.array(chunk, dtype=str)
    if kind == "I":
        return np.array(chunk, dtype=float).astype(int)
    if kind == "L":
        return np.array([[v.upper().startswith("T") for v in values]
                         for values in chunk], dtype=bool)
    return np.array(chunk, dtype=float)


# --- .pdb -----------------------------------------------------------------

# 'REMARK Step 530, E = -75.795', written above each frame of a CP2K .pdb
_PDB_REMARK = re.compile(r"Step\s+(-?\d+)|\bE\s*=\s*(-?\d+\.?\d*(?:[eE][-+]?\d+)?)"
                         r"|time\s*=\s*(-?\d*\.?\d+(?:[eE][-+]?\d+)?)")


def read_pdb(path, start: int = 0, stop: int | None = None, step: int = 1) -> Trajectory:
    """
    Parse a '.pdb' file, of one structure or of many.

    Columns are read where the PDB standard puts them, falling back on
    whitespace for the coordinates of the loosely formatted files codes write.
    Read per atom: the name, the element (guessed from the name when the file
    leaves the column blank), the residue and chain it belongs to, its
    occupancy and its temperature factor. Read per frame: the CRYST1 cell and
    space group, the CONECT bonds, and the 'Step'/'E =' of a CP2K REMARK.

    A new frame starts at every MODEL, and at every atom that follows an END,
    so both a multi-model file and the frames a code simply concatenates are
    read as a trajectory.

    Parameters
    ----------
    path
        Path to the '.pdb' file.
    start, stop, step
        Frames to read, as in `read_xyz`.

    Returns
    -------
    Trajectory
    """
    path = Path(path)
    frames, index = [], 0
    atoms, bonds, info, cell, space_group = [], [], {}, None, None

    def close():
        """Turn what has been read so far into a frame, if it holds atoms."""
        nonlocal atoms, bonds, info, index
        if atoms:
            if _wanted(index, start, step) and (stop is None or index < stop):
                frames.append(_pdb_frame(atoms, bonds, cell, space_group,
                                         info, path, index))
            index += 1
        atoms, bonds, info = [], [], {}

    with open(path, errors="replace") as handle:
        for line in handle:
            # the record name is the first six columns, or the first word of
            # them when a code wrote its atoms without counting columns
            record = line[:6].split()[0] if line[:6].strip() else ""

            if record in ("ATOM", "HETATM"):
                atoms.append(_pdb_atom(line, path))
            elif record == "CRYST1":
                cell, space_group = _pdb_cryst1(line)
            elif record == "CONECT":
                bonds.extend(_pdb_conect(line))
            elif record == "MODEL":
                close()
                model = line[10:14].strip()
                if model:
                    info["model"] = int(model)
            elif record in ("ENDMDL", "END"):
                close()
                if stop is not None and index >= stop:
                    break
            elif record == "REMARK":
                info.update(_pdb_remark(line))

    close()
    return Trajectory(frames, _metadata(path, "pdb", index, len(frames)))


def _pdb_atom(line: str, path: Path) -> dict:
    """One ATOM/HETATM record, by the columns the standard gives them."""
    try:
        position = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
    except ValueError:
        return _pdb_atom_by_fields(line, path)

    return {
        "name": line[12:16].strip(),
        "residue_name": line[17:20].strip(),
        "chain": line[21:22].strip(),
        "residue_id": line[22:26].strip(),
        "position": position,
        "occupancy": _float(line[54:60]),
        "temperature_factor": _float(line[60:66]),
        "element": line[76:78].strip(),
    }


def _pdb_atom_by_fields(line: str, path: Path) -> dict:
    """
    An atom of a pdb a code wrote without counting columns.

    Nothing is where the standard puts it, so the only thing to go on is the
    line itself: the position is the first three numbers in a row after the
    atom name, and the element is the last field when it is a symbol.
    """
    fields = line.split()

    for first in range(2, len(fields) - 2):
        try:
            position = [float(value) for value in fields[first:first + 3]]
        except ValueError:
            continue
        return {
            "name": fields[2] if len(fields) > 2 else "",
            "residue_name": "", "chain": "", "residue_id": "",
            "position": position,
            "occupancy": None, "temperature_factor": None,
            "element": fields[-1] if symbol(fields[-1]) else "",
        }

    raise ValueError(f"{path}: cannot read an atom out of {line!r}")


def _pdb_frame(atoms, bonds, cell, space_group, info, path: Path, index: int) -> Structure:
    """One frame of a pdb file, from the records read for it."""
    names = [atom["name"] for atom in atoms]
    elements = [symbol(atom["element"]) for atom in atoms]
    guessed = [found is None for found in elements]
    species = [found or guess_symbol(name) or name
               for found, name in zip(elements, names)]

    arrays = {}
    for key in ("residue_name", "chain", "residue_id"):
        values = [atom[key] for atom in atoms]
        if any(values):
            arrays[key] = np.array(values)
    for key in ("occupancy", "temperature_factor"):
        values = [atom[key] for atom in atoms]
        if any(value is not None for value in values):
            arrays[key] = np.array([np.nan if v is None else v for v in values])

    return Structure(
        species=species,
        positions=[atom["position"] for atom in atoms],
        labels=names,
        cell=cell,
        pbc=cell is not None,
        space_group=space_group,
        bonds=_pdb_bonds(bonds, len(atoms)),
        arrays=arrays,
        info=dict(info),
        metadata={"source": str(path), "file_type": "pdb", "frame": index,
                  "species_guessed": any(guessed)},
    )


def _pdb_cryst1(line: str) -> tuple[np.ndarray | None, str | None]:
    """
    The cell and space group of a CRYST1 record.

    Read where the standard puts them, and off the fields themselves for the
    codes that write the six numbers in columns of their own width.
    """
    try:
        parameters = [float(line[start:start + width]) for start, width in
                      ((6, 9), (15, 9), (24, 9), (33, 7), (40, 7), (47, 7))]
        return cell_from_parameters(*parameters), line[55:66].strip() or None
    except ValueError:
        pass

    fields = line.split()[1:]
    try:
        parameters = [float(value) for value in fields[:6]]
    except (ValueError, IndexError):
        return None, None
    if len(parameters) < 6:
        return None, None

    rest = fields[6:]
    if rest and rest[-1].isdigit():        # the Z value, not the space group
        rest = rest[:-1]
    return cell_from_parameters(*parameters), " ".join(rest) or None


def _pdb_conect(line: str) -> list[tuple[int, int]]:
    """The bonds of a CONECT record, as pairs of atom serial numbers."""
    fields = [line[start:start + 5].strip() for start in range(6, 31, 5)]
    numbers = [int(value) for value in fields if value.lstrip("-").isdigit()]
    return [(numbers[0], other) for other in numbers[1:]]


def _pdb_bonds(bonds, n_atoms: int) -> np.ndarray | None:
    """
    CONECT pairs as 0-based indices, each bond once.

    Serial numbers usually run 1..N, which is what is assumed here; a file
    numbering its atoms otherwise simply gets no bonds rather than wrong ones.
    """
    pairs = {(min(i, j) - 1, max(i, j) - 1) for i, j in bonds}
    pairs = {(i, j) for i, j in pairs if 0 <= i < n_atoms and 0 <= j < n_atoms}
    return np.array(sorted(pairs)) if pairs else None


def _pdb_remark(line: str) -> dict:
    """'Step', 'time =' (fs) and 'E =' out of a REMARK line, when it carries them."""
    info = {}
    for step, energy, time in _PDB_REMARK.findall(line):
        if step:
            info["step"] = int(step)
        if energy:
            info["E"] = float(energy)
        if time:
            info["time"] = float(time)
    return info


# --- .mol2 ----------------------------------------------------------------


def read_mol2(path, start: int = 0, stop: int | None = None, step: int = 1) -> Trajectory:
    """
    Parse a Tripos '.mol2' file, of one molecule or of many.

    Read per molecule: the ATOM records (name, type, position, partial charge,
    substructure), the BOND records with their order, and a CRYSIN cell when
    there is one. The molecule name and its charge model are kept in `info`.

    The element comes from the atom type where that is a SYBYL one, which is
    where a mol2 states it ('C.ar' -> C); a force field's own type says
    nothing about the element, however much it looks like one ('na' is an
    aromatic nitrogen in GAFF, not sodium), and the atom name is read instead.

    Parameters
    ----------
    path
        Path to the '.mol2' file.
    start, stop, step
        Molecules to read, as in `read_xyz`.

    Returns
    -------
    Trajectory
    """
    path = Path(path)
    frames, index = [], 0
    sections: dict[str, list[str]] = {}
    current = None

    def close():
        nonlocal sections, index
        if sections.get("ATOM"):
            if _wanted(index, start, step) and (stop is None or index < stop):
                frames.append(_mol2_frame(sections, path, index))
            index += 1
        sections = {}

    with open(path, errors="replace") as handle:
        for line in handle:
            if line.startswith("@<TRIPOS>"):
                current = line[len("@<TRIPOS>"):].strip().upper()
                if current == "MOLECULE":
                    close()
                    if stop is not None and index >= stop:
                        break
                sections.setdefault(current, [])
            elif current is not None and line.strip() and not line.startswith("#"):
                sections[current].append(line.rstrip("\n"))

    close()
    return Trajectory(frames, _metadata(path, "mol2", index, len(frames)))


def _mol2_frame(sections: dict, path: Path, index: int) -> Structure:
    """One molecule of a mol2 file, from its sections."""
    names, types, positions, charges = [], [], [], []
    residue_names, residue_ids = [], []

    for line in sections.get("ATOM", []):
        fields = line.split()
        if len(fields) < 6:
            raise ValueError(f"{path}: cannot read an atom out of {line!r}")
        names.append(fields[1])
        positions.append([float(v) for v in fields[2:5]])
        types.append(fields[5])
        residue_ids.append(fields[6] if len(fields) > 6 else "")
        residue_names.append(fields[7] if len(fields) > 7 else "")
        charges.append(float(fields[8]) if len(fields) > 8 else np.nan)

    species = [_mol2_species(kind, name) for kind, name in zip(types, names)]

    arrays = {"atom_type": np.array(types)}
    if not np.all(np.isnan(charges)):
        arrays["charge"] = np.array(charges)
    for key, values in (("residue_name", residue_names),
                        ("residue_id", residue_ids)):
        if any(values):
            arrays[key] = np.array(values)

    bonds, orders = _mol2_bonds(sections.get("BOND", []), len(names))
    cell, space_group = _mol2_crysin(sections.get("CRYSIN", []))

    return Structure(
        species=species,
        positions=positions,
        labels=names,
        cell=cell,
        pbc=cell is not None,
        space_group=space_group,
        bonds=bonds,
        bond_orders=orders,
        arrays=arrays,
        info=_mol2_molecule(sections.get("MOLECULE", [])),
        metadata={"source": str(path), "file_type": "mol2", "frame": index},
    )


def _mol2_species(kind: str, name: str) -> str:
    """
    The element of a mol2 atom: its type when that names one, its name if not.

    SYBYL puts the element in the type, written as a symbol is written:
    'C.ar', 'N.4', 'Fe'. A force field puts its own type there instead, and
    those read as elements they are not - antechamber writes GAFF, where 'na'
    is an aromatic nitrogen and not sodium, 'cd' an aromatic carbon and not
    cadmium, 'os' an ester oxygen and not osmium. The capitalisation is what
    tells them apart, so a type that is not spelt as a symbol is left alone
    and the atom name ('N1', 'C10') is what the element comes from.
    """
    base = kind.split(".")[0]
    if "." in kind or base == symbol(base) or len(base) == 1:
        # 'C.ar', 'Fe', 'c': the type is spelt as a symbol, so it is one
        return symbol(base) or guess_symbol(name) or name
    # 'na', 'cd', 'c3', 'ha': a force field's own type, which says nothing
    # about the element beyond what the name already says better
    return guess_symbol(name) or symbol(base) or name


def _mol2_molecule(lines: list[str]) -> dict:
    """The name, type and charge model of a @<TRIPOS>MOLECULE section."""
    info = {}
    if lines:
        info["name"] = lines[0].strip()
    if len(lines) > 2:
        info["molecule_type"] = lines[2].strip()
    if len(lines) > 3:
        info["charge_type"] = lines[3].strip()
    return info


def _mol2_bonds(lines: list[str], n_atoms: int):
    """The BOND records as 0-based index pairs and their orders."""
    bonds, orders = [], []
    for line in lines:
        fields = line.split()
        if len(fields) < 4:
            continue
        i, j = int(fields[1]) - 1, int(fields[2]) - 1
        if 0 <= i < n_atoms and 0 <= j < n_atoms:
            bonds.append((i, j))
            orders.append(fields[3])
    return (np.array(bonds), orders) if bonds else (None, None)


def _mol2_crysin(lines: list[str]):
    """The cell of a @<TRIPOS>CRYSIN section, and its space group number."""
    if not lines:
        return None, None
    fields = lines[0].split()
    if len(fields) < 6:
        return None, None
    cell = cell_from_parameters(*[float(v) for v in fields[:6]])
    return cell, fields[6] if len(fields) > 6 else None


# --- .dcd -----------------------------------------------------------------


def read_dcd(
    path, topology=None, start: int = 0, stop: int | None = None, step: int = 1
) -> Trajectory:
    """
    Parse a '.dcd' binary trajectory, as written by CHARMM, NAMD and LAMMPS.

    A dcd holds coordinates and, usually, the box: no names, no masses, no
    charges. `topology` is a structure file of the same atoms, in any format
    this module reads, whose names, elements, bonds and per-atom data are put
    on every frame; without it the frames have positions alone. That data is
    shared between the frames rather than copied, since a run of thousands of
    them repeats the same names: changing it in one frame changes it in all.

    The box record is six numbers, (A, gamma, B, beta, alpha, C). Codes
    disagree on whether the three angles are degrees or their cosines, so a
    value within [-1, 1] is read as a cosine and anything else as degrees,
    which is what every reader of this format does.

    Parameters
    ----------
    path
        Path to the '.dcd' file.
    topology
        Optional '.pdb', '.xyz' or '.mol2' file naming the atoms.
    start, stop, step
        Frames to read, as in `read_xyz`. Frames that are not wanted are
        skipped over without being read, so a stride costs next to nothing.

    Returns
    -------
    Trajectory
    """
    path = Path(path)
    template = read_structure(topology) if topology is not None else None

    frames = []
    with open(path, "rb") as handle:
        header = _dcd_header(handle, path)
        n_atoms = header["n_atoms"]
        if template is not None and template.n_atoms != n_atoms:
            raise ValueError(
                f"{path} has {n_atoms} atoms but {topology} has "
                f"{template.n_atoms}"
            )

        index = 0
        while stop is None or index < stop:
            wanted = _wanted(index, start, step)
            frame = _dcd_frame(handle, header, wanted, path, index, template)
            if frame is None:               # end of file
                break
            if wanted:
                frames.append(frame)
            index += 1

    metadata = _metadata(path, "dcd", index, len(frames))
    metadata.update(header["metadata"])
    if topology is not None:
        metadata["topology"] = str(topology)
    return Trajectory(frames, metadata)


def _dcd_header(handle, path: Path) -> dict:
    """
    The three header records of a dcd: control block, titles, number of atoms.

    Returns what reading the frames needs: the number of atoms, whether each
    frame carries a box, the byte order, and the run's own bookkeeping.
    """
    first = handle.read(4)
    if len(first) < 4:
        raise ValueError(f"{path} is not a dcd file: it is empty")

    endian = "<" if struct.unpack("<i", first)[0] == 84 else ">"
    if struct.unpack(f"{endian}i", first)[0] != 84:
        raise ValueError(f"{path} is not a dcd file: bad first record")

    block = handle.read(84)
    if block[:4] != b"CORD":
        raise ValueError(f"{path} is not a dcd file: missing the CORD tag")
    handle.read(4)                                   # closing record marker

    control = struct.unpack(f"{endian}20i", block[4:84])
    charmm = control[19] != 0
    if charmm:
        timestep = struct.unpack(f"{endian}f", block[4 + 9 * 4:4 + 10 * 4])[0]
    else:                                            # X-PLOR writes a double
        timestep = struct.unpack(f"{endian}d", block[4 + 9 * 4:4 + 11 * 4])[0]

    titles = _dcd_record(handle, endian, path)
    n_titles = struct.unpack(f"{endian}i", titles[:4])[0] if len(titles) >= 4 else 0
    title = " ".join(
        titles[4 + 80 * i:4 + 80 * (i + 1)]
        .decode("ascii", "replace").replace("\x00", " ").strip()
        for i in range(max(n_titles, 0))
    ).strip()

    n_atoms = struct.unpack(f"{endian}i", _dcd_record(handle, endian, path))[0]

    if control[8]:
        raise NotImplementedError(
            f"{path} was written with {control[8]} fixed atoms, which this "
            f"reader does not handle: the frames after the first hold the "
            f"free atoms only"
        )

    return {
        "endian": endian,
        "n_atoms": n_atoms,
        "has_cell": bool(charmm and control[10]),
        "fourth_dimension": bool(charmm and control[11]),
        "first_step": control[1],
        "every": control[2],
        "metadata": {
            "code": "CHARMM/NAMD/LAMMPS dcd",
            "title": title,
            "n_frames_declared": control[0],
            "first_step": control[1],
            "every": control[2],
            # in the time unit of whichever code wrote the file, so it is
            # reported rather than turned into a time axis here
            "timestep": timestep,
        },
    }


def _dcd_frame(handle, header, wanted: bool, path: Path, index: int, template):
    """One frame of a dcd, or None at the end of the file."""
    endian, n_atoms = header["endian"], header["n_atoms"]

    cell = None
    if header["has_cell"]:
        box = _dcd_record(handle, endian, path, skip=not wanted)
        if box is None:
            return None
        if wanted:
            cell = _dcd_cell(struct.unpack(f"{endian}6d", box))

    positions = []
    for _ in range(3):
        block = _dcd_record(handle, endian, path, skip=not wanted)
        if block is None:
            if positions:
                warnings.warn(f"{path}: frame {index} is truncated", stacklevel=3)
            return None
        if wanted:
            positions.append(np.frombuffer(block, dtype=f"{endian}f4", count=n_atoms))

    if header["fourth_dimension"]:
        _dcd_record(handle, endian, path, skip=True)

    if not wanted:
        return _SKIPPED

    frame = Structure(
        positions=np.stack(positions, axis=1).astype(float),
        cell=cell,
        pbc=cell is not None,
        info={"step": header["first_step"] + index * header["every"]},
        metadata={"source": str(path), "file_type": "dcd", "frame": index},
    )
    if template is not None:
        frame.species = template.species
        frame.labels = template.labels
        frame.bonds = template.bonds
        frame.bond_orders = template.bond_orders
        frame.arrays = dict(template.arrays)
    return frame


def _dcd_record(handle, endian: str, path: Path, skip: bool = False):
    """
    One Fortran unformatted record: its length, its bytes, its length again.

    None at the end of the file. With `skip`, the bytes are stepped over
    rather than read, which is how a strided read stays cheap.
    """
    marker = handle.read(4)
    if len(marker) < 4:
        return None

    length = struct.unpack(f"{endian}i", marker)[0]
    if skip:
        handle.seek(length, 1)
        data = b""
    else:
        data = handle.read(length)
        if len(data) < length:
            return None

    closing = handle.read(4)
    if len(closing) < 4 or struct.unpack(f"{endian}i", closing)[0] != length:
        raise ValueError(f"{path} is not a valid dcd file: broken record")
    return data


def _dcd_cell(box) -> np.ndarray:
    """
    The (3,3) cell of a dcd box record, (A, gamma, B, beta, alpha, C).

    The angles are cosines in CHARMM and degrees in some other writers; a
    value in [-1, 1] is taken for a cosine, anything else for degrees.
    """
    a, gamma, b, beta, alpha, c = box
    angles = [np.degrees(np.arccos(value)) if -1.0 <= value <= 1.0 else value
              for value in (alpha, beta, gamma)]
    return cell_from_parameters(a, b, c, *angles)


# a frame that was walked over rather than read
_SKIPPED = Structure()


# --- any of them ----------------------------------------------------------

# file extension -> its reader
READERS = {
    ".xyz": read_xyz,
    ".pdb": read_pdb,
    ".ent": read_pdb,
    ".mol2": read_mol2,
    ".dcd": read_dcd,
}


def read_trajectory(path, **options) -> Trajectory:
    """
    Parse any structure file this module knows, picked by its extension.

    Options are the reader's own (`start`, `stop`, `step`, and `topology` for
    a dcd).
    """
    path = Path(path)
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        raise LookupError(
            f"no reader for a {path.suffix!r} file; there is one for "
            f"{', '.join(sorted(READERS))}"
        )
    return reader(path, **options)


def read_structure(path, index: int = 0, **options) -> Structure:
    """
    One frame of any structure file this module knows, the first by default.

    A negative index counts from the end, but reaching it means reading the
    whole file: `read_structure(path)` on a long trajectory reads one frame.
    """
    if index >= 0:
        options.setdefault("start", index)
        options.setdefault("stop", index + 1)
    trajectory = read_trajectory(path, **options)

    if not trajectory.frames:
        raise ValueError(f"{path} holds no structure at frame {index}")
    return trajectory[0 if index >= 0 else index]


# --- core data structures -------------------------------------------------
#
# These formats are in Angstrom, which is what the core structures use, so
# `convert_units` has nothing to convert; it is taken for the sake of the one
# call signature every parser has.


def xyz_structure(xyz, *, convert_units: bool = True, index: int = 0) -> Structure:
    """Build a Structure out of one frame of an '.xyz' file."""
    return _frame(read_xyz, xyz, index)


def xyz_trajectory(
    xyz, *, convert_units: bool = True,
    start: int = 0, stop: int | None = None, step: int = 1,
) -> Trajectory:
    """Build a Trajectory out of an '.xyz' file."""
    return read_xyz(xyz, start=start, stop=stop, step=step)


def pdb_structure(pdb, *, convert_units: bool = True, index: int = 0) -> Structure:
    """Build a Structure out of one frame of a '.pdb' file."""
    return _frame(read_pdb, pdb, index)


def pdb_trajectory(
    pdb, *, convert_units: bool = True,
    start: int = 0, stop: int | None = None, step: int = 1,
) -> Trajectory:
    """Build a Trajectory out of a '.pdb' file."""
    return read_pdb(pdb, start=start, stop=stop, step=step)


def mol2_structure(mol2, *, convert_units: bool = True, index: int = 0) -> Structure:
    """Build a Structure out of one molecule of a '.mol2' file."""
    return _frame(read_mol2, mol2, index)


def mol2_trajectory(
    mol2, *, convert_units: bool = True,
    start: int = 0, stop: int | None = None, step: int = 1,
) -> Trajectory:
    """Build a Trajectory out of a '.mol2' file."""
    return read_mol2(mol2, start=start, stop=stop, step=step)


def dcd_trajectory(
    dcd, topology=None, *, convert_units: bool = True,
    start: int = 0, stop: int | None = None, step: int = 1,
) -> Trajectory:
    """
    Build a Trajectory out of a '.dcd' file.

    Files
    -----
    dcd
        The '.dcd' file itself, which holds positions and box only.
    topology
        Optional structure file naming the same atoms, e.g. the '.pdb' the
        run was set up from.
    """
    return read_dcd(dcd, topology=topology, start=start, stop=stop, step=step)


def dcd_structure(
    dcd, topology=None, *, convert_units: bool = True, index: int = 0
) -> Structure:
    """Build a Structure out of one frame of a '.dcd' file."""
    return _frame(read_dcd, dcd, index, topology=topology)


def _frame(reader, path, index: int, **options) -> Structure:
    """
    Frame `index` of a file, read by `reader` and by no other.

    A parser is told which format it is being handed, so it reads that format
    rather than the one the extension suggests; `read_structure` is the one
    that goes by the extension.
    """
    if index >= 0:
        options.update(start=index, stop=index + 1)
    trajectory = reader(path, **options)

    if not trajectory.frames:
        raise ValueError(f"{path} holds no structure at frame {index}")
    return trajectory[0 if index >= 0 else index]


# --- shared ---------------------------------------------------------------


def _wanted(index: int, start: int, step: int) -> bool:
    """Whether frame `index` is one of those asked for."""
    return index >= start and (index - start) % step == 0


def _suggestion(path: Path) -> str:
    """What to read a file with, when it was handed to the wrong reader."""
    suffix = Path(path).suffix.lower()
    if suffix in READERS:
        return (f" Its extension says {suffix}, which "
                f"{READERS[suffix].__name__} reads.")
    return ""


def _metadata(path: Path, file_type: str, n_seen: int, n_read: int) -> dict:
    """
    What every reader says about the file it read.

    'n_frames' is how many frames came back, 'n_frames_seen' how many the
    reader walked past on the way, which is the whole file unless `stop` cut
    it short.
    """
    return {
        "source": str(path),
        "file_type": file_type,
        "n_frames": n_read,
        "n_frames_seen": n_seen,
    }


def _float(text: str) -> float | None:
    """A number out of a fixed-width field, None when it is blank or bad."""
    try:
        return float(text)
    except ValueError:
        return None


def _number(text: str):
    """A value out of a comment: an int or a float when it is one, else text."""
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text
