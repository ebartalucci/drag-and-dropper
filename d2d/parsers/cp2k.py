"""
Parsers for CP2K output files.

Readers, each taking the exact path of one file:
    read_cell      -- *.cell  written by MOTION%PRINT%CELL   (NPT box evolution)
    read_ener      -- *.ener  written by MOTION%PRINT%ENERGY (MD energetics)
    read_ao_labels -- *-ao_matrices-*.Log written by DFT%PRINT%AO_MATRICES:
                      which atom and which basis function every AO row is
    read_wfn       -- *-RESTART.wfn, the MO coefficients, their energies and
                      their occupations, as unformatted Fortran records

Both files are plain column-formatted text with a single '#' header line.
CP2K *appends* to them when a run is restarted, so the same step can appear
more than once; see `dedupe_restarts` below.

The positions of an MD run go to a '-pos-1.xyz', or to a '.pdb' or a '.dcd'
when MOTION%PRINT%TRAJECTORY%FORMAT says so. Whichever it is, it is an
ordinary file of that format (parsers.structures reads them all, picked by the
extension), with CP2K's own line above each frame: ' i = 10, time = 5.0,
E = -4268.18' in an xyz, 'REMARK Step 10, E = -4268.18' in a pdb.

Two things are left for here: that energy is in Hartree, so it is converted,
and the file carries no box of its own along an NPT run, so the box comes from
the '.cell' file, matched to the frames on the step.

Core data structures, called through `parsers.parse`:
    thermodynamics  -- from the 'ener' file
    trajectory      -- from the 'pos' file, and the 'cell' and 'vel' files if any
    structure       -- one frame of the same
    atomic_orbitals -- from the 'wfn' restart, the 'ao' matrix print that names
                       its rows, and the structure file the run was done on
"""
from __future__ import annotations

from pathlib import Path
import re
import warnings

import numpy as np

from ..core.atomic_orbitals import AtomicOrbitals
from ..core.structure import Structure
from ..core.thermodynamics import Thermodynamics
from ..core.trajectory import Trajectory
from ..core.units import canonical_unit, convert
from .cp2k_electronic import (  # noqa: F401  (re-exported for parse("cp2k", "electronic"))
    electronic,
    organize_pdos,
    read_band_structure,
    read_pdos,
)
from .structures import read_structure, read_trajectory

# What a CP2K run leaves in its folder: role -> what the file is called, for
# whatever wants to find one on its own (see workflows.detect). A role with
# several shapes takes a tuple, and a role nothing matches is simply not found,
# which is what makes an optional one optional.
FILES = {
    "thermodynamics": {"ener": "*.ener"},
    "trajectory": {"pos": ("*-pos-*.xyz", "*-pos-*.pdb", "*-pos-*.dcd"),
                   "cell": "*.cell", "vel": "*-vel-*.xyz"},
    "structure": {"pos": ("*-pos-*.xyz", "*-pos-*.pdb", "*-pos-*.dcd"),
                  "cell": "*.cell"},
    "atomic_orbitals": {"wfn": "*-RESTART.wfn",
                        "ao": "*ao_matrices*.Log",
                        "topology": ("*.pdb", "*.xyz")},
    "electronic": {"bands": "*.bs", "pdos": "*.pdos", "out": "*.out",
                   "hartree": "*v_hartree*.cube"},
}

# CP2K native units for these two files
_CELL_UNITS = {"time": "fs", "cell": "Angstrom", "volume": "Angstrom^3"}
_ENER_UNITS = {"time": "fs", "energy": "Hartree", "temperature": "K",
               "used_time": "s"}


def read_cell(path: str | Path, dedupe_restarts: bool = True) -> dict:
    """
    Parse a CP2K '.cell' file (cell evolution along an MD/cell-opt run).

    Parameters
    ----------
    path
        Path to the '.cell' file.
    dedupe_restarts
        If True (default), keep only the last occurrence of each step and sort
        by step. CP2K appends to the file on restart, which duplicates the
        steps between the last restart dump and the point where the previous
        run stopped.

    Returns
    -------
    dict with keys
        'step'    : (N,)     int   MD step index
        'time'    : (N,)     float simulation time, fs
        'cell'    : (N,3,3)  float lattice matrix per frame, Angstrom.
                             Row 0 = A, row 1 = B, row 2 = C.
        'volume'  : (N,)     float cell volume, Angstrom^3
        'lengths' : (N,3)    float |A|, |B|, |C|, Angstrom
        'angles'  : (N,3)    float alpha, beta, gamma, degrees
        'columns' : list[str]      raw column labels from the header
        'units'   : dict
        'metadata': dict
    """
    path = Path(path)
    columns, data = _read_table(path)

    if data.shape[1] < 12:
        raise ValueError(
            f"{path}: expected at least 12 columns in a CP2K .cell file, "
            f"got {data.shape[1]}"
        )

    if dedupe_restarts:
        data = _dedupe(data)

    cell = data[:, 2:11].reshape(-1, 3, 3)
    lengths, angles = _cell_parameters(cell)

    return {
        "step": data[:, 0].astype(int),
        "time": data[:, 1],
        "cell": cell,
        "volume": data[:, 11],
        "lengths": lengths,
        "angles": angles,
        "columns": columns,
        "units": dict(_CELL_UNITS),
        "metadata": {"source": str(path), "code": "CP2K", "file_type": "cell",
                     "n_frames": len(data)},
    }


def read_ener(path: str | Path, dedupe_restarts: bool = True) -> dict:
    """
    Parse a CP2K '.ener' file (energetics along an MD run).

    Parameters
    ----------
    path
        Path to the '.ener' file.
    dedupe_restarts
        See `read_cell`.

    Returns
    -------
    dict with keys
        'step'        : (N,) int   MD step index
        'time'        : (N,) float simulation time, fs
        'kinetic'     : (N,) float kinetic energy, Hartree
        'temperature' : (N,) float instantaneous temperature, K
        'potential'   : (N,) float potential energy, Hartree
        'conserved'   : (N,) float conserved quantity, Hartree
        'used_time'   : (N,) float wall time per printed step, s
        'columns'     : list[str]  raw column labels from the header
        'units'       : dict
        'metadata'    : dict
    """
    path = Path(path)
    columns, data = _read_table(path)

    if data.shape[1] < 7:
        raise ValueError(
            f"{path}: expected at least 7 columns in a CP2K .ener file, "
            f"got {data.shape[1]}"
        )

    if dedupe_restarts:
        data = _dedupe(data)

    return {
        "step": data[:, 0].astype(int),
        "time": data[:, 1],
        "kinetic": data[:, 2],
        "temperature": data[:, 3],
        "potential": data[:, 4],
        "conserved": data[:, 5],
        "used_time": data[:, 6],
        "columns": columns,
        "units": dict(_ENER_UNITS),
        "metadata": {"source": str(path), "code": "CP2K", "file_type": "ener",
                     "n_frames": len(data)},
    }


# --- orbitals: the AO matrix print, and the wavefunction restart -----------


def read_ao_labels(path: str | Path, matrix: str | None = None) -> dict:
    """
    Parse the AO labels out of a printed CP2K AO matrix.

    DFT%PRINT%AO_MATRICES writes matrices over the basis functions, each row
    headed by the atom and the atomic orbital it belongs to::

        1    1  N     2s        1.864528     0.072780
        2    1  N     3s        0.072780     0.002841
        3    1  N     3py       0.000000     0.000000

    Only that heading is read, and only from the first block of columns, which
    is where every row appears once: the numbers are never needed, so a 20 MB
    per-iteration dump costs a fraction of a second.

    Parameters
    ----------
    path
        The '*-ao_matrices-*.Log' file.
    matrix
        Which printed matrix to read the labels from ('OVERLAP MATRIX',
        'DENSITY MATRIX', 'KOHN-SHAM MATRIX'). None takes the first there is;
        they all name their rows the same way.

    Returns
    -------
    dict with keys
        'atom'    : (n_ao,) int  atom of each row, 0-based
        'species' : (n_ao,) str  element of that atom
        'ao'      : (n_ao,) str  name of the basis function, '2s', '4d-2', ...
        'matrix'  : str          which matrix the labels came from
        'metadata': dict
    """
    path = Path(path)
    labels: dict[int, tuple[int, str, str]] = {}
    atom = species = None
    read = matrix is None
    found = matrix is None
    came_from = matrix or ""

    with open(path, errors="replace") as handle:
        for line in handle:
            if "MATRIX" in line.upper():
                if matrix and matrix.upper() in line.upper():
                    read = found = True
                    came_from = line.strip()
                    labels.clear()
                    atom = species = None
                elif labels:
                    break                  # the next matrix starts; done
                elif read:
                    came_from = line.strip()
                continue
            if not read:
                continue

            fields = line.split()
            if len(fields) < 2 or all(f.isdigit() for f in fields):
                continue                   # blank, or a row of column numbers
            try:
                row = int(fields[0])
            except ValueError:
                continue
            if row in labels:
                break                      # the second block of columns; done

            if (len(fields) >= 4 and fields[1].isdigit() and fields[2].isalpha()
                    and _is_ao(fields[3])):
                atom, species, name = int(fields[1]), fields[2], fields[3]
            elif atom is not None and _is_ao(fields[1]):
                name = fields[1]           # a row of the same atom as above
            else:
                continue
            labels[row] = (atom - 1, species.capitalize(), name)

    if not labels or not found:
        raise ValueError(
            f"{path}: {matrix!r} is not printed here" if matrix else
            f"{path}: no printed AO matrix here"
            + f"; it holds: {', '.join(list_matrices(path)) or 'none at all'}"
        )

    n_ao = max(labels)
    missing = [row for row in range(1, n_ao + 1) if row not in labels]
    if missing:
        raise ValueError(
            f"{path}: {len(missing)} of the {n_ao} AO rows are not in the "
            f"printed matrix, the first being row {missing[0]}"
        )

    rows = [labels[row] for row in range(1, n_ao + 1)]
    return {
        "atom": np.array([row[0] for row in rows], dtype=int),
        "species": [row[1] for row in rows],
        "ao": [row[2] for row in rows],
        "matrix": came_from,
        "metadata": {"source": str(path), "code": "CP2K",
                     "file_type": "ao_matrices", "n_ao": n_ao},
    }


def list_matrices(path: str | Path) -> list[str]:
    """The AO matrices printed in a file, in the order they come."""
    names = []
    try:
        with open(path, errors="replace") as handle:
            for line in handle:
                text = line.strip()
                if "MATRIX" in text.upper() and len(text) < 80:
                    if text not in names:
                        names.append(text)
    except OSError:
        pass
    return names


def read_wfn(path: str | Path) -> dict:
    """
    Parse a CP2K wavefunction restart, '*-RESTART.wfn'.

    Unformatted Fortran records, in the order CP2K writes them: a header of
    (n_atom, n_spin, n_ao, n_set_max, n_shell_max), three records describing
    the basis, then per spin channel a header of (n_mo, homo, lfomo,
    n_electron), one record holding the eigenvalues followed by the
    occupations, and one record per MO holding its coefficients.

    Returns
    -------
    dict with keys
        'n_atom', 'n_spin', 'n_ao' : int
        'coefficients' : (n_spin, n_ao, n_mo) float
        'eigenvalues'  : (n_spin, n_mo) float, in Hartree as written
        'occupations'  : (n_spin, n_mo) float
        'homo'         : (n_spin,) int, as the file states it, 1-based
        'n_electron'   : (n_spin,) int
        'metadata'     : dict
    """
    path = Path(path)
    with open(path, "rb") as handle:
        header = _record(handle, np.int32, path)
        if len(header) < 3:
            raise ValueError(
                f"{path}: this does not begin like a CP2K wavefunction "
                f"restart (its first record holds {len(header)} integers)"
            )
        n_atom, n_spin, n_ao = (int(header[0]), int(header[1]), int(header[2]))
        for _ in range(3):                 # n_set, n_shell, n_so per atom
            _record(handle, np.int32, path)

        coefficients, eigenvalues, occupations, homo, electrons = [], [], [], [], []
        for spin in range(n_spin):
            counts = _record(handle, np.int32, path)
            n_mo = int(counts[0])
            homo.append(int(counts[1]))
            electrons.append(int(counts[3]) if len(counts) > 3 else 0)

            both = _record(handle, np.float64, path)
            if len(both) < 2 * n_mo:
                raise ValueError(
                    f"{path}: spin {spin + 1} says it has {n_mo} orbitals but "
                    f"gives {len(both)} numbers for their energies and "
                    f"occupations"
                )
            eigenvalues.append(both[:n_mo])
            occupations.append(both[n_mo:2 * n_mo])
            coefficients.append(np.column_stack(
                [_record(handle, np.float64, path) for _ in range(n_mo)]
            ))

    return {
        "n_atom": n_atom,
        "n_spin": n_spin,
        "n_ao": n_ao,
        "coefficients": np.array(coefficients),
        "eigenvalues": np.array(eigenvalues),
        "occupations": np.array(occupations),
        "homo": np.array(homo),
        "n_electron": np.array(electrons),
        "metadata": {"source": str(path), "code": "CP2K", "file_type": "wfn",
                     "n_atoms": n_atom, "n_ao": n_ao, "n_spin": n_spin,
                     "units": {"energy": "Hartree"}},
    }


def _record(handle, dtype, path: Path) -> np.ndarray:
    """
    One unformatted Fortran record: a length, the data, the length again.

    Written by hand rather than with scipy's FortranFile, so that reading a
    wavefunction needs nothing beyond numpy, as the rest of the library does.
    """
    head = handle.read(4)
    if len(head) < 4:
        raise ValueError(f"{path}: the file ends where a record was expected")

    length = int(np.frombuffer(head, dtype=np.int32, count=1)[0])
    data = np.frombuffer(handle.read(length), dtype=dtype)
    tail = handle.read(4)

    if len(data) * data.itemsize != length or len(tail) < 4:
        raise ValueError(f"{path}: a record of {length} bytes is cut short")
    if int(np.frombuffer(tail, dtype=np.int32, count=1)[0]) != length:
        raise ValueError(
            f"{path}: a record says it is {length} bytes long at one end and "
            f"something else at the other; this is not a little-endian "
            f"unformatted Fortran file"
        )
    return data


def _is_ao(name: str) -> bool:
    """Whether a field is the name of a basis function: '2s', '3py', '4d-2'."""
    return bool(name) and name[0].isdigit() and any(c.isalpha() for c in name)


# --- core data structures -------------------------------------------------

# .ener column -> (Thermodynamics field or None, dimension or None)
_ENER_MAP = {
    "step": ("step", None),
    "time": ("time", "time"),
    "kinetic": ("kinetic", "energy"),
    "temperature": ("temperature", "temperature"),
    "potential": ("potential", "energy"),
    "conserved": ("conserved", "energy"),
    "used_time": (None, None),
}


def thermodynamics(
    ener, *, convert_units: bool = True, dedupe_restarts: bool = True
) -> Thermodynamics:
    """
    Build a Thermodynamics out of a CP2K run.

    Files
    -----
    ener
        The '.ener' file written by MOTION%PRINT%ENERGY.
    """
    raw = read_ener(ener, dedupe_restarts=dedupe_restarts)
    series = {name: raw[name] for name in _ENER_MAP}

    thermo = Thermodynamics.from_series(
        series, _ENER_MAP, raw["units"], raw["metadata"], convert_units
    )
    # CP2K prints the conserved quantity but not the total energy; for an MD
    # run the two differ by whatever the thermostat took out or put in.
    thermo.total = thermo.kinetic + thermo.potential
    thermo.units["total"] = thermo.units["potential"]
    # wall time is not a physical quantity of the run, so it is kept as printed
    thermo.units["used_time"] = _ENER_UNITS["used_time"]
    return thermo


def trajectory(
    pos,
    cell=None,
    vel=None,
    *,
    convert_units: bool = True,
    vel_unit: str = "bohr/au_t",
    dedupe_restarts: bool = True,
    start: int = 0,
    stop: int | None = None,
    step: int = 1,
) -> Trajectory:
    """
    Build a Trajectory out of a CP2K run.

    Files
    -----
    pos
        The trajectory written by MOTION%PRINT%TRAJECTORY, in whichever format
        it was asked for: '-pos-1.xyz', or a '.pdb' or '.dcd' of the same run.
    cell
        The '.cell' file written by MOTION%PRINT%CELL. Optional: needed for an
        NPT run, whose box moves, and pointless for anything else. The frames
        it is matched to are the ones whose step it holds.
    vel
        The '-vel-1.xyz' written by MOTION%PRINT%VELOCITIES. Optional: what a
        vibrational density of states is best computed from. Each frame gets
        its velocities as `arrays['velocities']`, in Angstrom/fs, matched on
        the MD step as the cell is.

    Options
    -------
    start, stop, step
        Frames of the 'pos' file to read, which is how a run of thousands of
        frames is looked at without reading them all.
    dedupe_restarts
        Drop the frames a restart printed twice, keeping the later copy, in
        the trajectory as in the '.cell' file (see `read_cell`).
    vel_unit
        The unit the '-vel-1.xyz' is written in: CP2K's default is atomic
        units, bohr per atomic unit of time; a run printing them with
        UNIT angstrom*fs^-1 wants 'Angstrom/fs'.
    """
    run = read_trajectory(pos, start=start, stop=stop, step=step)
    if dedupe_restarts:
        _dedupe_frames(run)

    for frame in run:
        energy = frame.info.pop("E", None)
        if energy is not None:
            frame.energy = float(convert(energy, "Hartree", "energy")) \
                if convert_units else energy

    if cell is not None:
        _attach_cells(run, read_cell(cell, dedupe_restarts=dedupe_restarts), cell)

    if vel is not None:
        _attach_velocities(run, vel, vel_unit if convert_units else None)

    run.metadata.update(code="CP2K", pos=str(pos),
                        units="canonical" if convert_units else "native")
    return run


def structure(
    pos, cell=None, *, convert_units: bool = True,
    dedupe_restarts: bool = True, index: int = 0,
) -> Structure:
    """
    Build a Structure out of one frame of a CP2K run, the first by default.

    Files are those of `trajectory`.
    """
    run = trajectory(pos, cell, convert_units=convert_units,
                     dedupe_restarts=dedupe_restarts,
                     start=max(index, 0),
                     stop=index + 1 if index >= 0 else None)
    if not run.frames:
        raise ValueError(f"{pos} holds no frame {index}")
    return run[0 if index >= 0 else index]


def atomic_orbitals(
    wfn, ao, topology=None, *, convert_units: bool = True,
    matrix: str | None = None,
) -> AtomicOrbitals:
    """
    Build an AtomicOrbitals out of a CP2K calculation.

    Files
    -----
    wfn
        The '*-RESTART.wfn' the run wrote: the MO coefficients, their energies
        and their occupations.
    ao
        An '*-ao_matrices-*.Log' from DFT%PRINT%AO_MATRICES. The restart says
        nothing about what its rows are; this is what names them, so that a
        coefficient can be put on an atom.
    topology
        Optional structure file the calculation was run on ('.pdb', '.xyz',
        ...), which is where the atoms are. Without it the orbitals are still
        read; there is simply nothing to draw them on.

    Options
    -------
    matrix
        Which printed matrix to take the AO labels from ('OVERLAP MATRIX',
        'DENSITY MATRIX', ...); the first there is by default.

    Returns
    -------
    AtomicOrbitals, with the energies in eV.
    """
    orbitals = read_wfn(wfn)
    labels = read_ao_labels(ao, matrix)

    if len(labels["ao"]) != orbitals["n_ao"]:
        raise ValueError(
            f"{ao} names {len(labels['ao'])} atomic orbitals but {wfn} holds "
            f"{orbitals['n_ao']}; the two files are from different runs"
        )

    structure = read_structure(topology) if topology is not None else None
    if structure is not None and structure.n_atoms != orbitals["n_atom"]:
        raise ValueError(
            f"{wfn} is a calculation on {orbitals['n_atom']} atoms but "
            f"{topology} holds {structure.n_atoms}"
        )

    energies = orbitals["eigenvalues"]
    units = {"energy": "Hartree"}
    if convert_units:
        energies = convert(energies, "Hartree", "energy")
        units = {"energy": canonical_unit("energy")}

    metadata = dict(orbitals["metadata"], units=units, ao=str(ao),
                    ao_matrix=labels["matrix"])
    if topology is not None:
        metadata["topology"] = str(topology)

    return AtomicOrbitals(
        coefficients=orbitals["coefficients"],
        eigenvalues=energies,
        occupations=orbitals["occupations"],
        ao_atom=labels["atom"],
        ao_label=labels["ao"],
        ao_species=labels["species"],
        structure=structure,
        info={"n_electron": orbitals["n_electron"].tolist()},
        metadata=metadata,
    )


def _dedupe_frames(run: Trajectory) -> None:
    """
    Keep one frame per MD step, the last one printed, as `_dedupe` does for
    the tables: a restart re-appends the steps since its last dump, and the
    later copy is the one the run continued from. Frames without a step are
    left alone.
    """
    steps = [frame.info.get("step") for frame in run]
    if None in steps or len(set(steps)) == len(steps):
        return
    last = {step: i for i, step in enumerate(steps)}
    run.frames = [run.frames[i] for i in sorted(last.values(), key=lambda i: steps[i])]


def _attach_velocities(run: Trajectory, path, unit: str | None) -> None:
    """
    Put the velocities of a '-vel-1.xyz' on the frames of a '-pos-1' file,
    matched on the MD step, which both of them print. The xyz reader takes the
    three columns for positions; they are velocities here, in `unit`.
    """
    by_step = {}
    for frame in read_trajectory(path):
        velocities = frame.positions
        if unit:
            velocities = convert(velocities, unit, "velocity")
        by_step[frame.info.get("step")] = velocities

    missing = []
    for frame in run:
        found = by_step.get(frame.info.get("step"))
        if found is None or len(found) != frame.n_atoms:
            missing.append(frame.info.get("step"))
        else:
            frame.set_array("velocities", found)

    if missing:
        warnings.warn(
            f"{path} has no velocities for {len(missing)} of the {len(run)} "
            f"frames read (step {missing[0]} is the first); they are left "
            f"without.",
            stacklevel=3,
        )
    run.metadata["vel"] = str(path)


def _attach_cells(run: Trajectory, cells: dict, path) -> None:
    """
    Put the box of a '.cell' file on the frames of a '-pos-1.xyz'.

    The two files are matched on the MD step, which both of them print, so a
    strided read or a '.cell' printed at another frequency still lines up.
    """
    by_step = dict(zip(cells["step"], cells["cell"]))

    missing = []
    for frame in run:
        found = by_step.get(frame.info.get("step"))
        if found is None:
            missing.append(frame.info.get("step"))
        else:
            frame.cell = found
            frame.pbc = (True, True, True)

    if missing:
        warnings.warn(
            f"{path} has no cell for {len(missing)} of the {len(run)} frames "
            f"read (step {missing[0]} is the first); they are left without a "
            f"box.",
            stacklevel=3,
        )
    run.metadata["cell"] = str(path)


def _read_table(path: Path) -> tuple[list[str], np.ndarray]:
    """
    Return (column labels, data array of shape (N, ncols)).

    The header is the leading '#' line; its labels are separated by runs of two
    or more spaces, since single labels contain spaces ('Step Nr.', 'Ax [Angstrom]').
    """
    columns: list[str] = []
    has_data = False
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                if not columns:
                    columns = [c for c in re.split(r"\s{2,}", line.lstrip("#").strip()) if c]
                continue
            if line.strip():
                has_data = True
                break

    if not has_data:
        # loadtxt warns on a file with only a header; return an empty frame set
        return columns, np.empty((0, len(columns)))

    return columns, np.loadtxt(path, comments="#", ndmin=2)


def _dedupe(data: np.ndarray) -> np.ndarray:
    """
    Drop steps duplicated by run restarts, keeping the last occurrence, and
    sort by step.

    On restart CP2K rewinds to the last restart dump and re-appends the steps
    that the killed run had already printed. The later block belongs to the
    trajectory that actually continued, so it wins.
    """
    if len(data) == 0:
        return data

    steps = data[:, 0]
    # np.unique on the reversed steps gives the first hit per step in reverse
    # order, i.e. the last hit in the original, already ordered by step.
    _, first_in_reversed = np.unique(steps[::-1], return_index=True)
    keep = len(steps) - 1 - first_in_reversed
    return data[keep]


def _cell_parameters(cell: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Lattice lengths (N,3) in Angstrom and angles (N,3) in degrees from
    lattice matrices (N,3,3) whose rows are the A, B, C vectors.
    """
    lengths = np.linalg.norm(cell, axis=2)          # (N, 3)

    a, b, c = cell[:, 0], cell[:, 1], cell[:, 2]
    la, lb, lc = lengths[:, 0], lengths[:, 1], lengths[:, 2]

    with np.errstate(invalid="ignore", divide="ignore"):
        alpha = np.sum(b * c, axis=1) / (lb * lc)   # between B and C
        beta = np.sum(a * c, axis=1) / (la * lc)    # between A and C
        gamma = np.sum(a * b, axis=1) / (la * lb)   # between A and B

    cosines = np.clip(np.stack([alpha, beta, gamma], axis=1), -1.0, 1.0)
    return lengths, np.degrees(np.arccos(cosines))
