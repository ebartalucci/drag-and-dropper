"""
Parsers for CP2K output files.

Readers, each taking the exact path of one file:
    read_cell  -- *.cell  files written by MOTION%PRINT%CELL   (NPT box evolution)
    read_ener  -- *.ener  files written by MOTION%PRINT%ENERGY (MD energetics)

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
    thermodynamics -- from the 'ener' file
    trajectory     -- from the 'pos' file, and the 'cell' file when there is one
    structure      -- one frame of the same
"""
from __future__ import annotations

from pathlib import Path
import re
import warnings

import numpy as np

from ..core.structure import Structure
from ..core.thermodynamics import Thermodynamics
from ..core.trajectory import Trajectory
from ..core.units import convert
from .structures import read_trajectory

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
    *,
    convert_units: bool = True,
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

    Options
    -------
    start, stop, step
        Frames of the 'pos' file to read, which is how a run of thousands of
        frames is looked at without reading them all.
    dedupe_restarts
        Applies to the '.cell' file, as in `read_cell`.
    """
    run = read_trajectory(pos, start=start, stop=stop, step=step)

    for frame in run:
        energy = frame.info.pop("E", None)
        if energy is not None:
            frame.energy = float(convert(energy, "Hartree", "energy")) \
                if convert_units else energy

    if cell is not None:
        _attach_cells(run, read_cell(cell, dedupe_restarts=dedupe_restarts), cell)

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
