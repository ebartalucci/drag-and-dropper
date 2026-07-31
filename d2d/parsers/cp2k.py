"""
Parsers for CP2K output files.

Currently supported:
    read_cell  -- *.cell  files written by MOTION%PRINT%CELL   (NPT box evolution)
    read_ener  -- *.ener  files written by MOTION%PRINT%ENERGY (MD energetics)

Both files are plain column-formatted text with a single '#' header line.
CP2K *appends* to them when a run is restarted, so the same step can appear
more than once; see `dedupe_restarts` below.
"""
from __future__ import annotations

from pathlib import Path
import re
import numpy as np

from ..core.thermodynamics import Thermodynamics
from .registry import detector, find, pick, register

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
        Path to the '.cell' file. A directory may also be given, in which case
        a unique '*.cell' file inside it is used.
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
    path = _resolve(path, "cell")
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
        Path to the '.ener' file. A directory may also be given, in which case
        a unique '*.ener' file inside it is used.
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
    path = _resolve(path, "ener")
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


@register(software="cp2k", produces="thermodynamics", patterns=("*.ener",))
def _thermodynamics_from_ener(files, **options) -> Thermodynamics:
    """Build Thermodynamics from a CP2K '.ener' file."""
    raw = read_ener(pick(files, "*.ener"), **options)
    series = {name: raw[name] for name in _ENER_MAP}

    thermo = Thermodynamics.from_series(
        series, _ENER_MAP, raw["units"], raw["metadata"]
    )
    # CP2K prints the conserved quantity but not the total energy; for an MD
    # run the two differ by whatever the thermostat took out or put in.
    thermo.total = thermo.kinetic + thermo.potential
    thermo.units["total"] = thermo.units["potential"]
    # wall time is not a physical quantity of the run, so it is kept as printed
    thermo.units["used_time"] = _ENER_UNITS["used_time"]
    return thermo


@detector("cp2k")
def _looks_like_cp2k(files) -> bool:
    """A CP2K run is recognised by the files MOTION%PRINT writes."""
    return bool(find(files, "*.ener", "*.cell"))


def _resolve(path: str | Path, suffix: str) -> Path:
    """Accept a file path, or a directory holding a unique '*.<suffix>' file."""
    path = Path(path)

    if path.is_dir():
        matches = sorted(path.glob(f"*.{suffix}"))
        if not matches:
            raise FileNotFoundError(f"No '*.{suffix}' file found in: {path}")
        if len(matches) > 1:
            names = ", ".join(m.name for m in matches)
            raise ValueError(
                f"Multiple '*.{suffix}' files in {path} ({names}); "
                f"pass the file path explicitly"
            )
        return matches[0]

    if not path.exists():
        raise FileNotFoundError(f"Cannot find CP2K .{suffix} file at: {path}")
    return path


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
