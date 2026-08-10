"""
Parsers for LAMMPS output files.

Readers, each taking the exact path of one file:
    read_thermo -- the thermodynamic output of a run, from the log file and,
                   when there is one, a ``fix print`` file

The column names are always taken from the log file, from the header line
printed directly above the thermo values, so they are available whether or
not the run also wrote a thermo file.  The values themselves come either from
the same log file or from a separate ``fix print`` file such as the
``thermo.out`` produced by::

    fix thermo_print all print ${out_freq} "$(step) $(time) ..." &
        file thermo.out screen no title "# step time ..."

The positions of a run go to a '.dcd' written by ``dump ... dcd``, which is
the plain binary format parsers.structures reads. It names no atom, so the
structure file the run was set up from is what says which atom is which.

Core data structures, called through `parsers.parse`:
    thermodynamics -- from the 'log' file, or from 'log' plus 'thermo'
    trajectory     -- from a 'dcd' file, and a 'topology' file when there is one
"""
from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np

from ..core.thermodynamics import Thermodynamics
from ..core.trajectory import Trajectory
from .structures import read_dcd


# What the thermo numbers mean depends entirely on the ``units`` command of
# the input deck: an energy is kcal/mol under 'real' but eV under 'metal', and
# nothing at all under 'lj'.  The style is echoed in the log, so it is read
# from there; these are the units LAMMPS documents for each style.
_UNIT_STYLES = {
    "lj": {},  # dimensionless
    "real": {
        "energy": "kcal/mol",
        "time": "fs",
        "temperature": "K",
        "pressure": "atm",
        "length": "Angstrom",
        "volume": "Angstrom^3",
        "density": "g/cm^3",
    },
    "metal": {
        "energy": "eV",
        "time": "ps",
        "temperature": "K",
        "pressure": "bar",
        "length": "Angstrom",
        "volume": "Angstrom^3",
        "density": "g/cm^3",
    },
    "electron": {
        "energy": "Hartree",
        "time": "fs",
        "temperature": "K",
        "pressure": "Pa",
        "length": "Bohr",
        "volume": "Bohr^3",
    },
    "si": {
        "energy": "J",
        "time": "s",
        "temperature": "K",
        "pressure": "Pa",
        "length": "m",
        "volume": "m^3",
        "density": "kg/m^3",
    },
}

# LAMMPS' own default when the input deck says nothing.
_DEFAULT_UNIT_STYLE = "lj"

# The log table uses pretty column titles ("PotEng") where a fix print title
# normally carries the thermo_style keyword ("pe").  Only the names that
# differ need listing; anything else is just lowercased.
_HEADER_ALIASES = {
    "poteng": "pe",
    "kineng": "ke",
    "toteng": "etotal",
    "volume": "vol",
    "e_pair": "epair",
    "e_mol": "emol",
    "e_bond": "ebond",
    "e_angle": "eangle",
    "e_dihed": "edihed",
    "e_impro": "eimp",
    "e_vdwl": "evdwl",
    "e_coul": "ecoul",
    "e_long": "elong",
    "e_tail": "etail",
    "t/cpu": "tpcpu",
    "s/cpu": "spcpu",
    "cpuleft": "cpuremain",
}

# Lines LAMMPS may interleave with the thermo table without ending it.
_INTERLEAVED_PREFIXES = ("WARNING", "SHAKE", "Ewald", "PPPM", "Bond ", "Angle ")


# What a LAMMPS run leaves in its folder, for whatever wants to find one on
# its own (see workflows.detect); see cp2k.FILES for how it is read.
FILES = {
    # 'log.*' and not '*.log': every code in existence writes something.log,
    # and only LAMMPS writes log.lammps
    "thermodynamics": {"log": ("log.lammps", "log.*"),
                       "thermo": ("thermo.out", "*thermo*.out", "*.thermo")},
    "trajectory": {"dcd": "*.dcd", "topology": ("*.pdb", "*.data")},
}


def read_thermo(
    log_path: str | Path,
    thermo_path: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """
    Parse the thermodynamic output of a LAMMPS run.

    Parameters
    ----------
    log_path
        Path to the LAMMPS log file.  The column names and the unit style are
        always read from this file.
    thermo_path
        Path to a ``fix print`` output file.  When given, the values are read
        from there instead of from the log; the log is then used for the
        column names alone.

    Returns
    -------
    dict
        One 1D array per thermo column, keyed by the thermo_style keyword
        (``"step"``, ``"temp"``, ``"pe"``, ...).  All arrays have the same
        length; ``"step"`` is integer typed when the values are integral.
        Alongside them:

        'units'    : dict  physical dimension -> unit, from the ``units``
                           command echoed in the log.  Empty for the 'lj'
                           style, which is dimensionless.
        'metadata' : dict  includes 'unit_style', the style itself.

    Notes
    -----
    A log file with several ``run`` commands contains several thermo blocks,
    and the last step of one block is repeated as the first step of the next.
    All blocks are concatenated and a row is dropped when its step equals the
    step of the row immediately before it, so the step axis stays monotonic.
    """
    log_path = Path(log_path)
    lines = log_path.read_text(errors="replace").splitlines()

    columns, values = _parse_log(
        lines, log_path, header_only=thermo_path is not None
    )
    unit_style = _read_unit_style(lines, log_path)

    if thermo_path is not None:
        values = _parse_thermo_values(Path(thermo_path), columns)

    values = _drop_repeated_steps(values, columns)

    data = {name: values[:, i] for i, name in enumerate(columns)}
    if "step" in data:
        step = data["step"]
        if np.all(np.isfinite(step)) and np.all(step == np.floor(step)):
            data["step"] = step.astype(np.int64)

    data["units"] = dict(_UNIT_STYLES[unit_style])
    data["metadata"] = {
        "source": str(thermo_path if thermo_path is not None else log_path),
        "code": "LAMMPS",
        "file_type": "thermo" if thermo_path is not None else "log",
        "unit_style": unit_style,
        "columns": list(columns),
        "n_frames": len(values),
    }
    return data


def _read_unit_style(lines: list[str], log_path: Path) -> str:
    """
    The style set by the ``units`` command echoed in the log.

    Without it the thermo numbers cannot be converted, since the same column
    means kcal/mol under 'real' and eV under 'metal'.
    """
    for line in lines:
        tokens = line.split()
        if len(tokens) >= 2 and tokens[0] == "units":
            style = tokens[1].lower()
            if style in _UNIT_STYLES:
                return style
            warnings.warn(
                f"{log_path}: unit style {style!r} is not known here; "
                f"values are left in their original units.",
                stacklevel=3,
            )
            return "lj"

    warnings.warn(
        f"{log_path}: no 'units' command found; assuming LAMMPS' default "
        f"'{_DEFAULT_UNIT_STYLE}' style, whose values are dimensionless.",
        stacklevel=3,
    )
    return _DEFAULT_UNIT_STYLE


def _normalise(name: str) -> str:
    """Map a printed column title onto its thermo_style keyword."""
    key = name.strip().lower()
    return _HEADER_ALIASES.get(key, key)


def _is_data(tokens: list[str]) -> bool:
    """True if every token is a number, i.e. the line is a row of values."""
    try:
        for token in tokens:
            float(token)
    except ValueError:
        return False
    return bool(tokens)


def _parse_log(
    lines: list[str], log_path: Path, header_only: bool = False
) -> tuple[list[str], np.ndarray]:
    """
    Column names and thermo rows from the log.

    A thermo block is recognised by its first row of values: the non-empty
    line directly above it, with the same number of fields but non-numeric,
    is the header.  The block then runs until a line that is neither a row of
    values nor something LAMMPS interleaves (``Loop time of ...``, the next
    echoed command, an error, ...).
    """
    columns: list[str] | None = None
    rows: list[list[float]] = []
    in_block = False
    previous = ""

    for line in lines:
        tokens = line.split()
        if not tokens:
            continue

        if in_block:
            if len(tokens) == len(columns) and _is_data(tokens):
                rows.append([float(t) for t in tokens])
            elif not line.startswith(_INTERLEAVED_PREFIXES):
                in_block = False

        elif len(tokens) >= 2 and _is_data(tokens):
            header = previous.split()
            if len(header) == len(tokens) and not _is_data(header):
                block_columns = [_normalise(t) for t in header]
                if columns is None:
                    columns = block_columns
                    if header_only:
                        return columns, np.empty((0, len(columns)))
                elif block_columns != columns:
                    raise ValueError(
                        f"{log_path}: thermo columns change between runs, "
                        f"{columns} then {block_columns}"
                    )
                rows.append([float(t) for t in tokens])
                in_block = True

        previous = line

    if columns is None or not rows:
        raise RuntimeError(f"No thermo data found in: {log_path}")

    return columns, np.array(rows, dtype=float)


def _parse_thermo_values(thermo_path: Path, columns: list[str]) -> np.ndarray:
    """Read a ``fix print`` file, checking it against the log header."""
    _check_thermo_title(thermo_path, columns)

    values = np.loadtxt(thermo_path, comments="#", ndmin=2)
    if values.size == 0:
        raise RuntimeError(f"No thermo data found in: {thermo_path}")
    if values.shape[1] != len(columns):
        raise ValueError(
            f"{thermo_path} has {values.shape[1]} columns but the log header "
            f"lists {len(columns)}: {columns}"
        )
    return values


def _check_thermo_title(thermo_path: Path, columns: list[str]) -> None:
    """Warn if the file's own '# ...' title disagrees with the log header."""
    with thermo_path.open(errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            if not line.lstrip().startswith("#"):
                return
            title = [_normalise(t) for t in line.lstrip("# ").split()]
            if title and title != columns:
                warnings.warn(
                    f"{thermo_path} title {title} does not match the log "
                    f"header {columns}; using the log header.",
                    stacklevel=4,
                )
            return


def _drop_repeated_steps(values: np.ndarray, columns: list[str]) -> np.ndarray:
    """Drop rows whose step repeats the step of the preceding row."""
    if "step" not in columns or len(values) < 2:
        return values
    step = values[:, columns.index("step")]
    keep = np.ones(len(step), dtype=bool)
    keep[1:] = step[1:] != step[:-1]
    return values[keep]


# --- core data structures -------------------------------------------------

# thermo_style keyword -> (Thermodynamics field or None, dimension or None).
# A keyword mapped to None is kept under its own name in Thermodynamics.extra;
# one missing altogether is kept too, but left in the units LAMMPS wrote it in.
_THERMO_MAP = {
    "step": ("step", None),
    "elapsed": (None, None),
    "time": ("time", "time"),
    "temp": ("temperature", "temperature"),
    "press": ("pressure", "pressure"),
    "vol": ("volume", "volume"),
    "density": ("density", "density"),
    "pe": ("potential", "energy"),
    "ke": ("kinetic", "energy"),
    "etotal": ("total", "energy"),
    "enthalpy": (None, "energy"),
    "ebond": (None, "energy"),
    "eangle": (None, "energy"),
    "edihed": (None, "energy"),
    "eimp": (None, "energy"),
    "evdwl": (None, "energy"),
    "ecoul": (None, "energy"),
    "elong": (None, "energy"),
    "etail": (None, "energy"),
    "epair": (None, "energy"),
    "emol": (None, "energy"),
    "lx": (None, "length"),
    "ly": (None, "length"),
    "lz": (None, "length"),
    "xlo": (None, "length"),
    "xhi": (None, "length"),
    "ylo": (None, "length"),
    "yhi": (None, "length"),
    "zlo": (None, "length"),
    "zhi": (None, "length"),
    "pxx": (None, "pressure"),
    "pyy": (None, "pressure"),
    "pzz": (None, "pressure"),
    "pxy": (None, "pressure"),
    "pxz": (None, "pressure"),
    "pyz": (None, "pressure"),
}


def thermodynamics(log, thermo=None, *, convert_units: bool = True) -> Thermodynamics:
    """
    Build a Thermodynamics out of a LAMMPS run.

    Files
    -----
    log
        The log file, e.g. 'log.lammps'.  It carries the column names and the
        ``units`` style, so it is needed either way.
    thermo
        A ``fix print`` file, e.g. 'thermo.out'.  Optional: given, the values
        come from it rather than from the log, which is what one wants when
        the log was thinned out or the fix printed more often.
    """
    raw = read_thermo(log, thermo_path=thermo)
    series = {k: v for k, v in raw.items() if k not in ("units", "metadata")}

    return Thermodynamics.from_series(
        series, _THERMO_MAP, raw["units"], raw["metadata"], convert_units
    )


def trajectory(
    dcd,
    topology=None,
    *,
    convert_units: bool = True,
    start: int = 0,
    stop: int | None = None,
    step: int = 1,
) -> Trajectory:
    """
    Build a Trajectory out of a LAMMPS run.

    Files
    -----
    dcd
        The '.dcd' written by ``dump ... dcd``, which holds the positions and
        the box, in Angstrom for every unit style but 'lj'.
    topology
        Optional structure file of the same atoms, e.g. the '.pdb' the system
        was built from. A dcd names no atom, so this is what gives the frames
        their species.

    Options
    -------
    start, stop, step
        Frames to read; frames left out are stepped over, not read.
    """
    run = read_dcd(dcd, topology=topology, start=start, stop=stop, step=step)
    run.metadata["code"] = "LAMMPS"
    return run
