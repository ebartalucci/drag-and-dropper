"""
Parsers for LAMMPS output files.

Readers, each taking the exact path of one file:
    read_thermo -- the thermodynamic output of a run, from the log file and,
                   when there is one, a ``fix print`` file

The column names are always taken from the log file, so they are available
whether or not the run also wrote a thermo file.  A log writes its thermo
output in one of two shapes, and both are read:

* the default table, one row per step under a header line::

      Step Temp E_pair TotEng Press
         0  300.0  -650338.25  -612172.47  -123.46

* the block ``thermo_style multi``, or any style under ``thermo_modify line
  multi``, writes instead - the values wrapped three to a line::

      ---------------- Step     1000 ----- CPU = 12.3456 (sec) ----------------
      Step     = 1000         Temp     = 300.1437     Volume   = 809150.1234
      PotEng   = -650300.1234 KinEng   = 38160.4321   TotEng   = -612139.6913

  The built-in 'multi' style does not print Step among the pairs, so the step
  of such a block is taken from the rule above it.

The values themselves come either from the same log file or from a separate
``fix print`` file such as the ``thermo.out`` produced by::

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
import re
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

# Lines LAMMPS may interleave with the thermo table without ending it.  Their
# numeric continuation lines are told apart by their width, not by a prefix.
_INTERLEAVED_PREFIXES = ("WARNING", "SHAKE", "Ewald", "PPPM", "Bond ", "Angle ",
                         "Dihedral ", "Improper ")

# A 'line multi' block opens with a rule carrying the step of the frame:
#     ---------------- Step     1000 ----- CPU = 12.3456 (sec) ----------------
_MULTI_RULE = re.compile(r"\s*-{3,}\s*Step\s+(\S+)\s+-{3,}")

# and goes on in 'Keyword = value' pairs, three to a line.  A keyword may carry
# digits and brackets, as the per-compute ones do ('c_1', 'f_press[2]',
# 'v_myVar'), and a value is whatever '%-14.8g' prints: plain, in exponent form
# when it is large or small, and 'nan' or 'inf' when the run has gone wrong.
_MULTI_PAIR = re.compile(
    r"([A-Za-z][A-Za-z0-9_/\[\]]*)\s*=\s*"
    r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[-+]?(?:nan|inf(?:inity)?))",
    re.IGNORECASE,
)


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
        'metadata' : dict  includes 'unit_style', the style itself, and
                           'timestep', the length of a step.

        A run whose thermo_style did not name 'time' still gets a ``"time"``
        entry, worked out as step x timestep, and 'time_from' in the metadata
        to say so.  A deck that changes its timestep mid-run gets none.

    Notes
    -----
    A log file with several ``run`` commands contains several thermo blocks,
    and the last step of one block is repeated as the first step of the next.
    All blocks are concatenated and a row is dropped when its step equals the
    step of the row immediately before it, so the step axis stays monotonic.
    Blocks printing different columns are reduced to the columns they share.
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

    timestep = _read_timestep(lines)
    if "time" not in data and "step" in data and timestep is not None:
        data["time"] = np.asarray(data["step"], dtype=float) * timestep

    data["units"] = dict(_UNIT_STYLES[unit_style])
    data["metadata"] = {
        "source": str(thermo_path if thermo_path is not None else log_path),
        "code": "LAMMPS",
        "file_type": "thermo" if thermo_path is not None else "log",
        "unit_style": unit_style,
        "columns": list(columns),
        "n_frames": len(values),
        "timestep": timestep,
    }
    if "time" in data and "time" not in columns:
        data["metadata"]["time_from"] = "step x timestep"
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


def _read_timestep(lines: list[str]) -> float | None:
    """
    The length of a step, from the ``timestep`` command echoed in the log.

    A thermo_style has to name 'time' for LAMMPS to print it, and most decks
    do not bother, so the time axis every analyser and plotter asks for is
    worked out from the step instead.  That only holds while the step keeps
    one length: a deck that changes it mid-run gets None, and no time axis,
    rather than one that is quietly wrong.
    """
    lengths = set()
    for line in lines:
        tokens = line.split()
        if len(tokens) >= 2 and tokens[0] == "timestep":
            try:
                lengths.add(float(tokens[1]))
            except ValueError:      # 'timestep ${dt}', left unsubstituted
                return None
    return lengths.pop() if len(lengths) == 1 else None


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


def _number(token: str) -> float:
    """A printed thermo value, nan when LAMMPS wrote something unreadable."""
    try:
        return float(token)
    except ValueError:
        return float("nan")


def _parse_log(
    lines: list[str], log_path: Path, header_only: bool = False
) -> tuple[list[str], np.ndarray]:
    """
    Column names and thermo rows from the log, in whichever shape it uses.

    Which shape a log uses is settled by the rule a 'line multi' block opens
    with, which a table never contains; that is a surer sign than trying the
    table first and falling back, since the run header of a multi log holds
    lines a table reader could mistake for a row.  Either way the answer is
    the same: the columns, and one row per frame.
    """
    read = _multi_blocks if any(map(_MULTI_RULE.match, lines)) else _table_blocks
    blocks = read(lines, header_only)
    if not blocks:
        raise RuntimeError(f"No thermo data found in: {log_path}")

    columns, values = _merge_blocks(blocks, log_path)
    if header_only:
        return columns, np.empty((0, len(columns)))
    return columns, values


def _table_blocks(
    lines: list[str], header_only: bool = False
) -> list[tuple[list[str], list[list[float]]]]:
    """
    The thermo blocks of a log written as the default one-row-per-step table.

    A block is recognised by its first row of values: the non-empty line
    directly above it, with the same number of fields but non-numeric, is the
    header.  The block then runs until a line that is neither a row of values
    nor something LAMMPS interleaves (``Loop time of ...``, the next echoed
    command, an error, ...).  What an interleaved report puts on its own
    continuation lines is numeric but of the wrong width, so a numeric line
    that is not a thermo row is stepped over rather than taken to end the
    block - a SHAKE report in the middle of a run used to truncate it.
    """
    blocks: list[tuple[list[str], list[list[float]]]] = []
    columns: list[str] | None = None       # of the block being read, None outside
    rows: list[list[float]] = []
    previous = ""

    for line in lines:
        tokens = line.split()
        if not tokens:
            continue

        if columns is not None:
            if len(tokens) == len(columns) and _is_data(tokens):
                rows.append([float(t) for t in tokens])
            elif not (_is_data(tokens)
                      or line.lstrip().startswith(_INTERLEAVED_PREFIXES)):
                blocks.append((columns, rows))
                columns, rows = None, []

        elif len(tokens) >= 2 and _is_data(tokens):
            header = previous.split()
            if len(header) == len(tokens) and not _is_data(header):
                columns = [_normalise(t) for t in header]
                rows = [[float(t) for t in tokens]]
                if header_only:
                    break

        previous = line

    if columns is not None:
        blocks.append((columns, rows))
    return blocks


def _multi_blocks(
    lines: list[str], header_only: bool = False
) -> list[tuple[list[str], list[list[float]]]]:
    """
    The thermo frames of a log written in 'line multi' blocks.

    One frame is a rule naming the step followed by its 'Keyword = value'
    pairs; it ends at the next rule or at the first line carrying no pair.
    Frames printing the same keywords are gathered into one block, so a log of
    several runs comes back as one block per run, as the table reader gives.
    """
    blocks: list[tuple[list[str], list[list[float]]]] = []
    fields: dict[str, float] | None = None    # of the frame being read
    step: float | None = None

    def close() -> None:
        """File the frame just read, if there is one, under its keywords."""
        nonlocal fields, step
        if not fields:
            fields, step = None, None
            return

        # the built-in 'multi' style prints no Step among its pairs; the rule
        # above the frame is then the only place the step is written
        frame = fields if "step" in fields else {"step": step, **fields}
        columns, row = list(frame), list(frame.values())
        if blocks and blocks[-1][0] == columns:
            blocks[-1][1].append(row)
        else:
            blocks.append((columns, [row]))
        fields, step = None, None

    for line in lines:
        rule = _MULTI_RULE.match(line)
        if rule:
            close()
            if header_only and blocks:
                return blocks
            fields, step = {}, _number(rule.group(1))
            continue

        if fields is None or not line.strip():
            continue

        pairs = _MULTI_PAIR.findall(line)
        if not pairs:
            close()
            continue
        for key, value in pairs:
            fields[_normalise(key)] = _number(value)

    close()
    return blocks


def _merge_blocks(
    blocks: list[tuple[list[str], list[list[float]]]], log_path: Path
) -> tuple[list[str], np.ndarray]:
    """
    One table out of every thermo block of a log.

    A log of several ``run`` commands holds one block each, normally printing
    the same columns.  When they do not - a minimisation and an MD run, a
    ``thermo_style`` changed halfway - the columns they share are kept and the
    rest reported, which leaves the run readable instead of failing outright.
    """
    columns = blocks[0][0]
    if any(block_columns != columns for block_columns, _ in blocks):
        columns = _shared_columns(blocks, log_path)

    rows: list[list[float]] = []
    for block_columns, block_rows in blocks:
        if block_columns == columns:
            rows.extend(block_rows)
            continue
        index = [block_columns.index(name) for name in columns]
        rows.extend([row[i] for i in index] for row in block_rows)

    return columns, np.array(rows, dtype=float)


def _shared_columns(
    blocks: list[tuple[list[str], list[list[float]]]], log_path: Path
) -> list[str]:
    """The columns every block of a log has, in the order the first prints them."""
    shared = [name for name in blocks[0][0]
              if all(name in block_columns for block_columns, _ in blocks)]
    if not shared:
        raise ValueError(
            f"{log_path}: the runs in this log share no thermo column: "
            + ", then ".join(str(c) for c, _ in blocks)
        )

    dropped = sorted({name for c, _ in blocks for name in c} - set(shared))
    if dropped:
        warnings.warn(
            f"{log_path}: the thermo columns change between runs; keeping "
            f"the {len(shared)} they share ({', '.join(shared)}) and dropping "
            f"{', '.join(dropped)}.",
            stacklevel=5,
        )
    return shared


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
