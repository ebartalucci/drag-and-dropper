"""
Parsers for GROMACS output files.

Currently supported:
    read_xvg -- *.xvg files written by the gmx analysis tools (gmx energy,
                gmx rms, gmx density, ...)

An .xvg file is a plain column-formatted text file wrapped in Grace/xmgrace
metadata: '#' lines hold the provenance written by gmx, '@' lines hold the
plotting commands, and the column labels live in the '@ s<n> legend "..."'
commands.  A '&' line separates one dataset from the next in the tools that
write more than one.
"""
from __future__ import annotations

from pathlib import Path
import re
import warnings

import numpy as np

from ..core.thermodynamics import Thermodynamics
from .registry import detector, find, pick, register

_XAXIS_RE = re.compile(r'^@\s*xaxis\s+label\s+"(.*)"\s*$')
_YAXIS_RE = re.compile(r'^@\s*yaxis\s+label\s+"(.*)"\s*$')
_TITLE_RE = re.compile(r'^@\s*title\s+"(.*)"\s*$')
_SUBTITLE_RE = re.compile(r'^@\s*subtitle\s+"(.*)"\s*$')
_TYPE_RE = re.compile(r"^@\s*TYPE\s+(\S+)", re.IGNORECASE)
# '@ s0 legend "Potential"', and the older xmgr '@ legend string 0 "Potential"'
_LEGEND_RE = re.compile(r'^@\s*s(\d+)\s+legend\s+"(.*)"\s*$')
_LEGEND_STRING_RE = re.compile(r'^@\s*legend\s+string\s+(\d+)\s+"(.*)"\s*$')
# Trailing unit in an axis label, e.g. 'Time (ps)' -> 'ps'
_UNIT_RE = re.compile(r"\(([^()]*)\)\s*$")


def read_xvg(path: str | Path) -> dict:
    """
    Parse a GROMACS '.xvg' file.

    Parameters
    ----------
    path
        Path to the '.xvg' file. A directory may also be given, in which case
        a unique '*.xvg' file inside it is used.

    Returns
    -------
    dict with keys
        'x'        : (N,)    float first column (usually time or distance)
        'y'        : (N, M)  float remaining columns
        'data'     : (N,1+M) float the full table, x included
        'columns'  : list[str]     label per column of 'data'; the x label
                                   followed by the '@ s<n> legend' entries
        'legends'  : list[str]     label per column of 'y' (columns[1:])
        'series'   : dict[str, np.ndarray]
                                   each y column keyed by its legend
        'title'    : str
        'subtitle' : str
        'xlabel'   : str
        'ylabel'   : str
        'units'    : dict  {'x': <unit parsed from xlabel>, 'y': <ylabel>}
        'metadata' : dict  includes the gmx command line when the file
                           records one, and 'comments', the raw '#' lines

    Notes
    -----
    Some gmx tools write several datasets into one file, separated by a '&'
    line. Every dataset is returned in ``metadata['datasets']``; 'x', 'y' and
    'data' describe the first one, and a warning is issued.
    """
    path = _resolve(path, "xvg")

    comments, commands, blocks = _read_sections(path)
    labels = _parse_commands(commands)

    if not blocks:
        raise ValueError(f"{path}: no data rows found")

    datasets = [_to_array(block, path) for block in blocks]
    if len(datasets) > 1:
        warnings.warn(
            f"{path}: contains {len(datasets)} datasets separated by '&'; "
            f"'x', 'y' and 'data' describe the first one, see "
            f"metadata['datasets'] for the rest.",
            stacklevel=2,
        )
    data = datasets[0]

    columns = _build_columns(labels, data.shape[1])
    legends = columns[1:]
    y = data[:, 1:]

    return {
        "x": data[:, 0],
        "y": y,
        "data": data,
        "columns": columns,
        "legends": legends,
        "series": {name: y[:, i] for i, name in enumerate(legends)},
        "title": labels["title"],
        "subtitle": labels["subtitle"],
        "xlabel": labels["xlabel"],
        "ylabel": labels["ylabel"],
        "units": {"x": _unit(labels["xlabel"]), "y": labels["ylabel"]},
        "metadata": {
            "source": str(path),
            "code": "GROMACS",
            "file_type": "xvg",
            "n_points": len(data),
            "plot_type": labels["type"],
            "command_line": _command_line(comments),
            "comments": comments,
            "datasets": datasets,
        },
    }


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
        raise FileNotFoundError(f"Cannot find GROMACS .{suffix} file at: {path}")
    return path


def _read_sections(path: Path) -> tuple[list[str], list[str], list[list[str]]]:
    """
    Split the file into its '#' comments, its '@' commands, and the data
    blocks (one per '&'-separated dataset), keeping the data rows as strings
    for np.loadtxt.
    """
    comments: list[str] = []
    commands: list[str] = []
    blocks: list[list[str]] = []
    current: list[str] = []

    with open(path, errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                comments.append(line.lstrip("#").strip())
            elif line.startswith("@"):
                commands.append(line)
            elif line.startswith("&"):
                # End of a dataset; an '&' before any data is a no-op.
                if current:
                    blocks.append(current)
                    current = []
            else:
                current.append(line)

    if current:
        blocks.append(current)
    return comments, commands, blocks


def _parse_commands(commands: list[str]) -> dict:
    """Pull the labels we care about out of the '@' plotting commands."""
    labels = {
        "title": "",
        "subtitle": "",
        "xlabel": "",
        "ylabel": "",
        "type": "",
        "legends": {},  # column index of the y column -> legend
    }

    for line in commands:
        for key, regex in (
            ("title", _TITLE_RE),
            ("subtitle", _SUBTITLE_RE),
            ("xlabel", _XAXIS_RE),
            ("ylabel", _YAXIS_RE),
        ):
            match = regex.match(line)
            if match:
                labels[key] = match.group(1)
                break
        else:
            match = _LEGEND_RE.match(line) or _LEGEND_STRING_RE.match(line)
            if match:
                labels["legends"][int(match.group(1))] = match.group(2)
                continue
            match = _TYPE_RE.match(line)
            if match:
                labels["type"] = match.group(1)

    return labels


def _to_array(block: list[str], path: Path) -> np.ndarray:
    """Data rows as an (N, ncols) float array."""
    try:
        return np.loadtxt(block, ndmin=2)
    except ValueError as exc:
        raise ValueError(f"{path}: cannot read the data columns: {exc}") from exc


def _build_columns(labels: dict, ncols: int) -> list[str]:
    """
    One label per column: the x axis label, then the legends.

    Legend s<n> describes the n-th y column, i.e. column n+1 of the table.
    Columns without a legend (unlabelled files, the error columns of a
    'TYPE xydy' plot) fall back to 'y0', 'y1', ...
    """
    legends = labels["legends"]
    columns = [labels["xlabel"] or "x"]
    for i in range(ncols - 1):
        columns.append(legends.get(i) or f"y{i}")
    return columns


def _unit(label: str) -> str:
    """The unit in a trailing bracket of an axis label: 'Time (ps)' -> 'ps'."""
    match = _UNIT_RE.search(label)
    return match.group(1) if match else ""


def _command_line(comments: list[str]) -> str:
    """The gmx command recorded under the '# Command line:' comment."""
    for i, line in enumerate(comments):
        if line.startswith("Command line:"):
            rest = line[len("Command line:"):].strip()
            if rest:
                return rest
            if i + 1 < len(comments):
                return comments[i + 1]
    return ""


# --- core data structures -------------------------------------------------

# GROMACS units are fixed by the code, not by the input, so unlike LAMMPS
# there is nothing to read out of the file.
_GROMACS_UNITS = {
    "energy": "kJ/mol",
    "time": "ps",
    "temperature": "K",
    "pressure": "bar",
    "length": "nm",
    "volume": "nm^3",
    "density": "kg/m^3",
}

# '@ s<n> legend' text, lowercased -> (Thermodynamics field or None, dimension)
_LEGEND_MAP = {
    "potential": ("potential", "energy"),
    "kinetic en.": ("kinetic", "energy"),
    "total energy": ("total", "energy"),
    "conserved en.": ("conserved", "energy"),
    "temperature": ("temperature", "temperature"),
    "pressure": ("pressure", "pressure"),
    "volume": ("volume", "volume"),
    "density": ("density", "density"),
    "enthalpy": (None, "energy"),
    "box-x": (None, "length"),
    "box-y": (None, "length"),
    "box-z": (None, "length"),
    "pres. dc.": (None, "pressure"),
    "constr. rmsd": (None, None),
}

# Energy terms gmx names freely ('LJ (SR)', 'Coulomb-14', 'Proper Dih.', ...);
# these prefixes catch them without listing every force field term.
_ENERGY_PREFIXES = (
    "lj", "coulomb", "disper", "bond", "angle", "dih", "improper", "position",
    "dihedral", "buck", "recip",
)


def _legend_entry(legend: str) -> tuple[str | None, str | None]:
    """What a '@ s<n> legend' column is, from its text."""
    name = legend.strip().lower()
    if name in _LEGEND_MAP:
        return _LEGEND_MAP[name]
    if name.startswith("t-"):        # a thermostat group, 'T-GRA'
        return None, "temperature"
    if name.startswith("lamb"):      # a lambda column of a FEP run
        return None, None
    if name.startswith(_ENERGY_PREFIXES):
        return None, "energy"
    return None, None


@register(software="gromacs", produces="thermodynamics", patterns=("*.xvg",))
def _thermodynamics_from_xvg(files, **options) -> Thermodynamics:
    """Build Thermodynamics from an '.xvg' file written by 'gmx energy'."""
    raw = read_xvg(pick(files, "*.xvg"), **options)

    # The first column is time for 'gmx energy', but not for every gmx tool.
    x_is_time = raw["xlabel"].strip().lower().startswith("time")
    x_name = "time" if x_is_time else (raw["xlabel"] or "x")

    series = {x_name: raw["x"], **raw["series"]}
    table = {name: _legend_entry(name) for name in raw["series"]}
    table[x_name] = ("time", "time") if x_is_time else (None, None)

    units = dict(_GROMACS_UNITS, time=raw["units"]["x"] or _GROMACS_UNITS["time"])
    return Thermodynamics.from_series(series, table, units, raw["metadata"])


@detector("gromacs")
def _looks_like_gromacs(files) -> bool:
    """A GROMACS run is recognised by the files gmx writes."""
    return bool(find(files, "*.xvg", "*.edr", "*.tpr"))
