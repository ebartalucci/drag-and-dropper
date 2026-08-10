"""
Parsers for GROMACS output files.

Readers, each taking the exact path of one file:
    read_xvg -- *.xvg files written by the gmx analysis tools (gmx energy,
                gmx rms, gmx density, ...)
    read_edr -- *.edr, the binary energy file mdrun writes directly

An .xvg file is a plain column-formatted text file wrapped in Grace/xmgrace
metadata: '#' lines hold the provenance written by gmx, '@' lines hold the
plotting commands, and the column labels live in the '@ s<n> legend "..."'
commands.  A '&' line separates one dataset from the next in the tools that
write more than one.

An .edr file is the binary (XDR) original the '.xvg' of 'gmx energy' is made
from.  Reading it needs no GROMACS installation and no term picking, and it
carries a unit per term rather than one axis label for the whole table, so it
is the better input of the two when a run left both.

Core data structures, called through `parsers.parse`:
    thermodynamics -- from an '.edr' file, or the '.xvg' of 'gmx energy'
"""
from __future__ import annotations

from pathlib import Path
import re
import warnings

import numpy as np

from ..core.thermodynamics import Thermodynamics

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


# What a GROMACS run leaves in its folder, for whatever wants to find one on
# its own (see workflows.detect); see cp2k.FILES for how it is read.
FILES = {
    "thermodynamics": {"edr": ("ener*.edr", "*.edr"),
                       "xvg": ("energy*.xvg", "*.xvg")},
}


def read_xvg(path: str | Path) -> dict:
    """
    Parse a GROMACS '.xvg' file.

    Parameters
    ----------
    path
        Path to the '.xvg' file.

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
    path = Path(path)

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


# --- the binary .edr ------------------------------------------------------

def read_edr(path: str | Path) -> dict:
    """
    Parse a GROMACS '.edr' energy file.

    Parameters
    ----------
    path
        Path to the '.edr' file.

    Returns
    -------
    dict shaped like `read_xvg` returns, so both readers feed the same code:
        'x'        : (N,)    float the time column
        'y'        : (N, M)  float every energy term
        'data'     : (N,1+M) float the full table, time included
        'columns'  : list[str]     'Time' followed by the term names
        'legends'  : list[str]     the term names (columns[1:])
        'series'   : dict[str, np.ndarray]
                                   each term keyed by its name
        'title'    : str           as 'gmx energy' would have titled it
        'subtitle' : str           empty, an '.edr' records none
        'xlabel'   : str           'Time (ps)'
        'ylabel'   : str           empty: every term has its own unit
        'units'    : dict  {'x': 'ps', 'y': '', 'terms': {term: unit}}
        'metadata' : dict

    Notes
    -----
    Needs `pyedr`, which reads the format in pure Python; there is no call out
    to a local GROMACS, so an '.edr' copied off a cluster reads anywhere.
    """
    path = Path(path)
    pyedr = _pyedr()

    terms = pyedr.edr_to_dict(str(path))
    term_units = pyedr.get_unit_dictionary(str(path))

    if not terms:
        raise ValueError(f"{path}: holds no energy terms")

    # pyedr keys in the order gmx wrote them, time first.
    columns = list(terms)
    x_name, legends = columns[0], columns[1:]
    x = np.asarray(terms[x_name])
    y = (np.column_stack([terms[name] for name in legends])
         if legends else np.empty((len(x), 0)))

    x_unit = term_units.get(x_name, "ps")
    return {
        "x": x,
        "y": y,
        "data": np.column_stack([x, y]),
        "columns": columns,
        "legends": legends,
        "series": {name: np.asarray(terms[name]) for name in legends},
        # what 'gmx energy' writes into the '.xvg' it makes from this file,
        # so a run read either way plots the same.
        "title": "Gromacs Energies",
        "subtitle": "",
        "xlabel": f"{x_name} ({x_unit})" if x_unit else x_name,
        "ylabel": "",
        "units": {"x": x_unit, "y": "", "terms": dict(term_units)},
        "metadata": {
            "source": str(path),
            "code": "GROMACS",
            "file_type": "edr",
            "n_points": len(x),
            "n_terms": len(legends),
            "term_units": dict(term_units),
        },
    }


def _pyedr():
    """The .edr reader, or what to install when it is not there."""
    try:
        import pyedr
    except ImportError as exc:
        raise ImportError(
            "reading a GROMACS '.edr' needs pyedr: pip install pyedr. "
            "Otherwise convert the file with 'gmx energy' and read the "
            "'.xvg' it writes."
        ) from exc
    return pyedr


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

# The inverse of that table. An '.edr' records the unit of every term, which
# places a term whose name says nothing to `_legend_entry`.
_UNIT_DIMENSIONS = {unit.lower(): dimension
                    for dimension, unit in _GROMACS_UNITS.items()}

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


def _split_unit(name: str) -> tuple[str, str]:
    """
    A column name and the unit it carries: 'Pressure (bar)' -> ('Pressure',
    'bar'); 'LJ (SR)' -> ('LJ (SR)', ''), 'SR' being no unit.

    Older GROMACS wrote the unit into the term name rather than beside it, so
    the same quantity is named two ways depending on the vintage of the run.
    """
    match = _UNIT_RE.search(name)
    if match and match.group(1).strip().lower() in _UNIT_DIMENSIONS:
        return name[:match.start()].strip(), match.group(1).strip()
    return name, ""


def _column_entry(name: str, unit: str = "") -> tuple[str | None, str | None]:
    """
    What a column is, from its name and, when the file gives one, its unit.

    The name is all an '.xvg' offers. An '.edr' also names the unit, which
    settles the dimension of a term named too freely to place otherwise.
    """
    field, dimension = _legend_entry(name)
    if dimension is None:
        dimension = _UNIT_DIMENSIONS.get(unit.strip().lower())
    return field, dimension


def thermodynamics(edr=None, xvg=None, *, convert_units: bool = True) -> Thermodynamics:
    """
    Build a Thermodynamics out of a GROMACS run.

    Files
    -----
    edr
        The '.edr' energy file mdrun wrote. Preferred when a run left both:
        it holds every term with its own unit, and reading it needs neither a
        GROMACS installation nor a 'gmx energy' run.
    xvg
        The '.xvg' file written by 'gmx energy'.
    """
    if edr is not None:
        raw = read_edr(edr)
    elif xvg is not None:
        raw = read_xvg(xvg)
    else:
        raise LookupError(
            "a GROMACS run needs one of an '.edr' or an '.xvg' file; call it "
            "as parse('gromacs', 'thermodynamics', {'edr': 'ener.edr'})"
        )

    # The first column is time for 'gmx energy' and for every '.edr', but not
    # for every gmx tool.
    x_is_time = raw["xlabel"].strip().lower().startswith("time")
    x_name = "time" if x_is_time else (raw["xlabel"] or "x")

    term_units = raw["units"].get("terms", {})
    series = {x_name: raw["x"]}
    table = {x_name: ("time", "time") if x_is_time else (None, None)}

    for name, values in raw["series"].items():
        # A column carries its unit in its name or beside it, never both.
        label, embedded = _split_unit(name)
        series[label] = values
        table[label] = _column_entry(label, term_units.get(name) or embedded)

    units = dict(_GROMACS_UNITS, time=raw["units"]["x"] or _GROMACS_UNITS["time"])
    return Thermodynamics.from_series(
        series, table, units, raw["metadata"], convert_units
    )
