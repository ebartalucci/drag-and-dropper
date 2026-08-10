"""
Parsers for the output of the Bader charge analysis code (Henkelman group).

Readers, each taking the exact path of one file:
    read_acf -- ACF.dat, one line per atom: where it is, how many electrons
                its Bader volume holds, and how big that volume is
    read_bcf -- BCF.dat, one line per Bader maximum, with the atom it belongs to
    read_avf -- AVF.dat, the Bader volumes making up each atom

All three are plain column-formatted text with a two-line header and a footer.

Units: the code prints in whatever unit its charge density file used, which is
Angstrom for a VASP CHGCAR and Bohr for a Gaussian cube. Nothing in the file
says which, so `positions_unit` below settles it, by default by comparing the
positions with the structure file the analysis was run on.

Core data structures, called through `parsers.parse`:
    structure -- from ACF.dat, with the structure file it was run on
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core.structure import Structure
from ..core.units import convert
from .structures import read_structure

_BOHR = 0.529177210903  # Angstrom

# Footer lines of an ACF.dat -> the name they are kept under
_ACF_FOOTER = {
    "VACUUM CHARGE": "vacuum_charge",
    "VACUUM VOLUME": "vacuum_volume",
    "NUMBER OF ELECTRONS": "n_electrons",
}


# What a Bader analysis leaves in its folder, for whatever wants to find one
# on its own (see workflows.detect); see cp2k.FILES for how it is read.
FILES = {
    "structure": {"acf": "ACF.dat", "topology": ("*.pdb", "*.xyz")},
}


def read_acf(path: str | Path) -> dict:
    """
    Parse an 'ACF.dat' file (one Bader volume per atom).

    Returns
    -------
    dict with keys
        'positions'  : (N,3) float atom positions, in the file's own length unit
        'charge'     : (N,)  float electrons in the atom's Bader volume
        'min_dist'   : (N,)  float distance to the nearest Bader surface
        'volume'     : (N,)  float volume of the Bader region of the atom
        'columns'    : list[str]  raw column labels from the header
        'n_electrons': float total number of electrons, from the footer
        'vacuum_charge', 'vacuum_volume' : float, from the footer
        'metadata'   : dict

    Notes
    -----
    'charge' is the number of electrons the volume holds, not a net charge:
    turning it into one means subtracting the valence of each atom, which the
    file does not know. `structure` below does it when given the valences.
    """
    path = Path(path)
    columns, rows, footer = _read_table(path)

    if not rows:
        raise ValueError(f"{path}: no atoms found in this ACF.dat")
    if len(rows[0]) < 7:
        raise ValueError(
            f"{path}: expected 7 columns in an ACF.dat, got {len(rows[0])}"
        )

    data = np.array(rows, dtype=float)
    return {
        "positions": data[:, 1:4],
        "charge": data[:, 4],
        "min_dist": data[:, 5],
        "volume": data[:, 6],
        "columns": columns,
        **footer,
        "metadata": {"source": str(path), "code": "Bader", "file_type": "acf",
                     "n_atoms": len(data)},
    }


def read_bcf(path: str | Path) -> dict:
    """
    Parse a 'BCF.dat' file (one line per Bader maximum).

    Returns
    -------
    dict with keys
        'positions': (M,3) float position of each Bader maximum
        'charge'   : (M,)  float electrons in it
        'atom'     : (M,)  int   index of the atom it belongs to, 0-based
        'distance' : (M,)  float distance from that atom
        'columns'  : list[str]
        'metadata' : dict
    """
    path = Path(path)
    columns, rows, _ = _read_table(path)

    if not rows:
        raise ValueError(f"{path}: no Bader maxima found in this BCF.dat")

    data = np.array(rows, dtype=float)
    return {
        "positions": data[:, 1:4],
        "charge": data[:, 4],
        "atom": data[:, 5].astype(int) - 1,
        "distance": data[:, 6],
        "columns": columns,
        "metadata": {"source": str(path), "code": "Bader", "file_type": "bcf",
                     "n_maxima": len(data)},
    }


def read_avf(path: str | Path) -> dict:
    """
    Parse an 'AVF.dat' file (the Bader volumes each atom is made of).

    Returns
    -------
    dict with keys
        'volumes' : dict  atom index (0-based) -> list of volume indices (0-based)
        'metadata': dict
    """
    path = Path(path)
    volumes: dict[int, list[int]] = {}

    for line in path.read_text(errors="replace").splitlines():
        fields = line.replace("...", " ").split()
        if len(fields) < 2 or not fields[0].isdigit():
            continue
        atom = int(fields[0]) - 1
        volumes[atom] = [int(v) - 1 for v in fields[1:] if v.isdigit()]

    return {
        "volumes": volumes,
        "metadata": {"source": str(path), "code": "Bader", "file_type": "avf",
                     "n_atoms": len(volumes)},
    }


def _read_table(path: Path) -> tuple[list[str], list[list[str]], dict]:
    """
    (column labels, rows of values, footer) of an ACF.dat or a BCF.dat.

    The header is the first line, the rows are the numeric lines between the
    two rules of dashes, and the footer is the 'NAME: value' lines under them.
    """
    columns: list[str] = []
    rows: list[list[str]] = []
    footer: dict = {}

    for line in path.read_text(errors="replace").splitlines():
        text = line.strip()
        if not text or set(text) <= set("- "):
            continue

        fields = text.lstrip("#").split()
        if not columns and not fields[0].lstrip("-").isdigit():
            columns = fields
            continue

        if fields[0].lstrip("-").isdigit():
            rows.append(fields)
        else:
            name, _, value = text.partition(":")
            key = _ACF_FOOTER.get(name.strip().upper())
            if key is not None:
                footer[key] = float(value)

    return columns, rows, footer


# --- core data structures -------------------------------------------------


def structure(
    acf,
    topology=None,
    *,
    convert_units: bool = True,
    positions_unit: str = "auto",
    valence: dict[str, float] | None = None,
) -> Structure:
    """
    Build a Structure out of a Bader analysis.

    Files
    -----
    acf
        The 'ACF.dat' written by the bader code.
    topology
        Optional structure file the analysis was run on ('.pdb', '.xyz',
        '.mol2', ...). ACF.dat has no chemical symbols, so this is what names
        the atoms; it also carries the cell, and settles the length unit.

    Options
    -------
    positions_unit
        'auto' (default), 'Angstrom' or 'Bohr'. The bader code writes the
        length unit of the density file it read, which the file itself does
        not state: Angstrom for a VASP CHGCAR, Bohr for a cube file. 'auto'
        picks whichever matches the topology, and Angstrom when there is none.
    valence
        Symbol -> number of valence electrons, e.g. {'C': 4, 'H': 1} for the
        pseudopotentials the calculation used. Given it, `charges` holds the
        net Bader charge of every atom, valence - electrons; without it, only
        the electron count is there, since nothing in ACF.dat gives the
        valence.

    Returns
    -------
    Structure with:
        positions               atom positions, Angstrom
        arrays['bader_charge']  electrons in each Bader volume
        arrays['bader_volume']  volume of each Bader region, Angstrom^3
        arrays['min_dist']      distance to the nearest Bader surface, Angstrom
        arrays['charge']        net charge per atom, only when `valence` is given
        info                    the vacuum charge and volume, the electron count
    """
    raw = read_acf(acf)
    reference = read_structure(topology) if topology is not None else None

    unit = _length_unit(positions_unit, raw["positions"], reference, acf)
    factor = convert(1.0, unit, "length") if convert_units else 1.0

    positions = raw["positions"] * factor
    arrays = {
        "bader_charge": raw["charge"],
        "bader_volume": raw["volume"] * factor ** 3,
        "min_dist": raw["min_dist"] * factor,
    }

    species = labels = cell = None
    pbc = (False, False, False)
    if reference is not None:
        if reference.n_atoms != len(positions):
            raise ValueError(
                f"{acf} holds {len(positions)} atoms but {topology} holds "
                f"{reference.n_atoms}"
            )
        species, labels = reference.species, reference.labels
        cell, pbc = reference.cell, reference.pbc

    if valence is not None:
        if species is None:
            raise ValueError(
                "the valences can only be subtracted once the atoms are "
                "named: pass the structure file the analysis was run on"
            )
        arrays["charge"] = np.array(
            [_valence_of(valence, name, acf) for name in species]
        ) - raw["charge"]

    info = {name: raw[name] for name in _ACF_FOOTER.values() if name in raw}
    metadata = dict(raw["metadata"], positions_unit=unit)
    if topology is not None:
        metadata["topology"] = str(topology)

    return Structure(
        species=species,
        positions=positions,
        labels=labels,
        cell=cell,
        pbc=pbc,
        charge=float(np.sum(arrays["charge"])) if "charge" in arrays else 0.0,
        arrays=arrays,
        info=info,
        metadata=metadata,
    )


def _length_unit(asked: str, positions, reference, acf) -> str:
    """
    The length unit of an ACF.dat: what the caller says, or what fits.

    'auto' puts the positions next to the ones the analysis was run on, in
    Angstrom and then in Bohr, and keeps the closer of the two. Without a
    reference there is nothing to compare, and Angstrom is assumed, which is
    what a VASP run gives.
    """
    if asked.strip().lower() != "auto":
        return asked

    if reference is None or reference.positions is None:
        return "Angstrom"

    known = reference.positions
    if len(known) != len(positions):
        return "Angstrom"

    in_angstrom = np.abs(positions - known).max()
    in_bohr = np.abs(positions * _BOHR - known).max()
    return "Bohr" if in_bohr < in_angstrom else "Angstrom"


def _valence_of(valence: dict, name: str, acf) -> float:
    """The valence of one species, complaining when it was not given."""
    if name in valence:
        return valence[name]
    raise LookupError(
        f"no valence given for {name!r}, which {acf} holds; valence must "
        f"name every species: {sorted(valence)} given"
    )
