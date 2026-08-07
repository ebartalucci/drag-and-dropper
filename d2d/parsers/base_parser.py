"""
Entry point of the parsing layer.

`parse` is the only function the rest of the package needs. Everything is
explicit: where the files come from, which core data structure to fill, and
exactly which file plays which role::

    parse("cp2k",    "thermodynamics", {"ener": "run-1.ener"})
    parse("gromacs", "thermodynamics", {"xvg": "energy.xvg"})
    parse("lammps",  "thermodynamics", {"log": "log.lammps",
                                        "thermo": "thermo.out"})
    parse("cp2k",    "trajectory",     {"pos": "run-pos-1.xyz",
                                        "cell": "run-1.cell"})
    parse("lammps",  "trajectory",     {"dcd": "out.dcd",
                                        "topology": "system.pdb"})
    parse("bader",   "structure",      {"acf": "ACF.dat",
                                        "topology": "system.pdb"})

The first argument is where a file comes from. Usually that is a code, but a
'.xyz', '.pdb', '.mol2' or '.dcd' belongs to no code in particular, so the
format itself stands there::

    parse("xyz",  "trajectory", {"xyz": "run-pos-1.xyz"})
    parse("pdb",  "structure",  {"pdb": "system.pdb"})
    parse("mol2", "structure",  {"mol2": "ligand.mol2"})

Nothing here looks at a folder, sniffs a file or guesses a code: finding the
files and deciding which role each one plays happens before `parse` is called.
`file_roles` says which roles a given parser wants, so whatever does that
resolution can ask instead of hard-coding it.

Each parser is a function taking one path per role, doing nothing but calling
the reader for that file format and mapping the dict it returns onto the
fields of the core data structure, converting units on the way unless
``convert_units=False``.
"""
from __future__ import annotations

import inspect
from pathlib import Path

from . import bader, cp2k, gromacs, lammps, structures

# (software or file format, data structure) -> the function that builds it.
# Adding a code means writing that function and adding one line here.
PARSERS = {
    ("cp2k", "thermodynamics"): cp2k.thermodynamics,
    ("gromacs", "thermodynamics"): gromacs.thermodynamics,
    ("lammps", "thermodynamics"): lammps.thermodynamics,

    ("cp2k", "structure"): cp2k.structure,
    ("cp2k", "trajectory"): cp2k.trajectory,
    ("lammps", "trajectory"): lammps.trajectory,
    ("bader", "structure"): bader.structure,

    # the formats no code owns
    ("xyz", "structure"): structures.xyz_structure,
    ("xyz", "trajectory"): structures.xyz_trajectory,
    ("pdb", "structure"): structures.pdb_structure,
    ("pdb", "trajectory"): structures.pdb_trajectory,
    ("mol2", "structure"): structures.mol2_structure,
    ("mol2", "trajectory"): structures.mol2_trajectory,
    ("dcd", "structure"): structures.dcd_structure,
    ("dcd", "trajectory"): structures.dcd_trajectory,
}


def parse(
    software: str,
    data_structure: str,
    files: dict[str, str | Path],
    convert_units: bool = True,
    **options,
):
    """
    Read `files` written by `software` into the `data_structure` core object.

    Parameters
    ----------
    software
        Name of the code, e.g. 'cp2k'. Case does not matter.
    data_structure
        Which core structure to fill, e.g. 'thermodynamics'.
    files
        Role -> exact path, e.g. ``{"log": "run/log.lammps"}``. The role says
        what the file is for, which is what lets a parser needing several
        files tell them apart. `file_roles` lists the roles a parser takes.
    convert_units
        True (default) converts every quantity to the canonical unit of its
        dimension (see core.units). False leaves the numbers as the code
        wrote them, with `.units` recording the code's own units.
    **options
        Parser-specific options, e.g. ``dedupe_restarts=False`` for CP2K.

    Returns
    -------
    The filled core data structure.
    """
    key = _key(software, data_structure)
    build = PARSERS[key]
    paths = check_files(files, key)
    return build(**paths, convert_units=convert_units, **options)


def available(software: str | None = None) -> dict[str, list[str]]:
    """What can be parsed: {code: [data structures it can build]}."""
    codes = sorted({code for code, _ in PARSERS})
    if software is not None:
        codes = [software.strip().lower()]
    return {
        code: sorted(produces for c, produces in PARSERS if c == code)
        for code in codes
    }


def file_roles(software: str, data_structure: str) -> dict[str, bool]:
    """
    The roles a parser takes: {role: is it required}.

    Whatever decides which file is which asks here rather than repeating the
    parser's expectations::

        file_roles("lammps", "thermodynamics")  # {'log': True, 'thermo': False}
    """
    return _roles(PARSERS[_key(software, data_structure)])


def check_files(
    files: dict[str, str | Path], key: tuple[str, str]
) -> dict[str, Path]:
    """
    Validate a {role: path} mapping against the parser named by `key`.

    Returns the same mapping with the paths as `Path`, having checked that
    every role is one the parser knows, that the required ones are there, and
    that the files exist. Optional roles given as None are dropped, so a
    caller can pass a role it did not find without special-casing it.
    """
    software, data_structure = key
    wanted = _roles(PARSERS[key])

    if not isinstance(files, dict):
        raise TypeError(
            f"files must be a dict of role -> path, e.g. "
            f"{{{_example(wanted)}}}; got {type(files).__name__}"
        )

    unknown = sorted(set(files) - set(wanted))
    if unknown:
        raise LookupError(
            f"{software} {data_structure} takes no file called "
            f"{', '.join(repr(u) for u in unknown)}; its roles are "
            f"{', '.join(_described(wanted))}"
        )

    paths = {}
    for role, required in wanted.items():
        path = files.get(role)
        if path is None:
            if required:
                raise LookupError(
                    f"{software} {data_structure} needs the {role!r} file; "
                    f"call it as parse({software!r}, {data_structure!r}, "
                    f"{{{_example(wanted)}}})"
                )
            continue

        path = Path(path)
        if path.is_dir():
            raise IsADirectoryError(
                f"the {role!r} file of a {software} run must be a file, "
                f"{path} is a directory"
            )
        if not path.is_file():
            raise FileNotFoundError(
                f"the {role!r} file of this {software} run is not there: {path}"
            )
        paths[role] = path

    return paths


def _key(software: str, data_structure: str) -> tuple[str, str]:
    """The PARSERS key, or an error naming what does exist."""
    key = (software.strip().lower(), data_structure.strip().lower())
    if key in PARSERS:
        return key

    code, wanted = key
    built = available().get(code)
    if built is None:
        raise LookupError(
            f"no parser for {code!r}; there is one for "
            f"{', '.join(sorted(available()))}"
        )
    raise LookupError(
        f"{code} has no {wanted!r} parser; it can build: {', '.join(built)}"
    )


def _roles(build) -> dict[str, bool]:
    """
    A parser's file roles, {role: is it required}, from its signature.

    A parser declares its files as ordinary parameters and its options as
    keyword-only ones, so the signature is the single place a role is named::

        def thermodynamics(log, thermo=None, *, convert_units=True):
    """
    return {
        name: parameter.default is inspect.Parameter.empty
        for name, parameter in inspect.signature(build).parameters.items()
        if parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    }


def _described(roles: dict[str, bool]) -> list[str]:
    return [role if required else f"{role} (optional)"
            for role, required in roles.items()]


def _example(roles: dict[str, bool]) -> str:
    return ", ".join(f'"{role}": ...' for role, required in roles.items()
                     if required)
