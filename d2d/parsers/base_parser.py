"""
Entry point of the parsing layer.

`parse` is the only function the rest of the package needs: given a code, a
core data structure and some files, it returns that data structure filled and
in canonical units. Which parser runs is decided by the registry, so a plotter
written against `parse` works for every code that has a parser::

    thermo = parse("cp2k", "thermodynamics", ".")
    thermo = parse("lammps", "thermodynamics", ".")
    thermo = parse(files=".")                        # code detected from the folder

    plt.plot(thermo.get("time"), thermo.get("potential"))
"""
from __future__ import annotations

from pathlib import Path

from . import registry

# What a user may write instead of the name of the core data structure.
_STRUCTURE_ALIASES = {
    "thermo": "thermodynamics",
    "thermodynamic": "thermodynamics",
    "energy": "thermodynamics",
    "energies": "thermodynamics",
}


def parse(
    software: str | None = None,
    data_structure: str = "thermodynamics",
    files=".",
    **options,
):
    """
    Read `files` written by `software` into the `data_structure` core object.

    Parameters
    ----------
    software
        Name of the code, e.g. 'cp2k'. Case does not matter. Left as None it
        is guessed from the files, which is what makes calling the same
        plotter inside a cp2k folder and inside a lammps folder work.
    data_structure
        Which core structure to fill, e.g. 'thermodynamics' (or 'energy').
    files
        A file, a directory, a glob, a bare extension such as '.ener', or a
        list of any of those. Defaults to the current directory.
    **options
        Passed on to the underlying reader, e.g. ``source="thermo"`` for
        LAMMPS or ``dedupe_restarts=False`` for CP2K.

    Returns
    -------
    The filled core data structure, in canonical units.
    """
    paths = expand(files)
    software = registry.detect(paths) if software is None else software.strip().lower()

    wanted = data_structure.strip().lower()
    wanted = _STRUCTURE_ALIASES.get(wanted, wanted)

    route = registry.resolve(software, wanted, paths)
    return route.build(paths, **options)


def available(software: str | None = None) -> dict[str, list[str]]:
    """
    What can be parsed: {code: [data structures it can build]}.

    Handy for a menu, and for telling a user what they can ask for when the
    thing they asked for is not there yet.
    """
    if software is None:
        return registry.catalogue()
    name = software.strip().lower()
    return {name: registry.produced_by(name)}


def expand(files) -> list[Path]:
    """
    Turn whatever the user passed into a plain list of existing files.

    Accepts a path, a directory (all the files inside it), a glob, a bare
    extension like '.ener' (all such files in the current directory), or a
    list mixing those.
    """
    if isinstance(files, (str, Path)):
        files = [files]

    found: list[Path] = []
    for item in files:
        path = Path(item)
        text = str(item)

        if path.is_dir():
            found += [p for p in sorted(path.iterdir()) if p.is_file()]
        elif path.exists():
            found.append(path)
        elif text.startswith(".") and "/" not in text:
            found += sorted(Path.cwd().glob(f"*{text}"))
        elif any(c in text for c in "*?["):
            found += sorted(Path.cwd().glob(text))
        else:
            raise FileNotFoundError(f"no such file or directory: {item}")

    unique = list(dict.fromkeys(found))
    if not unique:
        raise FileNotFoundError(f"no files found for: {files}")
    return unique
