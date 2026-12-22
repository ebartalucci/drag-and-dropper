"""
Finding out what a folder holds.

The parsing layer never guesses: it is told the code, the data structure and
which file plays which role. That is right for a library, and tiresome for
someone who just wants to look at the run they are standing in. This is where
the guessing lives, on its own, so that everything below it stays exact::

    detect(folder)                       everything that could be read here
    detect(folder, "thermodynamics")     only what an equilibration check needs
    detect_one(folder, "thermodynamics") the best of them, or an error
    load_electronic("run/")              a run's bands and/or DOS, read
    role_files(folder, "cp2k", "atomic_orbitals", "topology")
                                         the files a role was chosen from

Nothing here knows about any code. Each parser says what its own files are
called, in a `FILES` table next to the reader that takes them (see
`cp2k.FILES`), and this globs the folder for them. Adding a code therefore
means writing its parser and its patterns in the same file, and touching
nothing here.

What is offered comes from the files sitting in the folder, not from what its
subfolders hold. A folder need not be one run, though: a passivation study
writes the potential of both slabs side by side, and a folder of two '.ener'
files is two runs, so each file that can play a parser's main role is offered
as a run of its own - `most` says how many, before a folder of five hundred
frames becomes five hundred entries in a menu.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path

from ..parsers import PARSERS, file_patterns, file_roles, parse

# A saved run - what `writers.save` wrote - is offered before the files it was
# made from: it holds the same thing and loads in a fraction of the time.
SAVED = "d2d"

# How many runs one parser may be offered as out of one folder. A folder of
# several runs should offer each; a folder of an MD run's frames should not
# offer one entry per frame, and '*.xyz' cannot tell the two apart.
MOST = 25


@dataclass
class Candidate:
    """One way of reading this folder: a code, a structure and its files."""

    software: str
    structure: str
    files: dict[str, Path] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)  # roles it needs and lacks
    # how particular the patterns that matched were, which is what tells a
    # file found by name ('ACF.dat') from one found by extension ('*.pdb')
    specificity: int = 0

    @property
    def complete(self) -> bool:
        """Whether `parse` would take it as it stands."""
        return not self.missing

    @property
    def saved(self) -> bool:
        """Whether this is a run this library has already parsed and saved."""
        return self.software == SAVED

    def describe(self) -> str:
        """One line for a menu: 'cp2k thermodynamics - run-1.ener'."""
        named = ", ".join(path.name for path in self.files.values())
        parts = [f"{self.software} {self.structure}"]
        if named:
            parts.append(named)
        if self.saved:
            parts.append("(saved run)")
        if self.missing:
            parts.append(f"(missing {', '.join(self.missing)})")
        return " - ".join(parts)

    def load(self, **options):
        """Parse what was found, straight into its core data structure."""
        from ..parsers import parse

        return parse(self.software, self.structure, self.files, **options)


def detect(folder, structure: str | None = None, *,
           saved_first: bool = True, most: int = MOST) -> list[Candidate]:
    """
    Everything this folder could be read as, best first.

    Parameters
    ----------
    folder
        The folder to look in. Only the files in it are considered, and the
        '.d2d' folder a saved run goes to.
    structure
        Only look for one core data structure ('thermodynamics'), rather than
        for everything that could be read.
    saved_first
        Offer a saved run before the files it was made from (default). False
        leaves it in the list but ranked with the rest, which is what 'parse
        the run again' means when a run has grown since it was saved.
    most
        How many runs one parser may be offered as, newest first. A folder
        holding several runs of a kind offers each of them, and this is what
        stops a folder of five hundred '.xyz' frames offering five hundred;
        the ones left out are the oldest, and `role_files` still knows them.

    Returns
    -------
    The candidates, complete ones first, and among those the ones whose files
    were touched most recently. An incomplete candidate is still returned, so
    that something asking for a run can say what is missing rather than that
    nothing was found.
    """
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise NotADirectoryError(f"{folder} is not a folder")

    entries = _entries(folder)
    wanted = None if structure is None else structure.strip().lower()

    found = []
    for (software, builds) in sorted(PARSERS):
        if wanted is not None and builds != wanted:
            continue
        found.extend(_matches(software, builds, entries, most))

    return sorted(found, key=lambda c: _rank(c, saved_first), reverse=True)


def role_files(folder, software: str, structure: str, role: str) -> list[Path]:
    """
    Every file of this folder that could play one role of one parser.

    What `detect` chose between, and did not say: a role is filled by the most
    recently written file its patterns match, and a run that wrote five '.pdb'
    is exactly where that guess goes wrong. Whoever offers a way of changing
    the guess asks this, and the answer comes newest first - the order the
    guessing itself prefers them in, so the one it picked is the first.
    """
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        return []

    patterns = file_patterns(software, structure).get(role)
    if not patterns:
        return []
    if isinstance(patterns, str):
        patterns = (patterns,)

    matching = [(when, str(path)) for name, path, when in _entries(folder)
                if any(_fits(name, pattern) for pattern in patterns)]
    return [Path(path) for _, path in sorted(matching, reverse=True)]


def detect_one(folder, structure: str | None = None, **options) -> Candidate:
    """
    The best way of reading this folder, or an error saying what is there.

    What a workflow calls when it is given a folder and no files.
    """
    folder = Path(folder).expanduser()
    found = detect(folder, structure, **options)
    complete = [candidate for candidate in found if candidate.complete]

    if complete:
        return complete[0]
    if found:
        raise LookupError(
            f"nothing in {folder} can be read whole; the closest is "
            f"{found[0].describe()}. Name the files yourself, or point at "
            f"the folder the run is in."
        )
    raise LookupError(
        f"nothing in {folder} looks like a run this library reads"
        + (f" as a {structure}" if structure else "")
        + f"; it holds {_summary(folder)}"
    )


COMMON = ".d2d.json"   # what writers.common writes: an ElectronicStructure


def load_electronic(source, code: str | None = None, *, cache: bool = False):
    """
    A run's band structure and/or density of states, from a path.

    `source` is a calculation folder, one output file in it (a vasprun.xml,
    ...) or a '.d2d.json' that `writers.common` wrote. `code` ('vasp',
    'cp2k', 'qe') picks the parser when the folder could be read by several,
    or when a file is named so that nothing recognises it.

    cache
        True writes the parsed result as a '.d2d.json' next to `source`
        ('electronic_structure.d2d.json' in a folder) and reads that on later
        calls. A file newer than its copy is read again; a folder's copy is
        trusted once written, so delete it after rerunning into the folder.
    """
    from ..writers.common import read_electronic_structure, write_electronic_structure

    path = Path(source).expanduser()
    if path.name.endswith(COMMON) or code == "common":
        return read_electronic_structure(path)

    copy = None
    if cache:
        copy = (path / f"electronic_structure{COMMON}" if path.is_dir()
                else path.with_name(path.name + COMMON))
        fresh = copy.is_file() and (
            path.is_dir() or copy.stat().st_mtime >= path.stat().st_mtime)
        if fresh:
            return read_electronic_structure(copy)

    data = _read_electronic(path, code)
    if copy is not None:
        write_electronic_structure(data, copy)
    return data


def _read_electronic(path: Path, code: str | None):
    wanted = None if code is None else code.strip().lower()
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")

    folder = path if path.is_dir() else path.parent
    found = [candidate for candidate in detect(folder, "electronic")
             if candidate.complete and not candidate.saved
             and (wanted is None or candidate.software == wanted)]
    if path.is_file():
        found = [candidate for candidate in found
                 if path.resolve() in {f.resolve() for f in candidate.files.values()}]
    if found:
        return found[0].load()

    if path.is_file() and wanted is not None and (wanted, "electronic") in PARSERS:
        # a file named so that no pattern finds it: the code says what it is
        role = next(iter(file_roles(wanted, "electronic")))
        return parse(wanted, "electronic", {role: path})

    raise LookupError(
        f"nothing in {path} reads as a band structure or density of states"
        + (f" from {wanted}" if wanted else "")
        + "; pass code=... or point at the output file itself."
    )


# --- how a folder is looked at ---------------------------------------------


def _entries(folder: Path) -> list[tuple[str, Path, float]]:
    """
    (name, path, when it was last written) of everything worth matching.

    The '.d2d' folder is walked as well, since that is where a saved run goes
    and it is the one thing here that is not the code's own output.
    """
    found = []
    for path in list(folder.iterdir()) + list((folder / ".d2d").glob("*")):
        if not path.is_file():
            continue
        try:
            when = path.stat().st_mtime
        except OSError:      # a link going nowhere, a file just deleted
            continue
        found.append((str(path.relative_to(folder)), path, when))
    return found


def _matches(software: str, structure: str, entries, most: int) -> list[Candidate]:
    """
    Every way this folder's files fit one parser; empty when none do.

    The parser's main file - the first it requires, or its first of all when
    it requires none - is offered once per file that can play it, newest
    first, because a folder holding two runs of a kind holds two runs. Every
    other role is filled by the most recently written file matching it, so a
    run written over an older one is the one found.

    Only the main role is varied. One candidate per file of every role at once
    would be their product, and a folder of five '.pdos' and three '.out' is
    not fifteen runs; a role with several files of its own is still a guess,
    and `role_files` is still what corrects it.

    A parser none of whose required files are here is not a candidate at all:
    a lone '.pdb' does not make a folder a wavefunction analysis.
    """
    patterns = file_patterns(software, structure)
    if not patterns:
        return []

    roles = file_roles(software, structure)
    main = _main_role(roles, patterns)

    # every role but the main one, filled once and shared by all the candidates
    shared, absent, specificity = {}, [], 0
    for role, required in roles.items():
        if role == main:
            continue
        best, matched = _newest(entries, patterns.get(role))
        if best is not None:
            shared[role] = best
            specificity += _specificity(matched)
        elif required:
            absent.append(role)

    options = _every(entries, patterns.get(main))[:most] if main else []
    needed = [role for role, required in roles.items() if required]

    found = []
    for path, matched in options or [(None, "")]:
        files = dict(shared)
        missing = list(absent)
        if path is None:
            if main is not None and roles.get(main):
                missing.append(main)
        else:
            files[main] = path

        if not files or (needed and all(role in missing for role in needed)):
            continue
        found.append(Candidate(
            software, structure, files,
            [role for role in roles if role in set(missing)],   # in role order
            specificity + (_specificity(matched) if path is not None else 0),
        ))
    return found


def _main_role(roles: dict[str, bool], patterns: dict) -> str | None:
    """
    The role whose file says which run this is.

    The first one the parser requires - the '.ener' of a CP2K thermodynamics,
    the cube of a potential - or its first file of all when it requires none,
    as the electronic parsers do, every one of whose files is optional.
    """
    for role, required in roles.items():
        if required and patterns.get(role):
            return role
    return next((role for role in roles if patterns.get(role)), None)


def _newest(entries, patterns) -> tuple[Path | None, str]:
    """The most recently written file matching these, and what matched it."""
    found = _every(entries, patterns)
    return found[0] if found else (None, "")


def _every(entries, patterns) -> list[tuple[Path, str]]:
    """
    Every file matching these, newest first, with the pattern that matched it.

    Newest first because that is the order the guessing prefers them in: the
    first is the one a parser wanting only one of them takes.
    """
    if not patterns:
        return []
    if isinstance(patterns, str):
        patterns = (patterns,)

    matching = []
    for name, path, when in entries:
        fits = [pattern for pattern in patterns if _fits(name, pattern)]
        if fits:
            matching.append((when, str(path), max(fits, key=_specificity)))

    return [(Path(path), pattern)
            for _, path, pattern in sorted(matching, reverse=True)]


def _specificity(pattern: str) -> int:
    """
    How particular a pattern is: how much of it is not a wildcard.

    'ACF.dat' says far more about a folder than '*.pdb' does, and when two
    codes both fit, the one that recognised a file by name is the better
    guess. A pattern that does not begin with a wildcard counts for more, an
    exact name most of all.
    """
    if not pattern:
        return 0
    literal = sum(1 for character in pattern if character not in "*?[]")
    return literal + (4 if not pattern.startswith("*") else 0) \
        + (8 if "*" not in pattern and "?" not in pattern else 0)


def _fits(name: str, pattern: str) -> bool:
    """
    Whether a file matches a pattern, whatever its case.

    A pattern with no folder in it matches the name alone, so that '*.ener'
    finds a saved run's neighbour as readily as the run itself; one with a
    folder ('.d2d/*.d2d.npz') matches the path inside the folder looked at.
    """
    if "/" in pattern:
        return fnmatch(name.lower(), pattern.lower())
    return fnmatch(Path(name).name.lower(), pattern.lower())


def _rank(candidate: Candidate, saved_first: bool) -> tuple:
    """
    What makes one way of reading a folder better than another.

    Whole before partial, then the saved run - before the files behind it
    when it is wanted, and behind them when it is not, which is what asking
    to read the code's own files again means. Then the one recognised most
    particularly (a file found by its name beats one found by its extension),
    then the most files, then the most recent.
    """
    when = max((path.stat().st_mtime for path in candidate.files.values()),
               default=0.0)
    return (
        candidate.complete,
        candidate.saved if saved_first else not candidate.saved,
        candidate.specificity,
        len(candidate.files),
        when,
    )


def _summary(folder: Path) -> str:
    """What is in a folder, for an error message that helps."""
    suffixes = sorted({path.suffix or path.name for path in folder.iterdir()
                       if path.is_file()})
    if not suffixes:
        return "no files at all"
    shown = ", ".join(suffixes[:8])
    return shown + (", ..." if len(suffixes) > 8 else "")
