"""
Finding out what a folder holds.

The parsing layer never guesses: it is told the code, the data structure and
which file plays which role. That is right for a library, and tiresome for
someone who just wants to look at the run they are standing in. This is where
the guessing lives, on its own, so that everything below it stays exact::

    detect(folder)                       everything that could be read here
    detect(folder, "thermodynamics")     only what a convergence check needs
    detect_one(folder, "thermodynamics") the best of them, or an error
    role_files(folder, "cp2k", "atomic_orbitals", "topology")
                                         the files a role was chosen from

Nothing here knows about any code. Each parser says what its own files are
called, in a `FILES` table next to the reader that takes them (see
`cp2k.FILES`), and this globs the folder for them. Adding a code therefore
means writing its parser and its patterns in the same file, and touching
nothing here.

A folder is one run, for now: what is offered comes from the files sitting in
it, not from what its subfolders hold.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path

from ..parsers import PARSERS, file_patterns, file_roles

# A saved run - what `writers.save` wrote - is offered before the files it was
# made from: it holds the same thing and loads in a fraction of the time.
SAVED = "d2d"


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
           saved_first: bool = True) -> list[Candidate]:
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
        candidate = _match(folder, software, builds, entries)
        if candidate is not None:
            found.append(candidate)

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


def _match(folder: Path, software: str, structure: str, entries) -> Candidate | None:
    """
    The files of this folder that fit one parser, or None when none do.

    A role is filled by the most recently written file matching one of its
    patterns, so a run written over an older one is the one found. A parser
    none of whose required files are here is not a candidate at all: a lone
    '.pdb' does not make a folder a wavefunction analysis.
    """
    patterns = file_patterns(software, structure)
    if not patterns:
        return None

    roles = file_roles(software, structure)
    files, missing, specificity = {}, [], 0

    for role, required in roles.items():
        best, matched = _newest(entries, patterns.get(role))
        if best is not None:
            files[role] = best
            specificity += _specificity(matched)
        elif required:
            missing.append(role)

    needed = [role for role, required in roles.items() if required]
    if not files or (needed and all(role in missing for role in needed)):
        return None
    return Candidate(software, structure, files, missing, specificity)


def _newest(entries, patterns) -> tuple[Path | None, str]:
    """The most recently written file matching these, and what matched it."""
    if not patterns:
        return None, ""
    if isinstance(patterns, str):
        patterns = (patterns,)

    matching = []
    for name, path, when in entries:
        fits = [pattern for pattern in patterns if _fits(name, pattern)]
        if fits:
            matching.append((when, str(path), max(fits, key=_specificity)))

    if not matching:
        return None, ""
    when, path, pattern = max(matching)
    return Path(path), pattern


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
