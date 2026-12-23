"""
What the window knows: the projects, the folder being looked at, and the runs
loaded so far.

One Session is shared by every tab, so a project started in Lab deck is there
to be analysed in Analysis, and a tab left and come back to finds things as
they were. Tabs listen to the signals rather than reaching into each other.

The projects themselves are the library's own (see `d2d.projects`): the window
holds one registry, reads it at startup and writes it back as things change,
which is what makes a project still be there tomorrow.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QObject, pyqtSignal

from ..parsers.cache import cached_parse
from ..parsers import available
from ..projects import Project, Projects
from ..workflows import detect

# What reading or plotting a run may raise on a file it cannot make sense of.
# Parsers raise RuntimeError (LAMMPS/VASP with no data) and a bad number can
# give an ArithmeticError: the GUI says so in a dialog instead of dying.
READ_ERRORS = (LookupError, OSError, TypeError, ValueError, RuntimeError,
               ArithmeticError)


@dataclass
class Dataset:
    """One parsed run: what was read, from where, and by which parser."""

    name: str
    software: str
    structure: str
    files: dict[str, Path]
    data: object
    options: dict = field(default_factory=dict)

    def describe(self) -> str:
        """The same summary `plot_thermo.py --list` prints, for the panel."""
        lines = [
            f"name       : {self.name}",
            f"code       : {self.software}",
            f"structure  : {self.structure}",
            "files      : "
            + ", ".join(f"{role}={path.name}" for role, path in self.files.items()),
            f"units      : {getattr(self.data, 'metadata', {}).get('units', '?')}",
        ]
        lines.append(f"size       : {self.size()}")
        frames = {key: self.options[key] for key in ("start", "stop", "step")
                  if self.options.get(key) not in (None, 0, 1)}
        if frames:
            lines.append("frames     : " + ", ".join(
                f"{key} {value}" for key, value in frames.items()))
        cache = getattr(self.data, "metadata", {}).get("cache_status")
        if cache:
            lines.append("cache      : " + (
                "loaded from the cached copy" if cache == "loaded"
                else "cached for next time"))

        available_names = getattr(self.data, "available", None)
        if available_names is None:  # something with no interface to list
            return "\n".join(lines)

        lines.append("quantities :")
        for name in available_names():
            lines.append("  " + self._describe_quantity(name))
        return "\n".join(lines)

    def size(self) -> str:
        """
        How much there is of this run, in whatever it is counted in.

        A series has frames, a structure has atoms and a trajectory has both,
        and the panel says so rather than calling everything frames.
        """
        counts = [
            f"{getattr(self.data, name)} {label}"
            for name, label in (("n_frames", "frames"), ("n_atoms", "atoms"))
            if getattr(self.data, name, None) is not None
        ]
        return ", ".join(counts) or "?"

    def _describe_quantity(self, name: str) -> str:
        """
        One line about a quantity: its unit when it has one, then its range.

        Not everything a run holds is a series of numbers: a trajectory also
        carries the species, the cells and the positions, and those are said
        by their shape instead.
        """
        unit_of = getattr(self.data, "unit_of", None)
        unit = (unit_of(name) if unit_of else "") or "-"
        line = f"{name:<16} {unit:<12}"

        try:
            values = np.asarray(self.data.get(name))
        except (KeyError, LookupError, ValueError):
            return line

        if values.ndim == 0:                       # one value, so print it
            return line + f"{self.data.get(name)}"
        if values.dtype.kind in "fiu" and values.ndim == 1 and values.size:
            return line + f"{values.min():>16.4f} .. {values.max():<16.4f}"
        return line + f"{values.dtype}{list(values.shape)}"


class Session(QObject):
    """The state of the window, and who to tell when it changes."""

    project_changed = pyqtSignal(object)   # Path: the folder now being read
    projects_changed = pyqtSignal()        # one was added, removed or edited
    software_changed = pyqtSignal(str)
    datasets_changed = pyqtSignal()        # the runs there are to work on
    message = pyqtSignal(str)              # goes to the status bar

    def __init__(self, project_dir=None, software: str | None = None,
                 projects: Projects | None = None):
        super().__init__()
        self._project_dir = Path(project_dir or Path.cwd()).expanduser().resolve()
        # the folder the window was opened on: where working on no project at
        # all means, so that leaving a project goes back to it rather than
        # leaving the tree sitting in the folder of the project just left
        self._home = self._project_dir
        catalogue = available()
        # start on a code the window can plot, rather than on whichever comes
        # first alphabetically
        codes = [code for code, builds in sorted(catalogue.items())
                 if "thermodynamics" in builds] or sorted(catalogue)
        self._software = (software or codes[0]).strip().lower()

        self.datasets: dict[str, Dataset] = {}
        self.use_cache = True        # large files are parsed once, see parsers.cache
        self.projects = Projects() if projects is None else projects
        self.project: Project | None = self.projects.by_path(self._project_dir)

        # what the folder in use looks like it holds, and which of those have
        # already been read - so that a run is parsed once however many panels
        # ask for it
        self.found: list = []
        self._read: dict[tuple, str] = {}
        self.look()

    # ------------------------------------------------------------- projects

    def use(self, project: Project | None, folder=None) -> None:
        """
        Work on this project, and on a folder of it when one is given.

        The folder is where runs are looked for; it is the project itself
        unless a subfolder was chosen, which is what a project holding one
        folder per run needs. No project at all is the folder the window was
        opened on: the project just left is done with, folder and all.
        """
        self.project = project
        wanted = folder if folder is not None else (
            project.path if project is not None else self._home
        )
        if wanted is not None:
            self.project_dir = wanted
        else:
            self.look()
        self.projects_changed.emit()

    def save_project(self, project: Project) -> None:
        """Write a project that has been edited, and say it changed."""
        project.touch()
        self.projects.save_one(project)
        self.projects_changed.emit()

    # -------------------------------------------------------------- folders

    @property
    def project_dir(self) -> Path:
        return self._project_dir

    @project_dir.setter
    def project_dir(self, folder):
        folder = Path(folder).expanduser().resolve()
        if folder == self._project_dir:
            return
        self._project_dir = folder
        self.look()
        self.project_changed.emit(folder)

    @property
    def software(self) -> str:
        return self._software

    @software.setter
    def software(self, code: str):
        code = code.strip().lower()
        if code == self._software:
            return
        self._software = code
        self.software_changed.emit(code)

    # ----------------------------------------------------------------- runs

    def look(self, saved_first: bool = True) -> list:
        """
        Look at the folder in use and say what could be read from it.

        Nothing is parsed here - this is the glob, not the read - so it costs
        nothing to do on every change of folder.
        """
        try:
            self.found = detect(self._project_dir, saved_first=saved_first)
        except (OSError, ValueError):
            self.found = []
        self.datasets_changed.emit()
        return self.found

    def load(
        self,
        name: str,
        software: str,
        structure: str,
        files: dict[str, str | Path],
        *,
        refresh: bool = False,
        **options,
    ) -> Dataset:
        """
        Parse a run and keep it under `name`, replacing one of the same name.

        Whatever `parse` raises is left to raise: the tab that asked for the
        load is the one that knows how to show the mistake.

        Large files go through the cache (`d2d.parsers.cache`) unless the session
        says not to (`use_cache`); `refresh` reads them from source again.

        A name read again is read again from wherever it is read from now: the
        files it used to be read from stop meaning it, so that the way of
        reading the folder that was corrected is offered again as itself.
        """
        data = cached_parse(software, structure, files, cache=self.use_cache,
                            refresh=refresh, **options)
        dataset = Dataset(
            name=name,
            software=software,
            structure=structure,
            files={role: Path(path) for role, path in files.items() if path},
            data=data,
            options=dict(options),
        )
        self.datasets[name] = dataset
        self._read = {key: kept for key, kept in self._read.items()
                      if kept != name}
        self._read[_key(software, structure, dataset.files)] = name
        self.datasets_changed.emit()
        return dataset

    def load_found(self, candidate, **options) -> Dataset:
        """
        Read one of the ways of reading a folder, once.

        A candidate already read is handed back rather than parsed again: four
        panels looking at the same trajectory read it once between them.
        """
        already = self.read_as(candidate)
        if already is not None:
            return already

        name = self.unique_name(
            Path(next(iter(candidate.files.values()))).stem
            if candidate.files else candidate.structure
        )
        return self.load(name, candidate.software, candidate.structure,
                         dict(candidate.files), **options)

    def read_as(self, candidate) -> Dataset | None:
        """The run one of the folder's candidates was read into, if it was."""
        name = self._read.get(
            _key(candidate.software, candidate.structure, candidate.files)
        )
        return self.datasets.get(name) if name else None

    def remove(self, name: str) -> None:
        if self.datasets.pop(name, None) is not None:
            self._read = {key: kept for key, kept in self._read.items()
                          if kept != name}
            self.datasets_changed.emit()

    def of_structure(self, structure) -> list[Dataset]:
        """
        The loaded runs an analysis of this kind can work on.

        One core data structure, or several: a 3D view draws a Structure and
        just as well one frame of a Trajectory.
        """
        wanted = {structure} if isinstance(structure, str) else set(structure)
        return [d for d in self.datasets.values() if d.structure in wanted]

    def unread(self) -> list:
        """
        What the folder holds that nothing has read yet, with its place kept.

        (index in `found`, the candidate), so that whoever offers them can
        point back at the one that was chosen even as runs are read.
        """
        return [(index, candidate)
                for index, candidate in enumerate(self.found)
                if self.read_as(candidate) is None]

    def read_below(self, structures, folder=None, depth: int = 4) -> list[Dataset]:
        """
        Read every run of these kinds in the folders below `folder` (the one
        in use by default), each named after the path that leads to it -
        '02.temperature350/01.pw_cutoff400' - which is what a series is.

        One run per folder, the best way of reading it; a folder read before
        is not read again.
        """
        root = Path(folder or self._project_dir)
        wanted = {structures} if isinstance(structures, str) else set(structures)
        found = []
        for place in sorted(_folders_below(root, depth)):
            try:
                candidates = detect(place)
            except (OSError, ValueError):
                continue
            best = next((c for c in candidates
                         if c.complete and c.structure in wanted), None)
            if best is None:
                continue
            already = self.read_as(best)
            if already is not None:
                found.append(already)
                continue
            name = self.unique_name(str(place.relative_to(root)) or place.name)
            try:
                found.append(self.load(name, best.software, best.structure,
                                       dict(best.files)))
            except READ_ERRORS as error:
                self.message.emit(f"{place.name}: not read ({error})")
        return found

    def unique_name(self, wanted: str) -> str:
        """`wanted`, or 'wanted (2)' when that one is taken."""
        name, count = wanted, 1
        while name in self.datasets:
            count += 1
            name = f"{wanted} ({count})"
        return name


def _folders_below(root: Path, depth: int):
    """Every folder under `root`, `depth` deep at most, hidden ones left out."""
    def children(folder):
        try:
            return [child for child in folder.iterdir()
                    if child.is_dir() and not child.name.startswith(".")]
        except OSError:                      # unreadable: nothing below it
            return []

    level = [root]
    for _ in range(depth):
        level = [child for folder in level for child in children(folder)]
        yield from level
        if not level:
            return


def _key(software: str, structure: str, files) -> tuple:
    """What makes two ways of reading the same files the same run."""
    return (software, structure,
            tuple(sorted((role, str(path)) for role, path in files.items())))
