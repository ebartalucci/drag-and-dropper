"""
What the window knows: the project folder, the code being looked at, and the
runs loaded so far.

One Session is shared by every tab, so a run loaded in Project is there to be
plotted in Plot, and a tab left and come back to finds things as they were.
Tabs listen to the signals rather than reaching into each other.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QObject, pyqtSignal

from ..parsers import available, parse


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

    project_changed = pyqtSignal(object)   # Path
    software_changed = pyqtSignal(str)
    datasets_changed = pyqtSignal()
    message = pyqtSignal(str)              # goes to the status bar

    def __init__(self, project_dir=None, software: str | None = None):
        super().__init__()
        self._project_dir = Path(project_dir or Path.cwd()).expanduser().resolve()
        catalogue = available()
        # start on a code the window can plot, rather than on whichever comes
        # first alphabetically
        codes = [code for code, builds in sorted(catalogue.items())
                 if "thermodynamics" in builds] or sorted(catalogue)
        self._software = (software or codes[0]).strip().lower()
        self.datasets: dict[str, Dataset] = {}

    @property
    def project_dir(self) -> Path:
        return self._project_dir

    @project_dir.setter
    def project_dir(self, folder):
        folder = Path(folder).expanduser().resolve()
        if folder == self._project_dir:
            return
        self._project_dir = folder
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

    def load(
        self,
        name: str,
        software: str,
        structure: str,
        files: dict[str, str | Path],
        **options,
    ) -> Dataset:
        """
        Parse a run and keep it under `name`, replacing one of the same name.

        Whatever `parse` raises is left to raise: the tab that asked for the
        load is the one that knows how to show the mistake.
        """
        data = parse(software, structure, files, **options)
        dataset = Dataset(
            name=name,
            software=software,
            structure=structure,
            files={role: Path(path) for role, path in files.items() if path},
            data=data,
            options=dict(options),
        )
        self.datasets[name] = dataset
        self.datasets_changed.emit()
        return dataset

    def remove(self, name: str) -> None:
        if self.datasets.pop(name, None) is not None:
            self.datasets_changed.emit()

    def of_structure(self, structure) -> list[Dataset]:
        """
        The loaded runs a plotter of this kind can work on.

        One core data structure, or several: a 3D view draws a Structure and
        just as well one frame of a Trajectory.
        """
        wanted = {structure} if isinstance(structure, str) else set(structure)
        return [d for d in self.datasets.values() if d.structure in wanted]

    def unique_name(self, wanted: str) -> str:
        """`wanted`, or 'wanted (2)' when that one is taken."""
        name, count = wanted, 1
        while name in self.datasets:
            count += 1
            name = f"{wanted} ({count})"
        return name
