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

        available_names = getattr(self.data, "available", None)
        if available_names is None:  # a structure without a series interface
            return "\n".join(lines)

        lines.append(f"frames     : {len(self.data)}")
        lines.append("quantities :")
        for name in available_names():
            values = self.data.get(name)
            lines.append(
                f"  {name:<16} {self.data.unit_of(name) or '-':<12}"
                f"{values.min():>16.4f} .. {values.max():<16.4f}"
            )
        return "\n".join(lines)


class Session(QObject):
    """The state of the window, and who to tell when it changes."""

    project_changed = pyqtSignal(object)   # Path
    software_changed = pyqtSignal(str)
    datasets_changed = pyqtSignal()
    message = pyqtSignal(str)              # goes to the status bar

    def __init__(self, project_dir=None, software: str | None = None):
        super().__init__()
        self._project_dir = Path(project_dir or Path.cwd()).expanduser().resolve()
        codes = sorted(available())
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

    def of_structure(self, structure: str) -> list[Dataset]:
        """The loaded runs a plotter of this kind can work on."""
        return [d for d in self.datasets.values() if d.structure == structure]

    def unique_name(self, wanted: str) -> str:
        """`wanted`, or 'wanted (2)' when that one is taken."""
        name, count = wanted, 1
        while name in self.datasets:
            count += 1
            name = f"{wanted} ({count})"
        return name
