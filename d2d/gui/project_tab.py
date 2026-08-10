"""
Project tab: where the run is, what wrote it, and which file plays which role.

Nothing is guessed here either, exactly as in the parsing layer: the roles
shown are the ones `file_roles` reports for the chosen code, and the files are
the ones given. Loading a run parses it once and keeps it in the Session, from
where the other tabs pick it up.
"""
from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import QDir, Qt
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFileSystemModel,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTreeView,
    QVBoxLayout,
    QWidget,
)

from ..parsers import available, file_roles
from ..writers import save
from ..writers.saved import SUFFIX
from .session import Session
from .widgets import PathRow


class ProjectTab(QWidget):
    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.session = session
        self._role_rows: dict[str, PathRow] = {}
        # the (code, structure) the rows on screen belong to, which is not
        # what the combo says while a change of code is being applied
        self._built: tuple[str, str] = ("", "")
        # what was typed for a role, kept per code so that going back to a
        # code one has already filled in finds it filled in
        self._remembered: dict[tuple[str, str, str], str] = {}
        # the data structure last chosen for a code, same idea
        self._chosen: dict[str, str] = {}

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(self._project_box())
        left_layout.addWidget(self._files_box())

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(self._browser_box())
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        layout = QVBoxLayout(self)
        layout.addWidget(splitter, 1)
        layout.addWidget(self._loaded_box(), 1)

        session.project_changed.connect(self._on_project_changed)
        self._rebuild_roles()
        self._on_project_changed(session.project_dir)

    # ------------------------------------------------------------------ ui

    def _project_box(self) -> QGroupBox:
        box = QGroupBox("Project")

        self.folder = PathRow("Project folder", directory=True)
        self.folder.setText(str(self.session.project_dir))
        self.folder.edit.editingFinished.connect(self._apply_folder)
        self.folder.picked.connect(lambda _: self._apply_folder())

        self.software = QComboBox()
        self.software.addItems(sorted(available()))
        self.software.setCurrentText(self.session.software)
        self.software.currentTextChanged.connect(self._on_software_changed)

        self.structure = QComboBox()
        self.structure.setMinimumWidth(160)
        self.structure.currentTextChanged.connect(self._on_structure_changed)

        codes = QHBoxLayout()
        codes.addWidget(QLabel("Software"))
        codes.addWidget(self.software, 1)
        codes.addSpacing(16)
        codes.addWidget(QLabel("Data structure"))
        codes.addWidget(self.structure, 1)
        codes.addStretch(2)

        layout = QVBoxLayout(box)
        layout.addWidget(self.folder)
        layout.addLayout(codes)
        return box

    def _files_box(self) -> QGroupBox:
        box = QGroupBox("Run")

        self.roles_hint = QLabel()
        self.roles_hint.setWordWrap(True)
        self.roles = QWidget()
        self.roles_layout = QVBoxLayout(self.roles)
        self.roles_layout.setContentsMargins(0, 0, 0, 0)

        self.name = QLineEdit()
        self.name.setPlaceholderText("(named after the first file)")
        self.convert = QCheckBox("convert to canonical units")
        self.convert.setChecked(True)
        self.convert.setToolTip(
            "off keeps the numbers as the code wrote them (--native)"
        )

        load = QPushButton("Load run")
        load.setDefault(True)
        load.clicked.connect(self.load)

        form = QFormLayout()
        form.addRow("Name", self.name)

        bottom = QHBoxLayout()
        bottom.addWidget(self.convert)
        bottom.addStretch(1)
        bottom.addWidget(load)

        layout = QVBoxLayout(box)
        layout.addWidget(self.roles_hint)
        layout.addWidget(self.roles)
        layout.addLayout(form)
        layout.addLayout(bottom)
        layout.addStretch(1)
        return box

    def _browser_box(self) -> QGroupBox:
        box = QGroupBox("Project folder")

        self.model = QFileSystemModel()
        self.model.setFilter(QDir.AllEntries | QDir.NoDotAndDotDot)
        self.tree = QTreeView()
        self.tree.setModel(self.model)
        for column in (1, 2, 3):
            self.tree.hideColumn(column)
        self.tree.setHeaderHidden(True)
        self.tree.doubleClicked.connect(self._use_file)

        hint = QLabel(
            "Double-click a file to put it in the role that has focus, "
            "or drag it onto one."
        )
        hint.setWordWrap(True)

        layout = QVBoxLayout(box)
        layout.addWidget(self.tree, 1)
        layout.addWidget(hint)
        return box

    def _loaded_box(self) -> QGroupBox:
        box = QGroupBox("Loaded runs")

        self.loaded = QListWidget()
        self.loaded.currentTextChanged.connect(self._show_details)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.details.setPlaceholderText("what a loaded run holds")

        save = QPushButton("Save…")
        save.setToolTip(
            "write this run as it stands, so that it can be loaded again "
            "without parsing the files it came from (software 'd2d')"
        )
        save.clicked.connect(self._save)
        remove = QPushButton("Remove")
        remove.clicked.connect(self._remove)

        buttons = QHBoxLayout()
        buttons.addWidget(save)
        buttons.addWidget(remove)

        side = QVBoxLayout()
        side.addWidget(self.loaded, 1)
        side.addLayout(buttons)

        layout = QHBoxLayout(box)
        layout.addLayout(side, 1)
        layout.addWidget(self.details, 2)

        self.session.datasets_changed.connect(self._refresh_loaded)
        return box

    # -------------------------------------------------------------- events

    def _apply_folder(self) -> None:
        folder = Path(self.folder.text() or ".").expanduser()
        if not folder.is_dir():
            QMessageBox.warning(
                self, "Project folder", f"{folder} is not a folder."
            )
            self.folder.setText(str(self.session.project_dir))
            return
        self.session.project_dir = folder

    def _on_project_changed(self, folder: Path) -> None:
        folder = Path(folder)
        self.folder.setText(str(folder))
        self.model.setRootPath(str(folder))
        self.tree.setRootIndex(self.model.index(str(folder)))
        self.folder.set_start_dir(folder.parent)
        for row in self._role_rows.values():
            row.set_start_dir(folder)
        self.session.message.emit(f"project folder: {folder}")

    def _on_software_changed(self, code: str) -> None:
        self.session.software = code
        self._fill_structures(code)
        self._rebuild_roles()

    def _on_structure_changed(self, structure: str) -> None:
        if structure:
            self._chosen[self.software.currentText()] = structure
        self._rebuild_roles()

    def _fill_structures(self, code: str) -> None:
        """
        List what this code can build, and pick one.

        The one picked is the one last chosen for this code, else a
        thermodynamics, which is what the window can plot today, else
        whatever comes first.
        """
        structures = available().get(code, [])
        wanted = self._chosen.get(code)
        if wanted not in structures:
            wanted = ("thermodynamics" if "thermodynamics" in structures
                      else (structures[0] if structures else ""))

        self.structure.blockSignals(True)
        self.structure.clear()
        self.structure.addItems(structures)
        self.structure.setCurrentText(wanted)
        self.structure.blockSignals(False)
        if wanted:
            self._chosen[code] = wanted

    def _rebuild_roles(self) -> None:
        """Show one path field per role of the chosen (code, structure)."""
        self._remember()

        code = self.software.currentText()
        structures = available().get(code, [])
        if self.structure.currentText() not in structures:
            self._fill_structures(code)

        structure = self.structure.currentText()
        if not structure:
            return

        while self.roles_layout.count():
            item = self.roles_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._role_rows.clear()

        roles = file_roles(code, structure)
        for role, required in roles.items():
            row = PathRow(
                f"{role}" if required else f"{role} (optional)",
                placeholder=f"path of the {role!r} file of the run",
            )
            row.set_start_dir(self.session.project_dir)
            row.setText(self._remembered.get((code, structure, role), ""))
            self.roles_layout.addWidget(row)
            self._role_rows[role] = row
        self._built = (code, structure)

        self.roles_hint.setText(
            f"<b>{code}</b> builds a <b>{structure}</b> from: "
            + ", ".join(
                role if required else f"{role} (optional)"
                for role, required in roles.items()
            )
        )

    def _remember(self) -> None:
        """Keep what is typed, under the code the rows were built for."""
        code, structure = self._built
        for role, row in self._role_rows.items():
            self._remembered[(code, structure, role)] = row.text()

    def _use_file(self, index) -> None:
        """Double-click in the tree: fill a role with that file."""
        path = Path(self.model.filePath(index))
        if path.is_dir() or not self._role_rows:
            return

        focused = self.focusWidget()
        target = None
        for role, row in self._role_rows.items():
            if row.edit is focused:
                target = role
                break
        if target is None:
            empty = [role for role, row in self._role_rows.items() if not row.text()]
            target = empty[0] if empty else next(iter(self._role_rows))

        self._role_rows[target].setText(str(path))
        self.session.message.emit(f"{target} = {path.name}")

    def load(self) -> None:
        code = self.software.currentText()
        structure = self.structure.currentText()
        files = {role: row.text() for role, row in self._role_rows.items()
                 if row.text()}
        self._remember()

        name = self.name.text().strip()
        if not name:
            first = next(iter(files.values()), "")
            name = Path(first).stem if first else structure
        name = self.session.unique_name(name)

        try:
            dataset = self.session.load(
                name, code, structure, files,
                convert_units=self.convert.isChecked(),
            )
        except (LookupError, OSError, TypeError, ValueError) as error:
            QMessageBox.critical(
                self, "Could not read this run",
                error.args[0] if error.args else str(error),
            )
            return

        self.name.clear()
        self.loaded.setCurrentRow(self.loaded.count() - 1)
        self._show_details(name)
        self.session.message.emit(f"loaded {name}: {dataset.size()}")

    def _refresh_loaded(self) -> None:
        current = self.loaded.currentItem()
        wanted = current.text() if current else None

        self.loaded.clear()
        self.loaded.addItems(list(self.session.datasets))
        if wanted in self.session.datasets:
            self.loaded.setCurrentRow(list(self.session.datasets).index(wanted))
        elif self.loaded.count():
            self.loaded.setCurrentRow(self.loaded.count() - 1)
        else:
            self.details.clear()

    def _show_details(self, name: str) -> None:
        dataset = self.session.datasets.get(name)
        self.details.setPlainText(dataset.describe() if dataset else "")

    def _save(self) -> None:
        """
        Write the chosen run out, so it can be loaded without parsing again.

        It goes to the project's '.d2d' folder by default, which is where a
        project keeps what it has already read; loading it back is the 'd2d'
        software and the file itself.
        """
        item = self.loaded.currentItem()
        dataset = self.session.datasets.get(item.text()) if item else None
        if dataset is None:
            QMessageBox.information(
                self, "Nothing to save", "Load a run first."
            )
            return

        start = self.session.project_dir / ".d2d" / f"{dataset.name}{SUFFIX}"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save this run", str(start), f"d2d data (*{SUFFIX})"
        )
        if not path:
            return

        try:
            written = save(dataset.data, path)
        except (OSError, TypeError, ValueError) as error:
            QMessageBox.critical(
                self, "Could not save this run",
                error.args[0] if error.args else str(error),
            )
            return

        size = written.stat().st_size / 1e6
        self.session.message.emit(f"saved → {written} ({size:.1f} MB)")

    def _remove(self) -> None:
        item = self.loaded.currentItem()
        if item is not None:
            self.session.remove(item.text())
            self.session.message.emit(f"removed {item.text()}")
