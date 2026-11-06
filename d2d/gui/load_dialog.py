"""
Naming the files of a run yourself.

The folder in use is looked at and what it holds is offered without being
asked for, which is right nearly always and wrong exactly when it matters: a
code the guessing does not know, files named after the machine that made them,
two runs in one folder, five '.pdb' of which the newest is not the one meant.
This is the way out of that, and it asks what the parsing layer asks - which
code, which core data structure, and which file plays which role - because
that layer never guesses either.

Two ways in. Empty, for a run the folder does not give away at all; and filled
in from a run that is already there (`prefill`), which is the guessing put in
front of you to be corrected - one field to change rather than a form to fill
in again. Each field also offers the files the guessing chose between, so the
'.pdb' that was wanted is a menu away.

The dialog is built once and kept by the panel that opens it, so a role filled
in and a code chosen are still there the next time it is opened.
"""
from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import QDir
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileSystemModel,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QSpinBox,
    QTreeView,
    QVBoxLayout,
    QWidget,
)

from ..parsers import available, file_roles
from ..workflows import role_files
from .session import Session
from .widgets import PathRow


class LoadRunDialog(QDialog):
    """Which code, which data structure, and a file for each of its roles."""

    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.session = session
        self.setWindowTitle("Load a run")
        self.setMinimumWidth(760)

        self._role_rows: dict[str, PathRow] = {}
        # the (code, structure) the rows on screen belong to, which is not
        # what the combo says while a change of code is being applied
        self._built: tuple[str, str] = ("", "")
        # what was typed for a role, kept per code so that going back to a
        # code one has already filled in finds it filled in
        self._remembered: dict[tuple[str, str, str], str] = {}
        # the data structure last chosen for a code, same idea
        self._chosen: dict[str, str] = {}
        # the run being read again under its own name, when that is what this
        # is; None when what comes out of it is a run of its own
        self._replacing: str | None = None
        self.loaded = None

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

        # a long run need not be read whole: every n-th frame of a stretch
        self.first_frame = QLineEdit()
        self.first_frame.setPlaceholderText("first")
        self.last_frame = QLineEdit()
        self.last_frame.setPlaceholderText("end")
        for box in (self.first_frame, self.last_frame):
            box.setMaximumWidth(80)
        self.first_frame.setToolTip("the first frame read, counting from 0")
        self.last_frame.setToolTip("the frame reading stops before; empty is "
                                   "the end of the run")
        self.every = QSpinBox()
        self.every.setRange(1, 1_000_000)
        self.every.setToolTip("read one frame in this many: 10 reads a tenth "
                              "of the run, ten times faster")
        frames = QHBoxLayout()
        frames.setContentsMargins(0, 0, 0, 0)
        for widget in (QLabel("from"), self.first_frame, QLabel("to"),
                       self.last_frame, QLabel("every"), self.every):
            frames.addWidget(widget)
        frames.addStretch(1)
        self.frames = QWidget()
        self.frames.setLayout(frames)

        self.cache = QCheckBox("keep a fast copy of large files")
        self.cache.setChecked(session.use_cache)
        self.cache.setToolTip(
            "the first read of a large file also writes it, parsed, into a "
            ".d2d_cache folder beside it, and later reads load that instead; "
            "a file written again is read again"
        )
        self.refresh = QCheckBox("read from the files, not the fast copy")
        self.refresh.setToolTip("for when the copy is suspected of being stale")

        form = QFormLayout()
        form.addRow("Name", self.name)
        self.frames_label = QLabel("Frames")
        form.addRow(self.frames_label, self.frames)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok = buttons.button(QDialogButtonBox.Ok)
        self.ok.setText("Load run")
        buttons.accepted.connect(self.load)
        buttons.rejected.connect(self.reject)

        left = QVBoxLayout()
        left.addLayout(codes)
        left.addWidget(self.roles_hint)
        left.addWidget(self.roles)
        left.addLayout(form)
        left.addWidget(self.convert)
        left.addWidget(self.cache)
        left.addWidget(self.refresh)
        left.addStretch(1)

        middle = QHBoxLayout()
        middle.addLayout(left, 3)
        middle.addWidget(self._browser(), 2)

        layout = QVBoxLayout(self)
        layout.addLayout(middle, 1)
        layout.addWidget(buttons)

        session.project_changed.connect(self._on_folder_changed)
        self._rebuild_roles()
        self._on_folder_changed(session.project_dir)

    # ------------------------------------------------------------------ ui

    def _browser(self) -> QWidget:
        box = QWidget()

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
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.tree, 1)
        layout.addWidget(hint)
        return box

    # -------------------------------------------------------------- events

    def _on_folder_changed(self, folder) -> None:
        folder = Path(folder)
        self.model.setRootPath(str(folder))
        self.tree.setRootIndex(self.model.index(str(folder)))
        for row in self._role_rows.values():
            row.set_start_dir(folder)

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
        thermodynamics, which is what most runs are looked at for, else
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
            # the files the folder offers for this role, which is what the
            # guessing chose between: a run writing five '.pdb' is read as the
            # newest of them, and the other four are here
            row.offer(
                lambda code=code, structure=structure, role=role: role_files(
                    self.session.project_dir, code, structure, role
                ),
                empty=f"(nothing here looks like a {role!r} file)",
            )
            self.roles_layout.addWidget(row)
            self._role_rows[role] = row
        self._built = (code, structure)
        for widget in (self.frames, self.frames_label):
            widget.setVisible(structure == "trajectory")

        self.roles_hint.setText(
            f"<b>{code}</b> builds a <b>{structure}</b> from: "
            + ", ".join(
                role if required else f"{role} (optional)"
                for role, required in roles.items()
            )
        )

    # ------------------------------------------------------- filled in or not

    def prefill(self, software: str, structure: str, files: dict,
                *, name: str = "", replacing: str | None = None,
                options: dict | None = None) -> None:
        """
        Show a run that already exists, to be corrected.

        What the folder was guessed to hold, or what a run was read from, put
        back in the fields it came from, so that the one file that is wrong is
        the one thing to change. `replacing` is the run this is read again as:
        it keeps its name, and whatever panel was on it stays on it.
        """
        code = software.strip().lower()
        if self.software.findText(code) < 0:
            return                          # a code this window cannot parse

        self.software.blockSignals(True)
        self.software.setCurrentText(code)
        self.software.blockSignals(False)
        self.session.software = code

        self._fill_structures(code)
        if self.structure.findText(structure) >= 0:
            self.structure.blockSignals(True)
            self.structure.setCurrentText(structure)
            self.structure.blockSignals(False)
            self._chosen[code] = structure

        self._rebuild_roles()
        for role, row in self._role_rows.items():
            row.setText(str(files.get(role, "")) if files.get(role) else "")
        self._remember()

        self.name.setText(name)
        options = options or {}
        self.convert.setChecked(bool(options.get("convert_units", True)))
        start, stop = options.get("start"), options.get("stop")
        self.first_frame.setText(str(start) if start else "")
        self.last_frame.setText("" if stop is None else str(stop))
        self.every.setValue(int(options.get("step") or 1))
        self._editing(replacing)

    def start_fresh(self) -> None:
        """A run of its own, rather than a change to one already there."""
        self._editing(None)

    def _editing(self, name: str | None) -> None:
        """Say, on the dialog itself, which of the two things it is doing."""
        self._replacing = name
        self.setWindowTitle(
            f"Change the files of {name}" if name else "Load a run"
        )
        self.ok.setText("Read again" if name else "Load run")
        self.name.setToolTip(
            "the run is read again under this name, and keeps its place in "
            "the panels; change it to get a run of its own"
            if name else "what to call this run"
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

    # --------------------------------------------------------------- doing

    def load(self) -> None:
        """Read what was named, and close on the run that came of it."""
        code = self.software.currentText()
        structure = self.structure.currentText()
        files = {role: row.text() for role, row in self._role_rows.items()
                 if row.text()}
        self._remember()

        try:
            frames = self._frames() if structure == "trajectory" else {}
        except ValueError as error:
            QMessageBox.critical(self, "Could not read this run", str(error))
            return

        name = self.name.text().strip()
        if not name:
            first = next(iter(files.values()), "")
            name = Path(first).stem if first else structure
            if frames.get("step", 1) > 1:     # a strided read says so
                name += f" (every {frames['step']})"
        # a run read again keeps its name, and so keeps its place in the
        # panels; anything else is a run of its own and is not written over
        if name != self._replacing:
            name = self.session.unique_name(name)

        try:
            self.session.use_cache = self.cache.isChecked()
            self.loaded = self.session.load(
                name, code, structure, files,
                refresh=self.refresh.isChecked(),
                convert_units=self.convert.isChecked(),
                **frames,
            )
        except (LookupError, OSError, TypeError, ValueError) as error:
            QMessageBox.critical(
                self, "Could not read this run",
                error.args[0] if error.args else str(error),
            )
            return

        again = name == self._replacing
        self.name.clear()
        self.refresh.setChecked(False)
        self.start_fresh()          # kept and opened again: a run of its own
        self.session.message.emit(
            f"{'read again' if again else 'loaded'} {name}: {self.loaded.size()}"
        )
        self.accept()

    def _frames(self) -> dict:
        """start/stop/step as `parse` takes them, only those not the default."""
        found = {}
        for key, box in (("start", self.first_frame), ("stop", self.last_frame)):
            text = box.text().strip()
            if not text:
                continue
            try:
                found[key] = int(text)
            except ValueError:
                raise ValueError(
                    f"the {'first' if key == 'start' else 'last'} frame is a "
                    f"whole number, not {text!r}"
                ) from None
        if found.get("start") == 0:
            del found["start"]
        if self.every.value() > 1:
            found["step"] = self.every.value()
        return found
