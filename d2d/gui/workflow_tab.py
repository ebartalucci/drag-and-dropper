"""
Workflow tab: point at a folder, and get an answer.

The other tabs ask you to say everything: which code, which file in which
role, which quantity. This one asks nothing to begin with - it looks at the
project folder, says what it thinks is in it, and runs the workflow on that.
Everything it guessed is on screen and can be overruled: the runs it found,
the files behind them, and whether to read them again rather than the saved
copy.

It knows no workflow by name. What it offers is `d2d.workflows.WORKFLOWS`, and
running one is calling it, so a workflow added to the library appears here on
its own - and works exactly the same from a script, since the window adds
nothing to it. A workflow needing several runs (the snapshots want a
trajectory and a thermodynamics) gets one block of controls each, and one that
makes something worth keeping gets a button to write it out.
"""
from __future__ import annotations

from pathlib import Path

from matplotlib.figure import Figure

try:  # matplotlib >= 3.5
    from matplotlib.backends.backend_qtagg import (
        FigureCanvasQTAgg as FigureCanvas,
        NavigationToolbar2QT as NavigationToolbar,
    )
except ImportError:  # older matplotlib
    from matplotlib.backends.backend_qt5agg import (
        FigureCanvasQTAgg as FigureCanvas,
        NavigationToolbar2QT as NavigationToolbar,
    )

from PyQt5.QtCore import QSize, Qt
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..parsers import file_roles
from ..workflows import WORKFLOWS, detect, run_workflow
from .session import Dataset, Session
from .widgets import PathRow

BY_HAND = "name the files myself"
FORMATS = {"PNG (*.png)": ".png", "PDF (*.pdf)": ".pdf", "SVG (*.svg)": ".svg"}
FRAMES = {"xyz (*.xyz)": "xyz", "pdb (*.pdb)": "pdb"}


class RunPicker(QGroupBox):
    """
    One run a workflow needs: what was found for it, and the files behind it.

    A workflow wanting a trajectory and a thermodynamics has one of these
    each, so that the two can be found - or overruled - on their own.
    """

    def __init__(self, structure: str, optional: bool, session, parent=None):
        super().__init__(structure + (" (optional)" if optional else ""), parent)
        self.structure = structure
        self.optional = optional
        self.session = session
        self.candidates = []
        self.rows: dict[str, PathRow] = {}

        self.found = QComboBox()
        self.found.currentIndexChanged.connect(self._on_found_changed)

        self.files = QWidget()
        self.files_layout = QVBoxLayout(self.files)
        self.files_layout.setContentsMargins(0, 0, 0, 0)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(3)
        layout.addWidget(self.found)
        layout.addWidget(self.files)

    def look(self, folder: Path, saved_first: bool) -> None:
        """Look in the folder for this run, and offer what is there."""
        self.candidates = []
        if folder.is_dir():
            try:
                self.candidates = detect(folder, self.structure,
                                         saved_first=saved_first)
            except OSError as error:
                self.session.message.emit(str(error))

        self.found.blockSignals(True)
        self.found.clear()
        for index, candidate in enumerate(self.candidates):
            self.found.addItem(candidate.describe(), index)
        self.found.addItem(BY_HAND, None)
        self.found.blockSignals(False)
        self._on_found_changed()

    @property
    def candidate(self):
        """The way of reading chosen in the menu, None when named by hand."""
        data = self.found.itemData(self.found.currentIndex())
        return self.candidates[data] if isinstance(data, int) else None

    @property
    def software(self) -> str:
        found = self.candidate
        return found.software if found else self.session.software

    def paths(self) -> dict:
        """The files on screen, whether they were found or typed."""
        return {role: row.text() for role, row in self.rows.items() if row.text()}

    def _on_found_changed(self, *_) -> None:
        """Show one path field per file this way of reading needs."""
        while self.files_layout.count():
            item = self.files_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.rows.clear()

        found = self.candidate
        try:
            roles = file_roles(found.software if found else self.session.software,
                               self.structure)
        except LookupError:
            return

        for role, required in roles.items():
            row = PathRow(role if required else f"{role} (optional)",
                          placeholder=f"path of the {role!r} file")
            row.set_start_dir(self.session.project_dir)
            if found and role in found.files:
                row.setText(str(found.files[role]))
            self.files_layout.addWidget(row)
            self.rows[role] = row


class WorkflowTab(QWidget):
    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.session = session
        self.pickers: list[RunPicker] = []
        self.result = None

        layout = QVBoxLayout(self)
        layout.addWidget(self._what_box())
        layout.addWidget(self._where_box())
        layout.addWidget(self._output(), 1)

        session.project_changed.connect(self._on_project_changed)
        self._on_workflow_changed()

    # ------------------------------------------------------------------ ui

    def _what_box(self) -> QGroupBox:
        box = QGroupBox("Workflow")

        self.workflow = QComboBox()
        for key, flow in sorted(WORKFLOWS.items()):
            self.workflow.addItem(flow.label, key)
        self.workflow.currentIndexChanged.connect(self._on_workflow_changed)

        self.what = QLabel()
        self.what.setWordWrap(True)
        self.what.setStyleSheet("color:#555")

        self.count = QSpinBox()
        self.count.setRange(1, 10000)
        self.count.setValue(10)
        self.count.setMaximumWidth(80)
        self.count.setToolTip("how many snapshots to pick")
        self.count_label = QLabel("how many")

        row = QHBoxLayout()
        row.addWidget(self.workflow, 1)
        row.addSpacing(16)
        row.addWidget(self.count_label)
        row.addWidget(self.count)
        row.addStretch(2)

        layout = QVBoxLayout(box)
        layout.addLayout(row)
        layout.addWidget(self.what)
        return box

    def _where_box(self) -> QGroupBox:
        box = QGroupBox("Run")

        self.folder = PathRow("Folder", directory=True)
        self.folder.setText(str(self.session.project_dir))
        self.folder.edit.editingFinished.connect(self.detect)
        self.folder.picked.connect(lambda _: self.detect())

        look = QPushButton("Look again")
        look.setToolTip("look at the folder again, after it has changed")
        look.clicked.connect(self.detect)

        self.force = QCheckBox("read the code's files, not the saved run")
        self.force.setToolTip(
            "a run saved earlier is used by default, since it loads in a "
            "moment; tick this when the run has grown since it was saved"
        )
        self.force.toggled.connect(self.detect)

        self.keep = QCheckBox("keep the run in the project")
        self.keep.setChecked(True)
        self.keep.setToolTip(
            "put what was read in the list of loaded runs, so the other tabs "
            "can plot it"
        )

        run = QPushButton("Run")
        run.setDefault(True)
        run.clicked.connect(self.run)

        self.save_plot = QPushButton("Save plot…")
        self.save_plot.clicked.connect(self._save_plot)

        self.one_file = QCheckBox("one file")
        self.one_file.setToolTip(
            "put every snapshot in a single file instead of one file each"
        )
        self.save_frames = QPushButton("Save snapshots…")
        self.save_frames.setToolTip(
            "write what this workflow produced: one file per frame, named "
            "after the frame it came from"
        )
        self.save_frames.clicked.connect(self._save_frames)

        self.runs = QWidget()
        self.runs_layout = QHBoxLayout(self.runs)
        self.runs_layout.setContentsMargins(0, 0, 0, 0)

        top = QHBoxLayout()
        top.addWidget(self.folder, 1)
        top.addWidget(look)

        bottom = QHBoxLayout()
        bottom.addWidget(self.force)
        bottom.addWidget(self.keep)
        bottom.addStretch(1)
        bottom.addWidget(self.one_file)
        bottom.addWidget(self.save_frames)
        bottom.addWidget(self.save_plot)
        bottom.addWidget(run)

        layout = QVBoxLayout(box)
        layout.addLayout(top)
        layout.addWidget(self.runs)
        layout.addLayout(bottom)
        return box

    def _output(self) -> QWidget:
        self.figure = Figure(figsize=(6, 4), tight_layout=True)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setMinimumHeight(200)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.toolbar.setIconSize(QSize(18, 18))

        left = QWidget()
        drawing = QVBoxLayout(left)
        drawing.setContentsMargins(0, 0, 0, 0)
        drawing.addWidget(self.toolbar)
        drawing.addWidget(self.canvas, 1)

        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        self.summary.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.summary.setPlaceholderText("what the workflow found")
        self.summary.setStyleSheet("font-family: monospace")

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(self.summary)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        return splitter

    # -------------------------------------------------------------- state

    @property
    def current_workflow(self):
        return WORKFLOWS[self.workflow.currentData()]

    def _on_project_changed(self, folder) -> None:
        self.folder.setText(str(folder))
        self.detect()

    def _on_workflow_changed(self, *_) -> None:
        """Build one block of controls per run this workflow needs."""
        flow = self.current_workflow
        self.what.setText(flow.description)

        while self.runs_layout.count():
            item = self.runs_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        self.pickers = []
        for structure in flow.structures:
            picker = RunPicker(structure, structure in flow.optional,
                               self.session)
            self.runs_layout.addWidget(picker)
            self.pickers.append(picker)

        # only some workflows pick a number of things, or write anything out
        takes_count = flow.key == "snapshots"
        for widget in (self.count, self.count_label, self.save_frames,
                       self.one_file):
            widget.setVisible(takes_count)

        self.detect()

    def detect(self) -> None:
        """Look at the folder and say what could be run on it."""
        folder = Path(self.folder.text() or ".").expanduser()
        for picker in self.pickers:
            picker.look(folder, saved_first=not self.force.isChecked())

        first = self.pickers[0] if self.pickers else None
        if first and first.candidates:
            self.session.message.emit(
                f"{folder}: {first.candidates[0].describe()}"
            )
        elif folder.is_dir():
            self.session.message.emit(
                f"nothing in {folder} looks like a "
                f"{self.current_workflow.structure} run; name the files "
                f"yourself"
            )

    # --------------------------------------------------------------- doing

    def run(self) -> None:
        """Run the workflow on what is on screen, and show what came of it."""
        flow = self.current_workflow
        files = {picker.structure: picker.paths() for picker in self.pickers
                 if picker.paths()}
        software = {picker.structure: picker.software
                    for picker in self.pickers if picker.paths()}

        if not files.get(flow.structure):
            QMessageBox.information(
                self, "Nothing to run on",
                f"No {flow.structure} was found and none was named. Point at "
                f"the folder the run is in, or fill the fields in yourself.",
            )
            return

        options = {"n": self.count.value()} if flow.key == "snapshots" else {}
        try:
            self.result = run_workflow(
                flow.key, files=files, software=software,
                force_parse=self.force.isChecked(), **options,
            )
            if self.result.draw is not None:
                self.result.draw(figure=self.figure)
        except (KeyError, LookupError, OSError, TypeError, ValueError) as error:
            QMessageBox.critical(
                self, "Could not run this",
                error.args[0] if error.args else str(error),
            )
            return

        self.canvas.draw_idle()
        self.summary.setPlainText(self.result.summary)
        self.save_frames.setEnabled(self.result.save is not None)
        self.session.message.emit(
            f"{flow.label}: {self.result.software} "
            + ", ".join(Path(p).name for p in self.result.files.values())
        )

        if self.keep.isChecked():
            self._keep(files, software)

    def _keep(self, files, software) -> None:
        """Put what was read among the loaded runs, for the other tabs."""
        for structure, paths in files.items():
            data = self.result.runs.get(structure) if self.result.runs else None
            if data is None and structure == self.current_workflow.structure:
                data = self.result.data
            if data is None:
                continue

            name = self.session.unique_name(
                Path(next(iter(paths.values()))).stem
            )
            self.session.datasets[name] = Dataset(
                name=name,
                software=software.get(structure, ""),
                structure=structure,
                files={role: Path(path) for role, path in paths.items()},
                data=data,
            )
        self.session.datasets_changed.emit()

    def _save_frames(self) -> None:
        """Write out what the workflow made, as .xyz or .pdb."""
        if self.result is None or self.result.save is None:
            QMessageBox.information(
                self, "Nothing to save",
                "Run a workflow that produces structures first.",
            )
            return

        start = self.session.project_dir / "snapshots"
        path, chosen = QFileDialog.getSaveFileName(
            self, "Save the snapshots (a name, not a file)", str(start),
            ";;".join(FRAMES),
        )
        if not path:
            return

        try:
            written = self.result.save(
                Path(path), format=FRAMES.get(chosen, "xyz"),
                one_file=self.one_file.isChecked(),
            )
        except (OSError, TypeError, ValueError) as error:
            QMessageBox.critical(self, "Could not save these", str(error))
            return

        self.session.message.emit(
            f"saved {len(written)} file(s) → {written[0].parent}"
            f" ({written[0].name}, …)" if len(written) > 1
            else f"saved → {written[0]}"
        )

    def _save_plot(self) -> None:
        if not self.figure.get_axes():
            QMessageBox.information(self, "Nothing to save", "Run it first.")
            return

        start = self.session.project_dir / f"{self.current_workflow.key}.png"
        path, chosen = QFileDialog.getSaveFileName(
            self, "Save the plot", str(start), ";;".join(FORMATS)
        )
        if not path:
            return

        path = Path(path)
        if not path.suffix:
            path = path.with_suffix(FORMATS.get(chosen, ".png"))
        self.figure.savefig(path, dpi=300, bbox_inches="tight")
        self.session.message.emit(f"saved → {path}")
