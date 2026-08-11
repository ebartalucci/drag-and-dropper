"""
Inputs: the deck a run is given, and the next run made out of it.

The other end of the window from Analysis. That reads what a run produced;
this writes what the next one is asked to do - open the deck a run used,
change the one thing that should change, and write the new runs out.

    open a deck    an .inp, its .inc files followed, or a new empty one
    look at it     what it says, what it includes, what it is still waiting on
    change it      a value at a path, or one of its @SET variables
    make runs      a recipe - single point, geometry optimisation, dynamics,
                   a series over anything - previewed before it is written

Everything below the surface is `d2d.inputs`, which needs no Qt and knows no
CP2K keywords; this tab is a form over it. Nothing is written until 'Write
runs', and what is written is the whole bundle - the deck and its includes -
so a run folder stands on its own.
"""
from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import QDir, Qt
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFileSystemModel,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTreeView,
    QVBoxLayout,
    QWidget,
)

from ..inputs import derive
from ..inputs.cp2k import AmbiguousPath, Input, InputError
from .session import Session

NOTHING = "(none)"      # the same 'no project' entry the Analysis tab offers

# what the tree shows unless it is asked for everything: the files a deck is
# made of, plus the .restart CP2K writes, which is a deck in its own right
DECKS = ["*.inp", "*.inc", "*.restart"]

# what a series over one thing usually varies, as a starting point in the box
SERIES_EXAMPLES = [
    "MOTION/MD/TEMPERATURE = 300, 400, 500",
    "$PW_CUTOFF = 300, 400, 500, 600",
    "FORCE_EVAL/DFT/SCF/EPS_SCF = 1.0E-6, 1.0E-7",
]


def _faint(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet("color:#8494a1; font-size:11px")
    return label


def _mono(widget):
    widget.setStyleSheet("font-family: monospace")
    return widget


class InputsTab(QWidget):
    """Open a deck, change it, make the next runs out of it."""

    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.session = session
        self.deck: Input | None = None
        self.source: Path | None = None
        self.runs: list = []

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._left())
        splitter.addWidget(self._right())
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 4)

        layout = QVBoxLayout(self)
        layout.addWidget(self._head())
        layout.addLayout(self._toolbar())
        layout.addWidget(splitter, 1)

        # One Session for the whole window, so the project chosen here is the
        # project the Lab deck and the Analysis tab are on, and either of them
        # choosing another one is followed here.
        session.projects_changed.connect(self._refresh_projects)
        session.project_changed.connect(lambda _folder: self._look())

        self._refresh_projects()
        self._refresh()

    # ------------------------------------------------------------------ ui

    def _head(self) -> QWidget:
        title = QLabel("<h2 style='margin:0'>Inputs</h2>")
        subtitle = QLabel("the deck a run is given · and the next run out of it")
        subtitle.setStyleSheet("color:#8494a1; font-size:11px")

        head = QWidget()
        layout = QVBoxLayout(head)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(title)
        layout.addWidget(subtitle)
        return head

    def _toolbar(self) -> QVBoxLayout:
        open_ = QPushButton("Open…")
        open_.setToolTip("a deck from anywhere, inside a project or not")
        open_.clicked.connect(self.open_deck)
        new = QPushButton("New deck")
        new.setToolTip("an empty &GLOBAL and &FORCE_EVAL to build on")
        new.clicked.connect(self.new_deck)

        self.label = _faint("no deck open")

        row = QHBoxLayout()
        row.addWidget(self.label, 1)
        row.addWidget(open_)
        row.addWidget(new)

        column = QVBoxLayout()
        column.setSpacing(2)
        column.addLayout(row)
        return column

    def _browser(self) -> QGroupBox:
        """
        The project, and its folders to open a deck out of.

        The same picker and the same tree the Analysis tab puts on its left,
        so the two halves of the window are browsed the same way. The tree
        shows files as well as folders, because here a file is the thing
        being reached for: click one and it opens.
        """
        box = QGroupBox("Projects")

        self.projects = QComboBox()
        self.projects.setToolTip(
            "the project being worked on - the same one the Lab deck and the "
            "Analysis tab are on"
        )
        self.projects.currentIndexChanged.connect(self._on_project_chosen)

        self.model = QFileSystemModel()
        self.model.setFilter(QDir.AllDirs | QDir.Files | QDir.NoDotAndDotDot)
        self.model.setNameFilters(DECKS)
        self.model.setNameFilterDisables(False)   # hide them, do not grey them

        self.tree = QTreeView()
        self.tree.setModel(self.model)
        for column in (1, 2, 3):
            self.tree.hideColumn(column)
        self.tree.setHeaderHidden(True)
        self.tree.setMinimumHeight(140)
        self.tree.setToolTip(
            "the project's folders; click a deck to open it"
        )
        self.tree.clicked.connect(self._on_tree_clicked)

        self.everything = QCheckBox("every file")
        self.everything.setToolTip(
            "show what is not an input as well - the outputs, the structures, "
            "whatever else a run folder holds"
        )
        self.everything.stateChanged.connect(self._on_filter_changed)

        bottom = QHBoxLayout()
        bottom.addWidget(self.everything)
        bottom.addStretch(1)

        layout = QVBoxLayout(box)
        layout.addWidget(self.projects)
        layout.addWidget(self.tree, 1)
        layout.addLayout(bottom)
        return box

    def _left(self) -> QWidget:
        """Where the decks are, above what the open one says."""
        column = QSplitter(Qt.Vertical)
        column.addWidget(self._browser())
        column.addWidget(self._deck_panel())
        column.setStretchFactor(0, 2)
        column.setStretchFactor(1, 3)
        return column

    def _deck_panel(self) -> QWidget:
        """What the deck says, and how to change it."""
        self.summary = _faint("Open a deck to see what it holds.")

        self.files = QListWidget()
        self.files.setMaximumHeight(90)
        self.files.setToolTip("the deck and the files it includes")

        self.variables = QListWidget()
        self.variables.setMinimumHeight(110)
        self.variables.setSelectionMode(QAbstractItemView.SingleSelection)
        self.variables.itemDoubleClicked.connect(self._edit_variable)
        self.variables.setToolTip(
            "the @SET variables. Double-click one to change it - which is how "
            "a deck waiting on a launcher gets filled in"
        )

        self.path = QLineEdit()
        self.path.setPlaceholderText("FORCE_EVAL/DFT/MGRID/CUTOFF")
        self.value = QLineEdit()
        self.value.setPlaceholderText("600")
        self.value.returnPressed.connect(self.set_value)

        look = QPushButton("Look up")
        look.clicked.connect(self.look_up)
        change = QPushButton("Set")
        change.clicked.connect(self.set_value)
        remove = QPushButton("Remove")
        remove.clicked.connect(self.remove_path)

        buttons = QHBoxLayout()
        buttons.addWidget(look)
        buttons.addStretch(1)
        buttons.addWidget(remove)
        buttons.addWidget(change)

        edit = QFormLayout()
        edit.addRow("Path", self.path)
        edit.addRow("Value", self.value)

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("<b>The deck</b>"))
        layout.addWidget(self.summary)
        layout.addWidget(QLabel("Files"))
        layout.addWidget(self.files)
        layout.addWidget(QLabel("@SET variables"))
        layout.addWidget(self.variables, 1)
        layout.addWidget(_line())
        layout.addWidget(QLabel("<b>Change one thing</b>"))
        layout.addLayout(edit)
        layout.addWidget(_faint(
            "a path is read from the top and case does not matter; a repeated "
            "section is picked out by its parameter, KIND[C]. A path that is "
            "in the deck twice is refused rather than guessed at."
        ))
        layout.addLayout(buttons)
        return panel

    def _right(self) -> QWidget:
        """The recipe, what it would make, and what the deck would look like."""
        self.recipe = QComboBox()
        for key, recipe in derive.RECIPES.items():
            self.recipe.addItem(recipe.label, key)
        self.recipe.currentIndexChanged.connect(self._recipe_changed)

        self.recipe_note = _faint("")
        self.options = QFormLayout()
        self.option_widgets: dict = {}

        preview = QPushButton("Preview")
        preview.setToolTip("work out the runs without writing anything")
        preview.clicked.connect(self.preview)
        self.write = QPushButton("Write runs…")
        self.write.setEnabled(False)
        self.write.clicked.connect(self.write_runs)

        actions = QHBoxLayout()
        actions.addStretch(1)
        actions.addWidget(preview)
        actions.addWidget(self.write)

        self.made = QListWidget()
        self.made.setMaximumHeight(140)
        self.made.currentRowChanged.connect(self._show_run)

        self.text = _mono(QPlainTextEdit())
        self.text.setReadOnly(True)

        holder = QWidget()
        form = QVBoxLayout(holder)
        form.setContentsMargins(0, 0, 0, 0)
        form.addLayout(self.options)

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("<b>Make the next runs</b>"))
        layout.addWidget(self.recipe)
        layout.addWidget(self.recipe_note)
        layout.addWidget(holder)
        layout.addLayout(actions)
        layout.addWidget(QLabel("What it would make"))
        layout.addWidget(self.made)
        layout.addWidget(QLabel("The deck"))
        layout.addWidget(self.text, 1)
        self._recipe_changed()
        return panel

    # ------------------------------------------------------------- opening

    def _refresh_projects(self) -> None:
        """
        Offer the projects there are, staying on the one in use.

        Written the same way the Analysis tab writes it, and off the same
        Session, so the two are never showing different projects.
        """
        wanted = self.session.project.id if self.session.project else None

        self.projects.blockSignals(True)
        self.projects.clear()
        self.projects.addItem(NOTHING, None)
        for project in self.session.projects:
            label = project.name or "(unnamed)"
            if project.path is None:
                label += "  - no folder"
            self.projects.addItem(label, project.id)
        index = self.projects.findData(wanted)
        self.projects.setCurrentIndex(max(index, 0))
        self.projects.blockSignals(False)

        self._look()

    def _on_project_chosen(self, _index: int) -> None:
        project = self.session.projects.get(self.projects.currentData())
        if project is not None and project.path is None:
            self.session.message.emit(
                f"{project.name} has no folder yet: give it one on the Lab deck"
            )
        self.session.use(project)

    def _look(self) -> None:
        """
        Root the tree at the project in use.

        Nothing is listed by us: the model reads the folder as it is opened,
        so a run folder written a minute ago is there without a refresh, and
        a project with thousands of runs costs nothing until it is expanded.
        """
        folder = self.session.project_dir
        self.model.setRootPath(str(folder))
        self.tree.setRootIndex(self.model.index(str(folder)))

    def _on_tree_clicked(self, index) -> None:
        """A file in the tree is a deck to open; a folder is one to look in."""
        path = Path(self.model.filePath(index))
        if path.is_file():
            self.load(path)

    def _on_filter_changed(self, _state) -> None:
        self.model.setNameFilters([] if self.everything.isChecked() else DECKS)

    def open_deck(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open a CP2K deck", str(self.session.project_dir),
            "CP2K input (*.inp *.restart *.inc);;All files (*)"
        )
        if path:
            self.load(Path(path))

    def new_deck(self) -> None:
        self.deck = Input.new(project=self.session.project_dir.name or "project")
        self.source = None
        self.runs = []
        self.session.message.emit("new deck")
        self._refresh()

    def load(self, path: Path) -> None:
        try:
            self.deck = Input.read(path)
        except (OSError, InputError) as exc:
            QMessageBox.warning(self, "Open", f"{path.name}\n\n{exc}")
            return
        self.source = path
        self.runs = []
        if self.deck.warnings:
            self.session.message.emit(self.deck.warnings[0])
        self._refresh()

    # ------------------------------------------------------------ showing

    def _refresh(self) -> None:
        self.files.clear()
        self.variables.clear()
        self.made.clear()
        self.write.setEnabled(False)

        if self.deck is None:
            self.label.setText("no deck open")
            self.text.setPlainText("")
            return

        self.label.setText(str(self.source) if self.source else "new deck")
        self.summary.setText(self.deck.describe())

        for name in [self.deck.main] + sorted(
                n for n in self.deck.files if n != self.deck.main):
            item = QListWidgetItem(
                f"{name}{'   (the deck)' if name == self.deck.main else ''}")
            self.files.addItem(item)
        for warning in self.deck.warnings:
            self.files.addItem(QListWidgetItem(f"! {warning}"))

        for name, value in self.deck.variables().items():
            self.variables.addItem(QListWidgetItem(f"{name} = {value}"))
        for name in self.deck.free_variables():
            self.variables.addItem(
                QListWidgetItem(f"{name} = ?   (never set in the deck)"))

        self.text.setPlainText(self.deck.text())

    # ------------------------------------------------------------ changing

    def look_up(self) -> None:
        """Say what is at a path, and where, without changing anything."""
        if self.deck is None or not self.path.text().strip():
            return
        found = self.deck.find(self.path.text().strip())
        if not found:
            self.session.message.emit(f"{self.path.text()} is not in this deck")
            return
        said = "\n".join(f"{o.value or '(no value)'}    {o.node.where()}"
                         for o in found)
        self.value.setText(found[0].value if len(found) == 1 else "")
        QMessageBox.information(
            self, self.path.text().strip(),
            f"{len(found)} occurrence(s):\n\n{said}"
        )

    def set_value(self) -> None:
        if self.deck is None:
            return
        path = self.path.text().strip()
        if not path:
            return
        try:
            if path in self.deck:
                self.deck[path] = self.value.text()
                said = f"{path} set"
            else:
                self.deck.add(path, self.value.text())
                said = f"{path} added"
        except (AmbiguousPath, InputError, KeyError) as exc:
            QMessageBox.warning(self, "Set", str(exc))
            return
        self.session.message.emit(said)
        self._refresh()

    def remove_path(self) -> None:
        if self.deck is None or not self.path.text().strip():
            return
        path = self.path.text().strip()
        taken = self.deck.remove(path)
        self.session.message.emit(
            f"removed {taken} at {path}" if taken else f"{path} is not in this deck")
        self._refresh()

    def _edit_variable(self, item: QListWidgetItem) -> None:
        """Fill in a variable - which is how a templated deck is completed."""
        if self.deck is None:
            return
        name = item.text().split("=", 1)[0].strip()
        self.path.setText(f"${name}")

        current = self.deck.variables().get(name, "")
        value, ok = _ask(self, f"@SET {name}", "Value:", current)
        if not ok:
            return
        self.deck.set_variable(name, value)
        self.session.message.emit(f"@SET {name} {value}")
        self._refresh()

    # -------------------------------------------------------------- making

    def _recipe_changed(self, *_args) -> None:
        """Build the form for whichever recipe is chosen, out of its options."""
        while self.options.count():
            item = self.options.takeAt(0)
            if item.widget():
                item.widget().setParent(None)
        self.option_widgets = {}

        recipe = derive.RECIPES.get(self.recipe.currentData())
        if recipe is None:
            return
        self.recipe_note.setText(recipe.description)

        for name, default in recipe.options.items():
            if name == "vary":
                widget = QPlainTextEdit("\n".join(SERIES_EXAMPLES[:1]))
                widget.setMaximumHeight(70)
                _mono(widget)
                widget.setToolTip(
                    "one per line: a path or a $VARIABLE, '=', then the values "
                    "to try, comma separated. Several lines makes every "
                    "combination of them."
                )
            elif isinstance(default, bool):
                widget = QCheckBox()
                widget.setChecked(default)
            else:
                widget = QLineEdit("" if default is None else str(default))
            self.option_widgets[name] = widget
            self.options.addRow(name.replace("_", " "), widget)

    def _options(self) -> dict:
        """What the form says, in the shape the recipe takes."""
        values = {}
        for name, widget in self.option_widgets.items():
            if isinstance(widget, QCheckBox):
                values[name] = widget.isChecked()
            elif isinstance(widget, QPlainTextEdit):
                values[name] = _vary(widget.toPlainText())
            else:
                text = widget.text().strip()
                values[name] = text if text else (
                    None if name in ("max_iter", "steps", "timestep") else "")
        return values

    def preview(self) -> None:
        """Work the runs out and show them; nothing is written."""
        if self.deck is None:
            QMessageBox.information(self, "Preview", "Open a deck first.")
            return

        key = self.recipe.currentData()
        try:
            self.runs = derive.make(key, self.deck, **self._options())
        except (InputError, ValueError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, "Preview", str(exc))
            return

        self.made.clear()
        for run in self.runs:
            item = QListWidgetItem(run.describe())
            if run.notes:
                item.setForeground(Qt.darkYellow)
                item.setToolTip("\n".join(run.notes))
            self.made.addItem(item)

        self.write.setEnabled(bool(self.runs))
        self.made.setCurrentRow(0)
        self.session.message.emit(
            f"{len(self.runs)} run(s) ready to write" if self.runs
            else "that recipe made nothing")

    def _show_run(self, row: int) -> None:
        if 0 <= row < len(self.runs):
            self.text.setPlainText(self.runs[row].deck.text())

    def write_runs(self) -> None:
        """Write each run into a folder of its own, includes and all."""
        if not self.runs:
            return
        folder = QFileDialog.getExistingDirectory(
            self, "Where the runs go", str(self.session.project_dir))
        if not folder:
            return

        existing = [run.name for run in self.runs
                    if (Path(folder) / run.name).exists()]
        if existing and QMessageBox.question(
            self, "Write runs",
            "These folders are already there and will be written over:\n  "
            + "\n  ".join(existing[:8])
            + ("\n  …" if len(existing) > 8 else "")
        ) != QMessageBox.Yes:
            return

        written = []
        try:
            for run in self.runs:
                written.extend(run.write(folder))
        except OSError as exc:
            QMessageBox.warning(self, "Write runs", str(exc))
            return

        self.session.message.emit(
            f"wrote {len(self.runs)} run(s), {len(written)} files, into {folder}")
        QMessageBox.information(
            self, "Written",
            f"{len(self.runs)} run folder(s), {len(written)} files:\n\n  "
            + "\n  ".join(run.name for run in self.runs[:12])
            + ("\n  …" if len(self.runs) > 12 else "")
        )


def _vary(text: str) -> dict:
    """
    The series box as a {what: [values]} mapping.

    'MOTION/MD/TEMPERATURE = 300, 400, 500', one per line. Written out rather
    than picked from a list of known quantities, because the whole point of a
    series is that it varies whatever the run happens to turn on.
    """
    vary = {}
    for line in text.splitlines():
        if "=" not in line:
            continue
        key, values = line.split("=", 1)
        wanted = [v.strip() for v in values.split(",") if v.strip()]
        if key.strip() and wanted:
            vary[key.strip()] = wanted
    return vary


def _ask(parent, title: str, label: str, value: str):
    from PyQt5.QtWidgets import QInputDialog
    return QInputDialog.getText(parent, title, label, text=value)


def _line() -> QFrame:
    rule = QFrame()
    rule.setFrameShape(QFrame.HLine)
    rule.setStyleSheet("color:#2a3441")
    return rule
