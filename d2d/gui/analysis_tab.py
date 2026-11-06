"""
Analysis tab: the projects on the left, what one makes of them on the right.

On the left is where the data is - the projects, the folder of a project one
is standing in, and the runs that folder holds. On the right is what to do
with it: up to four panels, each one a run, an analysis and its controls, and
each panel's controls in two rows - what the numbers are worked out from above
what the drawing looks like, the second sitting directly above the picture.

A panel knows nothing about any particular plot or workflow: it offers what
`analyses.ANALYSES` holds and calls it (see that module). A panel is taken
off the grid by the X on the panel itself, so it is that analysis that goes
and not whichever happens to be last. Panels are built once and hidden
rather than destroyed, so a panel taken off the grid and put back is the one
that was there, plot and all - except when the last one is taken off: an
empty grid is asked for to be left with nothing, so every panel lets go of
what it was holding then.

The grid is splitters rather than a table: two panels side by side share the
width evenly to begin with, and the bar between them is there to be dragged
when one plot wants more room than the other.
"""
from __future__ import annotations

import copy
import shutil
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

from PyQt5.QtCore import QDir, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFileSystemModel,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QShortcut,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QToolButton,
    QTreeView,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from ..figures import make as make_figure
from ..plotters.movie import can_write_mp4, write_movie
from ..plotters.style import PRESETS, preset_size
from ..reproduce import SCRIPT, Source, write_bundle
from ..writers import save as save_run
from ..writers.saved import SUFFIX
from . import web
from .analyses import ANALYSES, Many, NoOptions, takes
from .load_dialog import LoadRunDialog
from .session import Session
from .widgets import FolderChooser

MAX_PANELS = 4
LARGE_DATA = 500e6       # bytes of data past which copying it in is asked about
FORMATS = {
    "PNG (*.png)": ".png",
    "PDF (*.pdf)": ".pdf",
    "SVG (*.svg)": ".svg",
    "EPS (*.eps)": ".eps",
}
# a page is saved as itself, and as a picture of what is on screen
PAGE_FORMATS = {
    "Web page (*.html)": ".html",
    "PNG (*.png)": ".png",
}
FRAMES = {"xyz (*.xyz)": "xyz", "pdb (*.pdb)": "pdb"}

NOT_READ = "⟨read⟩ "        # marks a run the folder holds but nothing has read
NOTHING = "(none)"


def _under(folder, root) -> bool:
    """Whether `folder` is `root` itself or something inside it."""
    folder = Path(folder).expanduser().resolve()
    root = Path(root).expanduser().resolve()
    return folder == root or root in folder.parents


# --------------------------------------------------------------------- left


class ProjectPanel(QWidget):
    """
    The projects, the folder of one in use, and the runs it holds.

    Which project is being worked on, not what the projects are: starting one,
    dropping one and saying which folders it is in all belong to the Lab deck,
    the one place a project is said. Doing any of it in two places is how two
    of the same project get started, or how a project quietly ends up pointing
    somewhere else than the deck says it does.
    """

    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.session = session
        self.dialog: LoadRunDialog | None = None
        # what the tree is rooted at while no project is chosen; a project
        # roots it at its own folder instead
        self._loose_root: Path | None = None

        splitter = QSplitter(Qt.Vertical)
        splitter.addWidget(self._project_box())
        splitter.addWidget(self._runs_box())
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)

        session.projects_changed.connect(self._refresh_projects)
        session.project_changed.connect(self._on_folder_changed)
        session.datasets_changed.connect(self._refresh_runs)
        self._refresh_projects()

    # ------------------------------------------------------------------ ui

    def _project_box(self) -> QGroupBox:
        box = QGroupBox("Projects")

        # What a project is - its folders as much as its name - is said on the
        # Lab deck and nowhere else: this tab chooses among the projects there
        # are and works in the folders they already have.
        self.projects = QComboBox()
        self.projects.setToolTip(
            "the project being worked on - the same one the Lab deck and the "
            "Inputs tab are on"
        )
        self.projects.currentIndexChanged.connect(self._on_project_chosen)

        # A project holds as many folders as its work is scattered over (see
        # `d2d.projects`); this offers the others, and stays out of the way
        # of a project that has the one.
        self.folders = FolderChooser()
        self.folders.chosen.connect(
            lambda folder: self.session.use(self.session.project, folder))

        self.model = QFileSystemModel()
        self.model.setFilter(QDir.Dirs | QDir.NoDotAndDotDot)
        self.tree = QTreeView()
        self.tree.setModel(self.model)
        for column in (1, 2, 3):
            self.tree.hideColumn(column)
        self.tree.setHeaderHidden(True)
        self.tree.setToolTip(
            "a subfolder of the project to work in; the project itself when "
            "none is chosen"
        )
        self.tree.clicked.connect(self._on_subfolder_chosen)

        self.tree.setMinimumHeight(80)

        self.where = QLabel()
        self.where.setWordWrap(True)
        self.where.setStyleSheet("color:#555")

        whole = QPushButton("Whole project")
        whole.setToolTip(
            "work in the folder at the top of the tree again - the project's "
            "own folder, or the folder in use when there is no project"
        )
        whole.clicked.connect(self._use_project_folder)

        bottom = QHBoxLayout()
        bottom.addWidget(self.where, 1)
        bottom.addWidget(whole)

        layout = QVBoxLayout(box)
        layout.addWidget(self.projects)
        layout.addWidget(self.folders)
        layout.addWidget(self.tree, 1)
        layout.addLayout(bottom)
        return box

    def _runs_box(self) -> QGroupBox:
        box = QGroupBox("Runs in this folder")

        self.runs = QListWidget()
        self.runs.setToolTip(
            "what this folder holds and what has been read; double-click "
            "something not read yet to read it"
        )
        self.runs.currentItemChanged.connect(self._show_details)
        self.runs.itemDoubleClicked.connect(self._read_item)

        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.details.setMaximumHeight(120)
        self.details.setPlaceholderText("what a run holds")

        read = QPushButton("Read")
        read.setToolTip("parse the run chosen above, so a panel can plot it")
        read.clicked.connect(lambda: self._read_item(self.runs.currentItem()))

        by_hand = QPushButton("Load run…")
        by_hand.setToolTip(
            "name the files yourself, for a run the folder does not give away"
        )
        by_hand.clicked.connect(self.load_by_hand)

        again = QPushButton("Look again")
        again.setToolTip("look at the folder again, after it has changed")
        again.clicked.connect(lambda: self.session.look())

        change = QPushButton("Change files…")
        change.setToolTip(
            "say which files the run chosen above is made of, when the "
            "folder was read the wrong way round"
        )
        change.clicked.connect(self.change_files)

        keep = QPushButton("Save…")
        keep.setToolTip(
            "write this run as it stands, so that it can be loaded again "
            "without parsing the files it came from (software 'd2d')"
        )
        keep.clicked.connect(self.save_run)

        drop = QPushButton("Forget")
        drop.setToolTip("take this run out of the panels; the files stay")
        drop.clicked.connect(self.forget_run)

        top = QHBoxLayout()
        top.addWidget(read)
        top.addWidget(by_hand)
        top.addWidget(again)

        bottom = QHBoxLayout()
        bottom.addWidget(change)
        bottom.addWidget(keep)
        bottom.addWidget(drop)
        bottom.addStretch(1)

        layout = QVBoxLayout(box)
        layout.addWidget(self.runs, 1)
        layout.addWidget(self.details)
        layout.addLayout(top)
        layout.addLayout(bottom)
        return box

    # -------------------------------------------------------------- projects

    def _refresh_projects(self) -> None:
        """Offer the projects there are, staying on the one in use."""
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

        self._refresh_folders()
        self._show_folder()

    def _refresh_folders(self) -> None:
        """Offer this project's folders, when there is more than one to offer."""
        self.folders.show_folders(self.session.project, self._root())

    def _on_project_chosen(self, _index: int) -> None:
        project = self.session.projects.get(self.projects.currentData())
        if project is not None and project.path is None:
            self.session.message.emit(
                f"{project.name} has no folder yet: the Lab deck gives it one"
            )
        self.session.use(project)
        self._show_folder()

    def _use_project_folder(self) -> None:
        """Out of a subfolder, back to the folder at the top of the tree."""
        root = self._root() or self._loose_root
        if root is not None:
            self.session.use(self.session.project, root)

    def _root(self) -> Path | None:
        """Which of the project's folders is being worked in."""
        project = self.session.project
        return None if project is None \
            else project.root_of(self.session.project_dir)

    def _tree_root(self) -> Path:
        """
        The folder the tree is rooted at.

        A project roots it at the folder of it being worked in; with no
        project there is nothing to root at but the folder in use, and that
        one is held on to while the work goes into its subfolders, the same
        way a project's folder is - narrowing should not put the rest of the
        folder out of reach with no way back.
        """
        root = self._root()
        if root is not None:
            self._loose_root = None
            return Path(root)

        folder = self.session.project_dir
        if self._loose_root is None or not _under(folder, self._loose_root):
            self._loose_root = folder
        return self._loose_root

    def _on_subfolder_chosen(self, index) -> None:
        path = Path(self.model.filePath(index))
        if path.is_dir():
            self.session.use(self.session.project, path)

    def _on_folder_changed(self, _folder) -> None:
        self._refresh_folders()
        self._show_folder()

    def _show_folder(self) -> None:
        """
        Root the tree at the project and say which folder is being read.

        With no project chosen the tree is rooted at the folder in use, the
        way the Inputs tab roots it: the runs on the right are that folder's
        runs whether or not a project has been said, and a blank tree next to
        them only makes it look as though there is nothing there.
        """
        root = self._tree_root()

        if root is not None and Path(root).is_dir():
            self.model.setRootPath(str(root))
            self.tree.setRootIndex(self.model.index(str(root)))
            self.tree.setEnabled(True)
        else:
            self.tree.setEnabled(False)

        self.where.setText("reading: " + self._inside())
        self.where.setToolTip(str(self.session.project_dir))

    def _inside(self) -> str:
        """
        Which folder is being read, said as shortly as it can be.

        A project's own folder is 'the project folder' - saying its path over
        four lines tells nobody anything - and a subfolder is named from the
        project down, which is what one wants to see. With no project it is
        the folder itself that is named, as the Inputs tab names it.
        """
        folder = self.session.project_dir
        root = self._tree_root()
        try:
            inside = folder.relative_to(Path(root).expanduser().resolve())
        except ValueError:
            return str(folder)
        if str(inside) != ".":
            return str(inside)
        return "the project folder" if self._root() is not None \
            else (folder.name or str(folder))

    # ------------------------------------------------------------------ runs

    def _refresh_runs(self) -> None:
        """
        What there is to work on: what has been read, and what is lying there.

        Both in one list, because they are one thing to whoever is looking: a
        run of this folder. The ones nothing has read yet say so, and reading
        one is a double-click.
        """
        chosen = self.runs.currentItem()
        wanted = chosen.text() if chosen else None

        self.runs.clear()
        for dataset in self.session.datasets.values():
            item = QListWidgetItem(
                f"{dataset.name}  [{dataset.structure}]  {dataset.software}"
            )
            item.setData(Qt.UserRole, ("dataset", dataset.name))
            self.runs.addItem(item)

        for index, candidate in self.session.unread():
            item = QListWidgetItem(NOT_READ + candidate.describe())
            item.setData(Qt.UserRole, ("found", index))
            item.setForeground(Qt.gray)
            self.runs.addItem(item)

        for row in range(self.runs.count()):
            if self.runs.item(row).text() == wanted:
                self.runs.setCurrentRow(row)
                break

    def _chosen_run(self):
        """(what it is, what it is) for the item chosen, or (None, None)."""
        item = self.runs.currentItem()
        if item is None:
            return None, None
        kind, which = item.data(Qt.UserRole)
        if kind == "dataset":
            return "dataset", self.session.datasets.get(which)
        found = self.session.found
        return "found", found[which] if which < len(found) else None

    def _show_details(self, *_) -> None:
        kind, thing = self._chosen_run()
        if thing is None:
            self.details.clear()
        elif kind == "dataset":
            self.details.setPlainText(thing.describe())
        else:
            self.details.setPlainText(
                f"{thing.describe()}\n\nnot read yet: double-click to read it"
            )

    def _read_item(self, item) -> None:
        """Read a run the folder holds, so that the panels can plot it."""
        if item is not None:
            self.runs.setCurrentItem(item)
        kind, thing = self._chosen_run()
        if thing is None or kind != "found":
            return

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            dataset = self.session.load_found(thing)
        except (LookupError, OSError, TypeError, ValueError) as error:
            QMessageBox.critical(
                self, "Could not read this run",
                error.args[0] if error.args else str(error),
            )
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.session.message.emit(f"read {dataset.name}: {dataset.size()}")

    def load_by_hand(self) -> None:
        """Open the dialog that asks which file plays which role."""
        dialog = self.by_hand()
        dialog.start_fresh()
        dialog.exec_()

    def change_files(self) -> None:
        """
        Say which files the chosen run is made of, rather than be told.

        The folder is read by guessing, and a run that wrote several files a
        role could take - five '.pdb' of one cp2k run - is read as the newest
        of them, which is not always the one meant. This opens the dialog
        already filled in with what was guessed, so that the file that is
        wrong is the one thing to change.

        A run already read is read again under its own name and keeps its
        place in the panels; one only found is read for the first time, with
        the files it is actually made of.
        """
        kind, thing = self._chosen_run()
        if thing is None:
            QMessageBox.information(
                self, "Nothing chosen",
                "Choose a run above, then say which files it is made of.",
            )
            return

        read = kind == "dataset"
        dialog = self.by_hand()
        dialog.prefill(
            thing.software, thing.structure, thing.files,
            name=thing.name if read else "",
            replacing=thing.name if read else None,
            options=thing.options if read else None,
        )
        dialog.exec_()

    def by_hand(self) -> LoadRunDialog:
        """
        The dialog that names files by role, made the first time it is asked
        for and kept, so that what was typed in it is still there next time.
        """
        if self.dialog is None:
            self.dialog = LoadRunDialog(self.session, self)
        return self.dialog

    def save_run(self) -> None:
        """
        Write the chosen run out, so it can be loaded without parsing again.

        It goes to the folder's '.d2d' by default, which is where a project
        keeps what it has already read; loading it back is the 'd2d' software
        and the file itself, which is what the folder then offers on its own.
        """
        kind, dataset = self._chosen_run()
        if kind != "dataset" or dataset is None:
            QMessageBox.information(
                self, "Nothing to save", "Read a run first."
            )
            return

        start = self.session.project_dir / ".d2d" / f"{dataset.name}{SUFFIX}"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save this run", str(start), f"d2d data (*{SUFFIX})"
        )
        if not path:
            return

        try:
            written = save_run(dataset.data, path)
        except (OSError, TypeError, ValueError) as error:
            QMessageBox.critical(
                self, "Could not save this run",
                error.args[0] if error.args else str(error),
            )
            return

        size = written.stat().st_size / 1e6
        self.session.message.emit(f"saved → {written} ({size:.1f} MB)")
        self.session.look()

    def forget_run(self) -> None:
        kind, dataset = self._chosen_run()
        if kind == "dataset" and dataset is not None:
            self.session.remove(dataset.name)
            self.session.message.emit(f"forgot {dataset.name}")


# -------------------------------------------------------------------- right


class SourceRow(QWidget):
    """
    Which run this analysis works on: one menu per run it asks for.

    A menu offers the runs already read and, after them, what the folder holds
    and nothing has read yet - so that pointing at a folder and pressing Run
    is enough, and reading happens when it is actually needed.
    """

    def __init__(self, session: Session, analysis, parent=None):
        super().__init__(parent)
        self.session = session
        self.analysis = analysis
        self.combos: list[QComboBox] = []
        self.empty: list[QLabel] = []      # beside a menu with nothing in it

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.lists: dict[int, QListWidget] = {}     # the slots taking several
        for index, slot in enumerate(analysis.structures):
            if isinstance(slot, Many):
                layout.addWidget(self._many(index, slot), 1)
                self.combos.append(None)
                self.empty.append(QLabel())
                continue
            combo = QComboBox()
            combo.setToolTip(f"the {analysis.name_of(index)} to work on")
            # a run is named after its files, which are long: the menu must
            # not grow to fit the longest of them, or four panels do not fit
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLength)
            combo.setMinimumContentsLength(10)
            # ten characters is what it asks for, not what it must have: an
            # analysis working on three runs would otherwise make its panel so
            # wide that the bar between two panels has nowhere to be dragged
            combo.setMinimumWidth(60)
            # an empty menu says what would go in it, rather than nothing
            combo.setPlaceholderText(
                f"no {analysis.name_of(index)} yet: read one on the left"
            )
            label = analysis.name_of(index)
            optional = label in analysis.optional
            if len(analysis.structures) > 1:
                caption = QLabel(label + (" (opt.)" if optional else ""))
            else:
                caption = QLabel("run")
                caption.setToolTip(f"the {label} to work on")
            caption.setStyleSheet("color:#555")
            if optional:
                caption.setToolTip("this analysis can do without it")
            layout.addWidget(caption)
            layout.addWidget(combo, 1)
            # Qt 5 draws no placeholder in a menu that cannot be typed in,
            # so the empty one is said beside it
            empty = QLabel("none yet: read one on the left")
            empty.setStyleSheet("color:#b07d18")
            empty.hide()
            layout.addWidget(empty)
            self.empty.append(empty)
            self.combos.append(combo)

    def _many(self, index: int, slot) -> QWidget:
        """A slot of several runs: a list to tick, and a way to read a series."""
        runs = QListWidget()
        runs.setMaximumHeight(96)
        runs.setToolTip(f"tick the {self.analysis.name_of(index)} runs to put "
                        "side by side")
        self.lists[index] = runs

        below = QPushButton("Read the runs below")
        below.setToolTip("read every run in the folders under the one in use "
                         "(a series the Inputs tab wrote, one folder each), "
                         "and tick them")
        below.clicked.connect(lambda: self._read_below(index, slot))
        every = QPushButton("All")
        every.clicked.connect(lambda: self._tick(index, True))
        none = QPushButton("None")
        none.clicked.connect(lambda: self._tick(index, False))

        buttons = QVBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        for button in (below, every, none):
            buttons.addWidget(button)
        buttons.addStretch(1)
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        caption = QLabel(self.analysis.name_of(index))
        caption.setStyleSheet("color:#555")
        row.addWidget(caption)
        row.addWidget(runs, 1)
        row.addLayout(buttons)
        return box

    def _read_below(self, index: int, slot) -> None:
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            read = self.session.read_below(takes(slot))
        finally:
            QApplication.restoreOverrideCursor()
        names = {dataset.name for dataset in read}
        self.refresh()
        runs = self.lists[index]
        for row in range(runs.count()):
            item = runs.item(row)
            if item.data(Qt.UserRole)[1] in names:
                item.setCheckState(Qt.Checked)
        self.session.message.emit(f"read {len(read)} run(s) below "
                                  f"{self.session.project_dir.name}")

    def _tick(self, index: int, on: bool) -> None:
        runs = self.lists[index]
        for row in range(runs.count()):
            runs.item(row).setCheckState(Qt.Checked if on else Qt.Unchecked)

    def _refresh_many(self, index: int, slot) -> None:
        """Offer the loaded runs of these kinds, keeping what is ticked."""
        runs = self.lists[index]
        ticked = {runs.item(row).data(Qt.UserRole)
                  for row in range(runs.count())
                  if runs.item(row).checkState() == Qt.Checked}
        runs.blockSignals(True)
        runs.clear()
        for dataset in self.session.of_structure(takes(slot)):
            item = QListWidgetItem(dataset.name)
            key = ("dataset", dataset.name)
            item.setData(Qt.UserRole, key)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if key in ticked else Qt.Unchecked)
            runs.addItem(item)
        runs.blockSignals(False)

    def _ticked(self, index: int) -> list:
        runs = self.lists[index]
        return [self.session.datasets[runs.item(row).data(Qt.UserRole)[1]]
                for row in range(runs.count())
                if runs.item(row).checkState() == Qt.Checked
                and runs.item(row).data(Qt.UserRole)[1] in self.session.datasets]

    def refresh(self) -> None:
        """Offer the runs of the right kind, keeping what is chosen."""
        unread = self.session.unread()
        for index, (slot, combo) in enumerate(
            zip(self.analysis.structures, self.combos)
        ):
            if combo is None:
                self._refresh_many(index, slot)
                continue
            wanted = self._still_wanted(combo.currentData())
            optional = self.analysis.name_of(index) in self.analysis.optional

            combo.blockSignals(True)
            combo.clear()
            if optional:
                combo.addItem(NOTHING, None)
            for dataset in self.session.of_structure(takes(slot)):
                combo.addItem(dataset.name, ("dataset", dataset.name))
            for place, candidate in unread:
                if candidate.structure in takes(slot) and candidate.complete:
                    combo.addItem(NOT_READ + candidate.describe(),
                                  ("found", place))

            found = _entry(combo, wanted)
            combo.setCurrentIndex(found if found >= 0 else 0)
            combo.blockSignals(False)
            self.empty[index].setVisible(combo.count() == 0)

    def _still_wanted(self, chosen):
        """
        What was chosen, as it is now called.

        Something the folder held and nothing had read is, once it has been
        read, the run it was read into - and choosing it, running, and finding
        the menu on something else would be no good.
        """
        if not chosen or chosen[0] != "found":
            return chosen
        found = self.session.found
        if chosen[1] >= len(found):
            return chosen
        dataset = self.session.read_as(found[chosen[1]])
        return ("dataset", dataset.name) if dataset is not None else chosen

    def loaded(self, which: int = 0):
        """The run chosen in one menu, but only if it has been read."""
        if which >= len(self.combos) or self.combos[which] is None:
            return None
        chosen = self.combos[which].currentData()
        if not chosen or chosen[0] != "dataset":
            return None
        return self.session.datasets.get(chosen[1])

    def all_loaded(self) -> list:
        """
        The run chosen in every menu, each of them only if it has been read;
        for a slot of several, the list of those ticked.
        """
        return [self._ticked(which) if which in self.lists else self.loaded(which)
                for which in range(len(self.combos))]

    def runs(self) -> dict:
        """
        Every run this analysis needs, read if it has not been read yet.

        Keyed by the core data structure each one turned out to be, which is
        what an analysis taking either a structure or a trajectory looks at -
        or by the slot's own name, when the analysis gave its slots names
        because their kind would not tell them apart.
        """
        found = {}
        for index, combo in enumerate(self.combos):
            name = self.analysis.name_of(index)
            if combo is None:                   # several runs: name/00, name/01
                ticked = self._ticked(index)
                if len(ticked) < 2 and name not in self.analysis.optional:
                    raise LookupError(f"tick two {name} runs at least")
                for k, dataset in enumerate(ticked):
                    found[f"{name}/{k:02d}"] = dataset
                continue
            chosen = combo.currentData()
            if not chosen:
                if name not in self.analysis.optional:
                    raise LookupError(f"choose a {name} for this analysis")
                continue
            if chosen[0] == "dataset":
                dataset = self.session.datasets.get(chosen[1])
            else:
                dataset = self.session.load_found(self.session.found[chosen[1]])
            if dataset is not None:
                found[self.analysis.slot_key(index, dataset.structure)] = dataset
        return found


class MovieDialog(QDialog):
    """How fast, from how many frames, and with the side plot or without."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Movie of the run")
        self.fps = QSpinBox()
        self.fps.setRange(1, 60)
        self.fps.setValue(12)
        self.every = QSpinBox()
        self.every.setRange(1, 1000)
        self.every.setToolTip("film one frame of the view in this many")
        self.side = QCheckBox("with the side plot beside it")
        self.side.setChecked(True)
        form = QFormLayout(self)
        form.addRow("frames per second", self.fps)
        form.addRow("every", self.every)
        form.addRow(self.side)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def values(self):
        return self.fps.value(), self.every.value(), self.side.isChecked()


def _size_of(path: Path) -> int:
    """Bytes in a file, or in everything under a folder."""
    try:
        if path.is_dir():
            return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        return path.stat().st_size
    except OSError:
        return 0


def _fit_to_current(stack: QStackedWidget) -> None:
    """
    Have a stack take the size of the page it shows, not of its largest.

    A QStackedWidget asks for room for the largest of its pages, so one
    analysis with a tall row of controls made every analysis's row as tall;
    a page whose size is Ignored is left out of what the stack asks for.
    """
    for index in range(stack.count()):
        page = stack.widget(index)
        policy = (QSizePolicy.Preferred if page is stack.currentWidget()
                  else QSizePolicy.Ignored)
        page.setSizePolicy(policy, policy)
    stack.updateGeometry()


def _entry(combo, wanted) -> int:
    """
    Where in a menu one choice sits, -1 when it is no longer offered.

    Not `QComboBox.findData`: what a menu here carries is a tuple, and Qt
    compares two Python objects held in a QVariant by identity rather than by
    value. A choice that outlived a refresh is the same tuple built again, not
    the same object, so `findData` does not find it - and the menu quietly
    falls back to its first entry, losing what was chosen.
    """
    for index in range(combo.count()):
        if combo.itemData(index) == wanted:
            return index
    return -1


class AnalysisPanel(QGroupBox):
    """One analysis: what to work on, what to do, and where to save it."""

    closed = pyqtSignal(int)          # this panel asks to be taken off the grid

    def __init__(self, session: Session, index: int, parent=None):
        super().__init__(f"Analysis {index + 1}", parent)
        self.session = session
        self.index = index
        self.outcome = None
        # what the last run was - the analysis, its runs, its settings - so
        # that a figure can be saved with the code that makes it again
        self.recipe = None

        self.kind = QComboBox()
        # it may be squeezed when four panels share the window, but never to
        # the point of saying nothing
        self.kind.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLength)
        self.kind.setMinimumContentsLength(16)
        self.kind.setMinimumWidth(90)
        for analysis in ANALYSES:
            self.kind.addItem(analysis.label, analysis.key)
        self.kind.currentIndexChanged.connect(self._on_kind_changed)

        # one of each per analysis, kept alive so that switching analysis and
        # back finds the same runs chosen and the same options set
        self.sources = QStackedWidget()
        self.processing = QStackedWidget()
        self.plotting = QStackedWidget()
        self._sources, self._processing, self._plotting = {}, {}, {}
        for analysis in ANALYSES:
            source = SourceRow(session, analysis)
            self._sources[analysis.key] = source
            self.sources.addWidget(source)
            for stack, held, which in (
                (self.processing, self._processing, analysis.processing),
                (self.plotting, self._plotting, analysis.plotting),
            ):
                widget = (which or NoOptions)()
                held[analysis.key] = widget
                stack.addWidget(widget)
                # a control that redraws live (the spin-texture energy slider)
                # re-runs the analysis without waiting for the Run button
                if hasattr(widget, "changed"):
                    widget.changed.connect(self._live_rerun)

        for stack in (self.sources, self.processing, self.plotting):
            stack.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)

        self.figure = Figure(figsize=(5, 3.5))
        self._fit_plot()
        self._hint = None
        self._show_hint()
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setMinimumHeight(120)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.toolbar.setIconSize(QSize(18, 18))

        # click-to-select for the Rashba analysis: left-click a band to set the
        # split pair, right-click near a high-symmetry vertical to fit around it.
        # Inert for every other analysis (their bands carry no picker).
        self.canvas.mpl_connect("pick_event", self._on_pick)
        self.canvas.mpl_connect("button_press_event", self._on_canvas_click)

        # the two things an analysis can be drawn on; the analysis picks one
        self.page = web.PageView(f"analysis{index + 1}")
        self.page.setMinimumHeight(120)
        self.page.message.connect(session.message)
        self.view = QStackedWidget()
        self.view.addWidget(self.canvas)
        self.view.addWidget(self.page)

        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        self.summary.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.summary.setPlaceholderText("what the analysis found")
        self.summary.setStyleSheet("font-family: monospace")
        self.summary.hide()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(4)
        layout.addLayout(self._top_row())
        layout.addWidget(self.sources)
        layout.addWidget(self.processing)
        layout.addWidget(self.plotting)
        layout.addWidget(self._drawing(), 1)

        session.datasets_changed.connect(self.refresh_sources)
        self._on_kind_changed(self.kind.currentIndex())

        # Ctrl+R (or Ctrl+Return) runs the panel the cursor is in
        for keys in ("Ctrl+R", "Ctrl+Return"):
            QShortcut(QKeySequence(keys), self, self.run,
                      context=Qt.WidgetWithChildrenShortcut)

    # ------------------------------------------------------------------ ui

    def _top_row(self) -> QHBoxLayout:
        """What to do, and the buttons that do it and keep it."""
        # the options fold away, for when four analyses share the window
        self.fold = QToolButton()
        self.fold.setText("Options")
        self.fold.setCheckable(True)
        self.fold.setChecked(True)
        self.fold.setToolTip("show or hide the controls of this analysis")
        self.fold.toggled.connect(self._show_options)

        run = QPushButton("Run")
        run.setObjectName("primary")
        run.setToolTip("do this analysis on the run chosen (Ctrl+R)")
        run.clicked.connect(self.run)
        clear = QPushButton("Clear")
        clear.clicked.connect(self.clear)

        # the panel is taken off from the panel itself, so that it is this one
        # that goes and not whichever happens to be last
        self.take_off = QToolButton()
        self.take_off.setText("\u2715")
        self.take_off.setToolTip(
            "take this analysis off the grid; what it holds is kept, and is "
            "back with it when a panel is added again"
        )
        self.take_off.clicked.connect(lambda: self.closed.emit(self.index))

        row = QHBoxLayout()
        row.addWidget(self.kind, 1)
        row.addWidget(run)
        row.addWidget(clear)
        row.addWidget(self._save_button())
        row.addWidget(self.fold)
        row.addWidget(self.take_off)
        return row

    def _save_button(self) -> QToolButton:
        """
        Everything that keeps what was drawn, behind one button.

        A menu rather than a row of buttons: four panels share the window, and
        the width that a resolution box and three buttons would take is width
        the picture does not get. What the analysis cannot produce is not on
        the menu at all.
        """
        self.dpi = QSpinBox()
        self.dpi.setRange(50, 1200)
        self.dpi.setValue(300)
        self.dpi.setMaximumWidth(80)
        self.dpi.setToolTip("resolution of the saved file")

        # a journal's column: the figure redrawn at its width, text to match
        self.preset = QComboBox()
        self.preset.addItem("as on screen", None)
        for name in PRESETS:
            self.preset.addItem(name, name)
        self.preset.setToolTip(
            "save the figure at the width of a journal column, text and lines "
            "scaled to it; it is drawn again at that size from the last run")
        self.aspect = QDoubleSpinBox()
        self.aspect.setRange(0.2, 3.0)
        self.aspect.setSingleStep(0.05)
        self.aspect.setValue(0.75)
        self.aspect.setToolTip("height over width, for a preset")

        resolution = QWidget()
        line = QHBoxLayout(resolution)
        line.setContentsMargins(24, 2, 8, 2)
        line.addWidget(QLabel("dpi"))
        line.addWidget(self.dpi)
        line.addWidget(QLabel("size"))
        line.addWidget(self.preset)
        line.addWidget(QLabel("h/w"))
        line.addWidget(self.aspect)

        menu = QMenu(self)
        self.save_picture = menu.addAction("Save the picture…", self.save)
        self.dpi_row = QWidgetAction(menu)
        self.dpi_row.setDefaultWidget(resolution)
        menu.addAction(self.dpi_row)
        self.with_code = menu.addAction("… with the code to reproduce it")
        self.with_code.setCheckable(True)
        self.with_code.setToolTip(
            "also write <name>_reproduce/ beside it: a script that redraws "
            "this figure from the data, the data itself, and a copy of d2d - "
            "what a referee needs to make it again with nothing but numpy and "
            "matplotlib"
        )

        self.browser = menu.addAction("Open in a browser…",
                                      self.open_in_browser)
        self.browser.setToolTip(
            "show this page in a browser, where it can be turned and zoomed "
            "in a window of its own"
        )

        self.movie = menu.addAction("Save a movie of the run…", self._save_movie)
        self.movie.setToolTip(
            "the frames of the 3D view one after the other, as a .gif (or an "
            ".mp4 where ffmpeg is installed), with the side plot beside it")

        menu.addSeparator()
        self.save_frames = menu.addAction("Save the structures…",
                                          self._save_frames)
        self.save_frames.setToolTip(
            "write what this analysis produced: one file per frame, named "
            "after the frame it came from"
        )
        self.one_file = menu.addAction("… all in one file")
        self.one_file.setCheckable(True)
        self.one_file.setToolTip(
            "put every structure in a single file instead of one file each"
        )

        button = QToolButton()
        button.setText("Save…")
        button.setPopupMode(QToolButton.InstantPopup)
        button.setMenu(menu)
        return button

    def _drawing(self) -> QWidget:
        drawn = QWidget()
        column = QVBoxLayout(drawn)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(2)
        column.addWidget(self.view, 1)
        column.addWidget(self.toolbar)

        self.summary.setMinimumWidth(150)
        self.split = QSplitter(Qt.Horizontal)
        self.split.addWidget(drawn)
        self.split.addWidget(self.summary)
        self.split.setStretchFactor(0, 3)
        self.split.setStretchFactor(1, 1)
        return self.split

    # ---------------------------------------------------------------- state

    @property
    def analysis(self):
        key = self.kind.currentData()
        return next(one for one in ANALYSES if one.key == key)

    @property
    def source(self) -> SourceRow:
        return self._sources[self.analysis.key]

    def current_dataset(self):
        """The main run, when it has been read; nothing is parsed to say so."""
        return self.source.loaded(0)

    def refresh_sources(self) -> None:
        for source in self._sources.values():
            source.refresh()
        self.refresh_options()

    def refresh_options(self) -> None:
        # every slot, not only the main run: the snapshots ask for a quantity
        # the thermodynamics beside the trajectory is the one to know
        datasets = self.source.all_loaded()
        for stack in (self.processing, self.plotting):
            stack.currentWidget().refresh_slots(datasets)

    def _show_options(self, shown: bool) -> None:
        self.processing.setVisible(shown and self.analysis.processing is not None)
        self.plotting.setVisible(shown and self.analysis.plotting is not None)

    def _on_kind_changed(self, _index: int) -> None:
        """Show the controls of this analysis, and what it draws on."""
        analysis = self.analysis
        self.sources.setCurrentWidget(self._sources[analysis.key])
        self.processing.setCurrentWidget(self._processing[analysis.key])
        self.plotting.setCurrentWidget(self._plotting[analysis.key])
        for stack in (self.sources, self.processing, self.plotting):
            _fit_to_current(stack)
        self._show_options(self.fold.isChecked())

        page = analysis.canvas == "page"
        self.view.setCurrentWidget(self.page if page else self.canvas)
        self.toolbar.setVisible(not page)   # panning a figure, not a page
        self.browser.setVisible(page)
        self.movie.setVisible(page)
        self.dpi_row.setVisible(not page)
        self.save_picture.setText(
            "Save the page…" if page else "Save the picture…"
        )
        self.summary.setVisible(False)
        for action in (self.one_file, self.save_frames):
            action.setVisible(False)

        self.refresh_sources()

    # ------------------------------------------------- rashba click-to-select

    def _rashba_processing(self):
        """The Rashba controls when that analysis is current, else None."""
        if self.analysis.key != "rashba":
            return None
        widget = self.processing.currentWidget()
        return widget if hasattr(widget, "set_band") else None

    def _on_pick(self, event) -> None:
        """Left-click on a band -> set it (and the next up) as the split pair."""
        proc = self._rashba_processing()
        if proc is None:
            return
        mouse = getattr(event, "mouseevent", None)
        if mouse is not None and mouse.button != 1:
            return
        band = getattr(event.artist, "d2d_band", None)
        if band is None:
            return
        proc.set_band(int(band))
        self.session.message.emit(
            f"Rashba: bands {proc.lower.value()}–{proc.upper.value()} "
            "(right-click a high-symmetry point, then Run)"
        )

    def _on_canvas_click(self, event) -> None:
        """Right-click near a high-symmetry vertical -> fit around that point."""
        proc = self._rashba_processing()
        if proc is None or event.inaxes is None or event.xdata is None:
            return
        if event.button != 3:              # left-click is for picking a band
            return
        ticks = event.inaxes.get_xticks()
        if len(ticks) == 0:
            return
        import numpy as np
        j = int(np.argmin(np.abs(np.asarray(ticks) - event.xdata)))
        proc.set_hs_position(float(ticks[j]))
        self.session.message.emit(
            f"Rashba: point {proc.hs.currentText()} (left-click a band, then Run)"
        )

    def _live_rerun(self) -> None:
        """A live control (e.g. the spin-texture energy slider) moved: redraw."""
        if not hasattr(self.processing.currentWidget(), "changed"):
            return
        if not self.figure.get_axes():
            return          # nothing drawn yet; the first Run draws it, then live
        self.run()

    # --------------------------------------------------------------- doing

    def _fit_plot(self) -> None:
        """
        Have the whole plot fit the panel, whatever size the panel is.

        A figure lays itself out at every drawing only while it holds a layout
        engine, and a plotter that calls `tight_layout` itself hands the
        figure back without one: what it drew fits the panel as it was then,
        and the axis labels fall off the edge as soon as the panel is resized.
        So the engine is asked for again once the drawing is done - and asked
        for on a figure nothing has drawn on yet, for the plotters that never
        lay themselves out at all.
        """
        try:
            self.figure.set_layout_engine("tight")
        except AttributeError:              # matplotlib < 3.6
            self.figure.set_tight_layout(True)

    def run(self) -> None:
        """Do the analysis on what is on screen, and show what came of it."""
        analysis = self.analysis
        shown_here = True

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            # the runs first, and the controls after them: reading a run the
            # folder held tells every panel, and the controls of this one fill
            # themselves in from it - so what is asked for below is asked of a
            # menu that knows what the run holds
            runs = self.source.runs()
            values = dict(self.processing.currentWidget().values())
            values.update(self.plotting.currentWidget().values())
            self._hide_hint()
            recipe = (analysis.key, runs, copy.deepcopy(values))
            self.outcome = analysis.run(self.figure, runs, values)
            self.recipe = recipe
        except (KeyError, LookupError, OSError, TypeError, ValueError) as error:
            QMessageBox.critical(
                self, "Could not do this",
                error.args[0] if error.args else str(error),
            )
            return
        finally:
            QApplication.restoreOverrideCursor()

        # what was read for it is now among the runs, and the controls have
        # not seen it yet
        self.refresh_options()

        if self.outcome.html is not None:
            shown_here = self.page.show_html(self.outcome.html)
        else:
            self._fit_plot()
            self.canvas.draw_idle()

        self.summary.setPlainText(self.outcome.summary)
        self.summary.setVisible(bool(self.outcome.summary))
        for action in (self.one_file, self.save_frames):
            action.setVisible(self.outcome.save is not None)

        name = ", ".join(dataset.name for dataset in runs.values())
        if not shown_here:
            # the panel says why; the plot itself is there, so show it where
            # it can be seen rather than leave a note and nothing else
            self.page.open_in_browser()
            self.session.message.emit(
                f"{self.title()}: {name} — opened in your browser"
            )
            return
        self.session.message.emit(f"{self.title()}: {name}")

    def _show_hint(self) -> None:
        """A word on the empty figure: what to do to have something on it."""
        self._hide_hint()
        self._hint = self.figure.text(
            0.5, 0.5, "choose a run above, then press Run  (Ctrl+R)",
            ha="center", va="center", color="#8494a1", fontsize=11,
        )

    def _hide_hint(self) -> None:
        if self._hint is not None and self._hint in self.figure.texts:
            self._hint.remove()
        self._hint = None

    def clear(self) -> None:
        """Let go of everything the last run left here."""
        self.figure.clear()
        self._hint = None
        self._show_hint()
        self._fit_plot()
        self.canvas.draw_idle()
        self.page.clear()
        self.summary.clear()
        self.summary.hide()
        # what was made is gone with it, so it is no longer on the menu
        self.outcome = None
        self.recipe = None
        for action in (self.one_file, self.save_frames):
            action.setVisible(False)

    def open_in_browser(self) -> None:
        if not self.page.open_in_browser():
            QMessageBox.information(
                self, "Nothing to show", "Run the analysis first."
            )

    def save(self) -> None:
        if self.analysis.canvas == "page":
            self._save_page()
        else:
            self._save_figure()

    def _save_figure(self) -> None:
        if not self.figure.get_axes():
            QMessageBox.information(
                self, "Nothing to save", "Run the analysis first."
            )
            return

        path, _ = self._where("plot.png", FORMATS)
        if path is None:
            return

        preset = self.preset.currentData()
        try:
            if preset is not None and self.recipe is not None:
                key, runs, values = self.recipe
                drawn, _ = make_figure(key, runs, values, preset=preset,
                                       aspect=self.aspect.value())
                # exactly the column: a tight box would grow past it
                drawn.savefig(path, dpi=self.dpi.value())
            else:
                self.figure.savefig(path, dpi=self.dpi.value(), bbox_inches="tight")
        except (OSError, ValueError, KeyError) as error:
            QMessageBox.critical(self, "Could not save this", str(error))
            return
        self.session.message.emit(f"saved → {path}")
        self._save_code(path)

    def _save_page(self) -> None:
        """
        Write the page out, or a picture of what it shows.

        The page itself is the thing to keep: it can still be turned, zoomed
        and hovered wherever it is opened. A '.png' is the view as it stands,
        which the page has to be asked for, and which it answers in its own
        time - `PageView` says so when it lands.
        """
        if self.page.html is None:
            QMessageBox.information(
                self, "Nothing to save", "Run the analysis first."
            )
            return

        path, _ = self._where("view.html", PAGE_FORMATS)
        if path is None:
            return

        if path.suffix.lower() == ".png":
            if not self.page.save_png(path):
                QMessageBox.information(
                    self, "Nothing to draw a picture of",
                    "This page is not shown in the window; open it in a "
                    "browser and use its own 'png' button, or save it as a "
                    "page.",
                )
                return
            self._save_code(path)
            return                          # the page says when it is written

        try:
            path.write_text(self.page.html, encoding="utf-8")
        except OSError as error:
            QMessageBox.critical(self, "Could not save this", str(error))
            return
        self.session.message.emit(f"saved → {path}")
        self._save_code(path)

    def _save_movie(self) -> None:
        """The run the 3D view plays, as a movie file."""
        if self.page.html is None:
            QMessageBox.information(self, "Nothing to film", "Run the analysis first.")
            return
        filters = "GIF animation (*.gif)" + (";;MP4 video (*.mp4)"
                                             if can_write_mp4() else "")
        path, chosen = QFileDialog.getSaveFileName(
            self, "Save a movie", str(self.session.project_dir / "run.gif"), filters)
        if not path:
            return
        path = Path(path)
        if path.suffix.lower() not in (".gif", ".mp4"):
            path = path.with_suffix(".mp4" if "mp4" in chosen else ".gif")
        settings = MovieDialog(self)
        if settings.exec_() != QDialog.Accepted:
            return
        fps, every, side = settings.values()

        def ready(pngs, plot, markers):
            QApplication.restoreOverrideCursor()
            if not pngs:
                QMessageBox.information(
                    self, "Nothing to film",
                    "Only a trajectory that plays can be made into a movie: "
                    "tick 'play the run' and run it again.")
                return
            try:
                write_movie(pngs, path, fps=fps, side=plot if side else None,
                            markers=markers)
            except (OSError, ValueError) as error:
                QMessageBox.critical(self, "Could not write the movie", str(error))
                return
            self.session.message.emit(f"saved {len(pngs)} frames → {path}")

        QApplication.setOverrideCursor(Qt.WaitCursor)
        if not self.page.capture_frames(every, ready):
            QApplication.restoreOverrideCursor()
            QMessageBox.information(
                self, "Nothing to film",
                "The view is not drawn in the window here; a movie is made "
                "from the view the window shows.")

    def _save_code(self, path: Path) -> None:
        """
        Beside a figure just saved, the folder that makes it again.

        Only when asked for on the Save menu. It is the last run that is
        written - its runs and its settings, not the controls as they stand
        now, which may have been changed since without pressing Run.
        """
        if not self.with_code.isChecked():
            return
        if self.recipe is None:
            QMessageBox.information(
                self, "No code to write", "Run the analysis first."
            )
            return
        key, runs, values = self.recipe
        folder = path.with_name(path.stem + "_reproduce")

        if folder.exists() and any(folder.iterdir()):
            if not (folder / SCRIPT).is_file():
                QMessageBox.critical(
                    self, "Could not write the code",
                    f"{folder} is there already and is not one of these; "
                    "save the figure under another name.",
                )
                return
            answer = QMessageBox.question(
                self, "Write the code again?",
                f"{folder.name} is there already, from an earlier save. "
                "Replace it?",
            )
            if answer != QMessageBox.Yes:
                return
            shutil.rmtree(folder)

        sources = [Source(slot, dataset.name, dataset.software,
                          dataset.structure, dict(dataset.files),
                          dict(dataset.options))
                   for slot, dataset in runs.items()]
        copy_data = self._copy_the_data(sources)
        if copy_data is None:
            return

        preset = (self.preset.currentData()
                  if self.analysis.canvas != "page" else None)
        if preset is not None:
            size = preset_size(preset, self.aspect.value())
        else:
            size = tuple(self.figure.get_size_inches())
        try:
            write_bundle(
                folder, key, sources, values, output=path.name,
                size=size, dpi=self.dpi.value(), preset=preset,
                label=f"{self.analysis.label}: "
                      + ", ".join(source.name for source in sources),
                copy_data=copy_data, figure_file=path,
                page=self.analysis.canvas == "page",
            )
        except (OSError, KeyError, ValueError) as error:
            QMessageBox.critical(self, "Could not write the code",
                                 error.args[0] if error.args else str(error))
            return
        self.session.message.emit(
            f"saved → {path}, and the code to make it again → {folder}"
        )

    def _copy_the_data(self, sources) -> bool | None:
        """
        Whether to copy the data in: yes, unless it is large and the answer
        is no. None when the save of the code is called off.
        """
        size = sum(_size_of(Path(path)) for source in sources
                   for path in source.files.values())
        if size < LARGE_DATA:
            return True
        box = QMessageBox(self)
        box.setWindowTitle("Copy the data?")
        box.setText(
            f"The files this figure was drawn from come to {size / 1e9:.1f} GB."
        )
        box.setInformativeText(
            "Copy them in, so the folder is all a referee needs, or have the "
            "script read them from where they are now?"
        )
        copy_in = box.addButton("Copy them in", QMessageBox.AcceptRole)
        point = box.addButton("Point at them", QMessageBox.ActionRole)
        box.addButton(QMessageBox.Cancel)
        box.exec_()
        if box.clickedButton() is copy_in:
            return True
        if box.clickedButton() is point:
            return False
        return None

    def _save_frames(self) -> None:
        """Write out what the analysis made, as .xyz or .pdb."""
        if self.outcome is None or self.outcome.save is None:
            QMessageBox.information(
                self, "Nothing to save",
                "Run an analysis that produces structures first.",
            )
            return

        start = self.session.project_dir / "snapshots"
        path, chosen = QFileDialog.getSaveFileName(
            self, "Save the structures (a name, not a file)", str(start),
            ";;".join(FRAMES),
        )
        if not path:
            return

        try:
            written = self.outcome.save(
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

    def _where(self, default: str, formats: dict):
        """Ask where to save, with the suffix filled in when none is typed."""
        dataset = self.current_dataset()
        name = f"{dataset.name}{Path(default).suffix}" if dataset else default
        path, chosen = QFileDialog.getSaveFileName(
            self, "Save the plot", str(self.session.project_dir / name),
            ";;".join(formats),
        )
        if not path:
            return None, None

        path = Path(path)
        if not path.suffix:
            path = path.with_suffix(formats.get(chosen, next(iter(formats.values()))))
        return path, chosen


class AnalysisTab(QWidget):
    """The projects on the left, and up to four analyses on the right."""

    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.session = session

        # all four exist from the start; `shown` is which of them are on the
        # grid, in the order they sit on it
        self.panels = [AnalysisPanel(session, i) for i in range(MAX_PANELS)]
        for panel in self.panels:
            panel.closed.connect(self.close_panel)
        self.shown = [0]

        self.add = QPushButton("Add panel")
        self.add.setToolTip(
            "put the next analysis on the grid; the \u2715 on a panel takes "
            "that one off again, and taking them all off leaves no plot held "
            "anywhere"
        )
        self.add.clicked.connect(self.add_panel)
        self.run_all = QPushButton("Run all")
        self.run_all.setToolTip(
            "run every analysis on the grid, each on the run it has chosen "
            "(Ctrl+Shift+R)"
        )
        self.run_all.clicked.connect(self.run_every_panel)
        QShortcut(QKeySequence("Ctrl+Shift+R"), self, self.run_every_panel)
        self.status = QLabel()

        # what the right-hand side says when no panel is on it
        self.empty = QLabel(
            "No analysis on screen.\n\nPress “Add panel” to start one; "
            "the runs on the left stay where they are."
        )
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.setWordWrap(True)
        self.empty.setStyleSheet("color:#555")

        bar = QHBoxLayout()
        bar.addWidget(self.add)
        bar.addWidget(self.run_all)
        bar.addWidget(self.status)
        bar.addStretch(1)

        # the grid: a row of panels above a row of panels, every bar between
        # them there to be dragged. A panel is never dragged away to nothing -
        # taking one off the grid is what the \u2715 on it is for
        self.rows = [QSplitter(Qt.Horizontal) for _ in range(2)]
        self.grid = QSplitter(Qt.Vertical)
        for row in self.rows:
            row.setChildrenCollapsible(False)
            self.grid.addWidget(row)
        self.grid.setChildrenCollapsible(False)

        right = QWidget()
        column = QVBoxLayout(right)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(bar)
        column.addWidget(self.grid, 1)

        self.projects = ProjectPanel(session)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.projects)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 4)

        layout = QVBoxLayout(self)
        layout.addWidget(splitter)

        self._relayout()

    @property
    def count(self) -> int:
        """How many panels are on the grid."""
        return len(self.shown)

    def run_every_panel(self) -> None:
        """Run the analyses on the grid, one after the other."""
        for index in self.shown:
            self.panels[index].run()

    def add_panel(self) -> None:
        """Put the first panel that is off the grid back on the end of it."""
        spare = next(
            (index for index in range(MAX_PANELS) if index not in self.shown),
            None,
        )
        if spare is None:
            return
        self.shown.append(spare)
        self._relayout()

    def close_panel(self, index: int) -> None:
        """
        Take one panel off the grid - this one, wherever it sits.

        The panels left close the gap, each keeping what it was holding; the
        one taken off keeps it too, and is the one that comes back when a
        panel is added again.
        """
        if index not in self.shown:
            return

        self.shown.remove(index)
        if not self.shown:
            # the last panel taken off is the way to be left with nothing, so
            # nothing is what is left: no figure, no page and no result of one
            for panel in self.panels:
                panel.clear()
        self._relayout()

    def set_count(self, count: int) -> None:
        """Show this many panels, adding to or taking from the end."""
        count = max(0, min(MAX_PANELS, count))
        while self.count > count:
            self.close_panel(self.shown[-1])
        while self.count < count:
            self.add_panel()

    def _relayout(self) -> None:
        """
        Split the right-hand side between the panels shown.

        Panels are taken out of the grid, never deleted: a panel put back is
        the one that was there, plot and all - unless the grid was emptied
        altogether, which `close_panel` takes as asking for a clean slate. Two
        panels of a row, and the two rows, start out with the same share of
        the room; whoever wants it otherwise drags the bar between them.
        """
        for widget in self.panels + [self.empty]:
            widget.setParent(None)

        if not self.shown:
            self.rows[0].addWidget(self.empty)
        for place, index in enumerate(self.shown):
            # a third panel goes on a row of its own and has it whole
            self.rows[place // 2].addWidget(self.panels[index])

        self.empty.setVisible(not self.shown)
        for index, panel in enumerate(self.panels):
            panel.setVisible(index in self.shown)
            # room is tight once the window is split in four, so the controls
            # fold away; the button on each panel brings them back
            panel.fold.setChecked(self.count <= 2)

        self.rows[1].setVisible(self.count > 2)
        for splitter in (*self.rows, self.grid):
            self._share(splitter)

        self.add.setEnabled(self.count < MAX_PANELS)
        self.status.setText(f"{self.count} of {MAX_PANELS} panels")

    @staticmethod
    def _share(splitter: QSplitter) -> None:
        """Give everything on a splitter the same share of it to start from."""
        parts = splitter.count()
        if not parts:
            return
        whole = (splitter.width() if splitter.orientation() == Qt.Horizontal
                 else splitter.height())
        splitter.setSizes([max(whole // parts, 1)] * parts)
