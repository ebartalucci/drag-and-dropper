"""
Inputs: the deck a run is given, and the runs made out of it.

The other end of the window from Analysis. That reads what a run produced;
this writes what the next ones are asked to do - open the deck a run used,
say what should be different about each of them, and write them out.

    open a deck    clicked in Projects, on the left: an .inp, its .inc files
                   followed. Or 'New deck', for an empty one
    the folder     what goes in every run beside the deck: the launcher, a
                   topology, a structure - added by hand
    change it      one of its @SET variables
    make runs      what the run is, where it starts, what varies - previewed
                   before any of it is written
    read anything  one panel shows whatever was last clicked, wherever it was
                   clicked: a file in the project, a file of the deck, a file
                   of a run that has not been written yet
    change it      and a file of a run that has not been written yet can be
                   typed into, because nothing it says is on the disk yet

The making is a pipeline, and every step of it can be left out::

    what it is      a recipe: the same deck, or a change of run type - which
                    is also a change of &MOTION, out of a file of your own
    where it starts a frame of a run that has finished, which is how a
                    dynamics is carried on as an optimisation
    what varies     a temperature ladder, a cutoff scan, eight structures
                    through the same protocol - nested, or all in one run
    what queues it  the launch script, copied in beside the deck

Everything below the surface is `d2d.inputs`, which needs no Qt and knows no
CP2K keywords; this tab is a form over `inputs.series.plan`. Nothing is
written until 'Write runs', and what is written is the whole run folder - the
deck, its includes, its structure and its launcher - so a run stands on its
own wherever it is moved to.

Changing a file before it is written
------------------------------------
The panel that reads a file of a preview is also the one that changes it. A
run under 'What it would make' is not on the disk, so its files are only text
this tab is holding, and typing into them is allowed where typing into a file
of the project is not::

    Apply               keep it, in this run
    Apply to every run  keep it, in all of them - which is how the partition
                        or the walltime of a launcher is changed once for
                        forty runs, each of them keeping its own job name
    Revert              back to what the recipe made

What is changed is the copy that will be written, never the file it was read
out of: the launch script on the disk, the deck that was opened, the structure
that is being copied in are all left exactly as they are. The changes are kept
against the file's name and put back after every 'Preview', so working on the
form does not throw away a launcher that was already fixed up.

And then off to a machine
-------------------------
A run folder that stands on its own is one that can be sent somewhere, which
is the last step and the one after 'Write runs':

    Send to cluster…   the folders that were just written, up to a cluster,
                       and - once they are there - handed to its queue

It is `send_dialog` over `d2d.sync.push` and `d2d.sync.submit`, the same
rsync-over-ssh the Lab deck brings data down with, pointed the other way. It
only ever offers what this tab has actually written, so what is sent is what
was previewed here.

Naming a file
-------------
Every field that wants one has a '←' beside it: arm it, then click - or
double-click, whichever the hand does - the file in the Projects tree at the
top left. A file already in sight should not have to be found again in a file
dialog, and the '…' button is still there for the files that are somewhere
else. A field that wants a folder rather than a file - the finished run a
continuation starts from - is armed the same way, and takes the folder that
is clicked, or the folder a file that is clicked sits in.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PyQt5.QtCore import QDir, Qt
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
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
    QRadioButton,
    QScrollArea,
    QSplitter,
    QTreeView,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..inputs import continuation, derive, launch, motion, series
from ..inputs.cp2k import Input, InputError
from .send_dialog import SendDialog
from .session import Session
from .widgets import FolderChooser

NOTHING = "(none)"      # the same 'no project' entry the Analysis tab offers

# what the tab says it is holding when it is holding nothing, which is also
# where a deck is opened from
NO_DECK = "no deck open — click one in Projects, on the left"

# what the tree shows unless it is asked for everything: the files a deck is
# made of, plus the .restart CP2K writes, which is a deck in its own right
DECKS = ["*.inp", "*.inc", "*.restart"]
DECK_FILES = {".inp", ".inc", ".restart"}

# the recipes the menu offers. The rest of `derive.RECIPES` still works and is
# still there to be called; this is what the tab puts in front of somebody.
OFFERED = ("same", "run_type")

# how much of a file the reading panel will show. Past this it is a
# trajectory or a wavefunction, and printing it would only hang the window.
MOST = 400_000

# what a series over one thing usually varies, shown in the empty box
SERIES_EXAMPLES = "\n".join([
    "MOTION/MD/TEMPERATURE = 300, 400, 500",
    "$PW_CUTOFF = 300, 400, 500, 600",
    "@file $PDBFILE = a.pdb, b.pdb",
])

# which frame a continuation starts from: what it is called, and what to pass
FRAMES = [
    ("the last frame", "last"),
    ("the first frame", "first"),
    ("a frame number…", "number"),
    ("frames at the average volume", "average"),
]

# the options that mean 'leave whatever the deck says' when the box is empty
UNSET = ("max_iter", "steps", "timestep")

# Where the saved motion blocks live is `inputs.motion`'s business; this is
# only what a project's own folder is called, for the tooltip that says so.
MOTION_FOLDER = motion.FOLDER
MOTION_FILES = motion.SUFFIXES

# how a block of the project's own is told from one that follows you between
# projects, in a menu that offers both
HERE = "  (this project)"

# where a deck usually keeps the file its system is in, best guess first
SYSTEM_VARIABLES = ("PDBFILE", "COORD", "STRUCTURE", "XYZFILE", "SYSTEM")

# what the reading panel says about itself, which is the whole of what makes
# typing into a preview safe to do
CHANGEABLE = ("this one can be changed: what is typed here goes into the run "
              "folder, and the file it came from is left as it is")
CHANGED = "changed - 'Apply' keeps it, and leaving this file keeps it too"
LOCKED = "the file as it is on the disk; open it in a preview to change it"

# how a file that has been changed by hand is marked in the preview tree
EDITED = "   (edited)"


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
        # the files added by hand, copied into every run folder as they are
        self.extras: list[Path] = []
        # where the last 'Write runs' landed, and under which names, so that
        # 'Send to cluster' offers what was really written rather than what
        # the form happens to say now
        self.written_into: Path | None = None
        self.written_runs: list[str] = []
        # what has been typed into a preview, and is put back into the runs
        # after every 'Preview': {(run name or None for all, file): text}
        self.edits: dict[tuple[str | None, str], str] = {}
        # which file of which run the reading panel is changing, if any
        self._editing: tuple[int, str] | None = None
        # the field waiting for a file to be clicked in the tree, if any
        self._pickers: list = []
        self._form_pickers: list = []   # the ones the recipe form owns
        self._take = None
        # the recipe form's motion field, while there is one
        self.motion: QComboBox | None = None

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
        session.project_changed.connect(self._on_project_changed)

        self._refresh_projects()
        self._refresh()

    # ------------------------------------------------------------------ ui

    def _head(self) -> QWidget:
        title = QLabel("<h2 style='margin:0'>Inputs</h2>")
        subtitle = QLabel("the deck a run is given · and the runs made out of it")
        subtitle.setStyleSheet("color:#8494a1; font-size:11px")

        head = QWidget()
        layout = QVBoxLayout(head)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(title)
        layout.addWidget(subtitle)
        return head

    def _toolbar(self) -> QVBoxLayout:
        """
        What is open, and the one deck that cannot be clicked open.

        A deck is opened by clicking it in Projects, on the left - which is
        where the decks are - so there is no 'Open…' here to do the same thing
        through a file dialog. A new deck is the exception: it is not anywhere
        to be clicked yet.
        """
        new = QPushButton("New deck")
        new.setToolTip("an empty &GLOBAL and &FORCE_EVAL to build on")
        new.clicked.connect(self.new_deck)

        self.label = _faint(NO_DECK)

        row = QHBoxLayout()
        row.addWidget(self.label, 1)
        row.addWidget(new)

        column = QVBoxLayout()
        column.setSpacing(2)
        column.addLayout(row)
        return column

    def _browser(self) -> QGroupBox:
        """
        The project, and its folders to open a deck out of.

        The same picker the Analysis tab puts on its left, off the same
        Session, and rooted at the project itself rather than at whichever
        subfolder is being read - so that a folder chosen for an analysis
        never leaves this tab looking at a corner of the project with no way
        back out. 'Whole project' is that way back.

        The tree shows files as well as folders, because here a file is the
        thing being reached for: click one and it opens, or goes into whatever
        field has been armed with '←'.
        """
        box = QGroupBox("Projects")

        self.projects = QComboBox()
        self.projects.setToolTip(
            "the project being worked on - the same one the Lab deck and the "
            "Analysis tab are on"
        )
        self.projects.currentIndexChanged.connect(self._on_project_chosen)

        # and which of that project's folders, for one whose work is in more
        # than one of them
        self.folders = FolderChooser()
        self.folders.chosen.connect(
            lambda folder: self.session.use(self.session.project, folder))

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
            "the project's folders; click a deck to open it, any other file "
            "to read it below"
        )
        self.tree.clicked.connect(self._on_tree_clicked)
        # a double click means the same thing: a file being reached for is
        # reached for the way the hand happens to do it
        self.tree.doubleClicked.connect(self._on_tree_double_clicked)

        self.everything = QCheckBox("every file")
        self.everything.setToolTip(
            "show what is not an input as well - the outputs, the structures, "
            "whatever else a run folder holds"
        )
        self.everything.stateChanged.connect(self._on_filter_changed)

        whole = QPushButton("Whole project")
        whole.setToolTip("work in the project folder itself again")
        whole.clicked.connect(self._use_project_folder)

        self.where = _faint("")

        bottom = QHBoxLayout()
        bottom.addWidget(self.everything)
        bottom.addStretch(1)
        bottom.addWidget(whole)

        layout = QVBoxLayout(box)
        layout.addWidget(self.projects)
        layout.addWidget(self.folders)
        layout.addWidget(self.tree, 1)
        layout.addLayout(bottom)
        layout.addWidget(self.where)
        return box

    def _left(self) -> QWidget:
        """Where the decks are, above what the open one says."""
        column = QSplitter(Qt.Vertical)
        column.addWidget(self._browser())
        column.addWidget(self._deck_panel())
        column.setStretchFactor(0, 3)
        column.setStretchFactor(1, 4)
        # the tree is now how a file is named anywhere in the tab, so it wants
        # enough of the column to find one in without scrolling first
        column.setSizes([380, 470])
        return column

    def _deck_panel(self) -> QWidget:
        """What the deck says, what goes with it, and its variables."""
        self.summary = _faint("Open a deck to see what it holds.")

        self.files = QListWidget()
        self.files.setMinimumHeight(120)
        self.files.setToolTip(
            "everything a run folder will hold: the deck, the files it "
            "includes, the launcher, and whatever is added here. Click one to "
            "read it."
        )
        self.files.currentItemChanged.connect(
            lambda item, _previous: self._show_file(item))

        add = QPushButton("Add…")
        add.setToolTip(
            "a file to copy into every run folder as it is: a topology, a set "
            "of pseudopotentials, the structure a single point starts on"
        )
        add.clicked.connect(self.add_files)
        pick = self._picker(self.add_file, "a file to copy into every run",
                            sticky=True)
        drop = QPushButton("Remove")
        drop.setToolTip(
            "take the file chosen above back off; the deck and what it "
            "includes stay, because they are the deck"
        )
        drop.clicked.connect(self.drop_file)

        buttons = QHBoxLayout()
        buttons.addWidget(add)
        buttons.addWidget(pick)
        buttons.addWidget(drop)
        buttons.addStretch(1)

        self.variables = QListWidget()
        self.variables.setMaximumHeight(84)
        self.variables.setSelectionMode(QAbstractItemView.SingleSelection)
        self.variables.itemDoubleClicked.connect(self._edit_variable)
        self.variables.setToolTip(
            "the @SET variables. Double-click one to change it - which is how "
            "a deck waiting on a launcher gets filled in"
        )

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("<b>The deck</b>"))
        layout.addWidget(self.summary)
        layout.addWidget(QLabel("What goes in every run folder"))
        layout.addWidget(self.files, 1)
        layout.addLayout(buttons)
        layout.addLayout(self._launcher())
        layout.addWidget(_line())
        layout.addWidget(QLabel("@SET variables"))
        layout.addWidget(self.variables)
        return panel

    def _launcher(self) -> QHBoxLayout:
        """The script that queues them, copied into every folder as it is."""
        self.script = QLineEdit()
        self.script.setPlaceholderText("no launch script")
        self.script.setToolTip(
            "copied into every run folder as it was written, with the queue's "
            "job name changed to the run's own"
        )
        self.script.textChanged.connect(lambda _text: self._refresh_files())

        pick = self._picker(lambda path: self.script.setText(str(path)),
                            "the launch script")
        browse = QPushButton("…")
        browse.setMaximumWidth(30)
        browse.clicked.connect(self.choose_script)

        row = QHBoxLayout()
        row.addWidget(QLabel("Launch script"))
        row.addWidget(self.script, 1)
        row.addWidget(pick)
        row.addWidget(browse)
        return row

    def _right(self) -> QWidget:
        """What the runs are, what they come to, and whatever is being read."""
        column = QSplitter(Qt.Vertical)
        column.addWidget(self._making())
        column.addWidget(self._preview())
        column.addWidget(self._reading())
        column.setStretchFactor(0, 3)
        column.setStretchFactor(1, 2)
        column.setStretchFactor(2, 3)
        # room for all three at once, rather than the form being something to
        # scroll through before anything can be asked for
        column.setSizes([430, 240, 380])
        return column

    def _making(self) -> QWidget:
        """
        The questions a set of runs is: what, from where, varying what. Each
        is a box that can be left alone.
        """
        self.recipe = QComboBox()
        for key in OFFERED:
            self.recipe.addItem(derive.RECIPES[key].label, key)
        self.recipe.setToolTip("what the runs are; 'Same deck' changes nothing")
        self.recipe.currentIndexChanged.connect(self._recipe_changed)

        self.recipe_note = _faint("")
        self.options = QFormLayout()
        self.option_widgets: dict = {}

        holder = QWidget()
        form = QVBoxLayout(holder)
        form.setContentsMargins(0, 0, 0, 0)
        form.addLayout(self.options)

        inside = QWidget()
        layout = QVBoxLayout(inside)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(QLabel("<b>Make the next runs</b>"))
        layout.addWidget(self.recipe)
        layout.addWidget(self.recipe_note)
        layout.addWidget(holder)
        layout.addWidget(self._varying())
        layout.addWidget(self._starting())
        layout.addStretch(1)

        # the boxes are forms and the panel is often narrow: scrolling keeps
        # 'Preview' reachable rather than pushing the runs off the bottom
        scroll = QScrollArea()
        scroll.setWidget(inside)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        self._recipe_changed()
        return scroll

    def _varying(self) -> QGroupBox:
        """
        What is different between the runs, one line each.

        Written out rather than picked from a menu: a series varies whatever
        this run happens to turn on, and no menu could hold all of those. Two
        lines can mean two different things, so which one is a button rather
        than a rule.
        """
        self.varies = QGroupBox("Vary something")
        self.varies.setCheckable(True)
        self.varies.setChecked(False)
        self.varies.setToolTip(
            "the same run several times over: a temperature ladder, a cutoff "
            "scan, a set of structures through the same protocol"
        )

        self.vary = _mono(QPlainTextEdit())
        self.vary.setPlaceholderText(SERIES_EXAMPLES)
        self.vary.setMaximumHeight(72)
        self.vary.setToolTip(
            "one per line: a path or a $VARIABLE, '=', then the values to "
            "try, comma separated."
        )
        self.counted = _faint("")

        self.nested = QRadioButton("nested")
        self.nested.setChecked(True)
        self.nested.setToolTip(
            "every combination of the lines, a folder deep each: three "
            "temperatures of two cutoffs is six runs"
        )
        self.together = QRadioButton("all in one run")
        self.together.setToolTip(
            "the first value of every line, then the second of every line: "
            "three runs, one folder each, everything changed in it. The lines "
            "need the same number of values."
        )
        self.layout_of = QButtonGroup(self.varies)
        self.layout_of.addButton(self.nested)
        self.layout_of.addButton(self.together)

        structures = QPushButton("Structures…")
        structures.setToolTip(
            "vary the system itself: the files are copied into the run "
            "folders and each deck is pointed at its own"
        )
        structures.clicked.connect(self.choose_structures)
        pick = self._picker(self._add_structure,
                            "one more system to run", sticky=True)

        how = QHBoxLayout()
        how.addWidget(QLabel("Several lines:"))
        how.addWidget(self.nested)
        how.addWidget(self.together)
        how.addStretch(1)

        bottom = QHBoxLayout()
        bottom.addWidget(structures)
        bottom.addWidget(pick)
        bottom.addWidget(self.counted, 1)

        layout = QVBoxLayout(self.varies)
        layout.addWidget(self.vary)
        layout.addLayout(how)
        layout.addLayout(bottom)

        self.varies.toggled.connect(self._count)
        self.vary.textChanged.connect(self._count)
        self.nested.toggled.connect(self._count)
        return self.varies

    def _starting(self) -> QGroupBox:
        """Where the runs start: a frame of a run that has already finished."""
        self.starts = QGroupBox("Start from a finished run")
        self.starts.setCheckable(True)
        self.starts.setChecked(False)
        self.starts.setToolTip(
            "the geometry a previous run ended at, written into the new "
            "folder and read by the new deck - dynamics into an optimisation, "
            "an optimisation into a single point"
        )
        self.starts.toggled.connect(self._count)

        self.from_run = QLineEdit()
        self.from_run.setPlaceholderText("the folder that run is in")
        self.from_run.setToolTip(
            "the finished run itself - its folder. What is in it is worked "
            "out the way the Analysis tab works a folder out: the trajectory "
            "the frames come from, and everything read with it - a CP2K "
            "'.cell', so an NpT run is carried on in the box it ended in, or "
            "the topology a '.dcd' means nothing without."
            "\n\nA single file can be given instead, below; then it is the "
            "only thing read."
        )
        self.from_run.textChanged.connect(self._say_what_is_read)
        self.run_picker = self._picker(self._use_run,
                                       "the finished run's folder", folders=True)
        browse = QPushButton("…")
        browse.setMaximumWidth(30)
        browse.clicked.connect(self.choose_source)

        where = QHBoxLayout()
        where.addWidget(self.from_run, 1)
        where.addWidget(self.run_picker)
        where.addWidget(browse)

        self.found = _faint("")

        self.from_file = QLineEdit()
        self.from_file.setPlaceholderText("whatever the folder turns out to hold")
        self.from_file.setToolTip(
            "the file the geometry is taken out of, when the folder holds "
            "more than one worth reading: a trajectory to take a frame of, or "
            "the single structure a single point starts on. What is taken is "
            "written into every run folder and the deck pointed at it."
            "\n\nWith a folder named above, this only says which of its files "
            "the frames come from - the rest of the run is still read with "
            "it. On its own, it is all that is read."
            "\n\nA file that is not a structure - a topology, a wavefunction "
            "- is not this: add it under 'What goes in every run folder' and "
            "it is copied in untouched."
        )
        file_pick = self._picker(lambda path: self.from_file.setText(str(path)),
                                 "the trajectory or structure to start from")
        file_browse = QPushButton("…")
        file_browse.setMaximumWidth(30)
        file_browse.clicked.connect(self.choose_source_file)

        out_of = QHBoxLayout()
        out_of.addWidget(self.from_file, 1)
        out_of.addWidget(file_pick)
        out_of.addWidget(file_browse)

        self.frames = QComboBox()
        for label, key in FRAMES:
            self.frames.addItem(label, key)
        self.frames.currentIndexChanged.connect(self._frames_changed)

        self.frame_number = QLineEdit()
        self.frame_number.setMaximumWidth(70)
        self.frame_number.setEnabled(False)
        self.frame_number.setToolTip(
            "which frame, counting from 0 and from the end when negative; "
            "how many of them for the average volume"
        )
        self.frame_number.textChanged.connect(self._count)

        picked = QHBoxLayout()
        picked.addWidget(self.frames, 1)
        picked.addWidget(self.frame_number)

        self.geometry_format = QComboBox()
        self.geometry_format.addItems(["xyz", "pdb"])
        self.geometry_format.setToolTip(
            "what the frame is written as in the run folder"
        )

        self.coord_key = QLineEdit()
        self.coord_key.setPlaceholderText(derive.PATHS["coord_file"])
        self.coord_key.setToolTip(
            "where the deck says which file its coordinates are in. A deck "
            "that reaches it through a variable takes '$PDBFILE' instead."
        )

        layout = QFormLayout(self.starts)
        layout.addRow("The finished run", where)
        layout.addRow("", self.found)
        layout.addRow("Frames out of", out_of)
        layout.addRow("Frame", picked)
        layout.addRow("Written as", self.geometry_format)
        layout.addRow("Read by", self.coord_key)
        return self.starts

    def _use_run(self, path: Path) -> None:
        """A run named by its folder, or by any file sitting in it."""
        self.from_run.setText(str(path if path.is_dir() else path.parent))

    def _say_what_is_read(self, _text=None) -> None:
        """
        What that folder turns out to hold, said while it is being chosen.

        The answer to what the folder is for, in the place the question is
        asked: a run is not only its trajectory, and a '.cell' listed here is
        the reason the folder is named rather than the file.
        """
        folder = self.from_run.text().strip()
        if not folder:
            self.found.setText("")
            return
        said = continuation.what_is_read(folder)
        self.found.setText(f"read as: {said}" if said
                           else "nothing there this library knows how to read")

    def _preview(self) -> QWidget:
        """What it would make: a folder each, and what goes in it."""
        preview = QPushButton("Preview")
        preview.setToolTip("work the runs out without writing anything")
        preview.clicked.connect(self.preview)
        self.write = QPushButton("Write runs…")
        self.write.setEnabled(False)
        self.write.clicked.connect(self.write_runs)

        # the step after writing them: onto the machine they are meant to run
        # on. Off until something has been written, because what is sent is
        # folders that exist rather than a preview.
        self.send = QPushButton("Send to cluster…")
        self.send.setEnabled(False)
        self.send.setToolTip(
            "send the folders that were just written up to a cluster, and - "
            "once they are there - hand them to its queue"
        )
        self.send.clicked.connect(self.send_runs)

        actions = QHBoxLayout()
        actions.addStretch(1)
        actions.addWidget(preview)
        actions.addWidget(self.write)
        actions.addWidget(self.send)

        self.made = QTreeWidget()
        self.made.setHeaderHidden(True)
        self.made.setMinimumHeight(90)
        self.made.setToolTip(
            "a folder each, and the files that would go in it; click one to "
            "read it below - none of it has been written yet"
        )
        self.made.currentItemChanged.connect(
            lambda item, _previous: self._show_made(item))

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(actions)
        layout.addWidget(QLabel("What it would make"))
        layout.addWidget(self.made, 1)
        return panel

    def _reading(self) -> QWidget:
        """
        The one panel that shows a file, wherever the file was clicked - and
        changes it, when the file is one that has not been written yet.

        The deck, a file in the project tree, a file of a run that has not
        been written yet - all the same question, so all one panel, and what
        is being read is said above it rather than guessed at.

        A file of a preview is the one kind that can be typed into. It is not
        on the disk: it is text this tab worked out and is holding, so
        changing it changes what will be written and nothing else. Anything
        that is on the disk is read-only here, because a reading panel is no
        place to edit somebody's files by accident.
        """
        self.viewing = _faint("nothing open")
        self.text = _mono(QPlainTextEdit())
        self.text.setReadOnly(True)
        self.text.setMinimumHeight(160)
        self.text.document().modificationChanged.connect(self._typed_into)

        self.changeable = _faint(LOCKED)

        self.keep = QPushButton("Apply")
        self.keep.setToolTip(
            "keep what is typed here for this run.\n\nThe file it came from "
            "is not touched: what changes is the copy that 'Write runs' will "
            "put in the run folder."
        )
        self.keep.clicked.connect(self.apply_edit)

        self.keep_everywhere = QPushButton("Apply to every run")
        self.keep_everywhere.setToolTip(
            "keep it for all the runs at once - the partition or the "
            "walltime of a launcher, changed once for forty runs.\n\nA launch "
            "script still gets its own job name in each folder."
        )
        self.keep_everywhere.clicked.connect(self.apply_edit_everywhere)

        self.revert = QPushButton("Revert")
        self.revert.setToolTip(
            "back to what the recipe made, throwing the changes to this file "
            "away"
        )
        self.revert.clicked.connect(self.revert_edit)

        for button in (self.keep, self.keep_everywhere, self.revert):
            button.setEnabled(False)

        buttons = QHBoxLayout()
        buttons.addWidget(self.changeable, 1)
        buttons.addWidget(self.keep)
        buttons.addWidget(self.keep_everywhere)
        buttons.addWidget(self.revert)

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("<b>The deck</b>, or whatever else was clicked"))
        layout.addWidget(self.viewing)
        layout.addWidget(self.text, 1)
        layout.addLayout(buttons)
        return panel

    # ------------------------------------------------------- naming a file

    def _picker(self, take, what: str, sticky: bool = False,
                folders: bool = False) -> QPushButton:
        """
        A button that says 'the next thing clicked in Projects goes here'.

        Every field that names a file has one. A file already in sight in the
        tree should not have to be found again in a file dialog, and a field
        that takes several - the systems to run, the files to copy in - stays
        armed so they can be clicked one after another.

        `folders` is for the fields that want a folder rather than a file -
        the finished run a continuation starts from. Those take a folder
        clicked in the tree, and a file clicked in one as the folder it is in,
        so that either hand movement reaches the same place.
        """
        button = QPushButton("←")
        button.setCheckable(True)
        button.setMaximumWidth(28)
        button.setToolTip(
            f"{what}: press this, then click or double-click the "
            f"{'folder' if folders else 'file'} in Projects, above"
            + ("; it stays on for several" if sticky else "")
        )
        button.toggled.connect(
            lambda on, b=button: self._aim(on, b, take, sticky, folders))
        self._pickers.append(button)
        return button

    def _aim(self, on: bool, button, take, sticky: bool,
             folders: bool = False) -> None:
        """Arm one picker, and only one; the tree click does the rest."""
        for other in self._pickers:
            if other is not button and other.isChecked():
                _quietly(other)

        self._take = (take, sticky, button, folders) if on else None
        if not on:
            return
        if not folders and not self.everything.isChecked():
            # the tree is filtered down to decks, and what is being asked for
            # is usually not one. A folder is shown whatever the filter says.
            self.everything.setChecked(True)
        self.session.message.emit(
            f"now click or double-click the "
            f"{'folder' if folders else 'file'} in Projects")

    def _wanted(self, path: Path) -> bool:
        """Whether what was clicked is the kind of thing the armed field takes."""
        if self._take is None:
            return False
        # a folder picker takes a file as well, as the folder it sits in: a
        # run is as often reached for by the trajectory that names it
        return path.exists() if self._take[3] else path.is_file()

    def _picked(self, path: Path) -> None:
        """Give the armed field what was clicked, and disarm it."""
        take, sticky, button, _folders = self._take
        take(path)
        if not sticky:
            _quietly(button)
            self._take = None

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

    def _on_project_changed(self, _folder) -> None:
        """Another project: another tree to look at, and its own blocks."""
        self._look()
        self._refresh_motion()

    def _on_project_chosen(self, _index: int) -> None:
        project = self.session.projects.get(self.projects.currentData())
        if project is not None and project.path is None:
            self.session.message.emit(
                f"{project.name} has no folder yet: give it one on the Lab deck"
            )
        self.session.use(project)

    def _look(self) -> None:
        """
        Root the tree at the project, and say which folder is being worked in.

        At the project itself, not at the folder in use: a subfolder chosen
        here or in the Analysis tab narrows where runs are written and where
        the file dialogs open, and it should not also take the rest of the
        project out of sight with no way back.

        Nothing is listed by us: the model reads a folder as it is opened, so
        a run folder written a minute ago is there without a refresh, and a
        project with thousands of runs costs nothing until it is expanded.
        """
        root = self._root() or self.session.project_dir

        self.folders.show_folders(self.session.project, self._root())
        self.model.setRootPath(str(root))
        self.tree.setRootIndex(self.model.index(str(root)))
        self.where.setText(f"working in: {self._inside()}")
        self.where.setToolTip(str(self.session.project_dir))

    def _root(self):
        """
        Which of the project's folders is being worked in.

        A project is in as many folders as its work is scattered over, and
        the tree shows the one what is being read sits under rather than
        always the main one.
        """
        project = self.session.project
        return None if project is None \
            else project.root_of(self.session.project_dir)

    def _inside(self) -> str:
        """Which folder is being worked in, said as shortly as it can be."""
        folder = self.session.project_dir
        root = self._root()
        if root is None:
            return folder.name or str(folder)
        try:
            inside = folder.relative_to(root)
        except ValueError:
            return str(folder)
        return "the project folder" if str(inside) == "." else str(inside)

    def _use_project_folder(self) -> None:
        """Back out of a subfolder, to the project folder it is under."""
        root = self._root()
        if root is not None:
            self.session.use(self.session.project, root)
        self._look()

    def _on_tree_clicked(self, index) -> None:
        """
        What a click in the tree means, in the order it can mean it.

        A field waiting on one wins, because it was armed on purpose - and a
        field waiting on a folder is why a folder is not only a folder here.
        Then a deck is one to open, and anything else is a file to read.

        With nothing armed a folder is a folder to open: expanding one is
        looking, not choosing, and it would be a poor tab that moved the
        window's folder - and with it the Analysis tab - every time somebody
        went looking for a deck.
        """
        path = Path(self.model.filePath(index))

        if self._wanted(path):
            self._picked(path)
            return
        if path.is_dir():
            return
        if path.suffix.lower() in DECK_FILES:
            self.load(path)
            return
        self._view_path(path)

    def _on_tree_double_clicked(self, index) -> None:
        """
        A double click is the same reach as a single one, on a folder as much
        as on a file.

        Qt sends the click of a double click first, so an armed field has
        usually been filled by the time this arrives - which is why taking a
        file is written to be worth doing twice. What must not happen is the
        second half of a double click being read as something else entirely,
        so nothing here falls through to opening or reading.
        """
        path = Path(self.model.filePath(index))
        if self._wanted(path):
            self._picked(path)

    def _on_filter_changed(self, _state) -> None:
        self.model.setNameFilters([] if self.everything.isChecked() else DECKS)

    def new_deck(self) -> None:
        self.deck = Input.new(project=self.session.project_dir.name or "project")
        self.source = None
        self.runs = []
        self.edits = {}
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
        # another deck is another set of runs; what was typed into the last
        # one was typed into files that no longer exist even as a preview
        self.edits = {}
        if self.deck.warnings:
            self.session.message.emit(self.deck.warnings[0])
        self._refresh()

    # ------------------------------------------------------------ showing

    def _refresh(self) -> None:
        self.variables.clear()
        # the preview goes, so the file the panel was changing goes with it
        self._editing = None
        self.made.clear()
        self.write.setEnabled(False)
        self._refresh_files()

        if self.deck is None:
            self.label.setText(NO_DECK)
            return

        self.label.setText(str(self.source) if self.source else "new deck")
        self.summary.setText(self.deck.describe())

        for name, value in self.deck.variables().items():
            self.variables.addItem(QListWidgetItem(f"{name} = {value}"))
        for name in self.deck.free_variables():
            self.variables.addItem(
                QListWidgetItem(f"{name} = ?   (never set in the deck)"))

        self._view_deck()

    def _refresh_files(self) -> None:
        """
        List what a run folder would hold: the deck's own files, then ours.

        Each item carries what it is, so that a click knows where to read it
        from and 'Remove' knows what it may take off - the deck and the files
        it includes are the deck, and are not ours to drop.
        """
        self.files.blockSignals(True)
        self.files.clear()

        if self.deck is not None:
            self.files.addItem(_item(f"{self.deck.main}   (the deck)",
                                     ("deck", self.deck.main)))
            for name in sorted(n for n in self.deck.files if n != self.deck.main):
                self.files.addItem(_item(f"{name}   (included)",
                                         ("include", name)))
            for warning in self.deck.warnings:
                self.files.addItem(_item(f"! {warning}", None))

        script = self.script.text().strip()
        if script:
            self.files.addItem(_item(f"{Path(script).name}   (the launcher)",
                                     ("script", script)))
        for extra in self.extras:
            self.files.addItem(_item(f"{extra.name}   (copied in)",
                                     ("extra", str(extra))))
        self.files.blockSignals(False)

    def _show_file(self, item) -> None:
        """Read whichever file of the run folder was chosen."""
        what = item.data(Qt.UserRole) if item is not None else None
        if what is None:
            return

        kind, name = what
        if kind == "deck" and self.deck is not None:
            self._view_deck()
        elif kind == "include" and self.deck is not None:
            self._view_text(name, self.deck.files[name].text())
        else:
            self._view_path(Path(name))

    def _view_deck(self) -> None:
        if self.deck is not None:
            self._view_text(str(self.source) if self.source else "new deck",
                            self.deck.text())

    def _view_text(self, what: str, text: str, editing=None) -> None:
        """
        Show a file, and say whether this one can be typed into.

        `editing` is (which run, which file of it) for a file of a preview,
        and None for anything that is on the disk. Whatever was being changed
        before is kept on the way past, so that clicking the next run to look
        at it is not a way of losing the line just typed.
        """
        self._commit()

        self.viewing.setText(what)
        self.text.setReadOnly(editing is None)
        self.text.setPlainText(text)
        self.text.document().setModified(False)

        self._editing = editing
        for button in (self.keep, self.keep_everywhere, self.revert):
            button.setEnabled(editing is not None)
        self.changeable.setText(CHANGEABLE if editing is not None else LOCKED)

    def _view_path(self, path: Path) -> None:
        """Show a file as it is on disk, whatever kind of file it is."""
        self._view_text(str(path), _read(path))

    # ------------------------------------------------------------ changing

    def _edit_variable(self, item: QListWidgetItem) -> None:
        """Fill in a variable - which is how a templated deck is completed."""
        if self.deck is None:
            return
        name = item.text().split("=", 1)[0].strip()

        current = self.deck.variables().get(name, "")
        value, ok = _ask(self, f"@SET {name}", "Value:", current)
        if not ok:
            return
        self.deck.set_variable(name, value)
        self.session.message.emit(f"@SET {name} {value}")
        self._refresh()

    def add_files(self) -> None:
        """Files to copy into every run folder, chosen from anywhere."""
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Files to copy into every run", str(self.session.project_dir),
            "All files (*)"
        )
        for path in paths:
            self.add_file(Path(path))

    def add_file(self, path: Path) -> None:
        """
        One more file to copy in, from the tree or from a dialog.

        A run folder is flat, so two files of the same name are one file. It
        is said here rather than found out afterwards in a run folder holding
        the wrong one of them.
        """
        path = Path(path)
        if path in self.extras:
            return

        taken = ([str(name) for name in (self.deck.files if self.deck else {})]
                 + [extra.name for extra in self.extras])
        if path.name in taken:
            QMessageBox.warning(
                self, "Add",
                f"{path.name} is already the name of a file in the run folder."
                f"\n\nA run folder holds one file of each name, and this one "
                f"would be written over it. Rename it first."
            )
            return

        self.extras.append(path)
        self.session.message.emit(f"{path.name} will be copied into every run")
        self._refresh_files()

    def drop_file(self) -> None:
        """Take back a file that was added, or the launcher."""
        what = self.files.currentItem() and self.files.currentItem().data(Qt.UserRole)
        if what is None:
            return

        kind, name = what
        if kind == "script":
            self.script.clear()          # which refreshes the list itself
        elif kind == "extra":
            self.extras = [p for p in self.extras if str(p) != name]
            self._refresh_files()
        else:
            self.session.message.emit(
                f"{name} is part of the deck; it goes where the deck goes")

    # -------------------------------------------------------------- making

    def _recipe_changed(self, *_args) -> None:
        """Build the form for whichever recipe is chosen, out of its options."""
        # the form is thrown away and built again, so the pickers that belong
        # to it go too - one left in the list would be a dead widget the next
        # arming walked into
        for button in self._form_pickers:
            if self._take is not None and self._take[2] is button:
                self._take = None
            if button in self._pickers:
                self._pickers.remove(button)
        self._form_pickers = []

        while self.options.count():
            item = self.options.takeAt(0)
            if item.widget():
                item.widget().setParent(None)
        self.option_widgets = {}
        self.motion = None          # gone with the form, until one is built

        recipe = derive.RECIPES.get(self.recipe.currentData())
        if recipe is None:
            return
        self.recipe_note.setText(recipe.description)

        for name, default in recipe.options.items():
            if name == "motion":
                self.options.addRow("motion from", self._motion_field())
                continue
            if isinstance(default, bool):
                widget = QCheckBox()
                widget.setChecked(default)
            else:
                widget = QLineEdit("" if default is None else str(default))
                if name == "name":
                    widget.setPlaceholderText(
                        "a folder to put them under; blank for none")
            self.option_widgets[name] = widget
            self.options.addRow(name.replace("_", " "), widget)

    def _motion_field(self) -> QWidget:
        """
        Where a run type's &MOTION comes from: a file of your own.

        A run type is not only GLOBAL/RUN_TYPE - a GEO_OPT moves by
        &MOTION/&GEO_OPT and an MD by &MOTION/&MD - so changing it leaves the
        deck needing a section it has not got. Left blank, the section is made
        empty and CP2K's own defaults apply, which the run's notes say.

        What is offered is whatever has been saved; nothing is shipped. A
        block naming an optimiser or a timestep is a choice about the
        calculation, and this tab has no business making it - so it is a file
        somebody wrote, which is also why any deck that already does the right
        thing can be pointed at instead.

        'Save…' is what makes one of those a block to be offered again: the
        file named here, or the &MOTION of the deck that is open, kept under a
        name in `~/.d2d/motion` - so a block set up once is still there the
        next time the window is opened, and 'Remove' is how it stops being.
        """
        box = QComboBox()
        box.setEditable(True)
        box.setToolTip(
            "the file the &MOTION comes from: one of your own blocks, or any "
            "deck that already does this run type - its &MOTION is taken "
            "across whole.\n\nBlank leaves the section empty, which means "
            "CP2K's defaults.\n\nWhat is listed is what has been saved, in "
            f"<project>/{MOTION_FOLDER} and ~/.d2d/{MOTION_FOLDER}."
        )
        box.lineEdit().setPlaceholderText("empty: CP2K's defaults")
        self.motion = box
        self._refresh_motion()

        pick = self._picker(lambda path: box.setEditText(str(path)),
                            "the motion block to use")
        self._form_pickers.append(pick)

        browse = QPushButton("…")
        browse.setMaximumWidth(30)
        browse.clicked.connect(lambda: self._choose_motion(box))

        keep = QPushButton("Save…")
        keep.setToolTip(
            "keep this block under a name, so it is offered here again the "
            "next time the window is opened.\n\nWhat is saved is the file "
            "named beside it - or, with nothing named, the &MOTION of the "
            "deck that is open, which is how the run set up by hand becomes a "
            "template."
        )
        keep.clicked.connect(self.save_motion)

        forget = QPushButton("Remove")
        forget.setToolTip(
            "take the saved block chosen here away. Only a saved one: a deck "
            "of your own that was pointed at is somebody's run, and is left "
            "where it is."
        )
        forget.clicked.connect(self.remove_motion)

        field = QWidget()
        row = QHBoxLayout(field)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(box, 1)
        row.addWidget(pick)
        row.addWidget(browse)
        row.addWidget(keep)
        row.addWidget(forget)

        self.option_widgets["motion"] = box
        return field

    def _refresh_motion(self, wanted: str | None = None) -> None:
        """
        Offer the blocks there are, staying on the one that was in use.

        Read off the disk each time rather than kept in a list: a block saved
        a moment ago, or one dropped into the folder by hand, is offered
        without the window being restarted.
        """
        box = getattr(self, "motion", None)
        if box is None:
            return
        if wanted is None:
            wanted = _chosen(box)

        box.blockSignals(True)
        box.clear()
        box.addItem("", None)                 # blank: CP2K's own defaults
        project = self.session.project.path if self.session.project else None
        for path in motion.offered(project):
            here = project is not None and path.parent == Path(project) / MOTION_FOLDER
            box.addItem(motion.name_of(path) + (HERE if here else ""), str(path))
        box.blockSignals(False)

        index = box.findData(wanted)
        if index >= 0:
            box.setCurrentIndex(index)
        else:
            box.setEditText(wanted or "")

    def _choose_motion(self, box: QComboBox) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "The motion block to use", str(self.session.project_dir),
            "CP2K input (*.inc *.inp *.restart);;All files (*)"
        )
        if path:
            box.setEditText(path)

    def save_motion(self) -> None:
        """
        Keep the block in front of somebody, under a name, for good.

        Out of the file named beside the field, or out of the open deck's own
        &MOTION when nothing is named - the two ways a block that is worth
        keeping comes to be in front of somebody in the first place.
        """
        if self.motion is None:                # a recipe with no motion field
            return

        source = _chosen(self.motion).strip()
        text = None
        if not source:
            text = motion.block_of(self.deck) if self.deck is not None else ""
            if not text:
                QMessageBox.information(
                    self, "Save",
                    "There is nothing to save: name a file beside the field, "
                    "or open a deck that has a &MOTION of its own."
                )
                return
        elif not Path(source).expanduser().is_file():
            QMessageBox.warning(self, "Save", f"{source} is not a file.")
            return

        offer = motion.name_of(source) if source else "motion"
        name, ok = _ask(self, "Save this motion block", "Call it:", offer)
        if not ok or not name.strip():
            return

        try:
            path = motion.save(name, source=source or None, text=text)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Save", str(exc))
            return

        self._refresh_motion(str(path))
        self.session.message.emit(f"{motion.name_of(path)} saved in {path.parent}")

    def remove_motion(self) -> None:
        """Take a saved block away - only ever one of the saved ones."""
        if self.motion is None:
            return

        chosen = _chosen(self.motion).strip()
        project = self.session.project.path if self.session.project else None
        if not chosen:
            return
        if not motion.kept(chosen, project):
            QMessageBox.information(
                self, "Remove",
                f"{chosen}\n\nis not one of the saved blocks - it is a file of "
                f"your own, and is left where it is. Save it under a name "
                f"first if it should be offered here."
            )
            return

        if QMessageBox.question(
            self, "Remove", f"Delete {chosen}?"
        ) != QMessageBox.Yes:
            return

        try:
            motion.remove(chosen)
        except OSError as exc:
            QMessageBox.warning(self, "Remove", str(exc))
            return

        self._refresh_motion("")
        self.session.message.emit(f"{Path(chosen).name} removed")

    def _options(self) -> dict:
        """What the recipe's form says, in the shape the recipe takes."""
        values = {}
        for name, widget in self.option_widgets.items():
            if isinstance(widget, QCheckBox):
                values[name] = widget.isChecked()
            elif isinstance(widget, QComboBox):
                values[name] = _chosen(widget)
            else:
                text = widget.text().strip()
                values[name] = text if text else (
                    None if name in UNSET else "")
        return values

    def _axes(self) -> list:
        """What varies, as the library's axes; nothing when the box is off."""
        if not self.varies.isChecked():
            return []
        return series.parse_axes(self.vary.toPlainText())

    def _starting_from(self) -> dict:
        """
        The 'start from' box as arguments for `plan`.

        The folder is the run and is what is read - the trajectory in it and
        whatever goes with it. A file named as well says only which of its
        files the frames come out of; named on its own, it is the whole of
        what there is to read.
        """
        if not self.starts.isChecked():
            return {}
        folder = self.from_run.text().strip()
        named = self.from_file.text().strip()
        if not folder and not named:
            return {}

        which = self.frames.currentData()
        said = self.frame_number.text().strip()
        if which == "number":
            which = said or "last"
        return {
            "start_from": folder or named,
            "positions": named if folder and named else None,
            "which": which,
            "n": self._frames_wanted(),
            "geometry_format": self.geometry_format.currentText(),
            "coord_key": self.coord_key.text().strip() or None,
        }

    def _frames_changed(self, *_args) -> None:
        """Only the two choices that take a number offer one."""
        which = self.frames.currentData()
        self.frame_number.setEnabled(which in ("number", "average"))
        self.frame_number.setPlaceholderText(
            "-1" if which == "number" else ("10" if which == "average" else ""))
        self._count()

    def _count(self, *_args) -> None:
        """Say how many runs the boxes come to, before anything is worked out."""
        axes = self._axes()
        together = self.together.isChecked()
        total = series.count(axes, together)
        said = series.describe(axes, together) if axes else ""

        frames = self._frames_wanted()
        if frames > 1:
            said = f"{total} × {frames} frames = {total * frames} runs"
        self.counted.setText(said)

    def _frames_wanted(self) -> int:
        """How many frames a continuation would start runs from."""
        if not self.starts.isChecked() or self.frames.currentData() != "average":
            return 1
        said = self.frame_number.text().strip()
        return int(said) if said.isdigit() else 1

    def choose_structures(self) -> None:
        """
        Vary the system itself: a line of files, and where the deck says which.

        The files are put in the box as an '@file' axis rather than kept in a
        list of their own, so that what varies is all in one place and can be
        read, edited and pasted somewhere else as text.
        """
        paths, _ = QFileDialog.getOpenFileNames(
            self, "The systems to run", str(self.session.project_dir),
            "Structures (*.pdb *.xyz *.cif *.mol2 *.psf);;All files (*)"
        )
        if not paths:
            return

        key, ok = _ask(self, "The systems to run",
                       "Where the deck says which file its system is in:",
                       self._system_key())
        if not ok or not key.strip():
            return

        line = f"@file {key.strip()} = " + ", ".join(paths)
        self.varies.setChecked(True)
        text = self.vary.toPlainText().rstrip()
        self.vary.setPlainText(f"{text}\n{line}" if text else line)

    def _add_structure(self, path: Path) -> None:
        """
        One more system, onto the '@file' line there already is.

        What the picker beside 'Structures…' does: click four structures in
        the tree and they line up as one axis, rather than four lines that
        would be varied against each other.

        A system already on the line is left where it is, so that the same
        file arriving twice - the two halves of a double click - is one
        system rather than the same run made twice.
        """
        lines = [line for line in self.vary.toPlainText().splitlines()
                 if line.strip()]
        for index, line in enumerate(lines):
            if not line.strip().lower().startswith("@file"):
                continue
            if str(path) in [value.strip()
                             for value in line.split("=", 1)[-1].split(",")]:
                return
            head = line.rstrip().rstrip(",")
            lines[index] = head + (" " if head.endswith("=") else ", ") \
                + str(path)
            break
        else:
            lines.append(f"@file {self._system_key()} = {path}")

        self.varies.setChecked(True)
        self.vary.setPlainText("\n".join(lines))

    def _system_key(self) -> str:
        """
        The deck's own way of saying where its system is, as a first offer.

        A templated deck keeps it in an @SET the launcher fills in, and that
        variable is the thing to vary; a deck that spells it out has the
        keyword instead.
        """
        for name in (self.deck.variables() if self.deck else {}):
            if any(wanted in name.upper() for wanted in SYSTEM_VARIABLES):
                return f"${name}"
        return derive.PATHS["coord_file"]

    def choose_source(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "The run to carry on from", str(self.session.project_dir))
        if folder:
            self.from_run.setText(folder)
            self.starts.setChecked(True)

    def choose_source_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "The file the geometry comes out of",
            self.from_run.text().strip() or str(self.session.project_dir),
            "Structures (*.xyz *.pdb *.ent *.mol2 *.dcd);;All files (*)"
        )
        if path:
            self.from_file.setText(path)
            self.starts.setChecked(True)

    def choose_script(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "The script that queues a run", str(self.session.project_dir),
            "Scripts (*.sh *.bash *.slurm *.job *.pbs *.sbatch);;All files (*)"
        )
        if path:
            self.script.setText(path)

    def preview(self) -> None:
        """
        Work the runs out and show them; nothing is written.

        The runs are made again from the form each time, so anything typed
        into the last preview would go with them - `_apply_edits` puts it back
        once they are made.
        """
        if self.deck is None:
            QMessageBox.information(self, "Preview", "Open a deck first.")
            return

        self._commit()          # what is in the panel belongs to the old runs
        self._editing = None

        try:
            self.runs = series.plan(
                self.deck,
                recipe=self.recipe.currentData(),
                options=self._options(),
                vary=self._axes(),
                together=self.together.isChecked(),
                copy=[str(path) for path in self.extras],
                script=self.script.text().strip() or None,
                **self._starting_from(),
            )
        except (InputError, LookupError, ValueError, OSError, TypeError) as exc:
            QMessageBox.warning(self, "Preview", str(exc))
            return

        self._apply_edits()
        self._show_runs()
        self.write.setEnabled(bool(self.runs))
        self.session.message.emit(
            f"{len(self.runs)} run(s) ready to write" if self.runs
            else "that made nothing")

    def _show_runs(self) -> None:
        """
        The runs as folders with their files under them.

        The files as well as the folders, because what a run holds is half of
        whether it is right - a structure that was not copied in, a launcher
        under the wrong name - and each of them can be read before any of it
        is written.
        """
        self.made.blockSignals(True)
        self.made.clear()

        for row, run in enumerate(self.runs):
            folder = QTreeWidgetItem([f"{run.name or '.'}/"])
            folder.setData(0, Qt.UserRole, (row, None))
            folder.setToolTip(0, "\n".join(
                ["what was done:"] + [f"   {change}" for change in run.changes]))

            for name in run.contents():
                item = QTreeWidgetItem([self._shown_as(row, name)])
                item.setData(0, Qt.UserRole, (row, name))
                item.setToolTip(0, self._note_of(run, name))
                folder.addChild(item)

            for note in run.notes:
                item = QTreeWidgetItem([f"! {note}"])
                item.setForeground(0, Qt.darkYellow)
                folder.addChild(item)
            if run.notes:
                folder.setForeground(0, Qt.darkYellow)

            self.made.addTopLevelItem(folder)

        self.made.blockSignals(False)
        if self.runs:
            first = self.made.topLevelItem(0)
            first.setExpanded(True)
            self.made.setCurrentItem(first)

    def _note_of(self, run, name: str) -> str:
        """What one file of a run folder is, for a hover over it."""
        if name == run.deck.main:
            return "the deck"
        if name in run.deck.files:
            return "included by the deck"
        for attachment in run.attachments:
            if attachment.name == name:
                return attachment.note or "copied in"
        return ""

    def _show_made(self, item) -> None:
        """
        Read a file of a run that has not been written yet - and change it.

        Nothing here is on the disk, so the panel is opened for typing: see
        `_reading`. The folder itself stands for its deck, which is the file
        somebody means by clicking a run.
        """
        what = item.data(0, Qt.UserRole) if item is not None else None
        if what is None:
            return

        row, name = what
        if not 0 <= row < len(self.runs):
            return
        run = self.runs[row]
        name = name or run.deck.main
        self._view_text(f"{run.name or '.'}/{name}",
                        self._contents_of(run, name), editing=(row, name))

    def _contents_of(self, run, name: str) -> str:
        """
        What one file of a run would say, worked out rather than read.

        The deck and its includes are held as text already; an attachment is
        either text worked out here - a frame, a renamed launcher - or a file
        somewhere else that would be copied, and is read from there.
        """
        if name == run.deck.main:
            return run.deck.text()
        if name in run.deck.files:
            return run.deck.files[name].text()

        for attachment in run.attachments:
            if attachment.name != name:
                continue
            if attachment.text is not None:
                return attachment.text
            if attachment.source is not None:
                return _read(Path(attachment.source))
        return ""

    # ------------------------------------------- changing one before it lands

    def _typed_into(self, changed: bool) -> None:
        """Say, while it is being typed, that this is not kept yet."""
        if self._editing is not None:
            self.changeable.setText(CHANGED if changed else CHANGEABLE)

    def apply_edit(self) -> None:
        """Keep what is in the panel, for the run it was opened from."""
        self._commit(force=True)

    def apply_edit_everywhere(self) -> None:
        """
        Keep it for every run - the reason this is worth having.

        A launch script is the same file in forty folders, and a partition or
        a walltime that is wrong is wrong in all of them. Changed here it is
        changed in all of them at once, and each folder still gets its own job
        name, because that is the one line the launcher was never the same in.
        """
        if self._editing is None:
            return
        row, name = self._editing
        self._remember(row, name, self.text.toPlainText(), everywhere=True)

    def revert_edit(self) -> None:
        """
        This file back to what the recipe made.

        Its own change first, and the one made to every run only when it has
        none of its own - so reverting one run does not quietly undo the
        walltime for the other thirty-nine.
        """
        if self._editing is None or not self.runs:
            return
        row, name = self._editing
        run = self.runs[row]

        if self.edits.pop((run.name, name), None) is not None:
            said = f"{name} back to what the recipe made"
        elif self.edits.pop((None, name), None) is not None:
            said = f"{name} back to what the recipe made, in every run"
        else:
            return

        # nothing in the panel is worth keeping now, and the runs are about to
        # be worked out again from what is left
        self.text.document().setModified(False)
        self._editing = None

        self.preview()
        self._select_made(row, name)
        self.session.message.emit(said)

    def _commit(self, force: bool = False) -> None:
        """
        Keep whatever was typed, before the panel is left or replaced.

        Typing into a preview and clicking the next run to compare them is one
        movement, and the change should survive it. Nothing on the disk is
        touched by this, which is what makes doing it without being asked all
        right.
        """
        if self._editing is None:
            return
        if not force and not self.text.document().isModified():
            return
        row, name = self._editing
        self._remember(row, name, self.text.toPlainText())

    def _remember(self, row: int, name: str, text: str,
                  everywhere: bool = False) -> None:
        """
        Keep a change against the file it was made to, and put it in the runs.

        Kept by name rather than by run object, so that 'Preview' - which
        works every run out again from the form - does not throw away a
        launcher that was already fixed up. `_apply_edits` puts them back.
        """
        if not 0 <= row < len(self.runs):
            return
        run = self.runs[row]

        targets = self.runs if everywhere else [run]
        if not any([self._put(target, name, text, everywhere=everywhere)
                    for target in targets]):
            QMessageBox.warning(
                self, "Apply",
                f"{name} is no longer one of the files these runs hold, so "
                f"what was typed was not kept. Press 'Preview' and try again."
            )
            return

        if everywhere:
            # one text for all of them: the changes made run by run are gone,
            # because this is now what the file says everywhere
            self.edits = {where: kept for where, kept in self.edits.items()
                          if where[1] != name}
        self.edits[(None if everywhere else run.name, name)] = text

        self.text.document().setModified(False)
        self.changeable.setText(CHANGEABLE)
        self._mark_edits()
        self.session.message.emit(
            f"{name} changed in {'every run' if everywhere else run.name or '.'}"
            f" - only in what will be written")

    def _apply_edits(self) -> None:
        """
        Put the changes back into runs that have just been worked out again.

        Every run first, then the ones made to a run of their own, so that a
        run somebody went into by hand keeps what they did to it.
        """
        for run in self.runs:
            for (where, name), text in sorted(
                    self.edits.items(), key=lambda kept: kept[0][0] is not None):
                if where is None or where == run.name:
                    self._put(run, name, text, everywhere=where is None)

    def _put(self, run, name: str, text: str, everywhere: bool = False) -> bool:
        """
        One file of one run, as it will be written rather than as it was read.

        A file of the deck is read back into the deck, because a deck is a
        tree and not text by the time it is written - and the reading is
        forgiving and gives back what it was handed, so half a section typed
        in the middle of a change is still what lands in the folder. Anything
        else is an attachment, and one that was going to be copied from
        somewhere becomes one that is written out of this text instead -
        keeping the bits it would have been copied with, so a launcher that
        was executable still is.
        """
        said = f"{name} changed by hand"
        if name in run.deck.files:
            parsed = Input.from_text(text, name=name, follow_includes=False)
            run.deck.files[name] = parsed.files[name]
            if said not in run.changes:      # applied twice is still one change
                run.changes.append(said)
            return True

        for index, attachment in enumerate(run.attachments):
            if attachment.name != name:
                continue

            body = text
            if everywhere and name == self._script_name() and run.name:
                # the one line a launcher was never the same in: put this
                # run's job name back into the text taken from another
                body, _ = launch.rename(text, derive.job_name(run.name))

            run.attachments[index] = replace(
                attachment,
                source=None,
                text=body,
                mode=attachment.mode if attachment.mode is not None
                else _mode_of(attachment.source),
                note=f"{attachment.note}, changed by hand"
                if attachment.note and "changed by hand" not in attachment.note
                else attachment.note or "changed by hand",
            )
            if said not in run.changes:
                run.changes.append(said)
            return True
        return False

    def _edited(self, row: int, name: str) -> bool:
        """Whether this file of this run is one that was typed into."""
        if (None, name) in self.edits:
            return True
        if not 0 <= row < len(self.runs):
            return False
        return (self.runs[row].name, name) in self.edits

    def _shown_as(self, row: int, name: str) -> str:
        """A file of a preview, said with whether it was changed by hand."""
        return name + (EDITED if self._edited(row, name) else "")

    def _mark_edits(self) -> None:
        """
        Say in the tree which files were changed, without building it again.

        Built again it would fold every run back up and let go of what was
        being looked at, which is a poor answer to somebody typing one line.
        """
        for row in range(self.made.topLevelItemCount()):
            folder = self.made.topLevelItem(row)
            for index in range(folder.childCount()):
                item = folder.child(index)
                what = item.data(0, Qt.UserRole)
                if what is None or what[1] is None:
                    continue
                item.setText(0, self._shown_as(*what))

    def _select_made(self, row: int, name: str) -> None:
        """Come back to one file of one run, after the tree was built again."""
        folder = self.made.topLevelItem(row)
        if folder is None:
            return
        folder.setExpanded(True)
        for index in range(folder.childCount()):
            item = folder.child(index)
            what = item.data(0, Qt.UserRole)
            if what is not None and what[1] == name:
                self.made.setCurrentItem(item)
                return
        self.made.setCurrentItem(folder)

    def _script_name(self) -> str:
        """What the launch script is called in a run folder, if there is one."""
        script = self.script.text().strip()
        return Path(script).name if script else ""

    def write_runs(self) -> None:
        """
        Write each run into a folder of its own, includes and all.

        Whatever is in the reading panel is kept first: a line typed into a
        launcher and then written without pressing 'Apply' should be the line
        that lands in the folder, not the one somebody meant to replace.
        """
        self._commit()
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

        self.written_into = Path(folder)
        self.written_runs = [run.name for run in self.runs]
        self.send.setEnabled(True)

        # the next step, said where the last one finished: a set of runs is
        # written in order to be run, and the machine it runs on is not this
        # one. The button is now live and is now the default, so the pipeline
        # carries on where the eye already is.
        self.send.setDefault(True)
        self.send.setFocus()

        self.session.message.emit(
            f"wrote {len(self.runs)} run(s), {len(written)} files, into "
            f"{folder} — 'Send to cluster…' puts them on a machine")
        QMessageBox.information(
            self, "Written",
            f"{len(self.runs)} run folder(s), {len(written)} files:\n\n  "
            + "\n  ".join(run.name or "." for run in self.runs[:12])
            + ("\n  …" if len(self.runs) > 12 else "")
            + "\n\nThey are ready to run. 'Send to cluster…' puts them on a "
              "machine and, once they are there, hands them to its queue."
        )

    def send_runs(self) -> None:
        """
        Send what was written up to a cluster, and queue it there.

        Only what was written: the folder 'Write runs' landed in and the run
        names it made. A form that has been changed since then describes runs
        that are not on the disk, and sending those would be sending
        something nobody has looked at.
        """
        if self.written_into is None:
            QMessageBox.information(
                self, "Send to cluster",
                "Write the runs first: what is sent is the folders on the "
                "disk, not the preview."
            )
            return

        project = self.session.project
        if project is None:
            QMessageBox.information(
                self, "Send to cluster",
                "Choose a project first. The cluster folder, the launch "
                "script and the submit command are kept with it, so the next "
                "batch of runs is one button."
            )
            return

        dialog = SendDialog(
            self.session, project, self.written_into, self.written_runs,
            script=Path(self.script.text().strip()).name
            if self.script.text().strip() else "",
            parent=self,
        )
        dialog.exec_()
        dialog.deleteLater()


def _ask(parent, title: str, label: str, value: str):
    from PyQt5.QtWidgets import QInputDialog
    return QInputDialog.getText(parent, title, label, text=value)


def _item(text: str, what) -> QListWidgetItem:
    """A row that remembers what it stands for."""
    item = QListWidgetItem(text)
    item.setData(Qt.UserRole, what)
    return item


def _chosen(box: QComboBox) -> str:
    """
    What an editable combo of files says, as a path.

    An entry that was offered is shown by its name and carries where it came
    from; anything typed or dropped in is a path already.
    """
    text = box.currentText().strip()
    index = box.findText(text)
    where = box.itemData(index) if index >= 0 else None
    return str(where) if where else text


def _mode_of(source) -> int | None:
    """The bits a file would have been copied with, for one written instead."""
    if source is None:
        return None
    try:
        return Path(source).stat().st_mode & 0o777
    except OSError:
        return None


def _quietly(button) -> None:
    """Let a picker go without it thinking it was pressed."""
    button.blockSignals(True)
    button.setChecked(False)
    button.blockSignals(False)


def _read(path: Path) -> str:
    """
    A file as text, or a line saying why it is not shown.

    A run folder holds wavefunctions and trajectories as well as decks, and a
    panel that tried to print one of those would hang the window rather than
    tell anybody anything.
    """
    try:
        size = path.stat().st_size
        if size > MOST:
            return f"{path.name} is {size:,} bytes - too big to show here"
        return path.read_text(errors="replace")
    except OSError as exc:
        return str(exc)


def _line() -> QFrame:
    rule = QFrame()
    rule.setFrameShape(QFrame.HLine)
    rule.setStyleSheet("color:#2a3441")
    return rule
