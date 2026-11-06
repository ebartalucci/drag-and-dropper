"""
Inputs: the deck a run is given, and the runs made out of it.

The deck is called the *main template* everywhere the window says it out
loud - it is the one file every run made here is a copy of, and 'deck' was a
word only this code used. Below the surface it is still `deck`, because that
is what `d2d.inputs` calls it; the naming stops at the widgets.

The other end of the window from Analysis. That reads what a run produced;
this writes what the next ones are asked to do - open the deck a run used,
say what should be different about each of them, and write them out.

    the template   clicked in Projects, on the left: an .inp, its .inc files
                   followed - or a 'lammps.in' and the files it includes.
                   Or 'New template', for an empty one. It is bold in the
                   tree once it is open, said again at the top of the tab,
                   and replacing it is asked about rather than done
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

More than one code
------------------
'Code' at the top says whose deck is open. It is a CP2K deck, a LAMMPS script
or a GROMACS '.mdp', and it is set by clicking one rather than by choosing it
first: a 'lammps.in' clicked while the tab is on CP2K switches the tab and
opens, which is the answer to 'why is this greyed out' being asked before it
has been.

They are the same tab because they are the same work. A series over a
temperature, the files that go in every folder, the launcher, writing them and
sending them to a machine are one pipeline whichever code runs at the end of
it; only what a deck is and where a run starts differ, and those live on the
`Code` in `inputs.codes` rather than in branches here. What changes with the
code is what the form says::

    CP2K     @SET variables       a frame of a finished run, as an .xyz
             MOTION/MD/...        the &MOTION blocks kept under a name
    LAMMPS   variables            the system that run wrote, as its data file
             fix[2], $temp        the included blocks kept under a name
    GROMACS  define, and what     the .gro it ended on and the .cpt beside it
             is still waiting     the .mdp blocks kept under a name
             ref_t, nsteps

GROMACS is the one whose deck names no system - grompp does, in the launch
script - so the rows that ask where to write one are not shown at all, a
continuation says which 'grompp -c' line has to pick the file up, and a '.top'
added to the run folder brings the '.itp's it includes with it.

Lines a copy should not keep
----------------------------
Under the launch script is a button per `codes.Code.fixes` - none for a code
that has none, two for CP2K:

    Comment out fill_template   the launcher seds a template into the deck it
                                runs, and these folders already hold the
                                finished deck
    Comment out &EXT_RESTART    the deck carries a run on off a '.restart'
                                that is not here; a new run made out of the
                                same deck is not that run

They stay pressed, because the runs are worked out again from this form on
every 'Preview', and the lines are commented rather than cut so that what was
turned off can be read - and turned back on - in the folder it lands in. The
deck and the script on the disk are not touched, as with everything else here.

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
rsync-over-ssh the Lab deck brings data down with, pointed the other way.

The button is live whether or not this session wrote anything. Runs written
here go up as they were written, so what is sent is what was previewed; with
nothing written, it asks which folder, and every folder inside the one chosen
is a run - a folder with none inside it being a single run and sent as itself.
That is the whole of what is worked out from the disk. Which of them really go
up is ticked in the send window, and the launch script is named there rather
than looked for: a batch written last week and never sent, because a key had
expired or the machine was down, is sent by pointing at it.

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
from PyQt5.QtGui import QFont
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

from ..inputs import codes, derive, launch, series
from ..inputs.errors import InputError
from .send_dialog import SendDialog
from .session import Session
from .widgets import FolderChooser

NOTHING = "(none)"      # the same 'no project' entry the Analysis tab offers

# what the tab says it is holding when it is holding nothing, which is also
# where a main template comes from
NO_TEMPLATE = "no main template yet"

# how one is chosen, said under the name of the one that is open rather than
# hidden in a tooltip: 'how did this file become the template' was the
# question this tab was leaving somebody to work out for themselves
HOW = ("click an input file in Projects, on the left, to open it as the "
       "main template")

# what goes with the template that is open and what does not - said whenever
# one is about to be replaced, so that 'yes' is answered knowing what it costs
GOES = ("The runs previewed off it go, with whatever was typed into them. "
        "The launch script, the files added here and what varies all stay.")
KEPT = "The launch script, the files added here and what varies all stay."

# how the open main template is marked in the tree it was clicked in
MARK = "   ← main template"

# how much of a file the reading panel will show. Past this it is a
# trajectory or a wavefunction, and printing it would only hang the window.
MOST = 400_000

# which frame a continuation starts from: what it is called, and what to pass
FRAMES = [
    ("the last frame", "last"),
    ("the first frame", "first"),
    ("a frame number…", "number"),
    ("frames at the average volume", "average"),
]

# the options that mean 'leave whatever the deck says' when the box is empty
UNSET = ("max_iter", "steps", "timestep")

# how a block of the project's own is told from one that follows you between
# projects, in a menu that offers both
HERE = "  (this project)"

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


class _Files(QFileSystemModel):
    """
    The project's files, with the main template marked among them.

    The template is chosen by clicking a file here, so this is where somebody
    looks to find out which file that was: it is bold and it says so, in the
    tree the click happened in, rather than only as a path at the top of the
    tab that reads like every other line of the tab.

    Nothing else about the model changes - a name is still a name to
    `filePath`, so a click on a marked file is a click on that file.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.main: Path | None = None

    def show_main(self, path: Path | None) -> None:
        """
        Mark this file, and unmark whichever was marked before.

        Absolute, because `filePath` is: a template opened by a path relative
        to where the window was started is the same file as the one in the
        tree, and would otherwise be marked nowhere.
        """
        path = None if path is None else Path(path).absolute()
        if path == self.main:
            return
        self.main = path
        # the rows are the same; how two of them look is not
        self.layoutChanged.emit()

    def _is_main(self, index) -> bool:
        return (self.main is not None and index.column() == 0
                and Path(self.filePath(index)) == self.main)

    def data(self, index, role=Qt.DisplayRole):
        if self._is_main(index):
            if role == Qt.DisplayRole:
                return f"{super().data(index, role)}{MARK}"
            if role == Qt.FontRole:
                font = super().data(index, role) or QFont()
                font.setBold(True)
                return font
        return super().data(index, role)


class InputsTab(QWidget):
    """Open a main template, change it, make the next runs out of it."""

    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.session = session
        # whose deck is open. Set by clicking one far more often than by the
        # menu, and everything the form says about a deck comes off it.
        self.code = codes.get(codes.DEFAULT)
        self.deck = None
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
        # the recipe form's saved-block field, while there is one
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
        subtitle = QLabel(
            "the main template a run is given · and the runs made out of it")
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
        Whose main template is open, which one it is, and how it got chosen.

        The template is opened by clicking a file in Projects, on the left -
        which is where the inputs are - so there is no 'Open…' here to do the
        same thing through a file dialog. A new one is the exception: it is
        not anywhere to be clicked yet, so it is the one thing the code menu
        has to be set for first.

        Which file it is is said in the tab's own words rather than as a path
        in a faint line, and the line under it says how it is chosen whether
        or not one is open. Both are here because 'which file is every run a
        copy of' and 'how do I change it' were being answered by clicking
        around until something changed.

        The menu is otherwise something to read rather than something to use.
        Clicking a 'lammps.in' sets it, because what somebody clicked is a
        better answer to 'which code' than what they chose a minute ago.
        """
        self.codes = QComboBox()
        for code in codes.CODES.values():
            self.codes.addItem(code.label, code.key)
        self.codes.setCurrentIndex(max(self.codes.findData(self.code.key), 0))
        self.codes.setToolTip(
            "which code's inputs these are. Clicking an input file in "
            "Projects sets it; choosing it here is for 'New template', and "
            "for what the form offers before one is open."
        )
        self.codes.currentIndexChanged.connect(self._code_chosen)

        new = QPushButton("New template")
        new.setToolTip(
            "start from an empty one of this code's inputs instead of from a "
            "file. It becomes the main template, so it is asked about like "
            "any other change of one."
        )
        new.clicked.connect(self.start_new)

        self.label = QLabel(NO_TEMPLATE)
        self.label.setTextFormat(Qt.RichText)

        row = QHBoxLayout()
        row.addWidget(QLabel("Code"))
        row.addWidget(self.codes)
        row.addSpacing(8)
        row.addWidget(QLabel("<b>Main template:</b>"))
        row.addWidget(self.label, 1)
        row.addWidget(new)

        column = QVBoxLayout()
        column.setSpacing(2)
        column.addLayout(row)
        column.addWidget(_faint(HOW))
        return column

    def _browser(self) -> QGroupBox:
        """
        The project, and its folders to open a main template out of.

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

        self.model = _Files()
        self.model.setFilter(QDir.AllDirs | QDir.Files | QDir.NoDotAndDotDot)
        # every code's inputs, not only the one the menu is on: a template is
        # opened by clicking it, and a file that had to be found before it
        # could be clicked would be a file nobody found
        self.model.setNameFilters(codes.patterns())
        self.model.setNameFilterDisables(False)   # hide them, do not grey them

        self.tree = QTreeView()
        self.tree.setModel(self.model)
        for column in (1, 2, 3):
            self.tree.hideColumn(column)
        self.tree.setHeaderHidden(True)
        self.tree.setMinimumHeight(140)
        self.tree.setToolTip(
            "the project's folders; click an input file to make it the main "
            "template - the one in bold - and any other file to read it "
            "below.\n\nReplacing the main template is asked about first."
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
        """Where the inputs are, above what the open template says."""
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
        """What the main template says, what goes with it, its variables."""
        self.summary = _faint(
            "no main template yet - click an input file in Projects, above, "
            "to see what it holds.")

        self.files = QListWidget()
        self.files.setMinimumHeight(120)
        self.files.setToolTip(
            "everything a run folder will hold: the main template, the files "
            "it includes, the launcher, and whatever is added here. Click one "
            "to read it."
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
            "take the file chosen above back off; the main template and what "
            "it includes stay, because they are the template"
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
        self.variables_label = QLabel(self.code.variables_called)
        self.variables.setToolTip(
            f"the {self.code.variables_called}. Double-click one to change it "
            f"- which is how a template waiting on a launcher gets filled in"
        )

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("<b>The main template</b>"))
        layout.addWidget(self.summary)
        layout.addWidget(QLabel("What goes in every run folder"))
        layout.addWidget(self.files, 1)
        layout.addLayout(buttons)
        layout.addLayout(self._launcher())
        layout.addWidget(self._fixes())
        layout.addWidget(_line())
        layout.addWidget(self.variables_label)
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
        # the launcher is half of a templated deck - it is where '${myfile}'
        # gets its value - so changing it changes the variables list too
        self.script.textChanged.connect(lambda _text: self._launcher_changed())

        pick = self._picker(lambda path: self.script.setText(str(path)),
                            "the launch script")
        browse = QPushButton("…")
        browse.setMaximumWidth(30)
        browse.setProperty("compact", True)   # a glyph, not a word
        browse.clicked.connect(self.choose_script)

        row = QHBoxLayout()
        row.addWidget(QLabel("Launch script"))
        row.addWidget(self.script, 1)
        row.addWidget(pick)
        row.addWidget(browse)
        return row

    def _fixes(self) -> QWidget:
        """
        The lines this copy of somebody's run should not keep, a button each.

        Left in rather than taken out by a rule: a deck and a launcher written
        for one folder carry a little of that folder with them - a sed that
        fills a template in, a section that restarts off a file which is not
        here - and whether those are in the way is something only the person
        making the runs knows. Which lines they could be is the code's, out of
        `codes.Code.fixes`, so this builds whatever the open code has and
        knows nothing about any of them.

        They are pressed rather than typed, and they stay pressed: the runs
        are worked out again from this form on every 'Preview', and a button
        that only did it once would be undone by the next one.
        """
        self.fixes = QWidget()
        self.fix_buttons: list = []

        layout = QVBoxLayout(self.fixes)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self._refresh_fixes()
        return self.fixes

    def _refresh_fixes(self) -> None:
        """The buttons of whichever code is open, the last code's gone."""
        layout = self.fixes.layout()
        while layout.count():
            widget = layout.takeAt(0).widget()
            if widget is not None:
                widget.deleteLater()
        self.fix_buttons = []

        for fix in self.code.fixes:
            # '&' is Qt's mnemonic marker, and a CP2K section is named with
            # one: '&EXT_RESTART' would come out as '_EXT_RESTART' with the E
            # underlined. Doubled here rather than in `codes`, where the label
            # is the name of the thing rather than something for a widget.
            button = QPushButton(fix.label.replace("&", "&&"))
            button.setCheckable(True)
            button.setToolTip(fix.hint)
            button.toggled.connect(self._fix_toggled)
            layout.addWidget(button)
            self.fix_buttons.append((fix, button))
        self.fixes.setVisible(bool(self.code.fixes))

    def _fix_toggled(self, _on: bool) -> None:
        """Show it: the runs are cheap to work out, and this is about them."""
        if self.runs:
            self.preview()

    def _fixes_wanted(self) -> list:
        """The fixes whose buttons are down, for the runs about to be made."""
        return [fix for fix, button in self.fix_buttons if button.isChecked()]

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
        self.recipe.setToolTip("what the runs are; the first changes nothing")
        self._refresh_recipes()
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
        self.vary.setPlaceholderText(self.code.series_examples)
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
            "folders and each run's template is pointed at its own"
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
        self.starts.setToolTip(self.code.start_hint)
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
        browse.setProperty("compact", True)   # a glyph, not a word
        browse.clicked.connect(self.choose_source)

        where = QHBoxLayout()
        where.addWidget(self.from_run, 1)
        where.addWidget(self.run_picker)
        where.addWidget(browse)

        self.found = _faint("")

        self.from_file = QLineEdit()
        self.from_file.setPlaceholderText("whatever the folder turns out to hold")
        self.from_file.setToolTip(self.code.start_file_hint)
        file_pick = self._picker(lambda path: self.from_file.setText(str(path)),
                                 "the file to start from")
        file_browse = QPushButton("…")
        file_browse.setMaximumWidth(30)
        file_browse.setProperty("compact", True)   # a glyph, not a word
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
        self.coord_key.setPlaceholderText(self.code.coord_key())
        self.coord_key.setToolTip(
            "where the main template says which file its system is in. A "
            "template that reaches it through a variable takes '$PDBFILE' - "
            "or, in a LAMMPS script, '$myfile' - instead."
        )

        # kept, because which of these rows the form asks depends on the code:
        # a LAMMPS run is carried on from the whole system its last run wrote,
        # so there is no frame to pick and no format to write it in
        self.start_label = QLabel(self.code.start_label)
        self.frames_label = QLabel("Frame")
        self.written_as_label = QLabel("Written as")
        self.read_by_label = QLabel("Read by")

        layout = QFormLayout(self.starts)
        layout.addRow("The finished run", where)
        layout.addRow("", self.found)
        layout.addRow(self.start_label, out_of)
        layout.addRow(self.frames_label, picked)
        layout.addRow(self.written_as_label, self.geometry_format)
        layout.addRow(self.read_by_label, self.coord_key)
        self._say_what_the_code_wants()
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
        said = self.code.what_is_read(folder)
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
        # on. Always live, because folders on the disk are what is sent and
        # they are still there tomorrow - a send that failed for a reason
        # outside this window, an expired key most of all, is retried by
        # pressing this again, in this session or in the next one.
        self.send = QPushButton("Send to cluster…")
        self.send.setToolTip(
            "send run folders up to a cluster, and - once they are there - "
            "hand them to its queue. The folders just written, or, if none "
            "were, a folder chosen on the disk"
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
        layout.addWidget(
            QLabel("<b>The main template</b>, or whatever else was clicked"))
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
        button.setProperty("compact", True)   # a glyph, not a word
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
        Then an input file is one to open as the main template, and anything
        else is a file to read.

        With nothing armed a folder is a folder to open: expanding one is
        looking, not choosing, and it would be a poor tab that moved the
        window's folder - and with it the Analysis tab - every time somebody
        went looking for an input.

        Opening the first template is done on the click. Replacing one is
        asked about, because the same click that chooses a template is the
        click somebody makes while reading around the project, and a template
        swapped by accident takes the preview with it.
        """
        path = Path(self.model.filePath(index))

        if self._wanted(path):
            self._picked(path)
            return
        if path.is_dir():
            return
        code = codes.for_path(path)
        if code is not None:
            if self._may_replace(path):
                self.load(path, code)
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
        self.model.setNameFilters(
            [] if self.everything.isChecked() else codes.patterns())

    # ---------------------------------------------------------------- codes

    def _code_chosen(self, _index: int) -> None:
        """
        Another code from the menu: another kind of template to open.

        The menu closes whatever is open, so it is one of the ways a main
        template is lost by accident and is asked about like the others. Said
        no to, the menu goes back to the code of the template that is still
        open rather than sitting on a code the tab is not in.
        """
        code = codes.get(self.codes.currentData())
        if code is self.code:
            return
        if not self._may_replace(None, code=code):
            self.codes.blockSignals(True)
            self.codes.setCurrentIndex(
                max(self.codes.findData(self.code.key), 0))
            self.codes.blockSignals(False)
            return
        self.use_code(code)

    def use_code(self, code) -> None:
        """
        Work in another code, and say so everywhere the form says which.

        The template goes, because it belongs to the code that reads it and
        there is nothing to be gained by holding a CP2K deck while the form
        asks about LAMMPS. Everything that is not the template stays: the launch
        script, the files to copy in and the series box are all about the runs
        rather than about the code, and having them cleared by clicking the
        menu would be a poor surprise.
        """
        if code is self.code:
            return
        self.code = code

        self.codes.blockSignals(True)
        self.codes.setCurrentIndex(max(self.codes.findData(code.key), 0))
        self.codes.blockSignals(False)

        self.deck = None
        self.source = None
        self.runs = []
        self.edits = {}
        self._say_what_the_code_wants()
        self._refresh_fixes()
        self._refresh_recipes()
        # by hand, because the menu usually lands on the same row it was on -
        # both codes have a 'same' - and the form under it would otherwise
        # still be the last code's, describing a recipe that is not there
        self._recipe_changed()
        self._refresh()

    def _say_what_the_code_wants(self) -> None:
        """
        The parts of the form that are worded by the code, re-worded.

        Placeholders, labels and the fields a continuation needs: a LAMMPS run
        is carried on from the system the last one wrote rather than from a
        frame of its trajectory, so the questions about frames are not asked
        at all rather than asked and ignored.
        """
        code = self.code
        self.vary.setPlaceholderText(code.series_examples)
        self.variables_label.setText(code.variables_called)
        self.variables.setToolTip(
            f"the {code.variables_called}. Double-click one to change it - "
            f"which is how a {code.called} waiting on a launcher gets filled in"
        )
        self.starts.setToolTip(code.start_hint)
        self.from_file.setToolTip(code.start_file_hint)
        self.coord_key.setPlaceholderText(code.coord_key())

        frames = code.starts_from == "frame"
        self.start_label.setText(code.start_label)
        for widget in (self.frames, self.frame_number, self.geometry_format):
            widget.setVisible(frames)
        self.frames_label.setVisible(frames)
        self.written_as_label.setVisible(frames)

        # a deck that names no system - a GROMACS '.mdp', whose structure
        # grompp is told about in the launch script - has nowhere for this to
        # be written, so it is not asked either
        names_one = bool(code.coord_key())
        self.coord_key.setVisible(names_one)
        self.read_by_label.setVisible(names_one)

        self._say_what_is_read()
        self._count()

    # ------------------------------------------ choosing the main template

    def _what_is_open(self) -> str:
        """The main template, as it is named back to somebody being asked."""
        return f"{self.source.name}, in {self._under()}" if self.source else \
            f"a new {self.code.label} one, not saved anywhere yet"

    def _said(self) -> str:
        """
        The open template at the top of the tab: its name, then where it is.

        The name is what somebody is looking for and the folder is what tells
        two files of the same name apart, so both are there and only one of
        them is loud. The folder is said from the project down, because the
        whole path would make this row as wide as the path is long; the whole
        path is the tooltip.
        """
        if self.source is None:
            return ("<b>a new one</b> <span style='color:#8494a1'>· "
                    "not saved anywhere yet</span>")
        return (f"<b>{self.source.name}</b> "
                f"<span style='color:#8494a1'>· in {self._under()}</span>")

    def _under(self) -> str:
        """The folder the open template is in, as shortly as it can be said."""
        folder = self.source.parent
        root = self._root()
        if root is not None:
            try:
                inside = folder.relative_to(root)
            except ValueError:
                pass
            else:
                return root.name if str(inside) == "." \
                    else f"{root.name}/{inside}"
        return f"…/{folder.name}" if folder.parent.name else str(folder)

    def _may_replace(self, coming: Path | None, code=None) -> bool:
        """
        Ask before the main template that is open is replaced by another.

        The first one is taken without a question - there is nothing to throw
        away yet - and every one after it is asked about, because the click
        that chooses a template is the same click that reads a file, and the
        menu that says which code is a menu somebody reads. What goes with the
        old template is said in the question rather than found out afterwards.

        `coming` is the file about to be opened; None is for 'New template'
        and for `code`, a change of code, which closes the template because it
        belongs to the code that read it.
        """
        if self.deck is None:
            return True

        if coming is not None and coming == self.source:
            # the same file again. Nothing is lost while there is no preview,
            # so it is read again and nothing is asked
            if not self.runs and not self.edits:
                return True
            asked = (f"{coming.name} is already the main template.\n\n"
                     f"Read it again from the disk?")
        elif code is not None:
            asked = (f"The main template is {self._what_is_open()}, which is "
                     f"a {self.code.label} input.\n\nWorking in {code.label} "
                     f"closes it. Change the code?")
        elif coming is None:
            asked = (f"The main template is {self._what_is_open()}.\n\n"
                     f"Start an empty {self.code.label} one instead?")
        else:
            asked = (f"The main template is {self._what_is_open()}.\n\n"
                     f"Make {coming.name} the main template instead?")

        # what it costs is worth saying only where there is something to lose;
        # with no preview made yet, what stays is the whole of the answer
        goes = GOES if (self.runs or self.edits) else KEPT
        answer = QMessageBox.question(
            self, "Main template", f"{asked}\n\n{goes}",
            QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
        return answer == QMessageBox.Yes

    def start_new(self) -> None:
        """'New template', asked about when it would replace one."""
        if self._may_replace(None):
            self.new_deck()

    def new_deck(self) -> None:
        self.deck = self.code.new(
            project=self.session.project_dir.name or "project")
        self.source = None
        self.runs = []
        self.edits = {}
        self.session.message.emit(f"new {self.code.label} {self.code.called}")
        self._refresh()

    def load(self, path: Path, code=None) -> None:
        """
        Open a file as the main template, in whichever code's it is.

        The code comes from the file that was clicked rather than from the
        menu, so that a LAMMPS script clicked while the tab is on CP2K opens
        as a LAMMPS script. The menu follows.

        Whether one may replace another is `_may_replace`, asked where the
        click is: this opens what it is given, so that opening a template for
        somebody - a test, a window being set up - is not a question.
        """
        code = code or codes.for_path(path) or self.code
        if code is not self.code:
            self.use_code(code)

        try:
            self.deck = self.code.deck.read(path)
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
        self._drop_clashing_extras()
        self._refresh_files()
        # and the file the tree marks is the file that is open, wherever the
        # tab was last told to open one from
        self.model.show_main(self.source)

        if self.deck is None:
            self.label.setText(NO_TEMPLATE)
            self.label.setToolTip(HOW)
            return

        self.label.setText(self._said())
        self.label.setToolTip(str(self.source) if self.source
                              else "not saved anywhere yet")
        self.summary.setText(self.deck.describe())

        self._refresh_variables()
        self._view_deck()

    def _launcher_changed(self) -> None:
        """The launcher is in the folder list, and fills the variables in."""
        self._refresh_files()
        self._refresh_variables()

    def _refresh_variables(self) -> None:
        """
        What the deck sets, and what something else has to set for it.

        A LAMMPS script says 'read_data ${myfile}' and the run script beside it
        says which file that is, so a variable the deck never sets is shown
        with the launcher's value where the launcher has one. Without that the
        list says '?' for four variables that are not open at all - somebody
        would go looking for the answer in a file this window had already read.
        """
        self.variables.clear()
        if self.deck is None:
            return

        for name, value in self.deck.variables().items():
            self.variables.addItem(QListWidgetItem(f"{name} = {value}"))

        given = self._launcher_values()
        script = Path(self.script.text().strip()).name
        for name in self.deck.free_variables():
            if name in given:
                said = f"{name} = {given[name]}   (from {script})"
            else:
                said = f"{name} = ?   (never set in the {self.code.called})"
            self.variables.addItem(QListWidgetItem(said))

    def _launcher_values(self) -> dict:
        """
        What the launch script on the form fills the deck in with.

        Nothing when there is no launcher, when it cannot be read, or when
        this code's launchers say nothing to its decks - a CP2K deck names its
        own files.
        """
        script = self.script.text().strip()
        if not script or self.code.launcher_variables is None:
            return {}
        path = Path(script)
        if not path.is_file():
            return {}
        try:
            return self.code.launcher_values(_read(path))
        except OSError:
            return {}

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
            self.files.addItem(_item(f"{self.deck.main}   (the main template)",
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
            self._view_text(
                str(self.source) if self.source else "a new main template",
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

        given = self._launcher_values()
        # what it is now: the deck's own, or the launcher's for one the deck
        # is waiting on, so that filling one in starts from the value the runs
        # would have had rather than from nothing
        current = self.deck.variables().get(name) or given.get(name, "")
        value, ok = _ask(self, name, "Value:", current)
        if not ok:
            return

        said = len(self.deck.warnings)
        self.deck.set_variable(name, value)
        # a deck can have something to say about the change - a LAMMPS script
        # knows a '-var' would beat a variable it did not already have - and
        # saying it here is the only place somebody would see it. Where the
        # launcher is on the form, what it passes is known and is said instead
        # of the general warning: the run would be at that value, not this one.
        warnings = list(self.deck.warnings[said:])
        if name in given:
            script = Path(self.script.text().strip()).name
            warnings = [
                f"{script} passes {name} = {given[name]} on the command line, "
                f"and that beats what the {self.code.called} says.\n\nChange "
                f"it in {script} as well, or take it off that line, or the "
                f"runs will all be at {given[name]}."
            ]
        for warning in warnings:
            QMessageBox.information(self, "Variable", warning)
        self.session.message.emit(f"{name} = {value}")
        self._refresh()

    def add_files(self) -> None:
        """Files to copy into every run folder, chosen from anywhere."""
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Files to copy into every run", str(self.session.project_dir),
            "All files (*)"
        )
        for path in paths:
            self.add_file(Path(path))

    def add_file(self, path: Path, quietly: bool = False) -> None:
        """
        One more file to copy in, from the tree or from a dialog.

        A run folder is flat, so two files of the same name are one file. It
        is said here rather than found out afterwards in a run folder holding
        the wrong one of them.

        A file that other files belong to brings them: a GROMACS '.top'
        '#include's its position restraints, and a run folder holding the
        topology and not those is a folder grompp stops on - after the queue
        has been waited for. Which code that is true of is the code's own
        business; see `Code.extras_of`.
        """
        path = Path(path)
        if path in self.extras:
            return

        taken = ([str(name) for name in (self.deck.files if self.deck else {})]
                 + [extra.name for extra in self.extras])
        if path.name in taken:
            if not quietly:
                QMessageBox.warning(
                    self, "Add",
                    f"{path.name} is already the name of a file in the run "
                    f"folder.\n\nA run folder holds one file of each name, "
                    f"and this one would be written over it. Rename it first."
                )
            return

        self.extras.append(path)
        brought = [more for more in self.code.extras_of(path)
                   if more not in self.extras]
        for more in brought:
            self.add_file(more, quietly=True)

        self.session.message.emit(
            f"{path.name} will be copied into every run"
            + (f", and the {len(brought)} file(s) it includes" if brought
               else ""))
        self._refresh_files()

    def _drop_clashing_extras(self) -> None:
        """
        Take back the added files the open deck now has a file of its own for.

        `add_file` refuses a name the deck already holds, but the deck can
        arrive after the file does: a file added with nothing open, another
        deck opened over this one, or a variable changed so that the deck
        includes a different piece. The run folder would then be written with
        somebody else's copy of an include on top of the deck's own - the same
        file name, a different file, and nothing said about it.

        Taken off rather than kept and skipped, so that what the list says the
        run folder will hold is what it will hold.
        """
        if self.deck is None:
            return
        taken = set(self.deck.files)
        clashing = [path for path in self.extras if path.name in taken]
        if not clashing:
            return

        self.extras = [path for path in self.extras if path not in clashing]
        self._refresh_files()
        names = ", ".join(path.name for path in clashing)
        self.session.message.emit(f"{names} taken off: the {self.code.called} "
                                  f"holds a file of that name")
        QMessageBox.warning(
            self, "Add",
            f"{names}\n\nThe open {self.code.called} holds a file of that "
            f"name, and a run folder holds one file of each name - the copy "
            f"added here would be written over the {self.code.called}'s own. "
            f"It has been taken back off; add it again under another name if "
            f"it is the one the runs should have."
        )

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
                f"{name} is part of the main template; it goes where the "
                f"template goes")

    # -------------------------------------------------------------- making

    def _refresh_recipes(self) -> None:
        """
        Offer this code's recipes, staying on the one in use when it has it.

        Both codes have a 'same', which is what a series over a template
        wants, so the tab does not lose its place when the code changes under
        it. The rest of a code's recipes are its own.
        """
        wanted = self.recipe.currentData()

        self.recipe.blockSignals(True)
        self.recipe.clear()
        for key in self.code.offered:
            self.recipe.addItem(self.code.recipes[key].label, key)
        index = self.recipe.findData(wanted)
        self.recipe.setCurrentIndex(max(index, 0))
        self.recipe.blockSignals(False)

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

        recipe = self.code.recipes.get(self.recipe.currentData())
        if recipe is None:
            return
        self.recipe_note.setText(recipe.description)

        for name, default in recipe.options.items():
            if name and name == self.code.block_option:
                self.options.addRow(self.code.block_label, self._motion_field())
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
        Where the block a recipe needs comes from: a file of your own.

        A CP2K run type is not only GLOBAL/RUN_TYPE - a GEO_OPT moves by
        &MOTION/&GEO_OPT and an MD by &MOTION/&MD - so changing it leaves the
        deck needing a section it has not got. Left blank, the section is made
        empty and CP2K's own defaults apply, which the run's notes say. A
        LAMMPS script asks the same question of the file it `include`s, which
        is why one field answers both.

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
        folder = self.code.blocks.folder
        box = QComboBox()
        box.setEditable(True)
        box.setToolTip(
            "the file the block comes from: one of your own, or any input "
            "that already does this - the part that matters is taken across "
            "whole.\n\nBlank leaves the main template as it is, which means the code's "
            "own defaults.\n\nWhat is listed is what has been saved, in "
            f"<project>/{folder} and ~/.d2d/{folder}."
        )
        box.lineEdit().setPlaceholderText("empty: the code's own defaults")
        self.motion = box
        self._refresh_motion()

        pick = self._picker(lambda path: box.setEditText(str(path)),
                            "the motion block to use")
        self._form_pickers.append(pick)

        browse = QPushButton("…")
        browse.setMaximumWidth(30)
        browse.setProperty("compact", True)   # a glyph, not a word
        browse.clicked.connect(lambda: self._choose_motion(box))

        keep = QPushButton("Save…")
        keep.setToolTip(
            "keep this block under a name, so it is offered here again the "
            "next time the window is opened.\n\nWhat is saved is the file "
            "named beside it - or, with nothing named, the &MOTION of the "
            "main template, which is how the run set up by hand becomes a "
            "block to reach for again."
        )
        keep.clicked.connect(self.save_motion)

        forget = QPushButton("Remove")
        forget.setToolTip(
            "take the saved block chosen here away. Only a saved one: an "
            "input of your own that was pointed at is somebody's run, and is "
            "left where it is."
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

        self.option_widgets[self.code.block_option] = box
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

        blocks = self.code.blocks
        box.blockSignals(True)
        box.clear()
        box.addItem("", None)                 # blank: the code's own defaults
        project = self.session.project.path if self.session.project else None
        for path in blocks.offered(project):
            here = project is not None and \
                path.parent == Path(project) / blocks.folder
            box.addItem(blocks.name_of(path) + (HERE if here else ""), str(path))
        box.blockSignals(False)

        index = box.findData(wanted)
        if index >= 0:
            box.setCurrentIndex(index)
        else:
            box.setEditText(wanted or "")

    def _choose_motion(self, box: QComboBox) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "The block to use", str(self.session.project_dir),
            self.code.file_filter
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

        blocks = self.code.blocks
        source = _chosen(self.motion).strip()
        text = None
        if not source:
            text = self.code.block_of(self.deck) if self.deck is not None else ""
            if not text:
                QMessageBox.information(
                    self, "Save",
                    f"There is nothing to save: name a file beside the field, "
                    f"or open a {self.code.called} with one block of its own "
                    f"to take."
                )
                return
        elif not Path(source).expanduser().is_file():
            QMessageBox.warning(self, "Save", f"{source} is not a file.")
            return

        offer = blocks.name_of(source) if source else self.code.block_label
        name, ok = _ask(self, "Save this block", "Call it:", offer)
        if not ok or not name.strip():
            return

        try:
            path = blocks.save(name, source=source or None, text=text)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Save", str(exc))
            return

        self._refresh_motion(str(path))
        self.session.message.emit(f"{blocks.name_of(path)} saved in {path.parent}")

    def remove_motion(self) -> None:
        """Take a saved block away - only ever one of the saved ones."""
        if self.motion is None:
            return

        chosen = _chosen(self.motion).strip()
        project = self.session.project.path if self.session.project else None
        if not chosen:
            return
        if not self.code.blocks.kept(chosen, project):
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
            self.code.blocks.remove(chosen)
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
        if self.code.starts_from != "frame":
            return 1        # a file, taken whole; there are no frames to count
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

        Where the deck says which of them it is running is asked, unless the
        deck has no such place: a GROMACS '.mdp' names no system, so the file
        goes in the folder and the launcher's 'grompp -c' picks it up, and
        asking a question whose only honest answer is 'nowhere' would be worse
        than not asking.
        """
        paths, _ = QFileDialog.getOpenFileNames(
            self, "The systems to run", str(self.session.project_dir),
            "Structures (*.pdb *.xyz *.cif *.mol2 *.psf *.gro *.data);;"
            "All files (*)"
        )
        if not paths:
            return

        key = ""
        if self.code.coord_key():
            key, ok = _ask(self, "The systems to run",
                           "Where the main template says which file its "
                           "system is in:",
                           self._system_key())
            if not ok or not key.strip():
                return

        line = _file_axis(key, paths)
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
            lines.append(_file_axis(self._system_key(), [str(path)]))

        self.varies.setChecked(True)
        self.vary.setPlainText("\n".join(lines))

    def _system_key(self) -> str:
        """
        The deck's own way of saying where its system is, as a first offer.

        A templated deck keeps it in an @SET the launcher fills in, and that
        variable is the thing to vary; a deck that spells it out has the
        keyword instead.
        """
        known = list(self.deck.variables()) + self.deck.free_variables() \
            if self.deck else []
        for name in known:
            if any(wanted in name.upper()
                   for wanted in self.code.system_variables):
                return f"${name}"
        return self.code.coord_key()

    def choose_source(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "The run to carry on from", str(self.session.project_dir))
        if folder:
            self.from_run.setText(folder)
            self.starts.setChecked(True)

    def choose_source_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "The file the system comes out of",
            self.from_run.text().strip() or str(self.session.project_dir),
            self.code.start_filter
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
            QMessageBox.information(
                self, "Preview",
                "No main template yet: click an input file in Projects, on "
                "the left, to open one.")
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
                fixes=self._fixes_wanted(),
                **self.code.plans(),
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
            return "the main template, as this run has it"
        if name in run.deck.files:
            return "included by the main template"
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
            parsed = self.code.deck.from_text(text, name=name,
                                              follow_includes=False)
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
        except (OSError, InputError) as exc:
            QMessageBox.warning(self, "Write runs", str(exc))
            return

        self.written_into = Path(folder)
        self.written_runs = [run.name for run in self.runs]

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
        Send run folders up to a cluster, and queue them there.

        What was written by this tab, when it has written something: the
        folder 'Write runs' landed in and the run names it made, rather than
        what the form happens to say now - a form changed since then describes
        runs that are not on the disk.

        And when it has not, a folder asked for. Runs written yesterday are
        still folders on the disk today, and the send that did not happen -
        an expired key, a machine that was down, an app that was closed
        before it got that far - is one this tab can still make without the
        runs being written again.
        """
        project = self.session.project
        if project is None:
            QMessageBox.information(
                self, "Send to cluster",
                "Choose a project first. The cluster folder, the launch "
                "script and the submit command are kept with it, so the next "
                "batch of runs is one button."
            )
            return

        if self.written_into is not None and self.written_into.is_dir():
            folder, runs = self.written_into, self.written_runs
            # what this tab gave those runs as their launcher, which is a
            # better answer than any remembered one
            script = (Path(self.script.text().strip()).name
                      if self.script.text().strip() else "")
        else:
            chosen = self._folder_to_send()
            if chosen is None:
                return
            folder, runs = chosen
            # nothing here knows what a folder written by an earlier session
            # was launched with, so nothing here says: the dialog offers what
            # the last send to this project used, and it is asked for there
            script = ""

        dialog = SendDialog(
            self.session, project, folder, runs, script=script, parent=self)
        dialog.exec_()
        dialog.deleteLater()

    def _folder_to_send(self) -> tuple[Path, list[str]] | None:
        """
        A folder of runs asked for, and the run folders in it.

        The folders inside the one that is chosen, by name and nothing more:
        each is a run, the way 'Write runs' leaves them side by side. A folder
        with none inside it is a single run and is sent as itself. Nothing is
        read and nothing is worked out from what is in them - which ones
        really go up is ticked in the send window, where they are listed.
        """
        where = self.session.project_dir
        chosen = QFileDialog.getExistingDirectory(
            self, "Which folder of runs goes up", str(where))
        if not chosen:
            return None

        folder = Path(chosen)
        try:
            runs = sorted(inside.name for inside in folder.iterdir()
                          if inside.is_dir() and not inside.name.startswith("."))
        except OSError as exc:
            QMessageBox.warning(self, "Send to cluster", str(exc))
            return None
        return folder, runs


def _ask(parent, title: str, label: str, value: str):
    from PyQt5.QtWidgets import QInputDialog
    return QInputDialog.getText(parent, title, label, text=value)


def _file_axis(key: str, paths) -> str:
    """
    One line of the series box for a set of systems.

    '@file $PDBFILE = a.pdb, b.pdb', or '@file = a.gro, b.gro' for a deck that
    names no system - which is a file that goes in the run folder and nothing
    written into the deck at all.
    """
    named = f" {key.strip()}" if key.strip() else ""
    return f"@file{named} = " + ", ".join(str(path) for path in paths)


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
