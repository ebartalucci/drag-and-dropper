"""
The window that walks a cluster's folders, so that a path is chosen and not
remembered.

Every place in the deck that asks where something is on a cluster - the folder
a project syncs down, the folder a set of runs is sent up to - has a 'Browse…'
next to the box, and it opens this::

    chosen = choose_folder(cluster, start="co2rr/prod", parent=self)
    if chosen is not None:
        self.remote_path.setText(chosen)

It reads one folder at a time, off the window's thread, so a machine that is
slow to answer leaves the window usable and a folder with a hundred thousand
files in it costs one `ls` rather than a walk of the tree.

What it hands back
------------------
The path as it would have been typed into the box, which is not always the
path as the cluster spells it. A folder walked to from the cluster's root
comes back relative to that root - 'co2rr/prod', the way every other folder of
that cluster is written, so a root that is later corrected corrects this one
too. A folder walked to from anywhere else comes back absolute. Which of the
two it is about to hand back stands in the 'Directory' box under the tree,
rather than being discovered afterwards.

Only folders are offered. What is in one is said as a count with the names in
its tooltip: a run folder holds thousands of files, none of which is a place
data can be synced to or from.

It is laid out as the file dialog that 'Browse…' opens for a folder on this
machine - places down the left, 'Look in' with Up and New folder above,
'Directory' and the two buttons below - because the two are the same question
asked of two machines, and answering it should not feel like two different
windows. The parts a cluster needs and a local disk does not, the reading
line at the bottom, sit where they do not disturb that.
"""
from __future__ import annotations

from PyQt5.QtCore import QSize, Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStyle,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from ..sync import SyncError, browse
from .sync_dialog import _faint, _let_go, _line

# what a row of the tree is: where it is out there, what to type for it, and
# whether it has been asked about yet
_PATH = Qt.UserRole
_TYPED = Qt.UserRole + 1
_LOADED = Qt.UserRole + 2

# what a row of the side bar is: (where it is out there, what to type for it)
_PLACE = Qt.UserRole


class ListWorker(QThread):
    """Asks the cluster what is in one folder."""

    answered = pyqtSignal(str, object)      # the path asked about, Listing
    failed = pyqtSignal(str, str)           # the path asked about, why

    def __init__(self, cluster, path: str, expand: bool, parent=None):
        super().__init__(parent)
        self.cluster = cluster
        self.path = path
        self.expand = expand

    def run(self) -> None:
        try:
            found = browse.listing(self.cluster, self.path, expand=self.expand)
        except SyncError as exc:
            self.failed.emit(self.path, str(exc))
            return
        self.answered.emit(self.path, found)


class BrowseDialog(QDialog):
    """
    The folders of a cluster, walked rather than recalled.

    The tree is rooted where the browsing started - the folder the box already
    named, or the cluster's root - and grows downwards as folders are opened.
    'Up' re-roots it one level higher, 'Look in' jumps it anywhere, and the
    places down the left go back to the folders every browse starts from, so
    nothing is out of reach of a browser that starts deep in a scratch folder.

    The layout is a file dialog's, because that is the window this stands in
    for on a machine that is not this one.
    """

    def __init__(self, cluster, start: str = "", parent=None):
        super().__init__(parent)
        self.cluster = cluster
        self.chosen: str | None = None      # what 'Choose' hands back

        # one listing at a time, and the rows waiting for one
        self.queue: list[tuple[str, bool]] = []
        self.waiting: dict[str, QTreeWidgetItem] = {}
        self.worker = None
        self.rooting = None                 # the path the tree is being rooted at
        self.root_typed = ""                # what to type for that path
        self.reveal = ""                    # a folder to select as it appears

        self.setWindowTitle(f"Folders on {cluster.name or cluster.host}")
        self.setMinimumSize(620, 560)

        self.folder_icon = self.style().standardIcon(QStyle.SP_DirIcon)

        # 'Look in', with the two buttons a file dialog keeps beside it
        self.where = QLineEdit()
        self.where.setPlaceholderText("a folder to go to, under the root or absolute")
        self.where.setToolTip(
            "where the tree below is rooted. Type another folder and press "
            "Enter to look there instead."
        )
        self.where.returnPressed.connect(self._jump)

        up = self._tool(QStyle.SP_FileDialogToParent, "Up",
                        "root the tree one folder higher", self._up)
        new = self._tool(QStyle.SP_FileDialogNewFolder, "New folder",
                         "make a folder inside the one selected, out there",
                         self._new)

        address = QHBoxLayout()
        address.addWidget(QLabel("Look in:"))
        address.addWidget(self.where, 1)
        address.addWidget(up)
        address.addWidget(new)

        # the places, down the left as a file dialog puts them
        self.places = QListWidget()
        self.places.setIconSize(QSize(18, 18))
        self.places.setMaximumWidth(180)
        self.places.setToolTip("the folders a browse of this cluster starts from")
        self.places.itemClicked.connect(self._place)
        self._fill_places(start)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Name"])
        self.tree.setAlternatingRowColors(True)
        self.tree.setToolTip(
            "each folder is read when it is opened, so nothing is fetched "
            "ahead. Only folders can be chosen; what is in one is said under it."
        )
        self.tree.itemExpanded.connect(self._expanded)
        self.tree.itemSelectionChanged.connect(self._picked)

        panels = QSplitter(Qt.Horizontal)
        panels.addWidget(self.places)
        panels.addWidget(self.tree)
        panels.setStretchFactor(1, 1)
        panels.setSizes([150, 470])

        self.hidden = QCheckBox("show hidden")
        self.hidden.setToolTip("the folders whose name starts with a dot")
        self.hidden.toggled.connect(self._show_hidden)

        # what a file dialog calls the file name box: what 'Choose' hands back,
        # filled in by what is selected and typed over where that is quicker
        self.gives = QLineEdit()
        self.gives.setPlaceholderText("the folder chosen, as it will be written")
        self.gives.setToolTip(
            "what 'Choose' hands back. Selecting a folder fills it in; a "
            "folder typed here is handed back as it is typed."
        )
        self.gives.textChanged.connect(self._typed)

        self.status = _faint("")

        self.choose = QPushButton("Choose")
        self.choose.setDefault(True)
        self.choose.setEnabled(False)
        self.choose.clicked.connect(self._choose)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)

        buttons = QGridLayout()
        buttons.addWidget(QLabel("Directory:"), 0, 0)
        buttons.addWidget(self.gives, 0, 1)
        buttons.addWidget(self.choose, 0, 2)
        buttons.addWidget(QLabel("Show:"), 1, 0)
        buttons.addWidget(self.hidden, 1, 1)
        buttons.addWidget(cancel, 1, 2)
        buttons.setColumnStretch(1, 1)

        layout = QVBoxLayout(self)
        layout.addLayout(address)
        layout.addWidget(panels, 1)
        layout.addWidget(_line())
        layout.addWidget(self.status)
        layout.addLayout(buttons)

        typed = (start or "").strip()
        self._go(cluster.path_to(typed), expand=True, typed=typed)

    def _tool(self, icon, name: str, why: str, pressed) -> QToolButton:
        """A button of the bar above the tree, drawn as a file dialog draws it."""
        button = QToolButton()
        button.setIcon(self.style().standardIcon(icon))
        button.setToolTip(f"{name} - {why}")
        button.setAutoRaise(True)
        button.clicked.connect(pressed)
        return button

    # ----------------------------------------------------------- the places

    def _fill_places(self, start: str) -> None:
        """
        The side bar: the few folders a browse of a cluster starts from.

        What a file dialog puts there, with what a cluster has rather than
        what a disk has: its root, the login folder, the top of the machine,
        and the folder the box already named.
        """
        places = []
        if self.cluster.root:
            places.append((self.cluster.path_to(""), "", QStyle.SP_DriveHDIcon,
                           self.cluster.name or self.cluster.host))
        places.append(("~", "~", QStyle.SP_DirHomeIcon, "login folder"))
        places.append(("/", "/", QStyle.SP_ComputerIcon, "the machine"))

        typed = (start or "").strip()
        if typed:
            places.append((self.cluster.path_to(typed), typed, QStyle.SP_DirIcon,
                           typed.rstrip("/").rsplit("/", 1)[-1] or typed))

        for path, as_typed, icon, name in places:
            item = QListWidgetItem(self.style().standardIcon(icon), name)
            item.setData(_PLACE, (path, as_typed))
            item.setToolTip(path)
            self.places.addItem(item)

    def _place(self, item: QListWidgetItem) -> None:
        """A place clicked: the tree is rooted there, as 'Go' would root it."""
        path, as_typed = item.data(_PLACE)
        self._go(path, expand=True, typed=as_typed)

    # ------------------------------------------------------------- the tree

    def _go(self, path: str, expand: bool, typed: str) -> None:
        """
        Root the tree at one folder, whatever was in it before.

        Nothing is chosen until the answer is in, which is also what makes
        Enter in the address safe: 'Choose' is the window's default button, so
        the same key that goes somewhere would otherwise hand back whatever
        was selected before it went.
        """
        self.tree.clear()
        self.queue.clear()
        self.waiting.clear()
        self.rooting = path
        self.root_typed = typed
        self.gives.setText("")
        self.choose.setEnabled(False)
        self._ask(path, expand, None)

    def _jump(self) -> None:
        """Look at whatever was typed in the address, root and all."""
        typed = self.where.text().strip()
        self._go(self.cluster.path_to(typed), expand=True, typed=typed)

    def _up(self) -> None:
        """Root the tree one folder higher, keeping the typed form if it has one."""
        root = self.tree.topLevelItem(0)
        if root is None:
            return

        path = str(root.data(0, _PATH) or "").rstrip("/")
        if not path or path == "/":
            self.status.setText("that is as high as it goes.")
            return

        above = path.rsplit("/", 1)[0] or "/"
        # a folder written under the cluster's root stays written that way for
        # as long as there is a level of it left; above that, and for one that
        # was never written that way, it is the path itself
        typed = str(root.data(0, _TYPED) or "")
        if typed and not typed.startswith(("/", "~")):
            higher = typed.rsplit("/", 1)[0] if "/" in typed else ""
        else:
            higher = above
        self._go(above, expand=False, typed=higher)

    def _ask(self, path: str, expand: bool, item) -> None:
        """Put one folder in the queue of what to read."""
        if item is not None:
            self.waiting[path] = item
        self.queue.append((path, expand))
        self._pump()

    def _pump(self) -> None:
        """Read the next folder, one at a time so a slow machine stays orderly."""
        if self.worker is not None or not self.queue:
            return

        path, expand = self.queue.pop(0)
        self.status.setText(f"reading {path or 'the login folder'}…")

        self.worker = ListWorker(self.cluster, path, expand, self)
        self.worker.answered.connect(self._answered)
        self.worker.failed.connect(self._failed)
        self.worker.finished.connect(self._next)
        self.worker.start()

    def _next(self) -> None:
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.deleteLater()
        self._pump()

    def _answered(self, path: str, found) -> None:
        """One folder's contents, under the row that was opened."""
        self.status.setText(f"{found.path} — {found.describe()}")

        if path == self.rooting:
            self.rooting = None
            self.where.setText(found.path)
            root = QTreeWidgetItem(self.tree, [found.path])
            root.setIcon(0, self.style().standardIcon(QStyle.SP_DirOpenIcon))
            root.setData(0, _PATH, found.path)
            # kept as it was typed, empty and all: an empty root is what makes
            # what is under it come back as 'co2rr/prod' rather than in full
            root.setData(0, _TYPED, self.root_typed)
            root.setData(0, _LOADED, True)
            self._fill(root, found)
            root.setExpanded(True)
            self.tree.setCurrentItem(root)
            return

        item = self.waiting.pop(path, None)
        if item is None:                    # its tree was thrown away meanwhile
            return
        self._fill(item, found)

    def _fill(self, item: QTreeWidgetItem, found) -> None:
        """The folders of a listing as rows, and what else is in it as a note."""
        item.setData(0, _LOADED, True)
        item.takeChildren()
        typed = str(item.data(0, _TYPED) or "")

        for name in found.folders:
            child = QTreeWidgetItem(item, [name])
            child.setIcon(0, self.folder_icon)
            child.setData(0, _PATH, found.child(name))
            child.setData(0, _TYPED, f"{typed.rstrip('/')}/{name}" if typed
                          else name)
            child.setData(0, _LOADED, False)
            child.setChildIndicatorPolicy(QTreeWidgetItem.ShowIndicator)
            child.setHidden(name.startswith(".") and not self.hidden.isChecked())
            if child.data(0, _PATH) == self.reveal:
                self.reveal = ""
                self.tree.setCurrentItem(child)
                self.tree.scrollToItem(child)

        if found.files:
            names = found.files
            note = self._note(item, f"{len(names)} file(s)")
            note.setIcon(0, self.style().standardIcon(QStyle.SP_FileIcon))
            note.setToolTip(0, "\n".join(names[:40])
                            + ("\n…" if len(names) > 40 else ""))
        elif not found.folders:
            self._note(item, "empty")

    def _note(self, item: QTreeWidgetItem, text: str) -> QTreeWidgetItem:
        """A row that says something about a folder and is not one itself."""
        note = QTreeWidgetItem(item, [text])
        note.setFlags(Qt.ItemIsEnabled)     # nothing here is a path to choose
        note.setForeground(0, Qt.gray)
        return note

    def _failed(self, path: str, why: str) -> None:
        """A folder that could not be read, said where it was asked for."""
        self.status.setText(why.splitlines()[0])

        if path == self.rooting:
            self.rooting = None
            QMessageBox.warning(self, "Folders", why)
            return

        item = self.waiting.pop(path, None)
        if item is None:
            return
        item.setData(0, _LOADED, False)     # closing and opening it tries again
        item.takeChildren()
        note = self._note(item, why.splitlines()[0])
        note.setForeground(0, Qt.red)
        note.setToolTip(0, why)

    def _expanded(self, item: QTreeWidgetItem) -> None:
        """A folder is read the first time it is opened, and not again."""
        if item.data(0, _LOADED):
            return
        item.setData(0, _LOADED, True)
        self._ask(str(item.data(0, _PATH)), False, item)

    def _show_hidden(self, shown: bool) -> None:
        """Dotted folders are read either way; this is only whether they show."""
        for item in _walk(self.tree):
            if item.data(0, _PATH) is not None:
                item.setHidden(item.text(0).startswith(".") and not shown)

    # ---------------------------------------------------------- what is picked

    def _selected(self) -> QTreeWidgetItem | None:
        """The row selected, when it is a folder rather than a note."""
        item = self.tree.currentItem()
        if item is None or item.data(0, _PATH) is None or item.isHidden():
            return None
        return item

    def _picked(self) -> None:
        """Put what 'Choose' would hand back in the box, before it is pressed."""
        item = self._selected()
        if item is None:
            self.gives.setText("")
            return
        self.gives.setText(str(item.data(0, _TYPED) or item.data(0, _PATH)))

    def _typed(self, text: str) -> None:
        """A folder typed into the box is as good as one selected in the tree."""
        self.choose.setEnabled(bool(text.strip()))

    def _choose(self) -> None:
        """Hand back what is in the box, selected or typed over."""
        typed = self.gives.text().strip()
        if not typed:
            return
        self.chosen = typed
        self.accept()

    # ------------------------------------------------------------ making one

    def _new(self) -> None:
        """
        Make a folder inside the one selected, out there.

        For the send that is about to happen: runs go into a folder that does
        not exist yet as often as not, and making it here is how it can be
        walked to and chosen like any other.
        """
        item = self._selected()
        if item is None:
            QMessageBox.information(
                self, "New folder",
                "Choose the folder it goes inside first.")
            return

        where = str(item.data(0, _PATH))
        name, said = QInputDialog.getText(
            self, "New folder", f"A new folder in {where}:")
        if not said or not name.strip():
            return

        self.setCursor(Qt.WaitCursor)
        try:
            made = browse.make(self.cluster, where, name.strip())
        except SyncError as exc:
            self.unsetCursor()
            QMessageBox.warning(self, "New folder", str(exc))
            return
        self.unsetCursor()

        # read the folder again rather than guessing what is in it now: the
        # new one may be several deep, and only the listing says what took
        self.reveal = made
        self.status.setText(f"{made} made")
        self._ask(where, False, item)

    # ----------------------------------------------------------------- misc

    def reject(self) -> None:
        self._close_worker()
        super().reject()

    def accept(self) -> None:
        self._close_worker()
        super().accept()

    def _close_worker(self) -> None:
        """A window closed while a folder is being read lets the reading go."""
        self.queue.clear()
        worker, self.worker = self.worker, None
        if worker is not None and worker.isRunning():
            _let_go(worker)


def choose_folder(cluster, start: str = "", parent=None) -> str | None:
    """
    Walk a cluster's folders and come back with one, or with None.

    What comes back is the path as it would be typed into the box it came
    from - relative to the cluster's root where it can be, absolute where it
    cannot - so it can be put straight back into that box.
    """
    dialog = BrowseDialog(cluster, start, parent)
    if dialog.exec_() and dialog.chosen is not None:
        return dialog.chosen
    return None


def _walk(tree: QTreeWidget):
    """Every row of a tree, however deep."""
    stack = [tree.topLevelItem(index) for index in range(tree.topLevelItemCount())]
    while stack:
        item = stack.pop()
        yield item
        stack += [item.child(index) for index in range(item.childCount())]
