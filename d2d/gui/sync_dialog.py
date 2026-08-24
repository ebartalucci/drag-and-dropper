"""
The windows for cluster sync: which machines, which folders, and what comes.

Three dialogs over `d2d.sync`, which does the work and knows nothing about
Qt:

    ClustersDialog  the machines, named once and shared by every project
    RemoteDialog    one folder of one project, and the rules on it
    SyncDialog      what is new out there, and which of it to fetch

Nothing transfers until it has been looked at. 'Check' asks each cluster what
it would send and shows the list; the files are ticked or unticked; only then
does anything come down, and only what was ticked. The asking and the
fetching both run off the window's thread, so a cluster that is slow to
answer leaves the deck usable.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..projects import Project, now
from ..sync import Cluster, Remote, Rules, SyncError, human, rsync

# what a remote is, in the tree: (which plan it belongs to, the path)
_ITEM = Qt.UserRole
_SIZE = Qt.UserRole + 1


def _faint(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet("color:#8494a1; font-size:11px")
    return label


def _wrapped(text: str) -> QLabel:
    """A faint line long enough to need the width the window has."""
    label = _faint(text)
    label.setWordWrap(True)
    return label


def _stamp(when: float) -> str:
    """A time as the deck writes it, empty for never."""
    if not when:
        return "never"
    return datetime.fromtimestamp(when / 1000.0).strftime("%Y-%m-%d %H:%M")


def _short(text: str, keep: int = 34) -> str:
    """A long path from its end, which is the end that says which folder."""
    return text if len(text) <= keep else "…" + text[-(keep - 1):]


def _where(remote: Remote) -> str:
    """'there → here', each side shortened on its own so neither is lost."""
    return (f"{_short(remote.remote_path or '~', 30)} → "
            f"{_short(remote.local_path or '.')}")


def _line() -> QFrame:
    rule = QFrame()
    rule.setFrameShape(QFrame.HLine)
    rule.setStyleSheet("color:#2a3441")
    return rule


# --- the machines ---------------------------------------------------------

class ClustersDialog(QDialog):
    """
    The machines data comes off, and how ssh reaches each of them.

    A machine is a name and an ssh destination: an alias out of
    ``~/.ssh/config``, or ``user@machine``. Nothing about the key, the port
    or the jump host is asked for or kept here - ssh already knows all of
    that, and it is the one place that should.
    """

    def __init__(self, projects, parent=None):
        super().__init__(parent)
        self.projects = projects
        self.setWindowTitle("Clusters")
        self.setMinimumSize(680, 420)

        self.rows = QVBoxLayout()
        self.rows.setSpacing(6)

        holder = QWidget()
        holder_layout = QVBoxLayout(holder)
        holder_layout.setContentsMargins(0, 0, 0, 0)
        holder_layout.addLayout(self.rows)
        holder_layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(holder)
        scroll.setFrameShape(QFrame.NoFrame)

        add = QPushButton("+ Cluster")
        add.clicked.connect(self._add)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)

        buttons = QHBoxLayout()
        buttons.addWidget(add)
        buttons.addStretch(1)
        buttons.addWidget(close)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<b>Clusters</b>"))
        layout.addWidget(_faint(
            "the ssh host is what you would type after 'ssh' - an alias from "
            "~/.ssh/config, or user@machine. Keys and ports stay in ssh."
        ))
        layout.addWidget(scroll, 1)
        layout.addLayout(buttons)
        self._refresh()

    def _refresh(self) -> None:
        while self.rows.count():
            item = self.rows.takeAt(0)
            if item.widget():
                item.widget().setParent(None)

        if not self.projects.clusters:
            self.rows.addWidget(_faint("No cluster yet. Add one to sync from it."))
        for cluster in self.projects.clusters:
            self.rows.addWidget(self._row(cluster))

    def _row(self, cluster: Cluster) -> QWidget:
        name = QLineEdit(cluster.name)
        name.setPlaceholderText("Daint")
        name.editingFinished.connect(
            lambda: self._set(cluster, "name", name.text()))

        host = QLineEdit(cluster.host)
        host.setPlaceholderText("ssh host or user@machine")
        host.editingFinished.connect(
            lambda: self._set(cluster, "host", host.text()))

        root = QLineEdit(cluster.root)
        root.setPlaceholderText("/scratch/$USER   (optional, folders hang off it)")
        root.editingFinished.connect(
            lambda: self._set(cluster, "root", root.text()))

        test = QPushButton("Test")
        test.setToolTip("open an ssh connection and look for rsync on the far side")
        test.clicked.connect(lambda: self._test(cluster))

        remove = QPushButton("Remove")
        remove.clicked.connect(lambda: self._remove(cluster))

        grid = QGridLayout()
        grid.addWidget(QLabel("name"), 0, 0)
        grid.addWidget(name, 0, 1)
        grid.addWidget(QLabel("ssh host"), 0, 2)
        grid.addWidget(host, 0, 3)
        grid.addWidget(QLabel("root"), 1, 0)
        grid.addWidget(root, 1, 1, 1, 3)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(test)
        buttons.addWidget(remove)

        row = QFrame()
        row.setFrameShape(QFrame.StyledPanel)
        layout = QVBoxLayout(row)
        layout.addLayout(grid)
        layout.addLayout(buttons)
        return row

    def _set(self, cluster: Cluster, field: str, value: str) -> None:
        if getattr(cluster, field) == value.strip():
            return
        setattr(cluster, field, value.strip())
        self.projects.save()

    def _add(self) -> None:
        self.projects.add_cluster()
        self._refresh()

    def _remove(self, cluster: Cluster) -> None:
        using = [project.name or "unnamed"
                 for project in self.projects.projects
                 for remote in project.remotes if remote.cluster == cluster.id]
        question = f"Forget {cluster.name or cluster.host or 'this cluster'}?"
        if using:
            question += ("\n\nIt is used by " + ", ".join(sorted(set(using)))
                         + ". Their folders and rules are kept, but they will "
                           "have no machine to sync from.")
        if QMessageBox.question(self, "Remove cluster", question) != QMessageBox.Yes:
            return
        self.projects.remove_cluster(cluster)
        self._refresh()

    def _test(self, cluster: Cluster) -> None:
        """Try the connection, and say what came back either way."""
        if not cluster.host.strip():
            QMessageBox.warning(self, "Test", "Give it an ssh host first.")
            return

        self.setCursor(Qt.WaitCursor)
        try:
            remote = Remote(cluster=cluster.id, remote_path="", local_path=".")
            rsync.plan(remote, cluster, timeout=25)
        except SyncError as exc:
            self.unsetCursor()
            QMessageBox.warning(self, f"{cluster.host}", str(exc))
            return
        self.unsetCursor()
        QMessageBox.information(
            self, f"{cluster.host}",
            f"{cluster.host} answers, and has rsync.\n\n"
            f"Reading {cluster.root or 'the login folder'}."
        )


# --- one folder -----------------------------------------------------------

class RemoteDialog(QDialog):
    """
    One folder of a project: where it is, where it lands, what comes.

    `copied` is a folder made out of another one rather than from nothing.
    It is the same window - a copy is only a folder whose boxes are filled in
    already - but it says so, because two folders that read the same in the
    list would fetch the same files twice.
    """

    def __init__(self, projects, project: Project, remote: Remote, parent=None,
                 copied: bool = False):
        super().__init__(parent)
        self.projects = projects
        self.project = project
        self.remote = remote
        self.copied = copied
        self.setWindowTitle("Copy of a cluster folder" if copied
                            else "Cluster folder")
        self.setMinimumWidth(620)

        self.cluster = QComboBox()
        for cluster in projects.clusters:
            self.cluster.addItem(cluster.name or cluster.host, cluster.id)
        if not projects.clusters:
            self.cluster.addItem("no cluster set up yet", "")
        index = self.cluster.findData(remote.cluster)
        self.cluster.setCurrentIndex(max(index, 0))

        self.remote_path = QLineEdit(remote.remote_path)
        self.remote_path.setPlaceholderText("co2rr/prod   (under the cluster's root)")

        there = QPushButton("Browse…")
        there.setToolTip("walk the cluster's folders instead of typing one")
        there.clicked.connect(self._browse_there)

        remote_row = QHBoxLayout()
        remote_row.addWidget(self.remote_path, 1)
        remote_row.addWidget(there)

        self.local_path = QLineEdit(remote.local_path)
        self.local_path.setPlaceholderText(
            "prod   (inside the project folder, or an absolute path)")

        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)

        self.exclude = QLineEdit(", ".join(remote.rules.exclude))
        self.exclude.setPlaceholderText("*nvt*.out, *.trr, core.*")

        self.include = QLineEdit(", ".join(remote.rules.include))
        self.include.setPlaceholderText("empty for everything, or *.edr, *.log")

        self.max_size = QLineEdit(remote.rules.max_size)
        self.max_size.setPlaceholderText("500M   (empty for no limit)")

        local_row = QHBoxLayout()
        local_row.addWidget(self.local_path, 1)
        local_row.addWidget(browse)

        grid = QGridLayout()
        grid.addWidget(QLabel("cluster"), 0, 0)
        grid.addWidget(self.cluster, 0, 1)
        grid.addWidget(QLabel("folder there"), 1, 0)
        grid.addLayout(remote_row, 1, 1)
        grid.addWidget(QLabel("folder here"), 2, 0)
        grid.addLayout(local_row, 2, 1)
        grid.addWidget(QLabel("skip"), 3, 0)
        grid.addWidget(self.exclude, 3, 1)
        grid.addWidget(QLabel("only"), 4, 0)
        grid.addWidget(self.include, 4, 1)
        grid.addWidget(QLabel("size limit"), 5, 0)
        grid.addWidget(self.max_size, 5, 1)

        save = QPushButton("Save")
        save.setDefault(True)
        save.clicked.connect(self._save)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(cancel)
        buttons.addWidget(save)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "<b>A copy, to change into the folder beside it</b>" if copied
            else "<b>Where this project's data is</b>"))
        if copied:
            layout.addWidget(_wrapped(
                "the rules came with the copy and are its own from here on. "
                "Change what differs - usually the folder there - before "
                "saving, or the same files come down twice."
            ))
        layout.addLayout(grid)
        layout.addWidget(_wrapped(
            "skip and only are wildcards matched on the path below the "
            "folder; skip wins over only. Anything over the size limit is "
            "left there and listed by name, never dropped quietly."
        ))
        layout.addWidget(_line())
        layout.addLayout(buttons)

    def _browse_there(self) -> None:
        """Walk the cluster's folders rather than remembering one of them."""
        cluster = self.projects.cluster(self.cluster.currentData())
        if cluster is None:
            QMessageBox.information(
                self, "Browse",
                "Choose the cluster first: the folders offered are its.")
            return

        # imported here rather than at the top: the browser is built out of
        # the small parts of this module, so it cannot be imported into it
        from .browse_dialog import choose_folder

        chosen = choose_folder(cluster, self.remote_path.text().strip(), self)
        if chosen is not None:
            self.remote_path.setText(chosen)

    def _browse(self) -> None:
        """
        Open where the box already points, and at the project when it is empty.

        A relative folder is read against the project, the way it will be
        read when the sync runs. One that is not there yet - half typed, or
        about to be made - opens at the nearest folder above it that is,
        rather than wherever the file dialog was last.
        """
        typed = self.local_path.text().strip()
        start = (Remote(local_path=typed).local(self.project.path) if typed
                 else Path(self.project.path or "."))
        while not start.is_dir() and start.parent != start:
            start = start.parent

        folder = QFileDialog.getExistingDirectory(
            self, "Where the data lands here", str(start))
        if folder:
            self.local_path.setText(folder)

    def _save(self) -> None:
        try:
            rules = Rules(
                exclude=_patterns(self.exclude.text()),
                include=_patterns(self.include.text()),
                max_size=self.max_size.text().strip(),
            )
            rules.max_bytes()          # raises on a size that is not one
        except ValueError as exc:
            QMessageBox.warning(self, "Size limit", str(exc))
            return

        self.remote.cluster = self.cluster.currentData() or ""
        self.remote.remote_path = self.remote_path.text().strip()
        self.remote.local_path = self.local_path.text().strip()
        self.remote.rules = rules

        if self.remote not in self.project.remotes:
            self.project.remotes.append(self.remote)
        self.accept()


def _patterns(text: str) -> list[str]:
    """The wildcards typed into one box, comma separated."""
    return [part.strip() for part in text.split(",") if part.strip()]


# --- off the window's thread ----------------------------------------------

class PlanWorker(QThread):
    """Asks every cluster what it would send, one after another."""

    answered = pyqtSignal(object, object)   # Remote, Plan
    failed = pyqtSignal(object, str)        # Remote, why
    asking = pyqtSignal(str)

    def __init__(self, jobs, project_path, parent=None):
        super().__init__(parent)
        self.jobs = jobs                    # [(Remote, Cluster)]
        self.project_path = project_path
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        for remote, cluster in self.jobs:
            if self._stop:
                return
            self.asking.emit(f"asking {cluster.name or cluster.host}…")
            try:
                self.answered.emit(
                    remote, rsync.plan(remote, cluster, self.project_path))
            except SyncError as exc:
                self.failed.emit(remote, str(exc))


class RunWorker(QThread):
    """Fetches what was ticked, saying what has landed as it goes."""

    landed = pyqtSignal(str)                # a file, as it arrives
    finished_one = pyqtSignal(object, object)   # Plan, Result
    failed = pyqtSignal(object, str)        # Plan, why

    def __init__(self, work, parent=None):
        super().__init__(parent)
        self.work = work                    # [(Plan, [path])]
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        for plan, chosen in self.work:
            if self._stop:
                return
            try:
                result = rsync.run(
                    plan, chosen,
                    on_line=lambda item: self.landed.emit(item.path),
                    should_stop=lambda: self._stop,
                )
            except SyncError as exc:
                self.failed.emit(plan, str(exc))
                continue
            self.finished_one.emit(plan, result)


# --- the sync itself ------------------------------------------------------

class SyncDialog(QDialog):
    """
    A project's cluster folders, and what is new in them.

    Check asks; the tree is the answer, every file with a tick; Sync fetches
    the ticked ones. What the size limit held back sits in its own branch,
    unticked, so it is visible and can still be fetched deliberately.
    """

    def __init__(self, session, project: Project, parent=None):
        super().__init__(parent)
        self.session = session
        self.projects = session.projects
        self.project = project
        self.plans: list = []               # [Plan], indexed by the tree
        self.worker = None

        self.setWindowTitle(f"Sync — {project.name or 'project'}")
        self.setMinimumSize(860, 640)

        self.folders = QVBoxLayout()
        self.folders.setSpacing(6)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["what would come down", "size"])
        self.tree.setColumnWidth(0, 560)
        self.tree.setAlternatingRowColors(True)
        self.tree.itemChanged.connect(self._on_tick)

        self.status = _faint("Nothing asked for yet.")
        self.progress = QProgressBar()
        self.progress.setVisible(False)

        self.check = QPushButton("Check")
        self.check.setToolTip("ask each cluster what it would send; fetches nothing")
        self.check.clicked.connect(self.run_check)

        self.sync = QPushButton("Sync")
        self.sync.setEnabled(False)
        self.sync.clicked.connect(self.run_sync)

        self.stop = QPushButton("Stop")
        self.stop.setVisible(False)
        self.stop.clicked.connect(self._stop)

        clusters = QPushButton("Clusters…")
        clusters.clicked.connect(self._clusters)
        add = QPushButton("+ Folder")
        add.clicked.connect(self._add_folder)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)

        top = QHBoxLayout()
        top.addWidget(QLabel("<b>Data on clusters</b>"))
        top.addStretch(1)
        top.addWidget(clusters)
        top.addWidget(add)

        actions = QHBoxLayout()
        actions.addWidget(self.status, 1)
        actions.addWidget(self.stop)
        actions.addWidget(self.check)
        actions.addWidget(self.sync)
        actions.addWidget(close)

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addLayout(self.folders)
        layout.addWidget(_line())
        layout.addWidget(self.tree, 1)
        layout.addWidget(self.progress)
        layout.addLayout(actions)
        self._refresh_folders()

    # ------------------------------------------------------------- folders

    def _refresh_folders(self) -> None:
        while self.folders.count():
            item = self.folders.takeAt(0)
            if item.widget():
                item.widget().setParent(None)

        if not self.project.remotes:
            self.folders.addWidget(_faint(
                "No cluster folder yet. '+ Folder' says where this project's "
                "data lives and which of it to bring down."
            ))
        for remote in self.project.remotes:
            self.folders.addWidget(self._folder_row(remote))
        self.check.setEnabled(bool(self.project.remotes))

    def _folder_row(self, remote: Remote) -> QWidget:
        cluster = self.projects.cluster(remote.cluster)
        where = cluster.name or cluster.host if cluster else "cluster missing"

        on = QCheckBox()
        on.setChecked(remote.enabled)
        on.setToolTip("include this folder when checking and syncing")
        on.stateChanged.connect(lambda state: self._enable(remote, bool(state)))

        title = QLabel(f"<b>{where}</b>  {_where(remote)}")
        title.setToolTip(remote.label())
        if cluster is None:
            title.setStyleSheet("color:#e0803a")
            title.setToolTip(
                "this folder points at a cluster that is not set up on this "
                "machine; add it under 'Clusters…' to sync again"
            )

        detail = _faint(f"{remote.rules.describe()} · last sync "
                        f"{_stamp(remote.last_sync)}"
                        + (f" · {remote.last_result}" if remote.last_result else ""))

        edit = QPushButton("Edit")
        edit.clicked.connect(lambda: self._edit_folder(remote))
        copy = QPushButton("Copy")
        copy.setToolTip("another folder with these rules already filled in")
        copy.clicked.connect(lambda: self._copy_folder(remote))
        remove = QPushButton("Remove")
        remove.clicked.connect(lambda: self._remove_folder(remote))

        head = QHBoxLayout()
        head.addWidget(on)
        head.addWidget(title, 1)
        head.addWidget(edit)
        head.addWidget(copy)
        head.addWidget(remove)

        row = QFrame()
        row.setFrameShape(QFrame.StyledPanel)
        layout = QVBoxLayout(row)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(2)
        layout.addLayout(head)
        layout.addWidget(detail)
        return row

    def _enable(self, remote: Remote, on: bool) -> None:
        remote.enabled = on
        self._save()

    def _add_folder(self) -> None:
        if not self.projects.clusters:
            QMessageBox.information(
                self, "No cluster yet",
                "Add a cluster first: a name and the ssh host you would type "
                "after 'ssh'."
            )
            self._clusters()
            if not self.projects.clusters:
                return

        remote = Remote(cluster=self.projects.clusters[0].id)
        if RemoteDialog(self.projects, self.project, remote, self).exec_():
            self._save()
            self._refresh_folders()

    def _edit_folder(self, remote: Remote) -> None:
        if RemoteDialog(self.projects, self.project, remote, self).exec_():
            self._save()
            self._refresh_folders()

    def _copy_folder(self, remote: Remote) -> None:
        """
        The same folder again, to be changed into the one beside it.

        The window opens on the copy rather than it being kept straight away:
        a second folder identical to the first would fetch the same files
        into the same place, so what differs is asked for first. Cancelled,
        nothing is added.
        """
        copy = remote.copy()
        if not RemoteDialog(
                self.projects, self.project, copy, self, copied=True).exec_():
            return

        # next to the one it came from rather than at the end of the list:
        # the two are read together
        remotes = self.project.remotes
        if copy in remotes and remote in remotes:
            remotes.remove(copy)
            remotes.insert(remotes.index(remote) + 1, copy)

        self._save()
        self._refresh_folders()

    def _remove_folder(self, remote: Remote) -> None:
        if QMessageBox.question(
            self, "Remove folder",
            f"Stop syncing {remote.label()}?\n\nWhat has already been "
            f"downloaded stays where it is."
        ) != QMessageBox.Yes:
            return
        self.project.remotes = [r for r in self.project.remotes if r.id != remote.id]
        self._save()
        self._refresh_folders()

    def _clusters(self) -> None:
        ClustersDialog(self.projects, self).exec_()
        self._refresh_folders()

    def _save(self) -> None:
        self.session.save_project(self.project)

    # --------------------------------------------------------------- asking

    def run_check(self) -> None:
        """Ask every enabled folder's cluster what it would send."""
        jobs, missing = [], []
        for remote in self.project.remotes:
            if not remote.enabled:
                continue
            cluster = self.projects.cluster(remote.cluster)
            if cluster is None:
                missing.append(remote.label())
            else:
                jobs.append((remote, cluster))

        if missing:
            QMessageBox.warning(
                self, "Cluster missing",
                "These folders point at a cluster this machine does not know:\n  "
                + "\n  ".join(missing)
                + "\n\nAdd it under 'Clusters…' and it will sync again."
            )
        if not jobs:
            return

        self.tree.clear()
        self.plans = []
        self._busy(True, f"asking {len(jobs)} folder(s)…")

        self.worker = PlanWorker(jobs, self.project.path, self)
        self.worker.asking.connect(lambda text: self.status.setText(text))
        self.worker.answered.connect(self._add_plan)
        self.worker.failed.connect(self._plan_failed)
        self.worker.finished.connect(self._checked)
        self.worker.start()

    def _add_plan(self, remote: Remote, plan) -> None:
        """One cluster's answer, as a branch of the tree."""
        self.plans.append(plan)
        index = len(self.plans) - 1

        cluster = self.projects.cluster(remote.cluster)
        head = QTreeWidgetItem(self.tree, [
            f"{cluster.name or cluster.host if cluster else '?'} · "
            f"{_where(remote)} — {plan.describe()}",
            human(plan.total) if plan.items else "",
        ])
        head.setToolTip(0, f"{plan.source}  →  {plan.destination}")
        head.setFlags(head.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsAutoTristate)
        head.setCheckState(0, Qt.Checked if plan.items else Qt.Unchecked)
        head.setExpanded(True)

        for item in plan.items:
            child = QTreeWidgetItem(head, [item.path, human(item.size)])
            child.setFlags(child.flags() | Qt.ItemIsUserCheckable)
            child.setCheckState(0, Qt.Checked)
            child.setData(0, _ITEM, (index, item.path))
            child.setData(0, _SIZE, item.size)
            if not item.is_new:
                child.setToolTip(0, "already here, changed out there")

        if plan.skipped:
            # Held back, but never hidden: this is the branch that keeps a
            # file which grew past the limit from silently going missing.
            group = QTreeWidgetItem(head, [
                f"over the {remote.rules.max_size} limit — tick to fetch anyway",
                human(plan.skipped_total),
            ])
            group.setFlags(group.flags() | Qt.ItemIsUserCheckable
                           | Qt.ItemIsAutoTristate)
            group.setCheckState(0, Qt.Unchecked)
            group.setExpanded(True)
            for item in plan.skipped:
                child = QTreeWidgetItem(group, [item.path, human(item.size)])
                child.setFlags(child.flags() | Qt.ItemIsUserCheckable)
                child.setCheckState(0, Qt.Unchecked)
                child.setData(0, _ITEM, (index, item.path))
                child.setData(0, _SIZE, item.size)

    def _plan_failed(self, remote: Remote, why: str) -> None:
        head = QTreeWidgetItem(
            self.tree, [f"{_where(remote)} — could not ask", ""])
        head.setToolTip(0, why)
        head.setForeground(0, Qt.red)
        QTreeWidgetItem(head, [why.splitlines()[0], ""])
        head.setExpanded(True)

    def _checked(self) -> None:
        self._busy(False, "")
        self._on_tick()

    # -------------------------------------------------------------- ticking

    def _chosen(self) -> dict:
        """{plan index: [path]} for everything ticked."""
        chosen: dict[int, list[str]] = {}
        for index in range(self.tree.topLevelItemCount()):
            for item in _walk(self.tree.topLevelItem(index)):
                where = item.data(0, _ITEM)
                if where is not None and item.checkState(0) == Qt.Checked:
                    chosen.setdefault(where[0], []).append(where[1])
        return chosen

    def _on_tick(self, *_args) -> None:
        """Keep the button honest about what it is about to fetch."""
        if self.worker is not None and self.worker.isRunning():
            return

        chosen = self._chosen()
        files = sum(len(paths) for paths in chosen.values())
        size = sum(item.data(0, _SIZE) or 0
                   for index in range(self.tree.topLevelItemCount())
                   for item in _walk(self.tree.topLevelItem(index))
                   if item.data(0, _ITEM) is not None
                   and item.checkState(0) == Qt.Checked)

        self.sync.setText(f"Sync {files} files" if files else "Sync")
        self.sync.setEnabled(bool(files))
        if self.plans:
            self.status.setText(
                f"{files} files ticked, {human(size)}" if files
                else "nothing ticked" if any(p.items for p in self.plans)
                else "nothing new out there"
            )

    # ------------------------------------------------------------- fetching

    def run_sync(self) -> None:
        chosen = self._chosen()
        work = [(self.plans[index], paths) for index, paths in sorted(chosen.items())]
        if not work:
            return

        total = sum(len(paths) for _, paths in work)
        self.progress.setRange(0, total)
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self._busy(True, f"fetching {total} files…")
        self.stop.setVisible(True)

        self.worker = RunWorker(work, self)
        self.worker.landed.connect(self._landed)
        self.worker.finished_one.connect(self._one_done)
        self.worker.failed.connect(self._run_failed)
        self.worker.finished.connect(self._synced)
        self.worker.start()

    def _landed(self, path: str) -> None:
        self.progress.setValue(self.progress.value() + 1)
        self.status.setText(path)

    def _one_done(self, plan, result) -> None:
        """Remember what this folder came to, so the row can say it."""
        plan.remote.last_sync = now()
        plan.remote.last_result = result.describe()
        self._save()

    def _run_failed(self, plan, why: str) -> None:
        QMessageBox.warning(self, "Sync", f"{plan.remote.label()}\n\n{why}")

    def _synced(self) -> None:
        self.stop.setVisible(False)
        self.progress.setVisible(False)
        self._busy(False, "")
        fetched = self.progress.value()
        self.status.setText(f"{fetched} files fetched. Check again for what is left.")
        self._refresh_folders()
        self.session.message.emit(
            f"{self.project.name or 'project'}: {fetched} files synced")
        # what has landed changes what the folder holds, so the rest of the
        # window should look again
        self.session.look()

    def _stop(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.status.setText("stopping after this file…")

    # ----------------------------------------------------------------- misc

    def _busy(self, busy: bool, text: str) -> None:
        self.check.setEnabled(not busy and bool(self.project.remotes))
        self.sync.setEnabled(False if busy else self.sync.isEnabled())
        if text:
            self.status.setText(text)

    def reject(self) -> None:
        self._close_worker()
        super().reject()

    def accept(self) -> None:
        self._close_worker()
        super().accept()

    def _close_worker(self) -> None:
        """A window closed mid-transfer stops it rather than leaving it going."""
        worker, self.worker = self.worker, None
        if worker is not None and worker.isRunning():
            _let_go(worker)


# workers still going after the window that started them has closed
_LEAVING: set = set()


def _let_go(worker: QThread) -> None:
    """
    Ask a worker to stop, and let it outlive the window that started it.

    It cannot simply be waited on: rsync stops between files, and a large one
    can take minutes, so waiting would hold the window open on a close. It
    cannot simply be dropped either - a QThread freed while its thread runs
    ends the program, and a signal arriving in a closed window is worse than
    no signal at all. So it is cut loose from the window, kept alive here
    with nothing listening to it, and forgotten as it ends.
    """
    worker.stop()
    try:
        worker.disconnect()
    except TypeError:                       # nothing was connected
        pass
    worker.setParent(None)
    _LEAVING.add(worker)
    worker.finished.connect(lambda: _LEAVING.discard(worker))


def _walk(item: QTreeWidgetItem):
    """An item and everything under it."""
    yield item
    for index in range(item.childCount()):
        yield from _walk(item.child(index))
