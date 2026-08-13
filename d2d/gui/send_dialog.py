"""
The window that sends new runs to a cluster, and hands them to its queue.

The other direction of `sync_dialog`, and deliberately the same shape, so
that somebody who has synced data down already knows how this works::

    1  where they go     which machine, and which folder on it
    2  the runs          a run folder each, all ticked; untick to leave one
    3  then queue them   the launch script and the submit command, filled in
                         whenever the runs should also be handed to the queue
    4  Send              which checks, sends, and - if 3 is ticked - submits

All of it is live from the moment the window opens: nothing here is unlocked
by having pressed something else first. 'Send' asks the cluster what would
cross, sends it, and queues what went up, in that order and without stopping
in between - the check is rsync's dry run, which has to happen anyway, so it
is not a button of its own. What it answered fills the tree on the way past,
so the window still says file by file what was sent.

The one question asked is the one before it starts: how many runs, where
they land, and what is about to be queued. After that it runs.

Two things are asked for rather than guessed, because a wrong guess submits
the wrong thing: which file in the run folder is the launch script, and what
queues a job on that machine. The second is kept in a list that is edited
here and written to the registry, the way the machines are - so 'sbatch' or
whatever wrapper a group uses is typed once and offered ever after.

What is left behind
-------------------
A submitted run becomes a job on the Lab deck, with its id, so the project
says what is out there running. And the folder the runs were sent to can be
kept as one of the project's sync folders, which is what brings the results
back down again with the window that was already there.
"""
from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..projects import uid
from ..sync import Remote, Rules, SyncError, human, push, submit
from .browse_dialog import choose_folder
from .sync_dialog import ClustersDialog, _faint, _let_go, _line

# which run a top-level row of the tree stands for
_FOLDER = Qt.UserRole

# a run written with no name of its own is the folder itself
WHOLE = "the folder itself"


class SendDialog(QDialog):
    """Send the runs that were just written, and queue them."""

    def __init__(self, session, project, folder, runs, script: str = "",
                 parent=None):
        super().__init__(parent)
        self.session = session
        self.projects = session.projects
        self.project = project
        self.folder = Path(folder)
        # the run folders, by the names they were written under; a run with
        # no name of its own means the whole folder, and is not a name
        self.runs = [name for name in runs if str(name).strip()]
        # what the tab that wrote these runs called the launcher it copied
        # into them, which is a better answer than any remembered one
        self.script_name = (script or "").strip()
        self.upload = None                  # the last plan, once checked
        self.sent: list[str] = []           # the run folders that went up
        self.worker = None
        # whether a step is running: the buttons are off for as long as it is,
        # and one step starting the next must not turn them back on
        self._working = False

        self.setWindowTitle(f"Send to cluster — {project.name or 'project'}")
        self.setMinimumSize(880, 720)

        # the bottom row first: it holds the status line and the buttons the
        # sections above turn on and off as they are answered
        actions = self._actions()

        written = _faint(
            f"{len(self.runs)} run folder(s) written in {self.folder}"
            if self.runs else f"the run written into {self.folder}"
        )
        # a folder deep in somebody's home is longer than any window: wrapped
        # rather than left to widen this one past what it can be read in
        written.setWordWrap(True)

        inside = QWidget()
        layout = QVBoxLayout(inside)
        layout.addWidget(QLabel("<b>Send these runs to a cluster</b>"))
        layout.addWidget(written)
        layout.addWidget(self._where())
        layout.addWidget(self._what(), 1)
        layout.addWidget(self._queueing())

        scroll = QScrollArea()
        scroll.setWidget(inside)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)

        whole = QVBoxLayout(self)
        whole.addWidget(scroll, 1)
        whole.addWidget(self.progress)
        whole.addLayout(actions)

        self._refresh_runs()
        self._remember_or_offer()
        self._say_where()

    # -------------------------------------------------------------- 1 where

    def _where(self) -> QGroupBox:
        """Which machine, and which folder on it."""
        box = QGroupBox("Where they go")

        self.cluster = QComboBox()
        for cluster in self.projects.clusters:
            self.cluster.addItem(cluster.name or cluster.host, cluster.id)
        if not self.projects.clusters:
            self.cluster.addItem("no cluster set up yet", "")
        self.cluster.currentIndexChanged.connect(self._say_where)

        clusters = QPushButton("Clusters…")
        clusters.setToolTip("the machines, and the ssh host each of them is")
        clusters.clicked.connect(self._clusters)

        machine = QHBoxLayout()
        machine.addWidget(self.cluster, 1)
        machine.addWidget(clusters)

        self.remote_path = QLineEdit()
        self.remote_path.setPlaceholderText(
            "co2rr/new   (under the cluster's root; made if it is not there)")
        self.remote_path.setToolTip(
            "the folder out there the run folders land in, side by side. It "
            "is made if it does not exist yet, and nothing already in it is "
            "removed."
        )
        self.remote_path.textChanged.connect(self._say_where)

        there = QPushButton("Browse…")
        there.setToolTip(
            "walk the cluster's folders instead of typing one; a folder that "
            "is not there yet can be made from in there"
        )
        there.clicked.connect(self._browse_there)

        folder = QHBoxLayout()
        folder.addWidget(self.remote_path, 1)
        folder.addWidget(there)

        self.known = QComboBox()
        self.known.setToolTip(
            "the folders this project already syncs from, so runs can be sent "
            "to where their results are read back from"
        )
        self.known.addItem("a folder this project already syncs…", None)
        for remote in self.project.remotes:
            cluster = self.projects.cluster(remote.cluster)
            self.known.addItem(
                f"{cluster.name or cluster.host if cluster else '?'}: "
                f"{remote.remote_path or '~'}",
                (remote.cluster, remote.remote_path),
            )
        self.known.currentIndexChanged.connect(self._use_known)
        self.known.setVisible(bool(self.project.remotes))

        self.landing = _faint("")

        grid = QGridLayout(box)
        grid.addWidget(QLabel("cluster"), 0, 0)
        grid.addLayout(machine, 0, 1)
        grid.addWidget(QLabel("folder there"), 1, 0)
        grid.addLayout(folder, 1, 1)
        grid.addWidget(self.known, 2, 1)
        grid.addWidget(self.landing, 3, 1)
        return box

    def _use_known(self, _index: int) -> None:
        """Take a folder this project already syncs, machine and all."""
        chosen = self.known.currentData()
        if chosen is None:
            return
        cluster_id, remote_path = chosen
        index = self.cluster.findData(cluster_id)
        if index >= 0:
            self.cluster.setCurrentIndex(index)
        self.remote_path.setText(remote_path)

    def _browse_there(self) -> None:
        """
        Walk the cluster's folders rather than remembering one of them.

        Where the runs go is as often as not a folder that does not exist yet,
        which is why the browser can make one: walking to where it belongs and
        making it there is the same answer, checked.
        """
        cluster = self._cluster()
        if cluster is None:
            QMessageBox.information(
                self, "Browse",
                "Add a cluster first: a name and the ssh host you would type "
                "after 'ssh'."
            )
            self._clusters()
            return

        chosen = choose_folder(cluster, self.remote_path.text().strip(), self)
        if chosen is not None:
            self.remote_path.setText(chosen)

    def _clusters(self) -> None:
        """Add or edit the machines, and come back to the same choice."""
        wanted = self.cluster.currentData()
        ClustersDialog(self.projects, self).exec_()

        self.cluster.blockSignals(True)
        self.cluster.clear()
        for cluster in self.projects.clusters:
            self.cluster.addItem(cluster.name or cluster.host, cluster.id)
        if not self.projects.clusters:
            self.cluster.addItem("no cluster set up yet", "")
        self.cluster.setCurrentIndex(max(self.cluster.findData(wanted), 0))
        self.cluster.blockSignals(False)
        self._say_where()

    def _cluster(self):
        return self.projects.cluster(self.cluster.currentData())

    def _say_where(self, *_args) -> None:
        """Show the destination as rsync will be given it, before it is."""
        cluster = self._cluster()
        typed = self.remote_path.text().strip()
        if cluster is None:
            self.landing.setText("no cluster chosen")
        elif not typed:
            self.landing.setText("say which folder on it the runs go into")
        else:
            self.landing.setText(f"they land in  {cluster.destination(typed)}")
        self._on_tick()

    # --------------------------------------------------------------- 2 what

    def _what(self) -> QGroupBox:
        """The runs, and afterwards the files each of them sent."""
        box = QGroupBox("What goes up")

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["what is sent", "size"])
        self.tree.setColumnWidth(0, 560)
        self.tree.setAlternatingRowColors(True)
        self.tree.setMinimumHeight(220)
        self.tree.itemChanged.connect(self._on_tick)

        hint = _faint(
            "untick a run to leave it here. What actually crosses is worked "
            "out when 'Send' is pressed - a run already out there and "
            "unchanged sends nothing - and is listed here as it goes."
        )
        hint.setWordWrap(True)

        layout = QVBoxLayout(box)
        layout.addWidget(hint)
        layout.addWidget(self.tree, 1)
        return box

    def _refresh_runs(self) -> None:
        """One row per run folder, before anything has been asked."""
        self.tree.blockSignals(True)
        self.tree.clear()
        for name in (self.runs or [WHOLE]):
            item = QTreeWidgetItem(self.tree, [name, ""])
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(0, Qt.Checked)
            item.setData(0, _FOLDER, name)
        self.tree.blockSignals(False)

    def _wanted_folders(self) -> list[str]:
        """The run folders ticked, by name; empty means the whole folder."""
        wanted = []
        for index in range(self.tree.topLevelItemCount()):
            item = self.tree.topLevelItem(index)
            if item.checkState(0) != Qt.Unchecked and item.data(0, _FOLDER) != WHOLE:
                wanted.append(item.data(0, _FOLDER))
        return wanted

    def _on_tick(self, *_args) -> None:
        """
        Keep the buttons honest about what they are about to do.

        Everything a press of 'Send' depends on runs through here: the machine
        and the folder on it, which runs are ticked, and whether they are to
        be queued as well - which is what the button says it will do.
        """
        if self._working:
            return

        runs = len(self._wanted_folders()) if self.runs else 1
        queue = self.queueing.isChecked()
        self.send.setText(
            ("Send and submit" if queue else "Send")
            + (f" {runs} run(s)" if self.runs else ""))
        # both buttons want the same three things: a machine, a folder on it,
        # and a run to do it to
        ready = (bool(runs) and self._cluster() is not None
                 and bool(self.remote_path.text().strip()))
        self.send.setEnabled(ready)
        self.submit.setEnabled(ready)

    # ------------------------------------------------------------ 3 queuing

    def _queueing(self) -> QGroupBox:
        """
        What turns a folder on a cluster into a job in its queue.

        Filled in whenever it is wanted, rather than unlocked by a send that
        has already happened: ticking it here is how 'Send' is told to carry
        on into the queue once the runs are out there. Unticked, nothing is
        submitted and none of this is read.
        """
        self.queueing = QGroupBox("Then queue them")
        self.queueing.setCheckable(True)
        self.queueing.setChecked(False)
        self.queueing.toggled.connect(self._on_tick)
        self.queueing.setToolTip(
            "tick this and 'Send' carries on into the queue: each run folder "
            "that went up is handed to the cluster, one job each"
        )

        self.script = QLineEdit()
        self.script.setPlaceholderText("energy.bash")
        self.script.setToolTip(
            "the launch script, by its name inside the run folder - the file "
            "the queue is handed. Named rather than guessed: a run folder "
            "holds several things that look like one."
        )

        self.command = QComboBox()
        self.command.setToolTip(
            "what asks the queue for a job on that machine. The list is "
            "yours: 'Commands…' adds the wrapper your group uses."
        )
        self._refresh_commands()

        commands = QPushButton("Commands…")
        commands.setToolTip("edit the list of submit commands, kept for good")
        commands.clicked.connect(self._commands)

        test = QPushButton("Test")
        test.setToolTip("look for that command on the cluster, without submitting")
        test.clicked.connect(self._test_command)

        how = QHBoxLayout()
        how.addWidget(self.command, 1)
        how.addWidget(commands)
        how.addWidget(test)

        self.submitted = QListWidget()
        self.submitted.setMaximumHeight(110)
        self.submitted.setToolTip(
            "what the queue answered, one run at a time - the job id when it "
            "gave one, and why not when it did not"
        )

        self.submit = QPushButton("Submit only")
        self.submit.setToolTip(
            "queue the ticked runs as they already are on the cluster, "
            "without sending anything first - a run that was sent earlier, or "
            "one being started again"
        )
        self.submit.clicked.connect(self.run_submit)

        self.as_jobs = QCheckBox("keep them as jobs on the Lab deck")
        self.as_jobs.setChecked(True)
        self.as_jobs.setToolTip(
            "each submitted run becomes a job of this project, with its id, "
            "so the deck says what is out there running"
        )

        bottom = QHBoxLayout()
        bottom.addWidget(self.as_jobs, 1)
        bottom.addWidget(self.submit)

        grid = QGridLayout()
        grid.addWidget(QLabel("launch script"), 0, 0)
        grid.addWidget(self.script, 0, 1)
        grid.addWidget(QLabel("submit with"), 1, 0)
        grid.addLayout(how, 1, 1)

        layout = QVBoxLayout(self.queueing)
        layout.addLayout(grid)
        layout.addWidget(self.submitted)
        layout.addLayout(bottom)
        return self.queueing

    def _refresh_commands(self, wanted: str | None = None) -> None:
        """Offer the commands there are, staying on the one in use."""
        if wanted is None:
            wanted = self.command.currentData()

        self.command.blockSignals(True)
        self.command.clear()
        for command in self.projects.commands:
            self.command.addItem(command.describe(), command.id)
        if not self.projects.commands:
            self.command.addItem("no submit command yet", None)
        self.command.setCurrentIndex(max(self.command.findData(wanted), 0))
        self.command.blockSignals(False)

    def _commands(self) -> None:
        wanted = self.command.currentData()
        CommandsDialog(self.projects, self).exec_()
        self._refresh_commands(wanted)

    def _command(self):
        return self.projects.command(self.command.currentData())

    def _test_command(self) -> None:
        """Is that command even on the machine? Asked before forty runs are."""
        cluster, command = self._cluster(), self._command()
        if cluster is None or command is None or not command.command.strip():
            return

        self.setCursor(Qt.WaitCursor)
        try:
            found = submit.where(cluster, command)
        except SyncError as exc:
            self.unsetCursor()
            QMessageBox.warning(self, "Test", str(exc))
            return
        self.unsetCursor()

        if found:
            QMessageBox.information(
                self, "Test",
                f"{command.command} is {found} on {cluster.host}.")
        else:
            QMessageBox.warning(
                self, "Test",
                f"{cluster.host} has no {command.command.split()[0]} on the "
                f"PATH of a non-interactive shell.\n\nThat is often a module "
                f"that is only loaded by an interactive login: give the full "
                f"path here, or a wrapper that loads what it needs."
            )

    # ------------------------------------------------------------- 4 acting

    def _actions(self) -> QHBoxLayout:
        self.status = _faint("Nothing asked for yet.")
        self.progress = QProgressBar()
        self.progress.setVisible(False)

        self.send = QPushButton("Send")
        self.send.setEnabled(False)
        self.send.setToolTip(
            "ask the cluster what would cross, send it, and - when 'Then "
            "queue them' is ticked - hand what went up to the queue"
        )
        self.send.clicked.connect(self.run_send)

        self.stop = QPushButton("Stop")
        self.stop.setVisible(False)
        self.stop.clicked.connect(self._stop)

        close = QPushButton("Close")
        close.clicked.connect(self.accept)

        row = QHBoxLayout()
        row.addWidget(self.status, 1)
        row.addWidget(self.stop)
        row.addWidget(self.send)
        row.addWidget(close)
        return row

    def run_send(self) -> None:
        """
        The whole of it: check, send, and queue what went up if asked to.

        The check is rsync's dry run, which has to be made before anything can
        be sent, so it is made here rather than asked for - and what it comes
        back with is put in the tree on the way past. Each step starts the
        next one when it lands, so the only thing that stops the run part way
        is something going wrong, or 'Stop'.
        """
        cluster = self._cluster()
        if cluster is None:
            QMessageBox.information(
                self, "No cluster",
                "Add a cluster first: a name and the ssh host you would type "
                "after 'ssh'."
            )
            self._clusters()
            return

        if self.runs and not self._wanted_folders():
            QMessageBox.information(
                self, "Send",
                "Nothing is ticked, so there is nothing to send. Tick the "
                "runs that should go up."
            )
            return

        if self.queueing.isChecked() and not self._can_queue():
            return
        if not self._agreed(cluster):
            return

        self.upload = None
        self.sent = []
        self.submitted.clear()
        self._busy(True, f"asking {cluster.name or cluster.host}…")
        self.worker = PlanWorker(
            self.folder, cluster, self.remote_path.text().strip(),
            self._wanted_folders(), self)
        self.worker.answered.connect(self._checked)
        self.worker.failed.connect(self._went_wrong)
        self.worker.finished.connect(self._check_over)
        self.worker.start()

    def _can_queue(self) -> bool:
        """
        Whether there is enough to queue with - asked before anything is sent.

        A missing launch script or submit command is worth saying now: the
        send is about to happen either way, and finding out afterwards that
        nothing could be submitted is finding out too late.
        """
        command = self._command()
        if command is None or not command.command.strip():
            QMessageBox.information(
                self, "Submit",
                "There is no submit command to run. 'Commands…' is where "
                "sbatch, qsub or whatever queues a job on that machine is "
                "written down - once, and it is offered ever after."
            )
            return False
        if not self.script.text().strip():
            QMessageBox.information(
                self, "Submit",
                "Say which file in the run folder is the launch script - the "
                "one the queue is handed."
            )
            return False
        return True

    def _agreed(self, cluster) -> bool:
        """
        The one question, asked before the run rather than during it.

        What a check used to be looked at for is said here instead: how many
        runs, and where they land. What is about to be queued is said in the
        same breath, because that is the half of it that cannot be undone.
        """
        wanted = self._wanted_folders()
        how_many = f"{len(wanted)} run folder(s)" if wanted else "the folder"
        question = (
            f"Send {how_many} to "
            f"{cluster.destination(self.remote_path.text().strip())}?"
        )
        if self.queueing.isChecked():
            question += (
                f"\n\nThen queue each of them with "
                f"'{self._command().line(self.script.text().strip())}'. "
                f"Nothing here can call a job back once the queue has it."
            )
        return QMessageBox.question(self, "Send", question) == QMessageBox.Yes

    def _checked(self, upload) -> None:
        """The answer, as files under the run folders that were asked about."""
        self.upload = upload
        self.tree.blockSignals(True)

        for index in range(self.tree.topLevelItemCount()):
            head = self.tree.topLevelItem(index)
            head.takeChildren()
            name = head.data(0, _FOLDER)
            mine = (upload.items if name == WHOLE else upload.of(name))

            for item in mine:
                shown = (item.path if name == WHOLE
                         else item.path[len(name) + 1:])
                child = QTreeWidgetItem(head, [shown, human(item.size)])
                if not item.is_new:
                    child.setToolTip(0, "already out there, changed here")

            lands_in = (upload.remote_path if name == WHOLE
                        else upload.landing(name))
            head.setToolTip(0, f"lands in {lands_in}")
            # a run with nothing to send is either already out there and
            # unchanged, or one that was unticked before the check - and
            # those are worth telling apart
            asked = name == WHOLE or name in upload.folders
            head.setText(1, human(sum(item.size for item in mine)) if mine
                         else "already there" if asked else "left here")
            head.setExpanded(len(mine) <= 12)
        self.tree.blockSignals(False)

        self.status.setText(upload.describe())
        self._start_send()

    def _check_over(self) -> None:
        """
        A check that came back with nothing at all ends the run here.

        Which is 'Stop' pressed while it was being asked: the plan never
        arrives, so nothing starts the send, and the window would otherwise
        sit there with its buttons off.
        """
        if self.upload is None and self._working:
            self.status.setText("stopped")
            self._done()

    def _start_send(self) -> None:
        """Send the whole of what the check said would cross."""
        self.progress.setRange(0, len(self.upload.items))
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.stop.setVisible(True)
        self._busy(True, f"sending {len(self.upload.items)} files…")

        self.worker = SendWorker(self.upload, None, self)
        self.worker.gone.connect(self._gone)
        self.worker.done.connect(self._sent)
        self.worker.failed.connect(self._went_wrong)
        self.worker.start()

    def _gone(self, path: str) -> None:
        self.progress.setValue(self.progress.value() + 1)
        self.status.setText(path)

    def _sent(self, result) -> None:
        """
        What went up, and - unless it was stopped - what is queued next.

        The runs that sent at least one file are the ones that can be queued;
        a run that was already out there unchanged counts as sent, because it
        is there.
        """
        self.progress.setVisible(False)
        self.stop.setVisible(False)
        self.sent = self._folders_of(result.transferred)
        self.status.setText(
            f"{result.describe()} → {self.upload.remote_path}")
        self.session.message.emit(
            f"{self.project.name or 'project'}: {result.describe()} sent to "
            f"{self.upload.cluster.name or self.upload.cluster.host}")
        self._remember()

        if result.cancelled:
            # half of them are out there, and half a run is not a job
            self._done()
            return
        if self.queueing.isChecked():
            self._start_submit()
        else:
            self._done()

    def _start_submit(self) -> None:
        """Queue what has just gone up, in the folder it went up to."""
        if self.runs and not self.sent:
            self.status.setText("nothing went up, so nothing was queued")
            self._done()
            return
        self._submit_in(self.upload.remote_path)

    def _folders_of(self, transferred: list[str]) -> list[str]:
        """Which run folders those files belong to, in the order they were in."""
        if not self.runs:
            return []
        sent = set()
        for path in transferred:
            for name in self.runs:
                if path.startswith(name.strip("/") + "/"):
                    sent.add(name)
        # a run already out there and unchanged sends nothing, and is still
        # a run that is out there and can be queued
        ticked = self._wanted_folders()
        return [name for name in ticked
                if name in sent or not self.upload.of(name)]

    def _went_wrong(self, why: str) -> None:
        """A step that could not be made; nothing after it is started."""
        self.progress.setVisible(False)
        self.stop.setVisible(False)
        QMessageBox.warning(self, "Send", why)
        self.status.setText("the send stopped")
        self._busy(False, "")

    # ----------------------------------------------------------- 5 queueing

    def run_submit(self) -> None:
        """
        Queue the ticked runs as they already are on the cluster.

        The way in for runs that are out there already - sent a moment ago, or
        last week, or being started again after a walltime. Nothing is sent
        first, so what is on the cluster is what runs.
        """
        cluster = self._cluster()
        if cluster is None or not self._can_queue():
            return

        remote_path = cluster.path_to(self.remote_path.text().strip())
        folders = self._wanted_folders()
        if QMessageBox.question(
            self, "Submit",
            f"Queue {len(folders) or 1} run(s) already in "
            f"{cluster.host}:{remote_path} with "
            f"'{self._command().line(self.script.text().strip())}'?\n\n"
            f"Nothing is sent first: what is out there is what runs. Nothing "
            f"here can call a job back once the queue has it."
        ) != QMessageBox.Yes:
            return

        self.sent = folders
        self.submitted.clear()
        self._submit_in(remote_path)

    def _submit_in(self, remote_path: str) -> None:
        """Hand `self.sent` to the queue, one folder under `remote_path` each."""
        self.progress.setRange(0, len(self.sent) or 1)
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.stop.setVisible(True)
        self._busy(True, f"submitting {len(self.sent) or 1} run(s)…")

        self.worker = SubmitWorker(
            self._cluster(), remote_path, self.sent,
            self.script.text().strip(), self._command(), self)
        self.worker.answered.connect(self._submitted)
        self.worker.failed.connect(
            lambda why: QMessageBox.warning(self, "Submit", why))
        self.worker.finished.connect(self._all_submitted)
        self.worker.start()

    def _submitted(self, submission) -> None:
        """One run's answer, as a line and - when it took - as a job."""
        self.progress.setValue(self.progress.value() + 1)
        self.submitted.addItem(submission.describe())
        self.status.setText(submission.describe())

        if not submission.ok or not self.as_jobs.isChecked():
            return
        cluster = self._cluster()
        self.project.jobs.append({
            "id": uid(),
            "desc": f"{submission.folder} — {self.script.text().strip()}",
            "jobid": submission.job_id,
            "status": "queued",
            "machine": (cluster.name or cluster.host) if cluster else "",
        })

    def _all_submitted(self) -> None:
        self.session.save_project(self.project)
        self.session.message.emit(
            f"{self.submitted.count()} run(s) submitted")
        self._done()

    def _done(self) -> None:
        """The end of a run, at whichever step it ended."""
        self.progress.setVisible(False)
        self.stop.setVisible(False)
        self._busy(False, "")
        self._offer_a_remote()

    # -------------------------------------------------- what is remembered

    def _remember_or_offer(self) -> None:
        """
        Start on what the last send used, or on the folder this project syncs.

        A project that has sent runs before is asking the same question again
        and should not be asked it again; one that has only ever pulled data
        down still knows a folder on a machine, and that is the best offer
        there is.
        """
        said = dict(self.project.send or {})
        cluster_id = said.get("cluster") or ""
        remote_path = said.get("remote_path") or ""

        if not cluster_id and self.project.remotes:
            first = self.project.remotes[0]
            cluster_id, remote_path = first.cluster, first.remote_path

        index = self.cluster.findData(cluster_id)
        if index >= 0:
            self.cluster.setCurrentIndex(index)
        self.remote_path.setText(remote_path)

        # the launcher these runs were actually given first, whatever the
        # last send happened to be told
        self.script.setText(self.script_name or said.get("script", ""))
        if said.get("command"):
            self._refresh_commands(said["command"])

    def _remember(self) -> None:
        """Keep what this send was told, for the next one."""
        command = self._command()
        self.project.send = {
            "cluster": self.cluster.currentData() or "",
            "remote_path": self.remote_path.text().strip(),
            "script": self.script.text().strip(),
            "command": command.id if command else "",
        }
        self.session.save_project(self.project)

    def _offer_a_remote(self) -> None:
        """
        Offer to sync this folder back down, once something is in it.

        The point of sending runs is the results, and the results come back
        the way everything else does. A folder the project already syncs is
        not offered twice, and one that nothing was ever sent to is not
        offered at all.
        """
        if self.upload is None:
            return
        cluster_id = self.cluster.currentData() or ""
        remote_path = self.upload.remote_path
        if any(remote.cluster == cluster_id
               and remote.remote_path.strip("/") == remote_path.strip("/")
               for remote in self.project.remotes):
            return

        if QMessageBox.question(
            self, "Sync it back",
            f"Keep {remote_path} as one of this project's cluster folders?"
            f"\n\nIt is how the results come back down: the Lab deck's sync "
            f"window will check it with the rest."
        ) != QMessageBox.Yes:
            return

        self.project.remotes.append(Remote(
            cluster=cluster_id,
            remote_path=remote_path,
            local_path=self._under_the_project(),
            rules=Rules(),
        ))
        self.session.save_project(self.project)
        self.session.message.emit(f"{remote_path} added to the sync folders")

    def _under_the_project(self) -> str:
        """
        Where the results land, said against the project when it can be.

        A relative local path is read against the project folder, so a
        project moved to another machine still syncs to the right place; an
        absolute one is only right where it was written.
        """
        root = self.project.path
        if root is None:
            return str(self.folder)
        try:
            inside = self.folder.resolve().relative_to(Path(root).resolve())
        except (ValueError, OSError):
            return str(self.folder)
        return str(inside)

    # ----------------------------------------------------------------- misc

    def _busy(self, busy: bool, text: str) -> None:
        """Nothing can be started while something is running."""
        self._working = busy
        if busy:
            self.send.setEnabled(False)
            self.submit.setEnabled(False)
        else:
            self._on_tick()
        if text:
            self.status.setText(text)

    def _stop(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.status.setText("stopping…")

    def reject(self) -> None:
        self._close_worker()
        super().reject()

    def accept(self) -> None:
        self._close_worker()
        super().accept()

    def _close_worker(self) -> None:
        worker, self.worker = self.worker, None
        if worker is not None and worker.isRunning():
            _let_go(worker)


# --- the list of submit commands -------------------------------------------

class CommandsDialog(QDialog):
    """
    The ways a job is asked for, edited once and kept for good.

    The same list the machines are: written into the registry, offered to
    every project, and nothing but text - a name to recognise it by and the
    line of shell that is run in the run folder with the script's name after
    it. Flags belong in the line ('sbatch --account=xyz'), and anything more
    involved belongs in a wrapper on the cluster.
    """

    def __init__(self, projects, parent=None):
        super().__init__(parent)
        self.projects = projects
        self.setWindowTitle("Submit commands")
        self.setMinimumSize(640, 400)

        self.rows = QVBoxLayout()
        self.rows.setSpacing(6)

        holder = QWidget()
        inside = QVBoxLayout(holder)
        inside.setContentsMargins(0, 0, 0, 0)
        inside.addLayout(self.rows)
        inside.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(holder)
        scroll.setFrameShape(QFrame.NoFrame)

        add = QPushButton("+ Command")
        add.clicked.connect(self._add)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)

        buttons = QHBoxLayout()
        buttons.addWidget(add)
        buttons.addStretch(1)
        buttons.addWidget(close)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<b>How a job is asked for</b>"))
        layout.addWidget(_faint(
            "run in the run folder with the launch script's name after it, so "
            "'sbatch' becomes 'sbatch energy.bash'. Flags go in the command."
        ))
        layout.addWidget(scroll, 1)
        layout.addWidget(_line())
        layout.addLayout(buttons)
        self._refresh()

    def _refresh(self) -> None:
        while self.rows.count():
            item = self.rows.takeAt(0)
            if item.widget():
                item.widget().setParent(None)

        if not self.projects.commands:
            self.rows.addWidget(_faint(
                "No submit command. Add one - sbatch, qsub, or whatever "
                "queues a job on your machine."
            ))
        for command in self.projects.commands:
            self.rows.addWidget(self._row(command))

    def _row(self, command) -> QWidget:
        name = QLineEdit(command.name)
        name.setPlaceholderText("SLURM")
        name.editingFinished.connect(
            lambda: self._set(command, "name", name.text()))

        line = QLineEdit(command.command)
        line.setPlaceholderText("sbatch")
        line.editingFinished.connect(
            lambda: self._set(command, "command", line.text()))

        note = QLineEdit(command.note)
        note.setPlaceholderText("what it is for, if it needs saying")
        note.editingFinished.connect(
            lambda: self._set(command, "note", note.text()))

        remove = QPushButton("Remove")
        remove.clicked.connect(lambda: self._remove(command))

        grid = QGridLayout()
        grid.addWidget(QLabel("name"), 0, 0)
        grid.addWidget(name, 0, 1)
        grid.addWidget(QLabel("command"), 0, 2)
        grid.addWidget(line, 0, 3)
        grid.addWidget(QLabel("note"), 1, 0)
        grid.addWidget(note, 1, 1, 1, 3)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(remove)

        row = QFrame()
        row.setFrameShape(QFrame.StyledPanel)
        layout = QVBoxLayout(row)
        layout.addLayout(grid)
        layout.addLayout(buttons)
        return row

    def _set(self, command, field: str, value: str) -> None:
        if getattr(command, field) == value.strip():
            return
        setattr(command, field, value.strip())
        self.projects.save()

    def _add(self) -> None:
        self.projects.add_command()
        self._refresh()

    def _remove(self, command) -> None:
        self.projects.remove_command(command)
        self._refresh()


# --- off the window's thread -----------------------------------------------

class PlanWorker(QThread):
    """Asks the cluster what would go up."""

    answered = pyqtSignal(object)           # Upload
    failed = pyqtSignal(str)

    def __init__(self, folder, cluster, remote_path, only, parent=None):
        super().__init__(parent)
        self.folder = folder
        self.cluster = cluster
        self.remote_path = remote_path
        self.only = only
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        try:
            upload = push.plan(self.folder, self.cluster, self.remote_path,
                               only=self.only)
        except SyncError as exc:
            self.failed.emit(str(exc))
            return
        if not self._stop:
            self.answered.emit(upload)


class SendWorker(QThread):
    """Sends what was ticked, saying what has gone as it goes."""

    gone = pyqtSignal(str)                  # a file, as it crosses
    done = pyqtSignal(object)               # Result
    failed = pyqtSignal(str)

    def __init__(self, upload, chosen, parent=None):
        super().__init__(parent)
        self.upload = upload
        self.chosen = chosen
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        try:
            result = push.send(
                self.upload, self.chosen,
                on_line=lambda item: self.gone.emit(item.path),
                should_stop=lambda: self._stop,
            )
        except SyncError as exc:
            self.failed.emit(str(exc))
            return
        self.done.emit(result)


class SubmitWorker(QThread):
    """Hands each run folder to the queue, one ssh call at a time."""

    answered = pyqtSignal(object)           # Submission
    failed = pyqtSignal(str)

    def __init__(self, cluster, remote_path, folders, script, command,
                 parent=None):
        super().__init__(parent)
        self.cluster = cluster
        self.remote_path = remote_path
        self.folders = folders
        self.script = script
        self.command = command
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        try:
            submit.run(
                self.cluster, self.remote_path, self.folders, self.script,
                self.command,
                on_done=lambda one: self.answered.emit(one),
                should_stop=lambda: self._stop,
            )
        except SyncError as exc:
            self.failed.emit(str(exc))
