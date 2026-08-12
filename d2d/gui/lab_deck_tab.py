"""
Lab deck: every project on one screen, and what each of them is waiting for.

Nothing here reads a calculation. It is the other half of the work - which
projects are running, what the one thing to do next on each of them is, what
is queued where, what is blocked, and what one keeps meaning to check. The
window is deliberately manual about all of that: a job list that pretends to
know the queue is a job list that lies, so the numbers are typed in, and the
'Cluster check' button says which commands to type them from.

Moving the data is the exception, and 'Sync…' on a project does it (see
`d2d.sync` and `sync_dialog`). A queue status goes stale the moment it is
read, which is why it is not fetched; a file transfer says exactly what it
did and can be repeated, so there is nothing to lie about.

What it shows is `d2d.projects` and nothing else, so the same projects are the
ones the Analysis tab plots - a project is a folder, a status and a log at
once. Editing writes straight through to the registry, which is what makes it
still be there tomorrow.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from PyQt5.QtCore import QDate, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QPainter
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDateEdit,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..projects import (
    JOB_STATUSES,
    PRIORITIES,
    STATUSES,
    Project,
    uid,
)
from .session import Session
from .sync_dialog import ClustersDialog, SyncDialog

# what each status is drawn in, as the page this was ported from draws them
COLOURS = {
    "Planning": "#6f9bd1",
    "Running": "#1aa392",
    "Analyzing": "#8c62d6",
    "Stalled": "#d97a2b",
    "Writing": "#b99618",
    "Done": "#6d8a86",
}
JOB_COLOURS = {"queued": "#8299ad", "running": "#1aa392",
               "done": "#6d8a86", "failed": "#d0402a"}
AMBER = "#b07d18"
RED = "#c0392b"

ALL = "All"
CARD_WIDTH = 360

CLUSTER_CHECK = """\
The deck is deliberately manual for the thinking parts. The queue is the one
thing worth pulling with a command: ssh into each machine and run these, then
type the numbers into a project.

  SLURM
    squeue -u $USER --format="%.10i %.30j %.8T %.10M %.6D %R"
    sacct -u $USER --starttime now-1days \\
          --format=JobID,JobName%30,State,Elapsed,ExitCode

  PBS / Torque / SGE
    qstat -u $USER
    qstat -f | grep -A2 $USER

  High throughput - counts, not individual jobs
    sacct -u $USER --starttime now-2days -X -n -o State | sort | uniq -c
    squeue -u $USER -h -t running | wc -l
    squeue -u $USER -h -t pending | wc -l

  Driven by a workflow manager? Ask it directly
    verdi process list -a -p1                    # AiiDA
    lpad get_fws -d count                        # FireWorks
    snakemake --summary | tail -n +2 | wc -l     # Snakemake

  One line to paste back, as an alias in ~/.bashrc on each cluster
    alias deck='echo "=== $(hostname) $(date +%F\\ %H:%M) ==="; \\
      squeue -u $USER --format="%.30j %.8T %.10M %R"; echo "-- disk --"; \\
      du -sh /scratch/$USER/* 2>/dev/null | sort -h | tail -8'

Paste the output into a project's log, or update its job rows by hand. That
keeps the deck honest without building a whole pipeline.
"""


# --- small things the deck draws with --------------------------------------


class SegmentBar(QWidget):
    """How far a campaign has got: done, running, failed, and what is left."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(6)
        self.counts = (0, 0, 0, 0)      # total, done, running, failed

    def show_counts(self, total, done, running, failed) -> None:
        self.counts = (total, done, running, failed)
        self.update()

    def paintEvent(self, event):  # noqa: N802 (Qt name)
        total, done, running, failed = self.counts
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#d8dde2"))
        if total <= 0:
            return

        left = 0.0
        for count, colour in ((done, JOB_COLOURS["done"]),
                              (running, JOB_COLOURS["running"]),
                              (failed, JOB_COLOURS["failed"])):
            width = self.width() * min(count / total, 1.0)
            painter.fillRect(int(left), 0, int(width) + 1, self.height(),
                             QColor(colour))
            left += width


def _pill(text: str, colour: str) -> QLabel:
    """A word in a coloured box: a status, a priority, a count."""
    label = QLabel(text)
    label.setStyleSheet(
        f"color:{colour}; border:1px solid {colour}; border-radius:7px;"
        f"padding:1px 7px; font-weight:600;"
    )
    label.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
    return label


def _when(deadline: str) -> tuple[str, str]:
    """A deadline as it is read on a card: how far off, and in what colour."""
    if not deadline:
        return "", ""
    project = Project(deadline=deadline)
    days = project.days_until()
    if days is None:
        return "", ""
    try:
        shown = datetime.strptime(deadline, "%Y-%m-%d").strftime("%d %b")
    except ValueError:
        return "", ""
    if days < 0:
        return f"{shown} · {abs(days)}d over", RED
    return f"{shown} · {days}d", AMBER if days < 7 else "#555"


# --- one project on the deck -----------------------------------------------


class ProjectCard(QFrame):
    """One project, said in the six lines one actually looks at."""

    opened = pyqtSignal(str)      # the project's id

    def __init__(self, project: Project, parent=None):
        super().__init__(parent)
        self.project = project
        self.setFrameShape(QFrame.StyledPanel)
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumWidth(300)

        colour = COLOURS.get(project.status, "#888888")
        self.setStyleSheet(
            f"ProjectCard {{ border:1px solid #c9d1d8; border-left:4px solid "
            f"{colour}; border-radius:6px; background:palette(base); }}"
        )

        name = QLabel(f"<b>{project.name or 'Untitled project'}</b>")
        name.setWordWrap(True)
        priority = QLabel(f"{(project.priority or '').upper()} PRIORITY")
        priority.setStyleSheet(
            f"color:{RED if project.priority == 'High' else '#8494a1'};"
            f"font-size:10px; font-weight:600;"
        )

        head = QVBoxLayout()
        head.setSpacing(1)
        head.addWidget(name)
        head.addWidget(priority)

        top = QHBoxLayout()
        top.addLayout(head, 1)
        top.addWidget(_pill(project.status, colour), 0, Qt.AlignTop)

        nothing = not project.next_action
        following = QLabel(
            "<span style='color:#8494a1'>NEXT ACTION</span><br>"
            + (project.next_action or "— nothing set —")
        )
        following.setWordWrap(True)
        if nothing:
            following.setStyleSheet("color:#8494a1")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)
        layout.addLayout(top)
        layout.addWidget(following)

        counts = project.job_counts()
        if counts["batch_total"]:
            bar = SegmentBar()
            bar.show_counts(counts["batch_total"], counts["batch_done"],
                            counts["batch_running"], counts["batch_failed"])
            share = counts["batch_done"] / counts["batch_total"]
            campaign = QLabel(
                f"<span style='color:#8494a1'>HT</span>  "
                f"{counts['batch_done']}/{counts['batch_total']} done · "
                f"{share:.0%}"
            )
            campaign.setStyleSheet("font-size:11px")
            layout.addWidget(campaign)
            layout.addWidget(bar)

        layout.addWidget(self._meta(project, counts))
        layout.addStretch(1)

        # The whole card opens the project, so nothing on it takes a click of
        # its own: a QLabel swallows the press it is given (it may be holding
        # a link), which is what made the card openable only in the gaps
        # between its lines.
        for child in self.findChildren(QWidget):
            child.setAttribute(Qt.WA_TransparentForMouseEvents, True)

    def _meta(self, project: Project, counts: dict) -> QLabel:
        """The line of small print: when, how many, what is blocking it."""
        parts = []
        due, colour = _when(project.deadline)
        if due:
            parts.append(f"<span style='color:{colour}'>{due}</span>")
        if counts["running"]:
            parts.append(
                f"<span style='color:{JOB_COLOURS['running']}'>"
                f"{counts['running']} running</span>"
            )
        if counts["failed"]:
            parts.append(
                f"<span style='color:{RED}'>{counts['failed']} failed</span>"
            )
        if project.open_todos():
            parts.append(f"{project.open_todos()} to check")
        if project.waiting:
            parts.append(f"<span style='color:{AMBER}'>waiting</span>")

        if project.path is not None:
            where = str(project.path)
            if len(project.paths) > 1:
                where += f" +{len(project.paths) - 1}"
            parts.append(f"<span style='color:#8494a1'>{where}</span>")

        label = QLabel(" · ".join(parts))
        label.setWordWrap(True)
        label.setStyleSheet("font-size:11px")
        return label

    def mouseReleaseEvent(self, event):  # noqa: N802 (Qt name)
        # Qt first, then the click: opening a project redraws the deck, which
        # frees this very card, and anything done here afterwards would be
        # done on a card that is gone. The signal is delivered queued (see
        # `_refresh_cards`) so that the redraw happens once this has returned.
        super().mouseReleaseEvent(event)
        if event.button() == Qt.LeftButton:
            self.opened.emit(self.project.id)

    def mouseDoubleClickEvent(self, event):  # noqa: N802 (Qt name)
        # A double click is two clicks, and the first has already asked for
        # the project; asking again is harmless because the deck opens one
        # window at a time (see `LabDeckTab.open_project`), and asking is
        # what someone who double-clicked expects.
        super().mouseDoubleClickEvent(event)
        if event.button() == Qt.LeftButton:
            self.opened.emit(self.project.id)


# --- everything about one project ------------------------------------------


class ProjectDialog(QDialog):
    """
    One project, all of it: what it is, where it is, what is running, what to
    check, and a log.

    Where it is, is a list: work ends up in a scratch tree, an archive and
    whatever share it was handed over on, and all of them are the project
    (see `d2d.projects`). The first is the main one, and the deck is where
    they are added and dropped.

    Edits land in the Project as they are typed and are written when the
    dialog closes, which is the one moment it is worth touching the disk.
    """

    def __init__(self, session: Session, project: Project, parent=None):
        super().__init__(parent)
        self.session = session
        self.project = project
        self.deleted = False
        self.setWindowTitle(project.name or "Project")
        self.setMinimumSize(720, 640)

        self.name = QLineEdit(project.name)
        self.name.setPlaceholderText("Project name")
        self.name.textChanged.connect(lambda text: self._set("name", text))

        self.status = QComboBox()
        self.status.addItems(STATUSES)
        self.status.setCurrentText(project.status)
        self.status.currentTextChanged.connect(
            lambda text: self._set("status", text))

        self.priority = QComboBox()
        self.priority.addItems(PRIORITIES)
        self.priority.setCurrentText(project.priority)
        self.priority.currentTextChanged.connect(
            lambda text: self._set("priority", text))

        self.next_action = QLineEdit(project.next_action)
        self.next_action.setPlaceholderText(
            "e.g. re-run the stalled surfaces with dispersion"
        )
        self.next_action.textChanged.connect(
            lambda text: self._set("next_action", text))
        done = QPushButton("✓ Mark done")
        done.setToolTip("log this as done and clear it for the next one")
        done.clicked.connect(self._mark_done)

        self.deadline = QDateEdit()
        self.deadline.setCalendarPopup(True)
        self.deadline.setDisplayFormat("yyyy-MM-dd")
        self.deadline.setSpecialValueText("none")
        self.deadline.setMinimumDate(QDate(1970, 1, 1))
        self.deadline.setDate(
            QDate.fromString(project.deadline, "yyyy-MM-dd")
            if project.deadline else self.deadline.minimumDate()
        )
        self.deadline.dateChanged.connect(self._on_deadline)
        clear_deadline = QToolButton()
        clear_deadline.setText("✕")
        clear_deadline.setToolTip("no deadline")
        clear_deadline.clicked.connect(
            lambda: self.deadline.setDate(self.deadline.minimumDate()))

        self.waiting = QLineEdit(project.waiting)
        self.waiting.setPlaceholderText("e.g. compute allocation")
        self.waiting.textChanged.connect(lambda text: self._set("waiting", text))

        self.software = QLineEdit(project.software)
        self.software.setPlaceholderText("e.g. CP2K 2024.1 · PBE-D3 · env: cp2k-gpu")
        self.software.textChanged.connect(
            lambda text: self._set("software", text))

        self.folders = QVBoxLayout()

        self.jobs = QVBoxLayout()
        self.batches = QVBoxLayout()
        self.todos = QVBoxLayout()
        self.notes = QVBoxLayout()
        self.note = QPlainTextEdit()
        self.note.setPlaceholderText(
            "Add a note… (e.g. freq job died, likely out of memory)"
        )
        self.note.setMaximumHeight(60)

        body = QWidget()
        column = QVBoxLayout(body)
        column.addLayout(self._what(done, clear_deadline))
        column.addWidget(self._where())
        column.addWidget(self._section("Jobs / simulations", self.jobs,
                                       "+ Job", self._add_job))
        column.addWidget(self._section(
            "Campaigns — high throughput", self.batches,
            "+ Campaign", self._add_batch))
        column.addWidget(self._section("To do / to check", self.todos,
                                       "+ Item", self._add_todo))
        column.addWidget(self._log())
        column.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)

        delete = QPushButton("Delete project")
        delete.setStyleSheet(f"color:{RED}")
        delete.clicked.connect(self._delete)
        close = QPushButton("Done")
        close.setDefault(True)
        close.clicked.connect(self.accept)

        buttons = QHBoxLayout()
        buttons.addWidget(delete)
        buttons.addStretch(1)
        buttons.addWidget(close)

        layout = QVBoxLayout(self)
        layout.addWidget(scroll, 1)
        layout.addLayout(buttons)

        self._refresh_folders()
        self._refresh_jobs()
        self._refresh_batches()
        self._refresh_todos()
        self._refresh_notes()

    # ------------------------------------------------------------------ ui

    def _what(self, done, clear_deadline) -> QGridLayout:
        grid = QGridLayout()
        grid.addWidget(QLabel("Name"), 0, 0)
        grid.addWidget(self.name, 0, 1, 1, 3)

        grid.addWidget(QLabel("Status"), 1, 0)
        grid.addWidget(self.status, 1, 1)
        grid.addWidget(QLabel("Priority"), 1, 2)
        grid.addWidget(self.priority, 1, 3)

        grid.addWidget(QLabel("Next action"), 2, 0)
        following = QHBoxLayout()
        following.addWidget(self.next_action, 1)
        following.addWidget(done)
        grid.addLayout(following, 2, 1, 1, 3)

        grid.addWidget(QLabel("Deadline"), 3, 0)
        when = QHBoxLayout()
        when.addWidget(self.deadline)
        when.addWidget(clear_deadline)
        when.addStretch(1)
        grid.addLayout(when, 3, 1)
        grid.addWidget(QLabel("Waiting on"), 3, 2)
        grid.addWidget(self.waiting, 3, 3)

        grid.addWidget(QLabel("Software"), 4, 0)
        grid.addWidget(self.software, 4, 1, 1, 3)
        return grid

    def _where(self) -> QWidget:
        """
        The folders this project is in, however many that is.

        Work is scattered - a scratch tree, an archive, a share someone else
        fills - and saying so here is better than one box that has to be
        retyped. The first is the main one: what the window opens on, and
        where the project writes itself.
        """
        box = QWidget()

        heading = QLabel("<b>Project folders</b>")
        add = QPushButton("+ Folder")
        add.setToolTip("another folder this project's work is in")
        add.clicked.connect(self._add_folder)
        sync = QPushButton("Sync…")
        sync.setToolTip(
            "bring this project's data down off a cluster, and set the rules "
            "for what comes"
        )
        sync.clicked.connect(self._sync)

        top = QHBoxLayout()
        top.addWidget(heading, 1)
        top.addWidget(sync)
        top.addWidget(add)

        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.addLayout(top)
        layout.addLayout(self.folders)
        return box

    def _section(self, title: str, rows: QVBoxLayout, button: str,
                 add) -> QWidget:
        box = QWidget()

        heading = QLabel(f"<b>{title}</b>")
        more = QPushButton(button)
        more.clicked.connect(add)

        top = QHBoxLayout()
        top.addWidget(heading, 1)
        top.addWidget(more)

        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.addLayout(top)
        layout.addLayout(rows)
        return box

    def _log(self) -> QWidget:
        box = QWidget()

        add = QPushButton("Add")
        add.clicked.connect(self._add_note)

        adding = QHBoxLayout()
        adding.addWidget(self.note, 1)
        adding.addWidget(add)

        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.addWidget(QLabel("<b>Log</b>"))
        layout.addLayout(adding)
        layout.addLayout(self.notes)
        return box

    # -------------------------------------------------------------- editing

    def _set(self, field: str, value) -> None:
        setattr(self.project, field, value)
        self.project.touch()

    def _on_deadline(self, date: QDate) -> None:
        self._set("deadline", "" if date == self.deadline.minimumDate()
                  else date.toString("yyyy-MM-dd"))

    # -------------------------------------------------------------- folders

    def _refresh_folders(self) -> None:
        # A line edit hidden while it has the focus says it was edited, and
        # these rows are about to go: what one said then would land on
        # whichever folder took its place in the list.
        for index in range(self.folders.count()):
            widget = self.folders.itemAt(index).widget()
            for line in (widget.findChildren(QLineEdit) if widget else []):
                line.blockSignals(True)
        self._clear(self.folders)
        if not self.project.paths:
            self.folders.addWidget(_faint(
                "No folder yet. '+ Folder' says where this project's work is "
                "- the first one is what the Analysis tab reads."
            ))
        for index, folder in enumerate(list(self.project.paths)):
            self.folders.addWidget(self._folder_row(index, folder))

    def _folder_row(self, index: int, folder: Path) -> QWidget:
        row = QWidget()

        where = QLineEdit(str(folder))
        where.setPlaceholderText("the folder this project's work is in")
        where.editingFinished.connect(
            lambda: self._folder_typed(index, where.text()))

        browse = QToolButton()
        browse.setText("…")
        browse.setToolTip("find it")
        browse.clicked.connect(lambda: self._browse(index))

        drop = QToolButton()
        drop.setText("✕")
        drop.setToolTip("this folder is not part of the project")
        drop.clicked.connect(lambda: self._drop_folder(index))

        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        if index == 0:
            main = _pill("main", "#6d8a86")
            main.setToolTip("what the window opens on, and where the project "
                            "writes itself")
            layout.addWidget(main)
        else:
            promote = QToolButton()
            promote.setText("↑")
            promote.setToolTip("make this the main folder")
            promote.clicked.connect(lambda: self._make_main(index))
            layout.addWidget(promote)
        layout.addWidget(where, 1)
        layout.addWidget(browse)
        layout.addWidget(drop)
        return row

    def _folder_typed(self, index: int, text: str) -> None:
        """A folder typed into a row, emptied to take the row off."""
        text = text.strip()
        if index >= len(self.project.paths):
            return
        if not text:
            self._drop_folder(index)
            return
        if Path(text).expanduser() == Path(self.project.paths[index]):
            return
        self.project.paths[index] = Path(text).expanduser()
        self.project.touch()

    def _browse(self, index: int) -> None:
        start = (str(self.project.paths[index])
                 if index < len(self.project.paths)
                 else str(self.session.project_dir))
        folder = QFileDialog.getExistingDirectory(
            self, "A folder this project lives in", start,
        )
        if not folder:
            return
        if index < len(self.project.paths):
            self.project.paths[index] = Path(folder)
            self.project.touch()
        else:
            self.project.add_path(folder)
        self._refresh_folders()

    def _add_folder(self) -> None:
        """Another folder, asked for straight away rather than as a blank row."""
        folder = QFileDialog.getExistingDirectory(
            self, "Another folder this project lives in",
            str(self.project.path or self.session.project_dir),
        )
        if not folder:
            return
        if self.project.add_path(folder) is None:
            self.session.message.emit(f"{folder} is already on this project")
            return
        self._refresh_folders()

    def _drop_folder(self, index: int) -> None:
        if index < len(self.project.paths):
            del self.project.paths[index]
            self.project.touch()
        self._refresh_folders()

    def _make_main(self, index: int) -> None:
        if index < len(self.project.paths):
            self.project.make_main(self.project.paths[index])
        self._refresh_folders()

    def _sync(self) -> None:
        """
        Where this project's data is, and bringing it here.

        Saved first: the sync window writes the project itself as folders are
        added and syncs finish, and it should be writing over what has just
        been typed rather than under it.
        """
        self.session.save_project(self.project)
        sync = SyncDialog(self.session, self.project, self)
        sync.exec_()
        sync.deleteLater()
        if self.project.path is not None:
            self.session.look()

    def _mark_done(self) -> None:
        text = self.project.next_action.strip()
        if not text:
            return
        self.project.log(f"✔ Done: {text}")
        self.next_action.setText("")
        self._refresh_notes()

    def _delete(self) -> None:
        answer = QMessageBox.question(
            self, "Delete this project",
            f"Delete {self.project.name or 'this project'}?\n\n"
            f"It goes off the deck; nothing in its folder is touched.",
        )
        if answer == QMessageBox.Yes:
            self.deleted = True
            self.accept()

    # ---------------------------------------------------------------- rows

    def _clear(self, rows: QVBoxLayout) -> None:
        while rows.count():
            item = rows.takeAt(0)
            if item.widget():
                _drop(item.widget())

    def _refresh_jobs(self) -> None:
        self._clear(self.jobs)
        if not self.project.jobs:
            self.jobs.addWidget(_faint("No jobs tracked. Add one when you "
                                       "submit something."))
        for job in list(self.project.jobs):
            self.jobs.addWidget(self._job_row(job))

    def _job_row(self, job: dict) -> QWidget:
        row = QWidget()

        what = QLineEdit(job.get("desc", ""))
        what.setPlaceholderText("what it is")
        what.textChanged.connect(lambda text: self._edit(job, "desc", text))

        machine = QComboBox()
        machine.addItems(self.session.projects.machines)
        machine.setCurrentText(job.get("machine", ""))
        machine.currentTextChanged.connect(
            lambda text: self._edit(job, "machine", text))

        number = QLineEdit(job.get("jobid", ""))
        number.setPlaceholderText("job ID")
        number.setMaximumWidth(110)
        number.textChanged.connect(lambda text: self._edit(job, "jobid", text))

        status = QComboBox()
        status.addItems(JOB_STATUSES)
        status.setCurrentText(job.get("status", "queued"))
        status.currentTextChanged.connect(
            lambda text: self._edit(job, "status", text))

        drop = QToolButton()
        drop.setText("✕")
        drop.clicked.connect(lambda: self._drop(self.project.jobs, job,
                                                self._refresh_jobs))

        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(what, 3)
        layout.addWidget(machine, 1)
        layout.addWidget(number)
        layout.addWidget(status, 1)
        layout.addWidget(drop)
        return row

    def _add_job(self) -> None:
        self.project.jobs.append({
            "id": uid(), "desc": "", "jobid": "", "status": "queued",
            "machine": self.session.projects.machines[0],
        })
        self.project.touch()
        self._refresh_jobs()

    def _refresh_batches(self) -> None:
        self._clear(self.batches)
        if not self.project.batches:
            self.batches.addWidget(_faint(
                "No campaigns. Add one for high-throughput runs instead of "
                "tracking every job."
            ))
        for batch in list(self.project.batches):
            self.batches.addWidget(self._batch_row(batch))

    def _batch_row(self, batch: dict) -> QWidget:
        row = QFrame()
        row.setFrameShape(QFrame.StyledPanel)

        name = QLineEdit(batch.get("name", ""))
        name.setPlaceholderText("campaign — e.g. OER screening, 240 surfaces")
        name.textChanged.connect(lambda text: self._edit(batch, "name", text))

        machine = QComboBox()
        machine.addItems(self.session.projects.machines)
        machine.setCurrentText(batch.get("machine", ""))
        machine.currentTextChanged.connect(
            lambda text: self._edit(batch, "machine", text))

        drop = QToolButton()
        drop.setText("✕")
        drop.clicked.connect(lambda: self._drop(self.project.batches, batch,
                                                self._refresh_batches))

        top = QHBoxLayout()
        top.addWidget(name, 1)
        top.addWidget(machine)
        top.addWidget(drop)

        bar = SegmentBar()
        legend = QLabel()
        legend.setStyleSheet("font-size:11px; color:#555")

        boxes = QHBoxLayout()
        counters = {}
        for field in ("total", "running", "done", "failed"):
            box = QSpinBox()
            box.setRange(0, 10 ** 7)
            box.setValue(_int(batch.get(field)))
            box.setMaximumWidth(90)
            counters[field] = box
            boxes.addWidget(QLabel(field))
            boxes.addWidget(box)
        boxes.addStretch(1)

        def show() -> None:
            total = counters["total"].value()
            done = counters["done"].value()
            running = counters["running"].value()
            failed = counters["failed"].value()
            bar.show_counts(total, done, running, failed)
            legend.setText(
                f"{done}/{total} done · {running} running · {failed} failed · "
                f"{max(total - done - running - failed, 0)} pending"
            )

        for field, box in counters.items():
            box.valueChanged.connect(
                lambda value, name=field: (self._edit(batch, name, value), show())
            )
        show()

        layout = QVBoxLayout(row)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.addLayout(top)
        layout.addLayout(boxes)
        layout.addWidget(bar)
        layout.addWidget(legend)
        return row

    def _add_batch(self) -> None:
        self.project.batches.append({
            "id": uid(), "name": "", "total": 0, "running": 0, "done": 0,
            "failed": 0, "machine": self.session.projects.machines[0],
        })
        self.project.touch()
        self._refresh_batches()

    def _refresh_todos(self) -> None:
        self._clear(self.todos)
        if not self.project.todos:
            self.todos.addWidget(_faint("Nothing to check yet."))
        for todo in list(self.project.todos):
            self.todos.addWidget(self._todo_row(todo))

    def _todo_row(self, todo: dict) -> QWidget:
        row = QWidget()

        ticked = QCheckBox()
        ticked.setChecked(bool(todo.get("done")))
        ticked.toggled.connect(lambda on: self._edit(todo, "done", on))

        text = QLineEdit(todo.get("text", ""))
        text.setPlaceholderText("thing to do / check")
        text.textChanged.connect(lambda said: self._edit(todo, "text", said))

        drop = QToolButton()
        drop.setText("✕")
        drop.clicked.connect(lambda: self._drop(self.project.todos, todo,
                                                self._refresh_todos))

        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(ticked)
        layout.addWidget(text, 1)
        layout.addWidget(drop)
        return row

    def _add_todo(self) -> None:
        self.project.todos.append({"id": uid(), "text": "", "done": False})
        self.project.touch()
        self._refresh_todos()

    def _refresh_notes(self) -> None:
        self._clear(self.notes)
        for note in reversed(self.project.notes):
            self.notes.addWidget(self._note_row(note))

    def _note_row(self, note: dict) -> QWidget:
        row = QFrame()
        row.setFrameShape(QFrame.StyledPanel)

        when = QLabel(_stamp(note.get("ts")))
        when.setStyleSheet("color:#8494a1; font-size:10px")
        text = QLabel(note.get("text", ""))
        text.setWordWrap(True)

        drop = QToolButton()
        drop.setText("✕")
        drop.clicked.connect(lambda: self._drop(self.project.notes, note,
                                                self._refresh_notes))

        top = QHBoxLayout()
        top.addWidget(when, 1)
        top.addWidget(drop)

        layout = QVBoxLayout(row)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.addLayout(top)
        layout.addWidget(text)
        return row

    def _add_note(self) -> None:
        text = self.note.toPlainText().strip()
        if not text:
            return
        self.project.log(text)
        self.note.clear()
        self._refresh_notes()

    def _edit(self, record: dict, field: str, value) -> None:
        record[field] = value
        self.project.touch()

    def _drop(self, records: list, record: dict, refresh) -> None:
        if record in records:
            records.remove(record)
            self.project.touch()
        refresh()


def _drop(widget) -> None:
    """
    Take a widget off the window now, and let Qt free it when it can.

    Now rather than when Qt gets round to it: a readout redrawn twice before
    the event loop runs would otherwise be two readouts, and whatever went
    looking through the window would find the old one.

    Hidden before it is unparented: a visible widget with no parent is a
    window of its own, and one made and destroyed in the same breath is what
    X complains about (BadWindow on a window nobody ever meant to open).
    """
    widget.hide()
    widget.setParent(None)
    widget.deleteLater()


def _faint(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet("color:#8494a1; font-size:11px")
    return label


def _int(value) -> int:
    try:
        return max(int(value), 0)
    except (TypeError, ValueError):
        return 0


def _stamp(when) -> str:
    try:
        return datetime.fromtimestamp(float(when) / 1000.0).strftime(
            "%d %b %Y, %H:%M")
    except (TypeError, ValueError, OSError):
        return ""


# --- the deck itself -------------------------------------------------------


class LabDeckTab(QWidget):
    """Every project, the ones that need something first."""

    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.session = session
        self.filter = ALL
        self.query = ""
        self._columns = 0
        self._open: ProjectDialog | None = None   # the project window, if any

        self.readout = QHBoxLayout()
        self.chips: dict[str, QToolButton] = {}
        self.chip_row = QHBoxLayout()

        self.grid = QGridLayout()
        self.grid.setSpacing(10)
        holder = QWidget()
        holder_layout = QVBoxLayout(holder)
        holder_layout.setContentsMargins(0, 0, 0, 0)
        holder_layout.addLayout(self.grid)
        holder_layout.addStretch(1)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(holder)
        self.scroll.setFrameShape(QFrame.NoFrame)

        layout = QVBoxLayout(self)
        layout.addWidget(self._head())
        layout.addLayout(self.readout)
        layout.addLayout(self._toolbar())
        layout.addLayout(self.chip_row)
        layout.addWidget(self.scroll, 1)

        session.projects_changed.connect(self.refresh)
        self.refresh()

    # ------------------------------------------------------------------ ui

    def _head(self) -> QWidget:
        title = QLabel("<h2 style='margin:0'>Lab Deck</h2>")
        subtitle = QLabel("project · sim · status console")
        subtitle.setStyleSheet("color:#8494a1; font-size:11px")

        head = QWidget()
        layout = QVBoxLayout(head)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(title)
        layout.addWidget(subtitle)
        return head

    def _toolbar(self) -> QHBoxLayout:
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search projects, code, path…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._on_search)

        cluster = QPushButton("Cluster check")
        cluster.setToolTip("the commands the numbers on this deck come from")
        cluster.clicked.connect(self.cluster_check)

        clusters = QPushButton("Clusters")
        clusters.setToolTip("the machines data is pulled from, and how ssh reaches them")
        clusters.clicked.connect(self.clusters)

        export = QPushButton("Export")
        export.setToolTip("write every project to a JSON file")
        export.clicked.connect(self.export)

        import_ = QPushButton("Import")
        import_.setToolTip(
            "read a Lab Deck JSON file, replacing what is on the deck"
        )
        import_.clicked.connect(self.import_projects)

        new = QPushButton("+ Project")
        new.clicked.connect(self.new_project)

        row = QHBoxLayout()
        row.addWidget(self.search, 1)
        row.addWidget(cluster)
        row.addWidget(clusters)
        row.addWidget(export)
        row.addWidget(import_)
        row.addWidget(new)
        return row

    def _build_chips(self) -> None:
        """One button per status, saying how many projects are in it."""
        if not self.chips:
            for name in (ALL,) + STATUSES:
                chip = QToolButton()
                chip.setCheckable(True)
                chip.setText(name)
                chip.clicked.connect(
                    lambda _checked, which=name: self._on_filter(which))
                self.chips[name] = chip
                self.chip_row.addWidget(chip)
            self.chip_row.addStretch(1)

        counts = {name: 0 for name in STATUSES}
        for project in self.session.projects:
            counts[project.status] = counts.get(project.status, 0) + 1
        counts[ALL] = len(self.session.projects)

        for name, chip in self.chips.items():
            chip.setText(f"{name}  {counts.get(name, 0)}")
            chip.setChecked(name == self.filter)

    def _refresh_readout(self) -> None:
        """The four numbers worth a glance before anything else."""
        while self.readout.count():
            item = self.readout.takeAt(0)
            if item.widget():
                _drop(item.widget())

        projects = list(self.session.projects)
        running = sum(1 for p in projects if p.status == "Running")
        live = sum(p.job_counts()["running"] for p in projects)
        failed = sum(p.job_counts()["failed"] for p in projects)
        checks = sum(p.open_todos() for p in projects)

        soon, whose = None, ""
        for project in projects:
            days = project.days_until()
            if days is not None and project.status != "Done" \
                    and (soon is None or days < soon):
                soon, whose = days, project.name

        when = "—" if soon is None else (
            f"{abs(soon)}d over" if soon < 0 else f"{soon}d")
        for title, value, note, colour in (
            ("Projects running", str(running), f"of {len(projects)}", ""),
            ("Jobs live", str(live), f"{failed} failed" if failed else "",
             RED if failed else ""),
            ("Things to check", str(checks), "", AMBER if checks else ""),
            ("Next deadline", when, whose[:22],
             AMBER if soon is not None and soon < 7 else ""),
        ):
            self.readout.addWidget(_cell(title, value, note, colour))

    # -------------------------------------------------------------- showing

    def refresh(self) -> None:
        self._build_chips()
        self._refresh_readout()
        self._refresh_cards()

    def _shown(self) -> list[Project]:
        return [project for project in self.session.projects
                if (self.filter == ALL or project.status == self.filter)
                and project.matches(self.query)]

    def _refresh_cards(self) -> None:
        while self.grid.count():
            item = self.grid.takeAt(0)
            if item.widget():
                _drop(item.widget())

        shown = self._shown()
        if not shown:
            self.grid.addWidget(_faint(
                "No projects yet. '+ Project' starts one - a name, a folder, "
                "and the one thing to do next."
                if not len(self.session.projects) else "Nothing matches."
            ), 0, 0)
            return

        columns = max(self.width() // CARD_WIDTH, 1)
        self._columns = columns
        for index, project in enumerate(shown):
            card = ProjectCard(project)
            # Queued: the project window writes the project as it is used, and
            # every write redraws the deck and frees the cards. Opening it
            # from the event loop rather than from inside the card's own mouse
            # event keeps the card off the stack while that happens.
            card.opened.connect(self.open_project, Qt.QueuedConnection)
            self.grid.addWidget(card, index // columns, index % columns)

    def resizeEvent(self, event):  # noqa: N802 (Qt name)
        super().resizeEvent(event)
        if max(self.width() // CARD_WIDTH, 1) != self._columns:
            self._refresh_cards()

    def _on_search(self, text: str) -> None:
        self.query = text
        self._refresh_cards()

    def _on_filter(self, which: str) -> None:
        self.filter = which
        self.refresh()

    # --------------------------------------------------------------- doing

    def new_project(self) -> None:
        project = self.session.projects.add("")
        self.session.projects_changed.emit()
        self.open_project(project.id)

    def open_project(self, project_id: str) -> None:
        project = self.session.projects.get(project_id)
        if project is None or self._open is not None:
            # one window at a time: a double click on a card is two clicks,
            # and the second would otherwise put a second copy of the same
            # project on top of the first
            return

        dialog = ProjectDialog(self.session, project, self)
        self._open = dialog
        try:
            dialog.exec_()
        finally:
            self._open = None
        # freed rather than left hanging off the deck: it is a child of this
        # tab, so without this every project ever opened stays alive, windows
        # and all, until the program ends
        deleted = dialog.deleted
        dialog.deleteLater()
        if deleted:
            self.session.projects.remove(project)
            if self.session.project is project:
                self.session.use(None)
            self.session.projects_changed.emit()
            self.session.message.emit(f"deleted {project.name or 'a project'}")
            return

        self.session.save_project(project)
        self.session.message.emit(f"{project.name or 'project'} saved")

    def clusters(self) -> None:
        """The machines, edited once for every project that pulls off one."""
        dialog = ClustersDialog(self.session.projects, self)
        dialog.exec_()
        dialog.deleteLater()
        self.refresh()

    def cluster_check(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Cluster check")
        dialog.setMinimumSize(720, 560)

        text = QPlainTextEdit(CLUSTER_CHECK)
        text.setReadOnly(True)
        text.setStyleSheet("font-family: monospace")

        close = QPushButton("Close")
        close.clicked.connect(dialog.accept)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(close)

        layout = QVBoxLayout(dialog)
        layout.addWidget(text, 1)
        layout.addLayout(buttons)
        dialog.exec_()
        dialog.deleteLater()

    def export(self) -> None:
        start = Path.home() / f"labdeck-{datetime.now():%Y-%m-%d}.json"
        path, _ = QFileDialog.getSaveFileName(
            self, "Write the deck out", str(start), "JSON (*.json)"
        )
        if not path:
            return

        try:
            Path(path).write_text(
                json.dumps(self.session.projects.export(), indent=2),
                encoding="utf-8",
            )
        except OSError as error:
            QMessageBox.critical(self, "Could not write that", str(error))
            return
        self.session.message.emit(f"deck written → {path}")

    def import_projects(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Read a Lab Deck file", str(Path.home()), "JSON (*.json)"
        )
        if not path:
            return

        answer = QMessageBox.question(
            self, "Import projects",
            f"Read {Path(path).name}?\n\nIt replaces what is on the deck.",
        )
        if answer != QMessageBox.Yes:
            return

        try:
            count = self.session.projects.import_from(path)
        except ValueError as error:
            QMessageBox.critical(self, "Could not read that", str(error))
            return

        self.session.use(None)
        self.session.projects_changed.emit()
        self.session.message.emit(f"read {count} project(s) from {path}")


def _cell(title: str, value: str, note: str, colour: str) -> QWidget:
    """One of the four numbers along the top."""
    box = QFrame()
    box.setFrameShape(QFrame.StyledPanel)

    label = QLabel(title.upper())
    label.setStyleSheet("color:#8494a1; font-size:10px; font-weight:600")

    number = QLabel(value)
    number.setStyleSheet(
        "font-size:20px; font-weight:600;" + (f"color:{colour}" if colour else "")
    )
    beside = QLabel(note)
    beside.setStyleSheet(f"color:{colour or '#8494a1'}; font-size:11px")

    line = QHBoxLayout()
    line.addWidget(number)
    line.addWidget(beside, 1, Qt.AlignBottom)

    layout = QVBoxLayout(box)
    layout.setContentsMargins(10, 6, 10, 6)
    layout.setSpacing(1)
    layout.addWidget(label)
    layout.addLayout(line)
    return box
