"""
Projects: what is being worked on, where it lives, and where it got to.

A project is a name, its folders, and everything one keeps in one's head about
it: the status, the one thing to do next, what it is waiting on, the deadline,
the code and the environment, the jobs running, the checks to make, and a log.
Nothing here is a core data structure - none of it comes out of a calculation
- so it lives beside them rather than among them, and needs neither Qt nor
numpy::

    projects = Projects()
    project = projects.add("CO2 reduction", "runs/co2rr")
    project.paths.append(Path("scratch/co2rr-restarts"))
    project.next_action = "re-run the stalled surfaces with dispersion"
    projects.save_one(project)

Folders
-------
A project has as many folders as the work is scattered over
(``project.paths``): a scratch tree, an archive, a share someone else fills.
The first of them is the main one - ``project.path`` - and it is the one the
window opens on and the one the project writes itself into; the rest are as
much the project as it is, so a folder under any of them is recognised as
this project's (`Projects.by_path`) and a search looks through all of them.

Where it is kept
----------------
The list of projects is central, in ``~/.d2d/projects.json``: that is the one
thing that has to be found without knowing where anything is, and it is what
survives closing the window. What is *about* a project is written a second
time into the project's main folder, ``<project>/.d2d/project.json``, so that
it travels with the run - a folder copied to another machine arrives with its
log and its checklist. The two are read back and the newer one wins, which is
what one wants when a folder has been worked on somewhere else.

A project need not have a folder at all: one imported from the Lab Deck page,
or one whose data sits on a cluster, is kept centrally and nowhere else.

The clusters themselves are central only. A project says which folders of
which machine its data comes from (``project.remotes``, see `d2d.sync`), and
those travel with it; what a machine is called and how ssh reaches it stays
in the registry, so a folder handed to someone else arrives with the rules
and not with the way into a cluster.

The submit commands are central for the same reason and the opposite one:
``sbatch``, ``qsub`` or a wrapper of one's own is a fact about the machines
one uses rather than about any one project, so it is written once here
(``projects.commands``) and offered to every project.

Fields
------
The record is the one the Lab Deck page uses, key for key, so its JSON exports
can be read and written as they are. Nothing is required beyond a name.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from .sync.config import Cluster, Remote
from .sync.submit import Command, defaults as default_commands

HOME = Path.home() / ".d2d"
REGISTRY = HOME / "projects.json"

# where a project keeps what this library has written about it, the same
# folder a saved run goes to
FOLDER = ".d2d"
META = "project.json"

STATUSES = ("Planning", "Running", "Analyzing", "Stalled", "Writing", "Done")
PRIORITIES = ("High", "Medium", "Low")
JOB_STATUSES = ("queued", "running", "done", "failed")
MACHINES = ("Laptop", "Workstation", "HPC", "Cluster")

# the order projects are shown in: what is running first, what is finished last
ORDER = {status: index for index, status in enumerate(
    ("Running", "Analyzing", "Writing", "Planning", "Stalled", "Done")
)}


def uid() -> str:
    return uuid.uuid4().hex[:7]


def now() -> float:
    """The time in milliseconds, which is what the Lab Deck page writes."""
    return time.time() * 1000.0


@dataclass
class Project:
    """One thing being worked on."""

    name: str = ""
    # every folder this project is spread over, the first of them the main
    # one; empty for a project that has none here
    paths: list[Path] = field(default_factory=list)
    id: str = field(default_factory=uid)

    status: str = "Planning"
    priority: str = "Medium"
    next_action: str = ""          # 'next' in the file, the one thing to do
    waiting: str = ""              # what it is blocked on, if anything
    deadline: str = ""             # 'YYYY-MM-DD', empty for none
    software: str = ""             # code, functional, environment

    jobs: list = field(default_factory=list)
    batches: list = field(default_factory=list)
    todos: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    # the cluster folders this project's data comes from, and the rules on
    # each of them; see `d2d.sync`
    remotes: list = field(default_factory=list)

    # what the last 'send to cluster' was told: which machine, which folder
    # out there, which launch script, which submit command. Kept so that the
    # next batch of runs is one button rather than the same four answers -
    # and kept with the project, because it is about this project's runs.
    send: dict = field(default_factory=dict)

    created: float = field(default_factory=now)
    updated: float = field(default_factory=now)

    # anything a file held that this version does not know about, kept so that
    # reading and writing a project back does not quietly lose it
    extra: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- state

    def touch(self) -> None:
        self.updated = now()

    @property
    def path(self) -> Path | None:
        """
        The main folder: the first one, None when the project has none.

        The one the window opens on and the one the project writes itself
        into. Setting it swaps the main folder for another and leaves the
        rest alone; setting it to None says the project has no folder here.
        """
        return self.paths[0] if self.paths else None

    @path.setter
    def path(self, folder) -> None:
        if folder is None:
            self.paths = []
        elif self.paths:
            self.paths[0] = Path(folder).expanduser()
        else:
            self.paths = [Path(folder).expanduser()]

    def add_path(self, folder) -> Path | None:
        """
        Another folder of this project, unless it is already one of them.

        Hands back the folder that was added, None when it was there already
        - the same tree twice would be the same runs found twice.
        """
        folder = Path(folder).expanduser()
        if any(Path(known) == folder for known in self.paths):
            return None
        self.paths.append(folder)
        self.touch()
        return folder

    def make_main(self, folder) -> None:
        """Work on this folder first: it becomes `path`, the others follow."""
        folder = Path(folder).expanduser()
        rest = [known for known in self.paths if Path(known) != folder]
        if len(rest) != len(self.paths):
            self.paths = [folder] + rest
            self.touch()

    def root_of(self, folder) -> Path | None:
        """
        Which of this project's folders a folder is in, the main one for none.

        A project spread over a scratch tree and an archive is worked in
        whichever of them what is being read sits under: that is the folder a
        window roots its tree at, and the one 'the project folder' means
        while it is being read.
        """
        folder = Path(folder).expanduser().resolve()
        for path in self.paths:
            root = Path(path).expanduser().resolve()
            if folder == root or root in folder.parents:
                return Path(path)
        return self.path

    @property
    def folder(self) -> Path | None:
        """Where this project keeps its metadata, None when it has no path."""
        return None if self.path is None else Path(self.path) / FOLDER

    def days_until(self) -> int | None:
        """Days to the deadline, negative when it has gone by."""
        if not self.deadline:
            return None
        try:
            due = date.fromisoformat(self.deadline)
        except ValueError:
            return None
        return (due - date.today()).days

    def open_todos(self) -> int:
        return sum(1 for todo in self.todos if not todo.get("done"))

    def remote(self, remote_id: str):
        """One of this project's cluster folders, by id."""
        return next((r for r in self.remotes if r.id == remote_id), None)

    def job_counts(self) -> dict:
        """
        How many jobs are doing what, jobs and campaigns counted together.

        A high-throughput campaign is a row of numbers rather than a job each,
        so a project running five hundred relaxations does not become five
        hundred lines; both are summed here so that one figure can be shown.
        """
        counts = {state: sum(1 for job in self.jobs
                             if job.get("status") == state)
                  for state in JOB_STATUSES}

        total = {name: sum(_count(batch.get(name)) for batch in self.batches)
                 for name in ("total", "running", "done", "failed")}
        for state in ("running", "done", "failed"):
            counts[state] += total[state]

        counts["batch_total"] = total["total"]
        counts["batch_done"] = total["done"]
        counts["batch_running"] = total["running"]
        counts["batch_failed"] = total["failed"]
        counts["batch_pending"] = max(
            0, total["total"] - total["done"] - total["running"] - total["failed"]
        )
        return counts

    def matches(self, query: str) -> bool:
        """Whether a search for this text should find this project."""
        query = query.strip().lower()
        if not query:
            return True
        haystack = " ".join(
            [self.name, self.next_action, self.software, self.waiting]
            + [str(path) for path in self.paths]
            + [todo.get("text", "") for todo in self.todos]
            + [job.get("desc", "") for job in self.jobs]
            + [batch.get("name", "") for batch in self.batches]
        )
        return query in haystack.lower()

    def log(self, text: str) -> dict:
        """Add a note to the log, timestamped, and hand it back."""
        note = {"id": uid(), "ts": now(), "text": text}
        self.notes.append(note)
        self.touch()
        return note

    # ------------------------------------------------------------- the file

    def to_dict(self, with_path: bool = True) -> dict:
        """The record as it is written, Lab Deck's keys and this one's."""
        record = dict(self.extra)
        record.update({
            "id": self.id,
            "name": self.name,
            "status": self.status,
            "priority": self.priority,
            "next": self.next_action,
            "waiting": self.waiting,
            "deadline": self.deadline,
            "software": self.software,
            "jobs": self.jobs,
            "batches": self.batches,
            "todos": self.todos,
            "notes": self.notes,
            "remotes": [remote.to_dict() for remote in self.remotes],
            "send": self.send,
            "created": self.created,
            "updated": self.updated,
        })
        if with_path:
            # 'path' as well as 'paths': a file written here is read by
            # anything that only ever knew about the one folder
            record["path"] = None if self.path is None else str(self.path)
            record["paths"] = [str(path) for path in self.paths]
        return record

    @classmethod
    def from_dict(cls, record: dict) -> "Project":
        """A project read back from a file, whatever else that file held."""
        record = dict(record)
        known = {
            "id", "name", "status", "priority", "next", "waiting", "deadline",
            "software", "jobs", "batches", "todos", "notes",
            "remotes", "send", "created", "updated", "path", "paths",
        }
        return cls(
            name=record.get("name", "") or "",
            paths=_paths(record),
            id=record.get("id") or uid(),
            status=record.get("status") or "Planning",
            priority=record.get("priority") or "Medium",
            next_action=record.get("next", "") or "",
            waiting=record.get("waiting", "") or "",
            deadline=record.get("deadline", "") or "",
            software=record.get("software", "") or "",
            jobs=list(record.get("jobs") or []),
            batches=list(record.get("batches") or []),
            todos=list(record.get("todos") or []),
            notes=list(record.get("notes") or []),
            remotes=[Remote.from_dict(entry)
                     for entry in record.get("remotes") or []],
            send=dict(record.get("send") or {}),
            created=float(record.get("created") or now()),
            updated=float(record.get("updated") or now()),
            extra={key: value for key, value in record.items()
                   if key not in known},
        )


class Projects:
    """
    The projects there are, read from disk and written back to it.

    Iterate it for the projects in the order they should be shown; `add` and
    `remove` change the list and write it out; `save_one` writes a project
    that has been edited.
    """

    def __init__(self, registry=REGISTRY, load: bool = True):
        self.registry = Path(registry).expanduser()
        self.machines = list(MACHINES)
        # The machines to pull data off, named once here and referred to by
        # every project that has data on one. Central and nowhere else: a
        # project folder copied to another machine should not arrive telling
        # it how to log into someone's cluster.
        self.clusters: list[Cluster] = []
        # How a job is asked for on those machines - sbatch, qsub, a wrapper
        # of one's own. Central like the machines and edited the same way; a
        # registry that has never been asked starts on the shipped three.
        self.commands: list[Command] = default_commands()
        self.projects: list[Project] = []
        if load:
            self.load()

    # -------------------------------------------------------------- reading

    def load(self) -> "Projects":
        """
        Read the list, and each project's own copy of itself when it has one.

        A project whose folder holds a newer record than the central list is
        taken from the folder: that is a project worked on somewhere else, and
        the folder is where that work landed.
        """
        record = _read(self.registry) or {}
        self.machines = list(record.get("machines") or MACHINES)
        self.clusters = [Cluster.from_dict(entry)
                         for entry in record.get("clusters") or []]
        # An empty list is a list somebody emptied on purpose; only a file
        # that never had one falls back to the shipped commands.
        self.commands = ([Command.from_dict(entry)
                          for entry in record["commands"]]
                         if isinstance(record.get("commands"), list)
                         else default_commands())

        self.projects = []
        for entry in record.get("projects") or []:
            project = Project.from_dict(entry)
            local = _read(project.folder / META) if project.folder else None
            if local and float(local.get("updated") or 0) > project.updated:
                # the folder's own copy says nothing about where it is - the
                # list is what knows that, and it keeps knowing it
                kept = project.paths
                project = Project.from_dict(local)
                project.paths = kept
            self.projects.append(project)
        return self

    def __iter__(self):
        return iter(self.ordered())

    def __len__(self) -> int:
        return len(self.projects)

    def ordered(self) -> list[Project]:
        """
        Running first, then by deadline, then by when it was started.

        Nothing here looks at `updated`: opening a project writes it back,
        and a list that reordered itself under the last click is a list one
        cannot learn the shape of.
        """
        def key(project: Project):
            days = project.days_until()
            return (
                ORDER.get(project.status, len(ORDER)),
                days if days is not None else 10 ** 6,
                project.created,
            )
        return sorted(self.projects, key=key)

    def get(self, project_id: str) -> Project | None:
        return next((p for p in self.projects if p.id == project_id), None)

    def by_path(self, path) -> Project | None:
        """
        The project a folder belongs to, itself or one of its parents.

        Any of a project's folders will do: they are all it, so a run sitting
        under the scratch tree is found as readily as one under the main one.
        The innermost folder wins, which is what a project inside another
        project's tree needs.
        """
        path = Path(path).expanduser().resolve()
        best, deepest = None, -1
        for project in self.projects:
            for folder in project.paths:
                root = Path(folder).expanduser().resolve()
                if (path == root or root in path.parents) \
                        and len(root.parts) > deepest:
                    best, deepest = project, len(root.parts)
        return best

    # ------------------------------------------------------------- changing

    def add(self, name: str = "", path=None) -> Project:
        """Start a project, named after its folder when it is not named."""
        path = Path(path).expanduser() if path else None
        project = Project(name=name or (path.name if path else ""),
                          paths=[path] if path else [])
        self.projects.append(project)
        self.save_one(project)
        return project

    def remove(self, project: Project | str) -> None:
        """
        Take a project off the list.

        Only off the list: nothing in the folder is touched, so removing a
        project one is no longer looking at never loses a run.
        """
        project_id = project if isinstance(project, str) else project.id
        self.projects = [p for p in self.projects if p.id != project_id]
        self.save()

    def replace(self, projects: list[Project]) -> None:
        """The whole list at once, which is what importing a file does."""
        self.projects = list(projects)
        self.save()

    # -------------------------------------------------------------- writing

    def save(self) -> None:
        """Write the list out, and every project's own copy of itself."""
        _write(self.registry, self.export())
        for project in self.projects:
            self._save_metadata(project)

    def save_one(self, project: Project) -> None:
        """Write one project that has been edited, and the list with it."""
        _write(self.registry, self.export())
        self._save_metadata(project)

    def _save_metadata(self, project: Project) -> None:
        """
        Put a project's record in its own folder as well.

        Best effort: a folder on a share that has gone away, or one that is
        read-only, is no reason to lose the edit - the central list has it.
        """
        if project.folder is None:
            return
        _write(project.folder / META, project.to_dict(with_path=False))

    # ------------------------------------------------------ whole-file JSON

    def export(self) -> dict:
        """Everything, in the shape the Lab Deck page reads and writes."""
        return {
            "machines": self.machines,
            "clusters": [cluster.to_dict() for cluster in self.clusters],
            "commands": [command.to_dict() for command in self.commands],
            "projects": [p.to_dict() for p in self.projects],
        }

    def import_from(self, path) -> int:
        """
        Replace the list with what a Lab Deck export holds.

        Returns how many projects came in. A file that is not one raises, so
        that whoever asked can say so rather than end up with nothing.
        """
        record = _read(path)
        if not record or "projects" not in record:
            raise ValueError(
                f"{path} is not a Lab Deck export: it holds no 'projects'"
            )
        self.machines = list(record.get("machines") or self.machines)
        if record.get("clusters"):
            self.clusters = [Cluster.from_dict(entry)
                             for entry in record["clusters"]]
        if record.get("commands"):
            self.commands = [Command.from_dict(entry)
                             for entry in record["commands"]]
        self.replace([Project.from_dict(entry) for entry in record["projects"]])
        return len(self.projects)

    # ------------------------------------------------------------- clusters

    def cluster(self, cluster_id: str) -> Cluster | None:
        """The machine a project's remote refers to, None when it is gone."""
        return next((c for c in self.clusters if c.id == cluster_id), None)

    def add_cluster(self, name: str = "", host: str = "") -> Cluster:
        cluster = Cluster(name=name or host, host=host)
        self.clusters.append(cluster)
        self.save()
        return cluster

    def remove_cluster(self, cluster: Cluster | str) -> None:
        """
        Forget a machine.

        The folders that pointed at it are left alone rather than deleted:
        they say which cluster they wanted, and saying that the cluster is
        not set up here is better than losing the rules that were written.
        """
        cluster_id = cluster if isinstance(cluster, str) else cluster.id
        self.clusters = [c for c in self.clusters if c.id != cluster_id]
        self.save()

    # ------------------------------------------------------ submit commands

    def command(self, command_id: str) -> Command | None:
        """The submit command something was queued with, if it is still there."""
        return next((c for c in self.commands if c.id == command_id), None)

    def add_command(self, name: str = "", command: str = "") -> Command:
        entry = Command(name=name or command, command=command)
        self.commands.append(entry)
        self.save()
        return entry

    def remove_command(self, command: Command | str) -> None:
        """
        Forget a way of submitting.

        Only the entry: a project that says it was submitted with it keeps
        saying so, because that is what happened.
        """
        command_id = command if isinstance(command, str) else command.id
        self.commands = [c for c in self.commands if c.id != command_id]
        self.save()


def _paths(record: dict) -> list[Path]:
    """
    The folders a record says the project is in.

    'paths' is what is written now; 'path' is what was written when a project
    had one folder, and what the Lab Deck page's own exports hold, so a file
    with only that is read as a project with one folder rather than none.
    """
    written = record.get("paths")
    if not isinstance(written, list):
        written = [record.get("path")]

    folders: list[Path] = []
    for entry in written:
        if not entry:
            continue
        folder = Path(str(entry)).expanduser()
        if folder not in folders:
            folders.append(folder)
    return folders


def _count(value) -> int:
    """A number typed into a campaign, 0 for anything that is not one."""
    try:
        return max(int(value), 0)
    except (TypeError, ValueError):
        return 0


def _read(path) -> dict | None:
    """What a JSON file holds, None when there is none or it is unreadable."""
    if path is None:
        return None
    path = Path(path)
    if not path.is_file():
        return None
    try:
        with open(path, "rb") as handle:
            record = json.load(handle)
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def _write(path, record: dict) -> bool:
    """
    Write a JSON file, saying whether it landed rather than raising.

    Losing an edit is bad; stopping the window because a scratch folder has
    gone away is worse, and the central list is written first.
    """
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2)
    except (OSError, TypeError, ValueError):
        return False
    return True
