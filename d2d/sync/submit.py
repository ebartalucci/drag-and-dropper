"""
Handing a run that has been sent to the queue, over ssh.

`push` puts the folder on the cluster; something still has to ask the queue
to run it. That is one command, in one folder, per run::

    command = Command(name="SLURM", command="sbatch")
    done = submit.run(cluster, "co2rr/new", ["01.t300", "02.t400"],
                      script="energy.bash", command=command)
    [(one.folder, one.job_id) for one in done]

Two things are named rather than guessed, because guessing either of them
would submit the wrong thing:

    the script    a run folder can hold several files that look like a
                  launcher - the deck's own includes, a copied-in helper -
                  and only whoever wrote it knows which is the one
    the command   sbatch, qsub, bsub, or a wrapper somebody wrote for that
                  machine, sometimes with its own flags

The commands are kept as a list the user edits (see `Command` and
`d2d.projects`), the way the machines are: written once, there the next time.
`DEFAULTS` is what a list that has never been edited holds - the three
schedulers nearly every cluster runs - and any of them can be changed or
thrown away.

What comes back is a `Submission` per folder: the job id the queue answered
with when it can be read, and what the far side actually said either way, so
a rejected job says why rather than failing silently.
"""
from __future__ import annotations

import re
import shlex
import uuid
from dataclasses import dataclass, field

from .config import Cluster
from .transfer import SyncError, host_of, shell

__all__ = ["Command", "Submission", "DEFAULTS", "job_id", "run", "where"]

# How the queues answer a submission. First match wins, and a queue that
# answers with something none of these know is not a failure - the job id is
# left empty and what it said is kept whole.
JOB_ID = (
    re.compile(r"Submitted batch job\s+(\d+)", re.IGNORECASE),        # SLURM
    re.compile(r"Job\s+<(\d+)>", re.IGNORECASE),                      # LSF
    re.compile(r"^\s*(\d+(?:\.\S+)?)\s*$", re.MULTILINE),             # PBS
    re.compile(r"job[- ](\d+)", re.IGNORECASE),                       # SGE
)


def uid() -> str:
    return uuid.uuid4().hex[:7]


@dataclass
class Command:
    """
    One way of asking a queue for a run, named once and used everywhere.

    `command` is a line of shell run in the run folder with the script's name
    after it, so flags belong in it: 'sbatch --account=xyz' submits with an
    account, and anything more involved is a wrapper of your own.
    """

    name: str = ""           # what it is called here, 'SLURM'
    command: str = ""        # what is run, 'sbatch'
    note: str = ""
    id: str = field(default_factory=uid)

    def line(self, script: str) -> str:
        """The command as it is run, the script quoted onto the end."""
        return f"{self.command.strip()} {shlex.quote(script)}"

    def describe(self) -> str:
        said = self.command or "nothing to run"
        return f"{self.name}: {said}" if self.name else said

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "command": self.command,
                "note": self.note}

    @classmethod
    def from_dict(cls, record: dict) -> "Command":
        return cls(
            name=record.get("name", "") or "",
            command=record.get("command", "") or "",
            note=record.get("note", "") or "",
            id=record.get("id") or uid(),
        )


# what the list holds before anybody has edited it
DEFAULTS = (
    ("SLURM", "sbatch", "sbatch <script>, on nearly every HPC machine"),
    ("PBS / Torque", "qsub", "qsub <script>"),
    ("LSF", "bsub <", "bsub reads the script on its input, hence the '<'"),
)


def defaults() -> list[Command]:
    """A fresh copy of the shipped list, for a registry that has none."""
    return [Command(name=name, command=command, note=note)
            for name, command, note in DEFAULTS]


@dataclass
class Submission:
    """What became of one run being handed to the queue."""

    folder: str              # the run, as it is named on the cluster
    job_id: str = ""
    output: str = ""         # what the queue said, whole
    error: str = ""          # what it said on stderr, when it refused
    returncode: int = 0

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def describe(self) -> str:
        if not self.ok:
            first = (self.error or self.output or "").strip().splitlines()
            return f"{self.folder}: refused — {first[0] if first else 'no reason given'}"
        if self.job_id:
            return f"{self.folder}: job {self.job_id}"
        return f"{self.folder}: submitted"


def job_id(output: str) -> str:
    """The job id out of whatever the queue answered, '' when none is read."""
    for pattern in JOB_ID:
        match = pattern.search(output or "")
        if match:
            return match.group(1)
    return ""


def run(cluster: Cluster, remote_path: str, folders, script: str,
        command: Command | str, timeout: float = 60.0,
        on_done=None, should_stop=None) -> list[Submission]:
    """
    Submit each run folder, one ssh call at a time.

    Parameters
    ----------
    cluster
        The machine the runs were sent to.
    remote_path
        The folder they were sent into; each of `folders` sits under it.
        An empty `folders` submits `remote_path` itself, which is a single
        run sent on its own.
    folders
        The run folders, by the names they were written under.
    script
        The launch script, by its name in the run folder.
    command
        A `Command`, or the line of shell one holds.
    on_done
        Called with each `Submission` as it comes back, for a readout.
    should_stop
        Called between folders; a true answer stops. What has already been
        submitted is running - nothing here cancels a job - so the answer is
        the list of what went, and it is the caller's to keep.

    Returns
    -------
    A `Submission` per folder attempted, in order.
    """
    host_of(cluster)                     # says so at once when there is none
    command = command if isinstance(command, Command) else Command(
        name="", command=str(command))

    if not command.command.strip():
        raise SyncError(
            "there is no submit command to run. sbatch, qsub, bsub or a "
            "wrapper of your own - whatever queues a job on that machine."
        )
    if not (script or "").strip():
        raise SyncError(
            "say which file in the run folder is the launch script; it is "
            "the one the queue is handed."
        )

    wanted = [str(folder).strip("/") for folder in folders
              if str(folder).strip("/")] or [""]
    base = (remote_path or "").rstrip("/")

    done = []
    for folder in wanted:
        if should_stop is not None and should_stop():
            break
        where_it_is = f"{base}/{folder}" if folder else base
        answer = shell(
            cluster,
            f"cd {shlex.quote(where_it_is)} && {command.line(script)}",
            timeout=timeout,
        )
        submission = Submission(
            folder=folder or where_it_is,
            job_id=job_id(answer.stdout),
            output=(answer.stdout or "").strip(),
            error=(answer.stderr or "").strip(),
            returncode=answer.returncode,
        )
        done.append(submission)
        if on_done is not None:
            on_done(submission)
    return done


def where(cluster: Cluster, command: Command | str,
          timeout: float = 30.0) -> str:
    """
    Where the submit command is on the cluster, '' when there is none.

    What 'Test' asks: a command that is not on the far side's PATH is the
    usual reason a submission that looks right does nothing, and it is worth
    finding out before forty runs are sent.
    """
    line = command.command if isinstance(command, Command) else str(command)
    first = shlex.split(line or "")
    if not first:
        return ""
    answer = shell(cluster, f"command -v {shlex.quote(first[0])}",
                   timeout=timeout)
    return (answer.stdout or "").strip() if answer.returncode == 0 else ""
