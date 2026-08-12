"""
The launcher that goes in the run folder beside the deck.

A deck is not a run: something has to ask the queue for the nodes and start
the code. That something is a script somebody wrote for the machine they are
on, and this library has no business writing one - so it copies the one it is
given::

    runs = series.expand([run], axes)
    launch.attach(runs, "energy.bash")

Every folder gets the script as it was written, with one line changed: the job
name, which becomes the run's own so that a queue listing says which of forty
runs is which. Everything else - the modules, the partition, the sed that
fills a template in - is left exactly as it was, because it is the part that
was made to work on that machine.

`job_name=False` copies it byte for byte, for a script whose job name is
worked out inside it or that has none.
"""
from __future__ import annotations

import re
from pathlib import Path

from .derive import Attachment, job_name as name_of

# How the queues write a job name. A line matching one of these is the one
# line the copy differs by; a script with none is copied as it is.
JOB_NAME = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r"^(\s*#SBATCH\s+(?:--job-name[=\s]|-J\s)\s*)(\S+)(.*)$",     # SLURM
    r"^(\s*#PBS\s+-N\s+)(\S+)(.*)$",                              # PBS, Torque
    r"^(\s*#BSUB\s+-J\s+)(\S+)(.*)$",                             # LSF
    r"^(\s*#\$\s+-N\s+)(\S+)(.*)$",                               # SGE
))


def attach(runs, script, *, job_name: bool = True,
           name: str | None = None) -> list:
    """
    Put a launch script in every run folder.

    Parameters
    ----------
    runs
        The runs to give it to; they are changed in place and given back.
    script
        The script to copy. Its permissions come with it, so one that was
        executable still is.
    job_name
        Change the queue's job-name line to the run's folder name. A script
        without such a line is copied unchanged whatever this says.
    name
        What it is called in the run folder; its own name by default.
    """
    script = Path(script).expanduser()
    runs = list(runs)
    if not runs:
        return runs

    called = name or script.name
    try:
        text = script.read_text()
        mode = script.stat().st_mode & 0o777
    except OSError as exc:
        for run in runs:
            run.notes.append(f"the launch script could not be read: {exc}")
        return runs

    for run in runs:
        wanted = name_of(run.name)
        renamed, changed = rename(text, wanted) if job_name and wanted else \
            (text, False)
        run.attach(Attachment(
            called,
            source=None if changed else script,
            text=renamed if changed else None,
            mode=mode,
            note=f"the launcher, job name {wanted}" if changed else "the launcher",
        ))
        run.changes.append(f"{called} copied in")
    return runs


def rename(text: str, wanted: str) -> tuple[str, bool]:
    """
    The script with its job name changed, and whether it had one at all.

    Only the first such line is changed: a script that names the job twice is
    naming two jobs, and picking one of them would be a guess.
    """
    lines = text.splitlines(keepends=True)
    for index, line in enumerate(lines):
        body, end = _split(line)
        for pattern in JOB_NAME:
            match = pattern.match(body)
            if match:
                lines[index] = f"{match.group(1)}{wanted}{match.group(3)}{end}"
                return "".join(lines), True
    return text, False


def job_name_of(text: str) -> str:
    """What a script calls its job, or '' when it does not say."""
    for line in text.splitlines():
        for pattern in JOB_NAME:
            match = pattern.match(line)
            if match:
                return match.group(2)
    return ""


def _split(line: str) -> tuple[str, str]:
    """A line without its newline, and the newline it had."""
    stripped = line.rstrip("\r\n")
    return stripped, line[len(stripped):]
