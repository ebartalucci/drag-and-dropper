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

The one line worth losing
-------------------------
A script that fills its deck in on the way past - `fill_template`, a sed from
'energy.inp' into 'energy_run.inp' - would overwrite the deck this library has
just written, and stop on a template that was never copied in::

    launch.comment_calls(text, "fill_template")

The rest of the script is left as it was. `codes.Code.fixes` is where a window
finds this offered as a button.

Reading one
-----------
A launch script is also where half a deck's values live: a LAMMPS script says
``read_data ${myfile}`` and the run script says which file that is. So the
script is read as well as copied - the shell assignments it makes and the
lines it runs::

    launch.assignments(text)         # {'myfile': 'system_alpha.data', ...}
    launch.command_lines(text)       # ['mpirun -np 20 lmp -in lammps.in ...']

That much is shell and is the same on every machine. What the values then
*mean* to a deck - that '-var temp 300' fills in a LAMMPS variable - is the
code's own business and is with the code: see `lammps_derive.launcher_variables`
and `codes.Code.launcher_values`.
"""
from __future__ import annotations

import re
import shlex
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
           name: str | None = None, variables=None) -> list:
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
    variables
        How to read what this script fills the deck in with - a code's
        `launcher_variables`. Given one, a run whose deck says something the
        launcher says differently is told so in its notes, because the
        launcher is what the queue actually runs. Nothing is changed either
        way: somebody's run script is theirs.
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

    given = _given(text, variables)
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
        _disagreements(run, given, called)
    return runs


def _given(text: str, variables) -> dict:
    """What the script fills the deck in with, for a code that can say."""
    if variables is None:
        return {}
    try:
        return dict(variables(text))
    except (ValueError, TypeError, AttributeError):
        # reading somebody's shell script is a guess at the end of the day,
        # and a launcher that goes in the folder either way is worth more
        # than a series that stops on one
        return {}


def _disagreements(run, given: dict, called: str) -> None:
    """
    Say where the launcher and the deck would run different things.

    The one way varying a LAMMPS variable quietly does nothing: the deck says
    'temp 400' and the run script beside it still says '-var temp 100', which
    is what the queue runs. It is a note rather than a change - somebody's run
    script is theirs to edit - but it is said before the runs are written
    rather than found out in the output a week later.
    """
    if not given:
        return
    variables = getattr(run.deck, "variables", None)
    if variables is None:
        return
    for name, value in variables().items():
        said = given.get(name)
        if said is None or str(said) == str(value):
            continue
        # a deck that suspected this said so when it was changed, in the
        # general terms it had - 'a -var could beat this'. Now the launcher
        # has been read, what it passes is known, and one note that says the
        # value is worth more than two that say it twice.
        run.notes = [note for note in run.notes
                     if not (name in note and "command line" in note)]
        run.notes.append(
            f"{called} passes {name} = {said} on the command line, which beats "
            f"the {value} in the deck: this run would be at {said}. Change it "
            f"in {called} too, or take '{name}' off that line."
        )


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


def comment_calls(text: str, name: str, marker: str = "#") -> tuple[str, int]:
    """
    The script with the lines that call `name` commented out, and how many.

    The one edit a copied launcher regularly needs. A run script written for
    one folder usually fills its deck in on the way past - `fill_template`,
    a sed from 'energy.inp' into 'energy_run.inp' - and a folder made here
    already holds the finished deck: the call would overwrite it, and stop the
    job on a template that was never copied in.

    Only the calls. The function itself is left where it is, because a
    definition costs nothing and a script with the body cut out of it is no
    longer the script somebody wrote; a line continued with a backslash is
    commented to its end, because half a command is worse than all of it.
    """
    # the first word of a line, and not '<name> ()', which defines it
    call = re.compile(rf"^\s*{re.escape(name)}\b(?!\s*\()")

    lines = text.splitlines(keepends=True)
    done = 0
    carrying = False
    for index, line in enumerate(lines):
        body, end = _split(line)
        if not carrying and not call.match(body):
            continue
        lines[index] = f"{marker}{body}{end}"
        carrying = body.rstrip().endswith("\\")
        done += 1
    return "".join(lines), done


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


# --- what the script says ---------------------------------------------------

# 'myfile=system.data', 'export OMP_NUM_THREADS=1' - the value is taken as the
# rest of the line and split like a shell would, so that a quoted one holding
# spaces stays one value
_ASSIGNMENT = re.compile(r"^\s*(?:export\s+)?([A-Za-z_]\w*)=(.*)$")
# '$name' and '${name}'
_SHELL = re.compile(r"\$\{(\w+)\}|\$(\w+)")


def assignments(text: str) -> dict:
    """
    The shell variables a launch script sets, in the order it sets them.

    'myfile=system_alpha.data' followed by '-var myfile $myfile' is how a run
    script is written, so the value is here rather than on the line that uses
    it. Later wins, and a value naming a variable set earlier is filled in with
    it.

    One naming something only the queue knows - '$SLURM_CPUS_PER_TASK' - is
    left as it was written. Inventing a value for it would be worse than
    showing that it is the queue's.
    """
    found: dict[str, str] = {}
    for line in command_lines(text):
        match = _ASSIGNMENT.match(line)
        if not match:
            continue
        said = words(match.group(2))
        found[match.group(1)] = expand(said[0], found) if said else ""
    return found


def command_lines(text: str) -> list[str]:
    """
    The lines a launch script actually runs.

    Comments off - which is most of what a run script is, the four `mpirun`
    lines somebody tried before the one they kept - and a line continued with
    a backslash joined into the one command it is.
    """
    lines: list[str] = []
    carried = ""
    for line in text.splitlines():
        line = carried + _uncommented(line)
        carried = ""
        if line.rstrip().endswith("\\"):
            carried = line.rstrip()[:-1]
            continue
        if line.strip():
            lines.append(line)
    if carried.strip():
        lines.append(carried)
    return lines


def words(line: str) -> list[str]:
    """
    A command line split the way a shell would, quotes taken off.

    A line the shell itself could not parse - an unbalanced quote somebody is
    halfway through writing - is split on whitespace instead, because a
    half-written script is still worth reading.

    A '#' is not a comment here: it only starts one at the beginning of a word,
    which is `command_lines`' business, and a '#' in the middle of one is a
    character of somebody's file name.
    """
    try:
        return shlex.split(line, comments=False)
    except ValueError:
        return line.split()


def expand(text: str, values: dict) -> str:
    """'$name' and '${name}' filled in with what is known, the rest as it is."""
    if not text or "$" not in text:
        return text

    def one(match):
        name = match.group(1) or match.group(2)
        return values.get(name, match.group(0))

    return _SHELL.sub(one, text)


def _uncommented(line: str) -> str:
    """
    A line without the comment on the end of it, quotes respected.

    '#SBATCH' lines are comments to a shell and are comments here: what they
    say about the queue is `job_name_of`'s business, not a command's.
    """
    quote = ""
    for index, character in enumerate(line):
        if quote:
            if character == quote:
                quote = ""
        elif character in "\"'":
            quote = character
        elif character == "#" and (index == 0 or line[index - 1].isspace()):
            return line[:index]
    return line
