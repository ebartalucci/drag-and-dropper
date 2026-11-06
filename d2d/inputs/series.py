"""
A set of runs out of one deck: what varies, and the folders it lands in.

The first thing an input tab is for. One deck is the template, a few things
about it vary, and what comes out is a folder per combination, ready to
queue::

    axes = parse_axes('''
        MOTION/MD/TEMPERATURE = 300, 400, 500
        $PW_CUTOFF = 400, 600
    ''')
    runs = plan(deck, vary=axes, script="energy.bash")
    for run in runs:
        run.write("runs")

    runs/01.temperature300/01.pw_cutoff400/energy.inp
    runs/01.temperature300/02.pw_cutoff600/energy.inp
    runs/02.temperature400/01.pw_cutoff400/energy.inp
    ...

A folder per thing varied, one level deep each, numbered in the order the
values were asked for and named after what is different about them - so the
tree is the experiment, and a run says what it is without being opened.

What an axis can be
-------------------
Anything the deck can be changed by, which is three things::

    MOTION/MD/TEMPERATURE = 300, 400      a path into the deck
    $PW_CUTOFF = 400, 600                 an @SET variable
    @file $PDBFILE = a.pdb, b.pdb         a file, copied into each folder

The third is what a series over the system itself needs: the structures are
copied in beside the deck and the deck is pointed at the copy by name, so
every run folder holds the system it runs, and moving one somewhere else
moves a whole calculation.

Nothing here knows what any of those mean. A temperature ladder, a cutoff
convergence test, a basis-set comparison and eight structures through the same
protocol are the same function with different arguments.

Two ways of reading several lines
---------------------------------
Nested, which is the default above: every combination, a folder deep each -
three temperatures of two cutoffs is six runs. Or `together=True`: the first
value of every line, then the second of every line - three runs, one folder
each, everything changed in it. The first asks what the effect of each thing
is; the second runs a set of jobs that belong together.

The whole of it
---------------
`plan` is the pipeline the window drives, and each step of it is optional:

    a recipe        what the run is - the same deck, or a geometry
                    optimisation, or a single point   (`derive`)
    where it starts a frame of a run that has finished (`continuation`)
    what varies     the axes above
    the launcher    the script that queues it         (`launch`)
    what to drop    the lines a copy should not keep  (`tidy`, `codes.Fix`)

in that order, so that the folder names read outermost-first, the job name in
the launcher is the folder it sits in, and the last step sees the folder as it
will be written.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from itertools import product
from pathlib import Path

from . import derive, launch
from .continuation import continue_from
from .cp2k import Input
from .derive import Attachment, PATHS, Run, assign, joined_name, level_name

# '@file' or '@files', which marks an axis whose values are files to copy in
_MARKER = re.compile(r"^@files?\b\s*", re.IGNORECASE)

# what a file axis pointed at the coordinates has to say as well, so that a
# deck handed a '.pdb' where it read an '.xyz' still reads it
_FORMATS = {".xyz": "XYZ", ".pdb": "PDB", ".cif": "CIF", ".psf": "PSF",
            ".g96": "G96", ".crd": "CRD", ".xtl": "XTL"}


@dataclass
class Axis:
    """
    One thing a series varies, and the values it takes.

    `key` is a path into the deck, an '$@SET' variable, or either of those
    with `files` set - in which case the values are files to copy into each
    run folder and the deck is pointed at the copy.
    """

    key: str
    values: list = field(default_factory=list)
    label: str = ""            # what its folders are called; from the key
    files: bool = False        # the values are files, and go with the run

    @property
    def name(self) -> str:
        return self.label or derive.short_name(self.key) or "system"

    def describe(self) -> str:
        shown = ", ".join(str(value) for value in self.values[:4])
        if len(self.values) > 4:
            shown += ", …"
        return f"{self.key} = {shown}"


# --- the pipeline -----------------------------------------------------------

def plan(
    deck: Input,
    *,
    recipe: str = "same",
    options: dict | None = None,
    vary=(),
    together: bool = False,
    start_from=None,
    positions=None,
    which="last",
    n: int = 1,
    geometry: str = "start",
    geometry_format: str = "xyz",
    coord_key: str | None = None,
    cell: bool = True,
    copy=(),
    script=None,
    job_name: bool = True,
    fixes=(),
    make=None,
    start=None,
    launcher_variables=None,
) -> list[Run]:
    """
    Every run a deck and a set of choices come to, before any is written.

    Parameters
    ----------
    deck
        The template.
    recipe, options
        What the runs are, out of `derive.RECIPES`: 'same' leaves the deck as
        it is, 'geo_opt' makes it a geometry optimisation, and so on.
    vary
        What is different between the runs: `Axis` objects, the text of a
        series box, or a {key: values} mapping.
    together
        How several things varied at once are laid out: nested by default -
        every combination, a folder deep each - or all changed in the same run
        when this is set. See `expand`.
    start_from, positions, which, n, geometry, geometry_format, coord_key, cell
        The finished run the geometry comes from, and how - see
        `continuation.continue_from`. Nothing is read when `start_from` is
        None, which is the ordinary case of a series from a template.
    copy
        Files to put in every run folder as they are: a topology, a
        pseudopotential table, the structure a single point starts on.
    script, job_name
        The launcher to copy into each folder, and whether its job name
        follows the folder.
    fixes
        The lines of the deck or the launcher that this copy of them should
        not keep, commented out: `codes.Code.fixes`. Last, because it is the
        finished run folder they are wrong in - see `tidy`.
    make, start, launcher_variables
        Which code's recipes to make the runs with, how one of its runs is
        carried on from a finished one, and how to read what a launch script
        of its own fills a deck in with. CP2K's by default. Everything between
        those steps - what varies, the files to copy in, the launcher - is the
        same work whichever code wrote the deck, which is why they are the only
        ones a caller has to say; `inputs.codes` holds them for each code so
        that a window offering several passes `**code.plans()`.

    Returns
    -------
    The runs, in the order their folders sort. Nothing has been written.
    """
    made = (make or derive.make)(recipe, deck, **(options or {}))
    if start_from:
        made = (start or continue_from)(
                             made, start_from, which=which, n=n,
                             name=geometry, format=geometry_format,
                             coord_key=coord_key, cell=cell,
                             positions=positions)
    made = expand(made, to_axes(vary), together=together)
    if copy:
        attach_files(made, copy)
    if script:
        launch.attach(made, script, job_name=job_name,
                      variables=launcher_variables)
    if fixes:
        tidy(made, fixes, launcher=Path(str(script)).name if script else "")
    return made


def tidy(runs, fixes, launcher: str = "") -> list[Run]:
    """
    Comment out the lines a run folder was copied with and should not keep.

    The last step, and the only one that reads what the ones before it made:
    a deck that fills itself in from a template and a launcher that fills the
    deck in are both right where they were written and both wrong in a folder
    that already holds the finished deck.

    What those lines are is the code's, not this function's - see
    `codes.Fix`. Each is applied to one run's own copy, and what it did is
    said in that run's changes, so a preview shows it before anything lands.
    """
    runs = list(runs)
    for run in runs:
        for fix in fixes:
            if fix.where == "deck":
                done = fix.do(run.deck)
            elif launcher:
                done = _fix_attachment(run, launcher, fix)
            else:
                continue
            if done:
                run.changes.append(fix.done or f"{fix.key}: {done} line(s) "
                                               f"commented out")
    return runs


def _fix_attachment(run: Run, name: str, fix) -> int:
    """
    One fix applied to a file that was going to be copied in as it is.

    The launcher is usually a path rather than text - `launch.attach` copies
    the file somebody wrote - so it is read here, changed, and becomes an
    attachment written out of text instead. Its permissions come across with
    it, because a launcher that was executable still has to be.
    """
    for index, attachment in enumerate(run.attachments):
        if attachment.name != name:
            continue

        text = attachment.text
        if text is None and attachment.source is not None:
            try:
                text = Path(attachment.source).read_text()
            except OSError as exc:
                run.notes.append(f"{name} could not be read to change it: {exc}")
                return 0
        if text is None:
            return 0

        changed, done = fix.do(text)
        if not done:
            return 0
        run.attachments[index] = replace(attachment, source=None, text=changed,
                                         mode=attachment.mode)
        return done
    return 0


def expand(runs, axes, *, together: bool = False) -> list[Run]:
    """
    The runs again, once for every combination of the axes.

    A folder per axis, in the order they were given, so that the first thing
    varied is the outermost folder. No axes gives back the runs as they are,
    which is what makes this safe to put in a pipeline that may vary nothing.

    `together=True` is the other reading of several lines: not every
    combination of them but the first value of each, then the second of each -
    a run per position, one folder, everything changed in it. Which is what a
    set of runs that go together needs, where nesting would make a temperature
    of every cutoff::

        T = 300, 400, 500                 nested:   9 runs, two folders deep
        CUTOFF = 400, 600, 800            together: 3 runs, one folder each

    Together needs the same number of values on every line, because a run at
    position three of a line that has two is not a run.
    """
    axes = to_axes(axes)
    runs = list(runs)
    if not axes:
        return runs

    for axis in axes:
        if not axis.values:
            raise ValueError(f"{axis.key} is varied over nothing; it needs at "
                             f"least one value")

    if together:
        return [_together(base, axes, position)
                for base in runs
                for position in range(1, _abreast(axes) + 1)]

    made = []
    for base in runs:
        for combination in product(*[list(enumerate(axis.values, start=1))
                                     for axis in axes]):
            made.append(_one(base, axes, combination))
    return made


def _one(base: Run, axes, combination) -> Run:
    """One run of a series: the deck changed, and the folders it goes in."""
    run = base.copy()
    levels = []
    for axis, (position, value) in zip(axes, combination):
        shown = _vary(run, axis, value)
        levels.append(level_name(position, axis.name, shown))
        run.parameters[axis.name] = _plain(value)

    run.name = "/".join(filter(None, [base.name] + levels))
    return run


def _together(base: Run, axes, position: int) -> Run:
    """One run with every axis at the same position, in one folder."""
    run = base.copy()
    pairs = [(axis.name, _vary(run, axis, axis.values[position - 1]))
             for axis in axes]
    for axis in axes:
        run.parameters[axis.name] = _plain(axis.values[position - 1])
    run.name = "/".join(filter(None, [base.name, joined_name(position, pairs)]))
    return run


def _plain(value):
    """A value as the manifest keeps it: a number when it is one."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return Path(str(value)).stem if Path(str(value)).suffix else str(value)
    return int(number) if number.is_integer() and "." not in str(value) else number


def _abreast(axes) -> int:
    """How many runs axes taken together come to, refusing ragged ones."""
    sizes = {len(axis.values) for axis in axes}
    if len(sizes) > 1:
        said = ", ".join(f"{axis.key} has {len(axis.values)}" for axis in axes)
        raise ValueError(
            f"varied together, every line needs the same number of values "
            f"({said}); nest them instead, or write the missing ones out"
        )
    return sizes.pop()


def attach_files(runs, paths, note: str = "copied in") -> list[Run]:
    """
    Put the same files in every run folder, as they are.

    What the deck needs beside it that no recipe knows about: a topology, a
    table of pseudopotentials, the structure a single point starts on. They
    are copied under their own names, so a deck already naming them finds them
    once the run folder is the working directory.
    """
    runs = list(runs)
    for path in paths:
        source = Path(str(path)).expanduser()
        for run in runs:
            run.attach(Attachment(source.name, source=source, note=note))
            if not source.is_file():
                run.notes.append(f"{source} is not there to be copied in")
    return runs


def _vary(run: Run, axis: Axis, value) -> str:
    """
    Put one value of one axis into a run, and say what to call its folder.

    A file axis is the interesting one: the file goes into the folder and the
    deck is pointed at the name it will have there, never at where it was
    found, so that the run folder is the whole of the run.

    A file axis with no key at all is the same thing for a deck that names no
    files - a GROMACS '.mdp', whose system is named by grompp in the launch
    script. The file goes in the folder and nothing is written into the deck,
    which is all there is to do and is worth being able to say.
    """
    if not axis.files:
        assign(run.deck, axis.key, value, run.changes, run.notes)
        return str(value)

    source = Path(str(value)).expanduser()
    run.attach(Attachment(source.name, source=source, note="the system"))
    if not source.is_file():
        run.notes.append(f"{source} is not there to be copied in")

    if not axis.key:
        run.changes.append(f"{source.name} copied in")
        return source.stem

    assign(run.deck, axis.key, source.name, run.changes, run.notes)
    _format_of(run, axis.key, source)
    return source.stem


def _format_of(run: Run, key: str, source: Path) -> None:
    """Say which format the coordinates are in, when the deck asks for it."""
    if key.upper() != PATHS["coord_file"].upper():
        return
    said = _FORMATS.get(source.suffix.lower())
    if said:
        derive.apply(run.deck, PATHS["coord_format"], said,
                     run.changes, run.notes)


# --- what varies, as it is written down ------------------------------------

def to_axes(vary) -> list[Axis]:
    """
    Axes out of whatever they were given as.

    A list of `Axis`, the text of a series box, or a {key: values} mapping -
    the three ways of saying the same thing, so that a script, a window and a
    saved plan can all be handed to the same functions.
    """
    if vary is None:
        return []
    if isinstance(vary, str):
        return parse_axes(vary)
    if isinstance(vary, dict):
        return [Axis(key, list(values)) for key, values in vary.items()]

    axes = list(vary)
    if axes and all(isinstance(axis, Axis) for axis in axes):
        return axes
    if not axes:
        return []
    raise TypeError("what varies is Axis objects, a {key: values} mapping, or "
                    "the text of a series box")


def parse_axes(text: str) -> list[Axis]:
    """
    The series box as axes: one line each, '[label:] [@file] KEY = v1, v2'.

    Written out rather than picked from a list of known quantities, because
    the whole point of a series is that it varies whatever this run happens to
    turn on - and the deck itself has no list of those.

        MOTION/MD/TEMPERATURE = 300, 400, 500
        cutoff: $PW_CUTOFF = 400, 600
        @file $PDBFILE = systems/a.pdb, systems/b.pdb
        @file = systems/a.gro, systems/b.gro

    The last is a file axis with no key: the file is copied into each run
    folder and nothing is written into the deck, which is what a series over
    the system comes to for a deck that does not name one - a GROMACS '.mdp',
    whose structure grompp is told about in the launch script.

    Blank lines and '#' comments are skipped, as is anything without an '='.
    """
    axes = []
    for line in str(text).splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        left, values = line.split("=", 1)
        key, label, files = _key_of(left)
        wanted = [value.strip() for value in values.split(",") if value.strip()]
        if (key or files) and wanted:
            axes.append(Axis(key, wanted, label, files))
    return axes


def _key_of(left: str) -> tuple[str, str, bool]:
    """The left of a series line: its key, its label, and whether it is files."""
    text = left.strip()
    files = bool(_MARKER.match(text))
    text = _MARKER.sub("", text).strip()

    label = ""
    if ":" in text:
        label, text = (part.strip() for part in text.split(":", 1))
    if _MARKER.match(text):                  # 'label: @file KEY'
        files = True
        text = _MARKER.sub("", text).strip()
    return text, label, files


def count(axes, together: bool = False) -> int:
    """
    How many runs a set of axes comes to.

    Ragged lines taken together are counted by the longest rather than
    refused: this is what a window says while a series is still being typed,
    and `expand` is where saying no belongs.
    """
    axes = to_axes(axes)
    if not axes:
        return 1
    if together:
        return max(len(axis.values) for axis in axes)

    total = 1
    for axis in axes:
        total *= len(axis.values)
    return total


def describe(axes, together: bool = False) -> str:
    """'3 × 2 = 6 runs', for a window to say before it makes them."""
    axes = to_axes(axes)
    total = count(axes, together)
    said = f"{total} run{'s' if total != 1 else ''}"
    if len(axes) < 2:                    # nothing to multiply out
        return said

    sizes = [len(axis.values) for axis in axes]
    if together:
        ragged = "" if len(set(sizes)) == 1 else "  - the lines are not the " \
                                                 "same length"
        return f"{' + '.join(str(size) for size in sizes)} together = {said}" \
               f"{ragged}"
    return f"{' × '.join(str(size) for size in sizes)} = {said}"
