"""
The next run out of the last one: recipes over a LAMMPS script.

    deck = Input.read("equil/lammps.in")
    runs = swap_include(deck, include="in.setup", block="blocks/nvt.in")
    for run in runs:
        run.write("runs")

The LAMMPS half of `inputs.derive`, and it borrows that module's `Run`,
`Attachment` and `apply` rather than having its own: a run folder is a run
folder whichever code fills it, and the tab, the series and the launcher all
work on those.

How little these know
---------------------
`lammps.Input` knows no commands at all. A recipe has to know a couple,
because 'point this run at that system' means something, and all of it is in
`PATHS` below and nowhere else - so the whole of what this file assumes about
LAMMPS can be read in one go.

`PATHS` is LAMMPS' own vocabulary, not a way of using LAMMPS: `read_data` has
read the system for as long as there has been a LAMMPS. What a run *does* -
the pair style, the thermostat, the number of steps - is not here and is not
going to be: those are choices about the calculation, and a table of them in
this file would be the library deciding how somebody's science is done.

Which is also why there is no 'make this an NPT' recipe. In CP2K the run type
is one keyword and a section; in LAMMPS it is a `fix` among other `fix`es,
with an ensemble, a thermostat, a barostat, a coupling time and a `run` that
all have to agree, and no two people write it the same way. So the recipe is
`swap_include`: keep those commands in a file of your own, and change the run
by changing which file the script includes - which is how a LAMMPS script that
is used twice is written anyway.
"""
from __future__ import annotations

from pathlib import Path

from . import launch
from .derive import Recipe, Run
from .errors import InputError
from .lammps import Input

# Everything the recipes below know about LAMMPS, in one table.
PATHS = {
    "coord_file": "read_data",
    "restart_file": "read_restart",
    "timestep": "timestep",
    "units": "units",
    "atom_style": "atom_style",
    "run": "run",
}

# Where a script usually keeps the name of the file its system is in, best
# guess first. Only a first offer for a form to show - what a run script
# passes with '-var' is whatever its author called it.
SYSTEM_VARIABLES = ("MYFILE", "DATAFILE", "DATA", "STRUCTURE", "SYSTEM",
                    "CONF", "COORD")

# what counts as a restart point a finished run left behind, best first: what
# `write_data` wrote is a whole system in a file anyone can read, and a binary
# restart is the same thing in a form only LAMMPS can
RESTARTS = ("*.data", "*.lmp", "*.restart", "restart.*", "*.rst")


def same(deck: Input, name: str = "", **_rest) -> list[Run]:
    """
    The script as it stands.

    The recipe for when what changes is what is varied rather than what the
    run is - a temperature ladder of the run the script already describes -
    which for LAMMPS is most of the time.
    """
    return [Run(name, deck.copy(), [], [])]


def swap_include(deck: Input, include: str = "", block: str = "",
                 name: str = "", **_rest) -> list[Run]:
    """
    The same script, running something else: one included file for another.

    A LAMMPS script that is used twice keeps the part that differs in a file
    it `include`s - the thermostat and the run length in one, the force field
    in another - so changing what the run does is changing which file it
    includes. The new file is written into the run folder under its own name,
    beside the script, so the folder still stands on its own.

    Parameters
    ----------
    include
        Which of the script's includes to replace. May be left out when the
        script includes exactly one, which is the usual case; a script that
        includes three is asked about rather than guessed at.
    block
        The file to include instead: one of your saved blocks, or any file at
        all. Left blank, nothing is swapped and the script is passed through -
        so a form with the field empty behaves like 'the same script'.
    """
    made = deck.copy()
    changes, notes = [], []

    block = str(block).strip()
    if not block:
        notes.append("no block was named, so the script includes what it did")
        return [Run(name, made, changes, notes)]

    included = list(made.includes())
    wanted = str(include).strip()
    if not wanted:
        if len(included) == 1:
            wanted = included[0]
        elif not included:
            notes.append(
                f"the script includes nothing, so {Path(block).name} was not "
                f"put anywhere; add an 'include' line to it first"
            )
            return [Run(name, made, changes, notes)]
        else:
            notes.append(
                f"the script includes {', '.join(included)} - say which of "
                f"them to replace, because replacing the wrong one would run "
                f"something nobody asked for"
            )
            return [Run(name, made, changes, notes)]

    try:
        now = made.replace_include(wanted, block)
    except (KeyError, InputError, OSError) as exc:
        notes.append(str(exc).splitlines()[0])
        return [Run(name, made, changes, notes)]

    changes.append(f"includes {now} instead of {wanted}")
    return [Run(name or Path(block).stem, made, changes, notes)]


def block_of(deck) -> str:
    """
    The block of an open script worth keeping, when there is an obvious one.

    A CP2K deck has a &MOTION to lift out; a LAMMPS script has no sections, so
    what there is to keep is a file it already includes. One include is
    unambiguous and its text is the block; anything else - none, or several -
    is empty, and the window then asks for a file to be named instead.
    """
    try:
        included = [n for n in deck.includes() if n in deck.files]
    except AttributeError:
        return ""
    if len(included) != 1:
        return ""
    return deck.files[included[0]].text()


# --- what the run script fills in -------------------------------------------

# How a run script hands a LAMMPS script the values it does not set itself:
#
#     myfile=system_alpha.data
#     temp=100
#     srun lmp -in lammps.in -var myfile $myfile -var temp $temp
#
# which is how a LAMMPS script is templated in practice, and why a script read
# on its own is 'waiting on myfile, temp'. '-v' is LAMMPS' own short form of
# '-var'.
VARIABLE_FLAGS = ("-var", "-v")

# What the LAMMPS executable is called, by the start of its name: 'lmp',
# 'lmp_mpi', 'lmp_serial', a path to any of them, 'lammps'.
PROGRAMS = ("lmp", "lammps")

# How it is told which script to run, which is what marks the line out when
# the executable is behind a variable of the run script's own - 'srun $LMP'
INPUT_FLAGS = ("-in", "-i")


def launcher_variables(text: str) -> dict:
    """
    The variables a run script passes the script it starts: {'temp': '100'}.

    The other half of `Input.free_variables`. A script saying
    'read_data ${myfile}' is not incomplete, it is waiting, and what it is
    waiting for is on the LAMMPS command line of the run script beside it - so
    reading that is how the two halves are put together::

        deck = Input.read("lammps.in")
        deck.free_variables()                       # ['myfile', 'temp', ...]
        values = launcher_variables(script.read_text())
        deck.resolve(**values)                      # the script LAMMPS sees

    Only the lines the script runs count, which matters: a run script usually
    carries four commented-out `mpirun` lines from the times before the one
    that was kept, and taking a value off one of those would be reading a run
    nobody did.

    A value the script cannot say - '-var temp $TEMP' with `TEMP` coming from
    the queue rather than from the script - is left out rather than given as
    the '$TEMP' it is written as: what a run folder does not say, this does
    not either.
    """
    shell = launch.assignments(text)
    found: dict[str, str] = {}
    for line in launch.command_lines(text):
        said = launch.words(line)
        start = _lammps_at(said)
        if start is None:
            continue
        found.update(_variables_on(said, start, shell))
    return found


def _lammps_at(said: list) -> int | None:
    """
    Where LAMMPS starts on a command line, or None when it is not one.

    From the executable, so that a '-v' meant for whatever launches it -
    'mpirun -v' - is not read as LAMMPS' own '-v'. A line whose executable is
    a variable of the run script's own is still recognised by the '-in' that
    names the script, and read from there.
    """
    for index, word in enumerate(said):
        if Path(word).name.lower().startswith(PROGRAMS):
            return index
    for index, word in enumerate(said):
        if word.lower() in INPUT_FLAGS and index + 1 < len(said):
            return index
    return None


def _variables_on(said: list, start: int, shell: dict) -> dict:
    """The '-var name value' pairs of one command line, values filled in."""
    found: dict[str, str] = {}
    index = start
    while index < len(said):
        if said[index].lower() not in VARIABLE_FLAGS or index + 1 >= len(said):
            index += 1
            continue

        name = said[index + 1]
        values = []
        index += 2
        while index < len(said) and not _is_flag(said[index]):
            values.append(said[index])
            index += 1
        if not values or not name.isidentifier():
            continue

        # '-var x 1 2 3' is an index variable of three values, and a run that
        # does not `next` it runs the first; the first is what it is worth
        # saying the run is at
        value = launch.expand(values[0], shell)
        if "$" not in value:
            found[name] = value
    return found


def _is_flag(word: str) -> bool:
    """
    Whether a word ends the values of a '-var' rather than being one of them.

    A flag, a redirection or a pipe. '-300' is a value: what makes a flag is
    the letter after the dash, which is why a negative number is not one.
    """
    if not word:
        return True
    if word[0] in "><|;&":
        return True
    return word.startswith("-") and len(word) > 1 and not word[1].isdigit() \
        and word[1] != "."


# --- the menu -------------------------------------------------------------

RECIPES = {
    recipe.key: recipe for recipe in (
        Recipe("same", "Same script",
               "the script as it is; for when what changes is what is varied "
               "rather than what the run does",
               same, {"name": ""}),
        Recipe("swap_include", "Use another block",
               "the same script including a different file: the thermostat, "
               "the run length or the force field kept in a file of your own "
               "and swapped for another",
               swap_include, {"include": "", "block": "", "name": ""}),
    )
}


def available() -> dict:
    """{key: what it does}, for a menu."""
    return {key: recipe.description for key, recipe in RECIPES.items()}


def make(recipe: str, deck: Input, **options) -> list[Run]:
    """Run one recipe by name; `RECIPES` is what there is."""
    if recipe not in RECIPES:
        raise KeyError(f"no recipe called {recipe!r}; there is "
                       f"{', '.join(sorted(RECIPES))}")
    return RECIPES[recipe].make(deck, **options)
