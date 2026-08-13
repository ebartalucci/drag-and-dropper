"""
The next run out of the last one: recipes over a GROMACS '.mdp'.

    deck = Input.read("md.mdp")
    runs = run_type(deck, integrator="steep", settings="blocks/minim.mdp")
    for run in runs:
        run.write("runs")

The GROMACS half of `inputs.derive`, borrowing that module's `Run`,
`Attachment` and `apply`: a run folder is a run folder whichever code fills
it, and the tab, the series and the launcher all work on those.

How little these know
---------------------
`gromacs.Input` knows no parameters at all. A recipe has to know one, because
'what is this run' means something, and it is `integrator` - GROMACS' own
word for it, in `PATHS` below and nowhere else.

What goes with a run type is not here. An energy minimisation wants an
`emtol` and an `emstep` and no coupling; an NPT wants a barostat and a
`tau_p`. Those are choices about somebody's simulation, and a table of them
in this file would be the library deciding how their science is done - so
`settings` takes a file instead, which is somebody's own '.mdp' and is
usually the 'minim.mdp' or 'npt.mdp' they already have.

What is not in an .mdp
----------------------
The system and the topology. An '.mdp' says how to run, not what to run: the
'.gro' and the '.top' are named on the grompp command line, in a launch
script. So `PATHS['coord_file']` is empty, a continuation copies the structure
in and says the launcher names it, and `brings_along` is how a '.top' added to
a run folder takes the '.itp's it includes with it.
"""
from __future__ import annotations

import re
from pathlib import Path

from .derive import Recipe, Run, apply
from .errors import InputError
from .gromacs import Input

# Everything the recipes below know about GROMACS, in one table.
PATHS = {
    # an .mdp names no structure: grompp does, in the launch script. Empty
    # rather than absent, so that anything asking a deck where its system is
    # gets an answer rather than a KeyError.
    "coord_file": "",
    "run_type": "integrator",
    "steps": "nsteps",
    "timestep": "dt",
    "temperature": "ref_t",
    "pressure": "ref_p",
    "define": "define",
    "gen_vel": "gen_vel",
    "continuation": "continuation",
}

# What GROMACS calls the run types, for a form to offer. Not a rule about
# them: `integrator` takes whatever is typed, so a release adding one needs
# nothing here.
INTEGRATORS = ("md", "md-vv", "sd", "bd", "steep", "cg", "l-bfgs", "nm", "tpi")

# what a finished run leaves behind to carry on from, best first
RESTARTS = ("confout.gro", "*.gro", "*.pdb", "*.g96")
CHECKPOINTS = ("*.cpt",)

# '#include "posre.itp"' in a topology, which is the one thing a '.top' says
# about the files that have to travel with it
_INCLUDE = re.compile(r'^\s*#include\s+[<"]([^">]+)[">]', re.MULTILINE)

# what counts as a topology, for the same question
TOPOLOGIES = (".top", ".itp")


def same(deck: Input, name: str = "", **_rest) -> list[Run]:
    """
    The '.mdp' as it stands.

    The recipe for when what changes is what is varied rather than what the
    run is - a temperature ladder of the run the file already describes.
    """
    return [Run(name, deck.copy(), [], [])]


def run_type(deck: Input, integrator: str = "md", settings: str = "",
             name: str = "", **_rest) -> list[Run]:
    """
    The same run, run differently: another `integrator`.

    Not only `integrator`, when `settings` names a file. A deck taken from
    dynamics to an energy minimisation would keep its thermostat - which
    grompp reads, complains about and ignores, while the file still appears
    to describe an NPT - and would have no `emtol` at all, so the
    minimisation would run on GROMACS' defaults rather than on anything
    anybody chose.

    So `settings` is an '.mdp' of your own whose parameters are taken across:
    every one it sets is set here, in place where this file already had it -
    keeping the comment that says what it is for - and added where it did not.
    Left blank, only the integrator changes, which the run's notes say.
    """
    made = deck.copy()
    changes, notes = [], []

    if integrator:
        apply(made, PATHS["run_type"], integrator, changes, notes)

    settings = str(settings).strip()
    if not settings:
        notes.append(
            f"only {PATHS['run_type']} changed: nothing here knows what a "
            f"{integrator or 'run'} wants set with it, so the rest of the "
            f"file is whatever it already said. Name an .mdp of your own to "
            f"take those across."
        )
        return [Run(name or _called(integrator), made, changes, notes)]

    try:
        block = Input.read(Path(settings).expanduser())
    except (OSError, InputError) as exc:
        notes.append(f"the settings file could not be read: {exc}")
        return [Run(name or _called(integrator), made, changes, notes)]

    moved = made.merge(block)
    if moved:
        changes.append(f"{len(moved)} parameter(s) out of "
                       f"{Path(settings).name}: {', '.join(moved[:6])}"
                       + (", …" if len(moved) > 6 else ""))
    else:
        notes.append(f"{Path(settings).name} changed nothing: this file "
                     f"already says everything it says")
    return [Run(name or _called(integrator), made, changes, notes)]


def _called(integrator: str) -> str:
    """What to call the folder of a run type, when nothing else names it."""
    return str(integrator or "run").strip().lower().replace(" ", "-")


def block_of(deck) -> str:
    """
    The open '.mdp' itself, as a block worth keeping.

    A CP2K deck has a &MOTION to lift out and a LAMMPS script has a file it
    includes; an '.mdp' is small and is the settings, so the whole of it is
    the block. Which is how the 'npt.mdp' somebody got working once becomes
    the one offered under a name from then on.
    """
    try:
        return deck.text()
    except AttributeError:
        return ""


# --- the files a topology drags along ---------------------------------------

def brings_along(path, depth: int = 0) -> list[Path]:
    """
    The files a '.top' needs beside it, for a run folder to stand on its own.

    A topology '#include's its position restraints and, often, a molecule
    '.itp' or two sitting in the same folder. A run folder holding the '.top'
    and none of those is a folder grompp stops on, and it stops on the second
    one after somebody has waited for the queue.

    Only what is beside it. An include reached for by an absolute path, or by
    one climbing out of the folder, is somebody else's file in somebody else's
    place; and 'amber99sb.ff/forcefield.itp' is GROMACS' own, found in its
    share directory wherever the run happens - copying either into the run
    folder would quietly fork it. Those are left where they are.

    Returns what is there, nothing when the file is not a topology, and it
    follows what the included files include in turn.
    """
    path = Path(str(path)).expanduser()
    if depth > 8 or path.suffix.lower() not in TOPOLOGIES:
        return []
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return []

    found: list[Path] = []
    for name in _INCLUDE.findall(text):
        wanted = Path(name)
        if wanted.is_absolute() or ".." in wanted.parts or wanted.parent.parts:
            continue                # not beside it; see the docstring
        beside = path.parent / wanted.name
        if not beside.is_file() or beside in found:
            continue
        found.append(beside)
        found += [more for more in brings_along(beside, depth + 1)
                  if more not in found]
    return found


# --- the menu -------------------------------------------------------------

RECIPES = {
    recipe.key: recipe for recipe in (
        Recipe("same", "Same parameters",
               "the .mdp as it is; for when what changes is what is varied "
               "rather than what the run is",
               same, {"name": ""}),
        Recipe("run_type", "Change the integrator",
               "the same run done differently - dynamics into a minimisation "
               "- with the parameters that go with it taken from an .mdp of "
               "your own",
               run_type, {"integrator": "md", "settings": "", "name": ""}),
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
