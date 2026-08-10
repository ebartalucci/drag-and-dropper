"""
The next run out of the last one: recipes over a CP2K deck.

    deck = Input.read("geopt/energy.inp")
    runs = single_point(deck, restart_from="geopt")
    for run in runs:
        run.write("runs")

Each recipe takes a deck and gives back `Run` objects - a name, a deck, and
what was done to it - which is what makes them composable and what lets the
window show a preview before anything is written.

How little these know
---------------------
`cp2k.Input` knows no keywords at all. A recipe has to know a few, because
'make this a single point' means something: it is `GLOBAL/RUN_TYPE` and
`&MOTION`. Every path any recipe uses is in `PATHS` below and nowhere else,
so the whole of what this file assumes about CP2K is fifteen lines that can
be read in one go and changed in one place if a release moves something.

Those paths are CP2K's own top-level structure, not a way of using CP2K:
GLOBAL/RUN_TYPE has been where it is for as long as there has been a CP2K.
Nothing here assumes an .inc split, a naming scheme, a launcher, or that a
deck is filled in any particular way.

What a recipe will not do
-------------------------
Guess. A keyword that is in the deck twice - the two halves of an @IF/@ELSE,
which is how a deck says 'restart or not' - is left alone and said so in the
run's notes, rather than written to one branch and not the other. The caller
who knows which branch is meant can then say so with `deck.set_all` or by
resolving the deck first.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Callable

from .cp2k import AmbiguousPath, Input

# Everything the recipes below know about CP2K, in one table.
PATHS = {
    "run_type": "GLOBAL/RUN_TYPE",
    "project": "GLOBAL/PROJECT",
    "motion": "MOTION",
    "geo_opt": "MOTION/GEO_OPT",
    "cell_opt": "MOTION/CELL_OPT",
    "md": "MOTION/MD",
    "ensemble": "MOTION/MD/ENSEMBLE",
    "temperature": "MOTION/MD/TEMPERATURE",
    "timestep": "MOTION/MD/TIMESTEP",
    "steps": "MOTION/MD/STEPS",
    "wfn_restart": "FORCE_EVAL/DFT/WFN_RESTART_FILE_NAME",
    "scf_guess": "FORCE_EVAL/DFT/SCF/SCF_GUESS",
    "ext_restart": "EXT_RESTART/RESTART_FILE_NAME",
    "coord_file": "FORCE_EVAL/SUBSYS/TOPOLOGY/COORD_FILE_NAME",
    "cell_file": "FORCE_EVAL/SUBSYS/CELL/CELL_FILE_NAME",
}

# What CP2K calls the run types these recipes make.
RUN_TYPES = {
    "single_point": "ENERGY_FORCE",
    "geo_opt": "GEO_OPT",
    "cell_opt": "CELL_OPT",
    "md": "MD",
    "vibrational": "VIBRATIONAL_ANALYSIS",
}


@dataclass
class Run:
    """One deck a recipe made, and what to call it."""

    name: str                                    # the folder it belongs in
    deck: Input
    changes: list = field(default_factory=list)  # what was done, in words
    notes: list = field(default_factory=list)    # what could not be, and why

    def write(self, folder, filename: str | None = None) -> list[Path]:
        """
        Write this run into a folder of its own under `folder`.

        The whole bundle: the deck and every file it includes, so the run
        folder stands on its own and whatever launcher was written for the
        original still works against it.
        """
        folder = Path(folder).expanduser() / self.name
        return self.deck.write(folder / (filename or self.deck.main))

    def describe(self) -> str:
        said = f"{self.name}: " + ("; ".join(self.changes) or "unchanged")
        if self.notes:
            said += "  (" + "; ".join(self.notes) + ")"
        return said


@dataclass(frozen=True)
class Recipe:
    """One way of making runs out of a deck, for a menu of them."""

    key: str
    label: str
    description: str
    make: Callable                # (deck, **options) -> list[Run]
    options: dict = field(default_factory=dict)   # name -> default, for a form


# --- the one thing every recipe does --------------------------------------

def apply(deck: Input, path: str, value, changes: list, notes: list) -> bool:
    """
    Put a value at a path, making the path when it is not there.

    Says what it did in `changes`, and why it did not in `notes`: a path that
    is in the deck more than once is left alone, because writing to one of
    two @IF branches is a silent way of doing the wrong thing.
    """
    try:
        if path in deck:
            deck[path] = value
        else:
            deck.add(path, value)
    except AmbiguousPath as exc:
        notes.append(str(exc).splitlines()[0] + " - left alone")
        return False
    changes.append(f"{path} = {value}")
    return True


def drop(deck: Input, path: str, changes: list) -> bool:
    taken = deck.remove(path)
    if taken:
        changes.append(f"removed {path}")
    return bool(taken)


# --- recipes --------------------------------------------------------------

def run_type(deck: Input, run_type: str = "ENERGY", name: str = "",
             **_rest) -> list[Run]:
    """
    The plainest one: the same deck, run differently.

    Everything else here is this plus the sections that run type needs.
    """
    made = deck.copy()
    changes, notes = [], []
    apply(made, PATHS["run_type"], run_type, changes, notes)
    return [Run(name or run_type.lower(), made, changes, notes)]


def single_point(deck: Input, restart_from: str = "", forces: bool = True,
                 name: str = "single-point", **_rest) -> list[Run]:
    """
    A single point on the geometry a previous run ended at.

    What one does after a geometry optimisation: the same system, the same
    method, one energy. &MOTION goes, because a single point has nothing to
    move, and when `restart_from` names the previous run's project the
    wavefunction is picked up from it rather than started again.
    """
    made = deck.copy()
    changes, notes = [], []

    apply(made, PATHS["run_type"],
          RUN_TYPES["single_point"] if forces else "ENERGY", changes, notes)
    drop(made, PATHS["motion"], changes)

    if restart_from:
        apply(made, PATHS["wfn_restart"], f"{restart_from}-RESTART.wfn",
              changes, notes)
        apply(made, PATHS["scf_guess"], "RESTART", changes, notes)
    return [Run(name, made, changes, notes)]


def geo_opt(deck: Input, optimizer: str = "", max_iter=None,
            restart_from: str = "", name: str = "geo-opt", **_rest) -> list[Run]:
    """
    A geometry optimisation, out of a single point or a molecular dynamics.

    &MOTION/&GEO_OPT is made when the deck has none; a deck that already has
    one keeps its own convergence criteria, which are usually the thing that
    was tuned.
    """
    made = deck.copy()
    changes, notes = [], []

    apply(made, PATHS["run_type"], RUN_TYPES["geo_opt"], changes, notes)
    if PATHS["geo_opt"] not in made:
        made.add_section(PATHS["geo_opt"])
        changes.append(f"made {PATHS['geo_opt']}")
    if optimizer:
        apply(made, f"{PATHS['geo_opt']}/OPTIMIZER", optimizer, changes, notes)
    if max_iter is not None:
        apply(made, f"{PATHS['geo_opt']}/MAX_ITER", max_iter, changes, notes)
    if restart_from:
        apply(made, PATHS["wfn_restart"], f"{restart_from}-RESTART.wfn",
              changes, notes)
    return [Run(name, made, changes, notes)]


def cell_opt(deck: Input, name: str = "cell-opt", **_rest) -> list[Run]:
    """A cell optimisation: the geometry and the box together."""
    made = deck.copy()
    changes, notes = [], []
    apply(made, PATHS["run_type"], RUN_TYPES["cell_opt"], changes, notes)
    if PATHS["cell_opt"] not in made:
        made.add_section(PATHS["cell_opt"])
        changes.append(f"made {PATHS['cell_opt']}")
    return [Run(name, made, changes, notes)]


def md(deck: Input, ensemble: str = "NVT", temperature=300, steps=None,
       timestep=None, restart_from: str = "", name: str = "", **_rest
       ) -> list[Run]:
    """
    Molecular dynamics, usually out of an optimised geometry.

    Only what is asked for is written: leaving `steps` alone keeps whatever
    the deck already said, rather than replacing a considered number with a
    default of ours.
    """
    made = deck.copy()
    changes, notes = [], []

    apply(made, PATHS["run_type"], RUN_TYPES["md"], changes, notes)
    if PATHS["md"] not in made:
        made.add_section(PATHS["md"])
        changes.append(f"made {PATHS['md']}")
    apply(made, PATHS["ensemble"], ensemble, changes, notes)
    if temperature is not None:
        apply(made, PATHS["temperature"], temperature, changes, notes)
    if steps is not None:
        apply(made, PATHS["steps"], steps, changes, notes)
    if timestep is not None:
        apply(made, PATHS["timestep"], timestep, changes, notes)
    if restart_from:
        apply(made, PATHS["wfn_restart"], f"{restart_from}-RESTART.wfn",
              changes, notes)
    return [Run(name or f"md-{ensemble.lower()}", made, changes, notes)]


def restart(deck: Input, restart_from: str, wavefunction: bool = True,
            name: str = "restart", **_rest) -> list[Run]:
    """
    Carry on where a run stopped.

    &EXT_RESTART points CP2K at the .restart the last run wrote, which
    carries the geometry, the step count and the thermostat with it; the
    wavefunction is picked up separately.
    """
    made = deck.copy()
    changes, notes = [], []
    apply(made, PATHS["ext_restart"], f"{restart_from}-1.restart",
          changes, notes)
    if wavefunction:
        apply(made, PATHS["wfn_restart"], f"{restart_from}-RESTART.wfn",
              changes, notes)
    return [Run(name, made, changes, notes)]


def series(deck: Input, vary: dict, name: str = "", **_rest) -> list[Run]:
    """
    The same run several times over, with something different each time.

    `vary` is what changes, and every combination of it is made::

        series(deck, {"MOTION/MD/TEMPERATURE": [300, 400, 500]})
        series(deck, {"$PW_CUTOFF": [400, 600, 800],
                      "MOTION/MD/TEMPERATURE": [300, 500]})     # six runs

    A key beginning with '$' is an @SET variable rather than a path, which is
    how a deck that keeps its knobs at the top is varied without going
    looking for where each one ends up.

    This is the general one, and the reason it is general is that it knows
    nothing: any path, any variable, any values. Convergence tests, a
    temperature ladder, a basis-set comparison and a cutoff scan are all this
    function with different arguments.
    """
    if not vary:
        raise ValueError("series needs something to vary")

    keys = list(vary)
    columns = [list(vary[key]) for key in keys]
    if not all(columns):
        raise ValueError("series needs at least one value for each thing varied")

    runs = []
    for combination in product(*columns):
        made = deck.copy()
        changes, notes = [], []
        for key, value in zip(keys, combination):
            if key.startswith("$"):
                made.set_variable(key[1:], value)
                changes.append(f"{key} = {value}")
            else:
                apply(made, key, value, changes, notes)

        label = name.format(**_named(keys, combination)) if name else \
            "-".join(f"{_short(key)}{value}" for key, value in
                     zip(keys, combination))
        runs.append(Run(label, made, changes, notes))
    return runs


def _named(keys, values) -> dict:
    """The varied values under usable names, for a name template."""
    named = {}
    for key, value in zip(keys, values):
        named[_short(key)] = value
        named[key] = value
    named["value"] = values[0]
    return named


def _short(key: str) -> str:
    """'MOTION/MD/TEMPERATURE' -> 'temperature'; '$PW_CUTOFF' -> 'pw_cutoff'."""
    return key.lstrip("$").rsplit("/", 1)[-1].lower()


# --- the menu -------------------------------------------------------------

RECIPES = {
    recipe.key: recipe for recipe in (
        Recipe("single_point", "Single point",
               "one energy on the geometry a previous run ended at; drops "
               "&MOTION and picks up the wavefunction",
               single_point,
               {"restart_from": "", "forces": True, "name": "single-point"}),
        Recipe("geo_opt", "Geometry optimisation",
               "relax the geometry; keeps the convergence criteria a deck "
               "already has",
               geo_opt,
               {"optimizer": "", "max_iter": None, "restart_from": "",
                "name": "geo-opt"}),
        Recipe("cell_opt", "Cell optimisation",
               "relax the geometry and the box together",
               cell_opt, {"name": "cell-opt"}),
        Recipe("md", "Molecular dynamics",
               "run dynamics, usually out of an optimised geometry",
               md,
               {"ensemble": "NVT", "temperature": 300, "steps": None,
                "timestep": None, "restart_from": "", "name": ""}),
        Recipe("restart", "Restart",
               "carry on where a run stopped, geometry and wavefunction both",
               restart, {"restart_from": "", "wavefunction": True,
                         "name": "restart"}),
        Recipe("run_type", "Change the run type",
               "the same deck, run differently; nothing else touched",
               run_type, {"run_type": "ENERGY", "name": ""}),
        Recipe("series", "Series",
               "the same run several times with something different each "
               "time: a temperature ladder, a cutoff scan, a basis comparison",
               series, {"vary": {}, "name": ""}),
    )
}


def make(recipe: str, deck: Input, **options) -> list[Run]:
    """Run one recipe by name; `RECIPES` is what there is."""
    if recipe not in RECIPES:
        raise KeyError(f"no recipe called {recipe!r}; there is "
                       f"{', '.join(sorted(RECIPES))}")
    return RECIPES[recipe].make(deck, **options)


def available() -> dict:
    """{key: what it does}, for a menu."""
    return {key: recipe.description for key, recipe in RECIPES.items()}
