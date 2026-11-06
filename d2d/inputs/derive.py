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
`&MOTION`. All of it is in two tables below and nowhere else - `PATHS`, the
paths a recipe writes to, and `MOTION_OF`, which part of &MOTION each run
type moves by - so the whole of what this file assumes about CP2K can be read
in one go and changed in one place if a release moves something.

Both are CP2K's own top-level structure, not a way of using CP2K:
GLOBAL/RUN_TYPE has been where it is for as long as there has been a CP2K,
and a GEO_OPT has always moved by &MOTION/&GEO_OPT. Nothing here assumes an
.inc split, a naming scheme, a launcher, or that a deck is filled in any
particular way.

What is *inside* those sections is a different kind of knowledge and is not
here at all. An optimiser, a timestep, a thermostat: those are choices about
a calculation, and a table of them in this file would be the library deciding
how somebody's science is done. `set_run_type` takes a file instead.

What a recipe will not do
-------------------------
Guess. A keyword that is in the deck twice - the two halves of an @IF/@ELSE,
which is how a deck says 'restart or not' - is left alone and said so in the
run's notes, rather than written to one branch and not the other. The caller
who knows which branch is meant can then say so with `deck.set_all` or by
resolving the deck first.
"""
from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Callable

from .cp2k import AmbiguousPath, Input, InputError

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
    "coord_format": "FORCE_EVAL/SUBSYS/TOPOLOGY/COORD_FILE_FORMAT",
    "cell_file": "FORCE_EVAL/SUBSYS/CELL/CELL_FILE_NAME",
    "cell_abc": "FORCE_EVAL/SUBSYS/CELL/ABC",
    "cell_angles": "FORCE_EVAL/SUBSYS/CELL/ALPHA_BETA_GAMMA",
}

# What CP2K calls the run types these recipes make.
RUN_TYPES = {
    "single_point": "ENERGY_FORCE",
    "geo_opt": "GEO_OPT",
    "cell_opt": "CELL_OPT",
    "md": "MD",
    "vibrational": "VIBRATIONAL_ANALYSIS",
}

# The parts of &MOTION that drive a run, and which run type uses which.
#
# CP2K's own structure again, not a way of using it: a GEO_OPT moves by
# &MOTION/&GEO_OPT and an MD by &MOTION/&MD. A run type not in this table
# leaves &MOTION alone rather than being guessed at.
MOVERS = ("geo_opt", "cell_opt", "md")
MOTION_OF = {
    "GEO_OPT": "geo_opt",
    "CELL_OPT": "cell_opt",
    "MD": "md",
    "MOLECULAR_DYNAMICS": "md",
    "ENERGY": None,
    "ENERGY_FORCE": None,
    "WFN_OPT": None,
    "WAVEFUNCTION_OPTIMIZATION": None,
}


@dataclass
class Attachment:
    """
    A file a run folder gets besides the deck: a launcher, a structure.

    Either copied from somewhere - the launch script picked out of a folder -
    or written from text worked out here - the frame a run starts from, a
    launcher with its job name changed. It holds both rather than being two
    classes because a preview asks the same question of either: what will this
    folder be called, and what will be in it.
    """

    name: str                       # what it is called in the run folder
    source: Path | None = None      # copied from here ...
    text: str | None = None         # ... or written out of this
    mode: int | None = None         # bits to keep, so a launcher stays +x
    note: str = ""                  # what it is, for a preview

    def write(self, folder) -> Path:
        target = Path(folder).expanduser() / self.name
        target.parent.mkdir(parents=True, exist_ok=True)

        if self.text is not None:
            target.write_text(self.text)
            if self.mode is not None:
                target.chmod(self.mode)
        elif self.source is not None:
            shutil.copy2(self.source, target)
        else:
            raise InputError(f"{self.name}: nothing to write it from")
        return target

    def describe(self) -> str:
        return f"{self.name}{f'  ({self.note})' if self.note else ''}"


@dataclass
class Run:
    """One deck a recipe made, what to call it, and what goes beside it."""

    name: str                                    # the folder it belongs in
    deck: Input
    changes: list = field(default_factory=list)  # what was done, in words
    notes: list = field(default_factory=list)    # what could not be, and why
    # the files that are not the deck: the launcher, the structure it starts
    # from. What makes a folder a run rather than an input file.
    attachments: list = field(default_factory=list)
    # what was varied to make it, when it is one of a series: written beside
    # the deck as '.d2d_series.json', which is what lets the Analysis tab put
    # the runs of a series against the temperature they were run at
    parameters: dict = field(default_factory=dict)

    def write(self, folder, filename: str | None = None) -> list[Path]:
        """
        Write this run into a folder of its own under `folder`.

        The whole bundle: the deck, every file it includes and everything
        attached, so the run folder stands on its own and whatever launcher
        was written for the original still works against it.

        A name with '/' in it is a folder per thing varied - '01.temperature300
        /02.cutoff600' - and the folders are made on the way down.

        An attachment named after a file the deck writes is refused before
        anything is written. The attachments go in last, so such a file would
        otherwise land on top of the deck's own include - somebody else's copy
        of it, in a folder that looks right and runs something else.
        """
        folder = Path(folder).expanduser() / self.name
        clashing = self.clashes(filename)
        if clashing:
            raise InputError(
                f"{', '.join(clashing)}: attached under the name of a file the "
                f"main template writes itself, and would be written over it. A run "
                f"folder holds one file of each name: rename it, or take it off."
            )
        written = self.deck.write(folder / (filename or self.deck.main))
        written += [attachment.write(folder) for attachment in self.attachments]
        if self.parameters:
            from ..workflows.series import write_manifest
            write_manifest(folder, self.parameters)
        return written

    def clashes(self, filename: str | None = None) -> list[str]:
        """
        The attached names the deck itself writes - none, nearly always.

        Asked before writing rather than after: see `write`. An include reached
        for by an absolute path or out of the folder is not one of them,
        because `Input.write` leaves that where it is.
        """
        writes = {filename or self.deck.main}
        writes |= {name for name in self.deck.files
                   if name != self.deck.main
                   and not Path(name).is_absolute()
                   and ".." not in Path(name).parts}
        return sorted({a.name for a in self.attachments} & writes)

    def attach(self, attachment: Attachment) -> None:
        """Add a file to the folder, replacing one of the same name."""
        self.attachments = [a for a in self.attachments
                            if a.name != attachment.name]
        self.attachments.append(attachment)

    def contents(self, filename: str | None = None) -> list[str]:
        """What the folder will hold, before any of it is written."""
        main = filename or self.deck.main
        return ([main]
                + sorted(n for n in self.deck.files if n != self.deck.main)
                + [a.name for a in self.attachments])

    def copy(self) -> "Run":
        """This run again, so that changing one does not change the other."""
        return Run(self.name, self.deck.copy(), list(self.changes),
                   list(self.notes), list(self.attachments), dict(self.parameters))

    def describe(self) -> str:
        said = f"{self.name or '.'}: " + ("; ".join(self.changes) or "unchanged")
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
    # 'transform' changes one deck into one other; 'expansion' makes many out
    # of one. A menu offers the first and composes the second with any of them.
    kind: str = "transform"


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


def assign(deck: Input, key: str, value, changes: list, notes: list) -> bool:
    """
    Put a value where a key says, whichever kind of key it is.

    A key beginning with '$' is a variable - a CP2K @SET, a LAMMPS `variable`
    - and anything else is a path, which is the one distinction everything
    that varies a deck has to make: a deck that keeps its knobs at the top is
    varied through its variables, and a deck that spells them out is varied
    through its paths.

    Whatever the deck had to say about the change is carried into `notes`. A
    deck knows things about its own code that this does not - a LAMMPS script
    knows that a variable it did not already set can be overridden from the
    command line - and a note is how it says so where somebody will see it.
    """
    if key.startswith("$"):
        said = len(getattr(deck, "warnings", ()))
        deck.set_variable(key[1:], value)
        changes.append(f"{key} = {value}")
        notes.extend(deck.warnings[said:])
        return True
    return apply(deck, key, value, changes, notes)


def drop(deck: Input, path: str, changes: list) -> bool:
    taken = deck.remove(path)
    if taken:
        changes.append(f"removed {path}")
    return bool(taken)


# --- what the run is, and the &MOTION that says the same thing -------------

def set_run_type(deck: Input, run_type: str, changes: list, notes: list,
                 motion=None) -> None:
    """
    Say what the run is, and leave &MOTION saying the same thing.

    Writing GLOBAL/RUN_TYPE on its own is half a change. A deck taken from
    dynamics to a geometry optimisation would keep its &MD - which CP2K reads
    and never uses, while the deck still appears to describe an NPT run - and
    would have no &GEO_OPT at all, so the optimisation would run on CP2K's
    defaults rather than on anything anybody chose.

    So the movers the new run type does not use come out, and the one it does
    use goes in: out of `motion` when a file is given, and empty otherwise -
    which is CP2K's defaults, and is said in the notes rather than left to be
    discovered in the output.

    What goes *inside* it is not decided here. A table of optimisers and
    timesteps in this file would be the library choosing the method for a
    run, which is not its place; `motion` is where that choice comes from,
    and it is somebody's own file.
    """
    apply(deck, PATHS["run_type"], run_type, changes, notes)

    said = str(run_type).strip().upper()
    if said not in MOTION_OF:
        if motion:
            take_motion(deck, motion, None, changes, notes)
        else:
            notes.append(f"&MOTION left as it is: nothing here knows which "
                         f"part of it a {said} run moves by")
        return

    key = MOTION_OF[said]
    wanted = PATHS[key] if key else None

    if motion and take_motion(deck, motion, wanted, changes, notes):
        return                      # the whole of &MOTION came across

    for mover in MOVERS:
        if mover != key:
            drop(deck, PATHS[mover], changes)

    if wanted is None or wanted in deck:
        return
    deck.add_section(wanted)
    changes.append(f"made {wanted}")
    notes.append(f"{wanted} is empty, so CP2K's own defaults decide how it "
                 f"moves; give a motion file to say otherwise")


def take_motion(deck: Input, source, wanted, changes: list,
                notes: list) -> bool:
    """
    Put the motion settings of another file into this deck.

    Says whether the whole of &MOTION came across, so that a caller knows
    there is nothing left to tidy.

    A file that is a &MOTION and nothing else - the .inc a deck keeps its
    motion in - is *included* rather than copied, when the deck reaches its
    own motion through an @include. The run folder then holds that file under
    its own name and the deck says it includes it, which is what the folder
    would look like if somebody had done it by hand; grafting the text into
    'motion-md-npt.inc' would leave a file whose name says the opposite of
    what is in it.

    Anything else is grafted: the section is taken across whole and put where
    the deck's own was.
    """
    source = Path(str(source)).expanduser()
    try:
        other = Input.read(source)
    except (OSError, InputError) as exc:
        notes.append(f"the motion file could not be read: {exc}")
        return False

    included = _motion_include(deck)
    if included is not None and _only_motion(other.files[other.main]):
        deck.replace_include(included, source)
        changes.append(f"includes {source.name} instead of {included}")
        return True

    if PATHS["motion"] in other:
        deck.graft(PATHS["motion"], other)
        changes.append(f"&MOTION out of {source.name}")
        return True

    leaf = (wanted or PATHS["motion"]).rsplit("/", 1)[-1]
    if leaf in other:
        deck.graft(wanted, other, from_path=leaf)
        changes.append(f"&{leaf} out of {source.name}")
        return False

    notes.append(f"{source.name} holds no &MOTION or &{leaf} to take")
    return False


def _only_motion(file) -> bool:
    """Whether a file is a &MOTION and nothing else."""
    sections = [child for child in file.root.children
                if getattr(child, "kind", "") == "section"]
    return len(sections) == 1 and sections[0].name.upper() == "MOTION"


def _motion_include(deck: Input) -> str | None:
    """The included file the deck's &MOTION is kept in, when it is kept in one."""
    found = deck.find(PATHS["motion"])
    if len(found) != 1 or found[0].file.name == deck.main:
        return None
    name = found[0].file.name
    return name if _only_motion(deck.files[name]) else None


# --- what a run folder is called ------------------------------------------

def level_name(position: int, label: str, value) -> str:
    """
    One folder of a set of runs: '01.temperature300', '02.structure_water'.

    Numbered so that the folders sort in the order they were asked for, and
    named after what is different about them so that the folder says what the
    run is without opening it.
    """
    return joined_name(position, [(label, value)])


def joined_name(position: int, pairs) -> str:
    """
    One folder for several things varied at once: '01.temperature300-cutoff600'.

    What a run that changes three things together is called. `level_name` is
    this with one pair, so the two ways of laying a series out - a folder per
    thing varied, or one folder saying all of them - are named alike.
    """
    parts = []
    for label, value in pairs:
        shown = _clean(str(value))
        parts.append(f"{label}{'' if shown[:1].isdigit() else '_'}{shown}")
    return f"{position:02d}." + "-".join(parts) if parts else f"{position:02d}"


def job_name(name: str) -> str:
    """
    A run's folder path as a queue would have it: '01.a/02.b' -> 'a_b'.

    The numbers go, because they order folders rather than say anything, and
    what is left is what tells one job from another in a queue listing.
    """
    parts = [re.sub(r"^\d+\.", "", part) for part in Path(name).parts]
    return "_".join(part for part in parts if part)


def _clean(value: str) -> str:
    """A value as it can go in a folder name."""
    text = re.sub(r"\s+", "", str(value).strip()).replace("\\", "-")
    text = text.replace("/", "-")
    return re.sub(r"[^\w.+-]", "", text) or "value"


# --- recipes --------------------------------------------------------------

def same(deck: Input, name: str = "", **_rest) -> list[Run]:
    """
    The deck as it stands.

    The recipe for when the run type is not what changes - a temperature
    ladder of the run the deck already describes - so that varying something
    does not have to be dressed up as a change of run type.
    """
    return [Run(name, deck.copy(), [], [])]


def run_type(deck: Input, run_type: str = "ENERGY", motion: str = "",
             name: str = "", **_rest) -> list[Run]:
    """
    The plainest one: the same deck, run differently.

    Not only GLOBAL/RUN_TYPE: the &MOTION the new run type does not move by
    comes out and the one it does goes in - see `set_run_type` - because a
    deck saying GEO_OPT while holding an &MD is a deck whose settings are not
    the ones it will use. `motion` is the file those settings come from.
    """
    made = deck.copy()
    changes, notes = [], []
    set_run_type(made, run_type, changes, notes, motion=motion)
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


def geo_opt(deck: Input, optimizer: str = "", max_iter=None, motion: str = "",
            restart_from: str = "", name: str = "geo-opt", **_rest) -> list[Run]:
    """
    A geometry optimisation, out of a single point or a molecular dynamics.

    &MOTION/&GEO_OPT is made when the deck has none, and the &MD a dynamics
    was moving by comes out; a deck that already optimises keeps its own
    convergence criteria, which are usually the thing that was tuned.
    """
    made = deck.copy()
    changes, notes = [], []

    set_run_type(made, RUN_TYPES["geo_opt"], changes, notes, motion=motion)
    if optimizer:
        apply(made, f"{PATHS['geo_opt']}/OPTIMIZER", optimizer, changes, notes)
    if max_iter is not None:
        apply(made, f"{PATHS['geo_opt']}/MAX_ITER", max_iter, changes, notes)
    if restart_from:
        apply(made, PATHS["wfn_restart"], f"{restart_from}-RESTART.wfn",
              changes, notes)
    return [Run(name, made, changes, notes)]


def cell_opt(deck: Input, motion: str = "", name: str = "cell-opt",
             **_rest) -> list[Run]:
    """A cell optimisation: the geometry and the box together."""
    made = deck.copy()
    changes, notes = [], []
    set_run_type(made, RUN_TYPES["cell_opt"], changes, notes, motion=motion)
    return [Run(name, made, changes, notes)]


def md(deck: Input, ensemble: str = "NVT", temperature=300, steps=None,
       timestep=None, motion: str = "", restart_from: str = "",
       name: str = "", **_rest) -> list[Run]:
    """
    Molecular dynamics, usually out of an optimised geometry.

    Only what is asked for is written: leaving `steps` alone keeps whatever
    the deck already said, rather than replacing a considered number with a
    default of ours.
    """
    made = deck.copy()
    changes, notes = [], []

    set_run_type(made, RUN_TYPES["md"], changes, notes, motion=motion)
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

    The runs come back named flatly, one folder each. `inputs.series.expand`
    is the same thing with a folder per thing varied, structures to copy in
    and a launcher to go with them.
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
            assign(made, key, value, changes, notes)

        label = name.format(**_named(keys, combination)) if name else \
            "-".join(f"{short_name(key)}{value}" for key, value in
                     zip(keys, combination))
        runs.append(Run(label, made, changes, notes))
    return runs


def _named(keys, values) -> dict:
    """The varied values under usable names, for a name template."""
    named = {}
    for key, value in zip(keys, values):
        named[short_name(key)] = value
        named[key] = value
    named["value"] = values[0]
    return named


def short_name(key: str) -> str:
    """'MOTION/MD/TEMPERATURE' -> 'temperature'; '$PW_CUTOFF' -> 'pw_cutoff'."""
    return key.lstrip("$").rsplit("/", 1)[-1].lower()


# --- the menu -------------------------------------------------------------

RECIPES = {
    recipe.key: recipe for recipe in (
        Recipe("same", "Same template",
               "the main template as it is; for when what changes is what "
               "is varied rather than the run type",
               same, {"name": ""}),
        Recipe("single_point", "Single point",
               "one energy on the geometry a previous run ended at; drops "
               "&MOTION and picks up the wavefunction",
               single_point,
               {"restart_from": "", "forces": True, "name": "single-point"}),
        Recipe("geo_opt", "Geometry optimisation",
               "relax the geometry; keeps the convergence criteria the template "
               "already has",
               geo_opt,
               {"optimizer": "", "max_iter": None, "motion": "",
                "restart_from": "", "name": "geo-opt"}),
        Recipe("cell_opt", "Cell optimisation",
               "relax the geometry and the box together",
               cell_opt, {"motion": "", "name": "cell-opt"}),
        Recipe("md", "Molecular dynamics",
               "run dynamics, usually out of an optimised geometry",
               md,
               {"ensemble": "NVT", "temperature": 300, "steps": None,
                "timestep": None, "motion": "", "restart_from": "",
                "name": ""}),
        Recipe("restart", "Restart",
               "carry on where a run stopped, geometry and wavefunction both",
               restart, {"restart_from": "", "wavefunction": True,
                         "name": "restart"}),
        Recipe("run_type", "Change the run type",
               "the same main template, run differently: the &MOTION the new "
               "run type does not move by comes out, and the one it does "
               "goes in",
               run_type, {"run_type": "ENERGY", "motion": "", "name": ""}),
        Recipe("series", "Series",
               "the same run several times with something different each "
               "time: a temperature ladder, a cutoff scan, a basis comparison",
               series, {"vary": {}, "name": ""}, kind="expansion"),
    )
}


def transforms() -> dict:
    """The recipes that turn one deck into one other, for a menu of them."""
    return {key: recipe for key, recipe in RECIPES.items()
            if recipe.kind == "transform"}


def make(recipe: str, deck: Input, **options) -> list[Run]:
    """Run one recipe by name; `RECIPES` is what there is."""
    if recipe not in RECIPES:
        raise KeyError(f"no recipe called {recipe!r}; there is "
                       f"{', '.join(sorted(RECIPES))}")
    return RECIPES[recipe].make(deck, **options)


def available() -> dict:
    """{key: what it does}, for a menu."""
    return {key: recipe.description for key, recipe in RECIPES.items()}
