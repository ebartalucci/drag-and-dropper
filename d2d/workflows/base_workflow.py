"""
Entry point of the workflow layer.

A workflow is a thing one does to a run, start to finish: find the files, read
them, work something out, and say what came of it. Nothing a workflow does is
new - the parsing, the analysis and the plotting are the layers below - what it
adds is that you can point it at a folder and get an answer::

    result = run_workflow("equilibration", "runs/npt")
    print(result.summary)
    result.draw(figure)                 # the picture that goes with it

A workflow says which core data structures it needs, and `read_runs` finds and
reads them: one for an equilibration check, a trajectory and a thermodynamics for
the snapshots. Adding one means writing that function and adding a line to
WORKFLOWS. The window reads the same registry, so a new workflow appears in it
on its own, exactly as a new plot kind does.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


@dataclass
class Result:
    """What a workflow found: the run, what it made of it, and a picture."""

    workflow: str
    data: object = None                 # the core data structure it read
    summary: str = ""                   # what to tell whoever asked
    values: dict = field(default_factory=dict)   # the numbers, for a script
    draw: Callable | None = None        # (figure) -> None, when there is one
    save: Callable | None = None        # (path, **how) -> paths, when it makes
                                        # something worth keeping
    files: dict = field(default_factory=dict)    # what was read, role -> path
    software: str = ""                  # and what wrote it
    runs: dict = field(default_factory=dict)     # every structure it read

    def __str__(self) -> str:
        return self.summary


@dataclass(frozen=True)
class Workflow:
    """One thing that can be done to a run, start to finish."""

    key: str
    label: str                     # what the window's menu shows
    description: str               # one line saying what it answers
    structures: tuple              # the core data structures it needs
    run: Callable                  # (folder|files, **options) -> Result
    optional: tuple = ()           # of those, the ones it can do without

    @property
    def structure(self) -> str:
        """The main data structure, for whatever wants only one."""
        return self.structures[0]


def read_runs(
    workflow: Workflow,
    folder=None,
    files: dict | None = None,
    software: str | None = None,
    force_parse: bool = False,
    **options,
) -> dict:
    """
    Read everything a workflow needs, from a folder or from named files.

    Parameters
    ----------
    workflow
        The one being run; its `structures` say what to look for.
    folder
        Where the run is. Each structure is looked for in it (see detect).
    files
        The files instead of a folder: {structure: {role: path}} for a
        workflow needing several, or {role: path} for one needing a single.
    software
        What wrote them, when the files are named. Per structure as
        {structure: code}, or one code for all of them.
    force_parse
        Read the code's own files even when a saved run is there.
    **options
        Passed on to `parse`.

    Returns
    -------
    {structure: the core data structure, or None for an optional one that is
    not there}, with 'files' and 'software' under their own keys, so that the
    caller can say where everything came from.
    """
    from ..parsers import parse
    from .detect import detect_one

    wanted = tuple(workflow.structures)
    named = _per_structure(files, wanted)
    codes = _per_structure(software, wanted, plain=True)

    runs, found_files, found_codes = {}, {}, {}
    for structure in wanted:
        optional = structure in workflow.optional
        try:
            if named.get(structure):
                code = codes.get(structure)
                if code is None:
                    raise ValueError(
                        f"say what wrote the {structure} files, or give a "
                        f"folder to look in"
                    )
                runs[structure] = parse(code, structure, named[structure],
                                        **options)
                found_files[structure] = dict(named[structure])
                found_codes[structure] = code
            elif folder is not None:
                candidate = detect_one(Path(folder), structure,
                                       saved_first=not force_parse)
                runs[structure] = candidate.load(**options)
                found_files[structure] = dict(candidate.files)
                found_codes[structure] = candidate.software
            else:
                raise ValueError(
                    "there is nothing to look at: give a folder, or the "
                    "files themselves"
                )
        except (LookupError, OSError, ValueError):
            if not optional:
                raise
            runs[structure] = None

    return {"runs": runs, "files": found_files, "software": found_codes}


def _per_structure(given, structures, plain: bool = False) -> dict:
    """
    What was given, said per structure.

    A workflow needing one structure is given its files directly; one needing
    several is given a mapping of them. Both are understood, so that the
    simple case stays simple.
    """
    if given is None:
        return {}
    if isinstance(given, str) or plain and not isinstance(given, dict):
        return {structure: given for structure in structures}
    if all(name in structures for name in given) and \
            all(isinstance(value, (dict, str)) for value in given.values()):
        return dict(given)
    return {structures[0]: given}


def run_workflow(name: str, folder=None, **options) -> Result:
    """
    Run one workflow, on a folder or on the files it is given.

    Parameters
    ----------
    name
        Which workflow, e.g. 'equilibration'.
    folder
        Where the run is. What it holds is worked out (see detect); passing
        `files` and `software` instead says it exactly.
    **options
        Whatever that workflow takes.
    """
    key = (name or "").strip().lower()
    if key not in WORKFLOWS:
        raise LookupError(
            f"there is no {name!r} workflow; there is "
            f"{', '.join(sorted(WORKFLOWS))}"
        )
    return WORKFLOWS[key].run(folder, **options)


def available() -> dict[str, str]:
    """The workflows there are: {key: what it answers}."""
    return {key: flow.description for key, flow in sorted(WORKFLOWS.items())}


# imported here, at the end: a workflow module asks this one for Result
from . import equilibration, snapshots  # noqa: E402

WORKFLOWS = {
    "equilibration": Workflow(
        key="equilibration",
        label="Check equilibration",
        description=(
            "Has this run settled? The temperature and the potential energy "
            "along the run, what they settled into, and whether that looks "
            "like the bell curve an equilibrated run gives."
        ),
        structures=("thermodynamics",),
        run=equilibration.check_equilibration,
    ),
    "snapshots": Workflow(
        key="snapshots",
        label="Snapshots at the average value",
        description=(
            "What did the run settle to, and which frames look like it? The "
            "average volume of an NpT run - or of any series it carries - and "
            "the frames closest to it, spaced so that no two are the same "
            "moment, to be written out as .xyz or .pdb."
        ),
        structures=("trajectory", "thermodynamics"),
        optional=("thermodynamics",),
        run=snapshots.average_volume_snapshots,
    ),
}
