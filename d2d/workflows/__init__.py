"""
Workflows.

The steps one takes over and over, each written down once: point at the folder
a run is in, and get the answer::

    from d2d.workflows import run_workflow, available

    result = run_workflow("equilibration", "runs/npt")
    print(result.summary)

    available()                  # {'equilibration': 'Has this run settled? ...'}

Two things live here. `detect` works out what a folder holds - the one place
in the library allowed to guess, so that the parsing layer underneath stays
exact - and each workflow module does one job with what it found.

Nothing here needs the window, and the window needs nothing of its own: its
Workflow tab runs exactly these functions.
"""
from .base_workflow import (
    WORKFLOWS,
    Result,
    Workflow,
    available,
    read_runs,
    run_workflow,
)
from .detect import Candidate, detect, detect_one, role_files
from .equilibration import check_equilibration
from .snapshots import average_volume_snapshots

__all__ = [
    "run_workflow", "available", "WORKFLOWS", "Workflow", "Result", "read_runs",
    "check_equilibration", "average_volume_snapshots",
    "detect", "detect_one", "role_files", "Candidate",
]
