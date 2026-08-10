"""
Optional window onto the library.

The library does not know this package exists: everything here calls the same
`parse` and `plot_*` a script calls, so the terminal way of working is
untouched and nothing outside this package needs Qt::

    python -m d2d.gui                    # start on the current folder
    python -m d2d.gui runs/pbe -s cp2k   # start on a folder, with a code chosen

Qt is needed for this and only for this: ``pip install d2d[gui]``, or
``pip install PyQt5 matplotlib``.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

MISSING_QT = (
    "the graphical interface needs PyQt5 and matplotlib, which are not "
    "installed here.\n"
    "  pip install 'd2d[gui]'    (or: pip install PyQt5 matplotlib)\n"
    "The library itself does not need them: plot_thermo.py and the d2d "
    "package work as before."
)


def launch(project_dir=None, software: str | None = None) -> int:
    """
    Open the window on `project_dir`, the current folder when not given.

    Raises SystemExit with a readable message when Qt is not installed,
    rather than an ImportError from somewhere deep in the window.
    """
    for module in ("PyQt5", "matplotlib"):
        if importlib.util.find_spec(module) is None:
            raise SystemExit(f"error: {MISSING_QT}")

    from .main_window import run  # imported late: Qt is optional

    return run(project_dir, software)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="d2d-gui", description="Graphical interface of drag-and-dropper.",
    )
    parser.add_argument(
        "project_dir", nargs="?", default=None,
        help="project folder to start on (default: the current folder)",
    )
    parser.add_argument(
        "-s", "--software", default=None, help="code to start on: cp2k, lammps, ...",
    )
    args = parser.parse_args(argv)

    if args.project_dir is not None and not Path(args.project_dir).is_dir():
        print(f"error: {args.project_dir} is not a folder", file=sys.stderr)
        return 1

    return launch(args.project_dir, args.software)


__all__ = ["launch", "main"]
