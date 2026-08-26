#!/usr/bin/env python3
"""
Run a workflow on a run: point it at the folder, and it works out the rest.

    python workflow.py equilibration runs/npt
    python workflow.py equilibration .              -o equilibration.png
    python workflow.py equilibration runs/npt --force-parse
    python workflow.py equilibration --file ener=run-1.ener -s cp2k
    python workflow.py snapshots runs/npt -n 10 --save snapshots
    python workflow.py snapshots runs/npt -n 5 --save snaps --as pdb --one-file
    python workflow.py --list                     # what workflows there are
    python workflow.py --detect runs/npt          # what is in that folder

The folder is looked at, the run in it recognised and read, and the answer
printed. A run saved earlier (see d2d.writers) is used in preference to the
files it came from; --force-parse reads the code's own files instead, which is
what to do when the run has grown since it was saved.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from d2d.workflows import available, detect, run_workflow
except ModuleNotFoundError:  # not installed: run against the repo it sits in
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from d2d.workflows import available, detect, run_workflow


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("workflow", nargs="?", help="which workflow to run")
    parser.add_argument("folder", nargs="?", default=".",
                        help="the folder the run is in (default: here)")
    parser.add_argument(
        "-f", "--file", action="append", default=[], metavar="ROLE=PATH",
        help="name a file instead of letting the folder be searched",
    )
    parser.add_argument("-s", "--software", default=None,
                        help="what wrote those files, when they are named")
    parser.add_argument(
        "--force-parse", action="store_true",
        help="read the code's own files even when a saved run is there",
    )
    parser.add_argument("-o", "--output", default=None,
                        help="save the plot here (png/pdf/svg)")
    parser.add_argument(
        "-n", "--number", type=int, default=None, metavar="N",
        help="how many things to pick, for a workflow that picks any "
        "(snapshots: how many frames)",
    )
    parser.add_argument(
        "--save", default=None, metavar="NAME",
        help="write what the workflow produced under this name, so that the "
        "files come out as NAME_frame0512.xyz",
    )
    parser.add_argument("--as", dest="format", default="xyz",
                        help="what to write them as: xyz (default) or pdb")
    parser.add_argument(
        "--one-file", action="store_true",
        help="put them all in one file instead of one file each",
    )
    parser.add_argument("-l", "--list", action="store_true",
                        help="list the workflows there are, and exit")
    parser.add_argument("--detect", action="store_true",
                        help="say what is in the folder, and exit")
    args = parser.parse_args(argv)

    if args.list:
        for name, what in available().items():
            print(f"{name}\n    {what}")
        return 0

    try:
        if args.detect:
            # '--detect runs/npt' puts the folder where a workflow name goes,
            # since there is no workflow to name
            return describe(args.workflow or args.folder
                            if args.folder == "." else args.folder)
        if not args.workflow:
            raise ValueError("say which workflow to run, e.g. 'equilibration'")

        files = dict(_role(item) for item in args.file)
        extra = {"n": args.number} if args.number else {}
        result = run_workflow(
            args.workflow,
            None if files else args.folder,
            files=files or None,
            software=args.software,
            force_parse=args.force_parse,
            output_file=args.output,
            **extra,
        )
    except (LookupError, OSError, TypeError, ValueError) as error:
        print(f"error: {error.args[0] if error.args else error}", file=sys.stderr)
        return 1

    where = ", ".join(Path(path).name for path in result.files.values())
    print(f"read {result.software} {where}\n")
    print(result.summary)

    if args.save:
        if result.save is None:
            print(f"error: the {args.workflow} workflow produces nothing to "
                  f"save", file=sys.stderr)
            return 1
        written = result.save(args.save, format=args.format,
                              one_file=args.one_file)
        print(f"\nwrote {len(written)} file(s): "
              + ", ".join(path.name for path in written[:4])
              + (", ..." if len(written) > 4 else ""))
    return 0


def describe(folder) -> int:
    """Print what a folder holds, best first."""
    found = detect(folder)
    if not found:
        print(f"nothing in {folder} looks like a run this library reads")
        return 1

    for candidate in found:
        print(candidate.describe())
    return 0


def _role(item: str) -> tuple[str, str]:
    role, sep, path = item.partition("=")
    if not sep or not role or not path:
        raise ValueError(f"-f takes 'role=path', e.g. 'ener=run-1.ener'; got {item!r}")
    return role.strip(), path.strip()


if __name__ == "__main__":
    raise SystemExit(main())
