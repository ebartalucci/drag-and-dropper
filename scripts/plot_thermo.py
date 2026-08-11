#!/usr/bin/env python3
"""
Plot thermodynamic quantities of an MD run, whatever code produced it.

Name the code, and name each file with the role it plays in the run:

    python plot_thermo.py potential -s cp2k -f ener=run-1.ener
    python plot_thermo.py pe temp -s lammps -f log=log.lammps -f thermo=thermo.out
    python plot_thermo.py pressure -s gromacs -f xvg=energy.xvg -x step -o p.png
    python plot_thermo.py --list -s cp2k -f ener=run-1.ener   # what can I plot?
    python plot_thermo.py --parsers                           # which roles exist?

Nothing is guessed: the files are the ones given, in the roles they are given.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from d2d.parsers import available, file_roles, parse
    from d2d.plotters import plot_thermo
except ModuleNotFoundError:  # not installed: run against the repo it sits in
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from d2d.parsers import available, file_roles, parse
    from d2d.plotters import plot_thermo


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "quantity",
        nargs="*",
        default=["potential"],
        help="what to plot, one panel each (default: potential). "
        "Aliases such as 'pe' or 'energy' work, and so do the column names "
        "the code itself printed",
    )
    parser.add_argument(
        "-f", "--file", action="append", default=[], metavar="ROLE=PATH",
        help="a file and the role it plays, e.g. 'ener=run-1.ener' or "
        "'log=log.lammps'; repeat for a run needing several files. "
        "--parsers lists the roles of every code",
    )
    parser.add_argument(
        "-s", "--software", default=None, help="cp2k, lammps, gromacs, ...",
    )
    parser.add_argument("-x", default="time", help="x axis (default: time)")
    parser.add_argument(
        "-o", "--output", default=None,
        help="save here instead of opening a window (png/pdf/svg)",
    )
    parser.add_argument("-t", "--title", default=None, help="figure title")
    parser.add_argument(
        "--native", action="store_true",
        help="keep the units the code wrote instead of converting them",
    )
    parser.add_argument(
        "-l", "--list", action="store_true",
        help="list what this run offers, and exit without plotting",
    )
    parser.add_argument(
        "--parsers", action="store_true",
        help="list the codes that can be parsed and the files each one takes",
    )
    args = parser.parse_args(argv)

    if args.parsers:
        return describe_parsers()

    try:
        if not args.software:
            raise ValueError("say which code wrote the run, with -s")
        files = dict(_role(item) for item in args.file)
        options = {"convert_units": not args.native}

        if args.list:
            return describe(args.software, files, options)

        plot_thermo(
            args.quantity,
            files,
            software=args.software,
            x=args.x,
            output_file=args.output,
            title=args.title,
            **options,
        )
    except (LookupError, OSError, TypeError, ValueError) as error:
        # the everyday mistakes: wrong path, wrong role, quantity not printed.
        # args[0] rather than str(), which quotes the message of a KeyError.
        print(f"error: {error.args[0] if error.args else error}", file=sys.stderr)
        return 1

    return 0


def _role(item: str) -> tuple[str, str]:
    """Split a '-f role=path' argument."""
    role, sep, path = item.partition("=")
    if not sep or not role or not path:
        raise ValueError(
            f"-f takes 'role=path', e.g. 'ener=run-1.ener'; got {item!r}"
        )
    return role.strip(), path.strip()


def describe(software, files, options) -> int:
    """Print what is in this run, so one knows what to ask for."""
    thermo = parse(software, "thermodynamics", files, **options)

    print(f"code      : {thermo.metadata.get('code', '?')}")
    print(f"source    : {thermo.metadata.get('source', '?')}")
    print(f"frames    : {len(thermo)}")
    print("quantities:")
    for name in thermo.available():
        values = thermo.get(name)
        print(
            f"  {name:<14} {thermo.unit_of(name) or '-':<12} "
            f"{values.min():>16.4f} .. {values.max():<16.4f}"
        )
    return 0


def describe_parsers() -> int:
    """Print every (code, data structure) that can be parsed, and its files."""
    for code, structures in available().items():
        for structure in structures:
            roles = file_roles(code, structure)
            print(
                f"{code:<10} {structure:<16} "
                + " ".join(
                    f"{role}=..." if required else f"[{role}=...]"
                    for role, required in roles.items()
                )
            )
    print("\n[role] is optional.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
