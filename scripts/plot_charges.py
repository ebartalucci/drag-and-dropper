#!/usr/bin/env python3
"""
Plot the charges of a structure in 3D, whatever code produced them.

Name the format or the code, and name each file with the role it plays:

    python plot_charges.py -s mol2 -f mol2=ligand.mol2
    python plot_charges.py -s bader -f acf=ACF.dat -f topology=system.pdb
    python plot_charges.py -s bader -f acf=ACF.dat -f topology=system.pdb \\
                           --protons 'C=4 H=1 S=6'      # pseudopotentials
    python plot_charges.py -s bader -f acf=ACF.dat -f topology=system.pdb \\
                           --protons Z                  # all-electron
    python plot_charges.py -s pdb -f pdb=system.pdb --color temperature_factor
    python plot_charges.py -s mol2 -f mol2=ligand.mol2 -o charges.html

The page opens in a browser, or is written where -o says. Red is negative and
blue positive, as an electrostatic map is drawn; --colormap bwr turns it round.

Nothing is guessed: the files are the ones given, in the roles they are given.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from d2d.parsers import available, file_roles
    from d2d.plotters import plot_charges, view_molecule
    from d2d.plotters.charges import is_charge, protons_from_text
    from d2d.plotters.molecule3d import structure_of
except ModuleNotFoundError:  # not installed: run against the repo it sits in
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from d2d.parsers import available, file_roles
    from d2d.plotters import plot_charges, view_molecule
    from d2d.plotters.charges import is_charge, protons_from_text
    from d2d.plotters.molecule3d import structure_of


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-f", "--file", action="append", default=[], metavar="ROLE=PATH",
        help="a file and the role it plays, e.g. 'acf=ACF.dat' or "
        "'topology=system.pdb'; repeat for a structure needing several",
    )
    parser.add_argument(
        "-s", "--software", default=None,
        help="what wrote the files: bader, mol2, pdb, xyz, cp2k, ...",
    )
    parser.add_argument(
        "-c", "--color", default="auto", metavar="QUANTITY",
        help="what paints the atoms: a charge by default, or any other "
        "per-atom quantity the files hold ('bader_volume', "
        "'temperature_factor'), or 'element' for no scale at all",
    )
    parser.add_argument(
        "--size", default=None, metavar="QUANTITY",
        help="draw the atoms larger where this quantity is larger",
    )
    parser.add_argument(
        "-p", "--protons", default="", metavar="SPEC",
        help="what to take the electron count off, to make it a charge: 'Z' "
        "for every proton of the atom (all-electron), 'C=4 H=1 S=6' for the "
        "valence each pseudopotential holds, or one number for every atom. "
        "A Bader analysis counts electrons, so without this it is the count "
        "that is plotted",
    )
    parser.add_argument(
        "--colormap", default="bwr_r",
        help="bwr_r (default, red where negative), bwr, coolwarm, viridis, ...",
    )
    parser.add_argument(
        "--style", default="ball and stick",
        help="'ball and stick' (default), 'spacefill', 'stick', 'wireframe'",
    )
    parser.add_argument("--vmin", type=float, default=None, help="bottom of the scale")
    parser.add_argument("--vmax", type=float, default=None, help="top of the scale")
    parser.add_argument(
        "--frame", type=int, default=0,
        help="which frame to draw, for a file holding several (default: 0)",
    )
    parser.add_argument(
        "--no-cell", action="store_true", help="do not draw the box"
    )
    parser.add_argument(
        "--offline", action="store_true",
        help="inline 3Dmol.js instead of taking it from the internet; needs a "
        "3Dmol-min.js in d2d/plotters/assets/ or named in D2D_3DMOL",
    )
    parser.add_argument(
        "-o", "--output", default=None,
        help="write the page here instead of opening a browser on it",
    )
    parser.add_argument("-t", "--title", default=None, help="title of the page")
    parser.add_argument(
        "--parsers", action="store_true",
        help="list what can be read and the files each one takes",
    )
    args = parser.parse_args(argv)

    if args.parsers:
        return describe_parsers()

    try:
        if not args.software:
            raise ValueError("say what wrote these files, with -s")

        options = dict(
            colormap=args.colormap,
            style=args.style,
            vmin=args.vmin,
            vmax=args.vmax,
            size_by=args.size,
            frame=args.frame,
            show_cell=not args.no_cell,
            title=args.title,
            output_file=args.output,
            javascript="inline" if args.offline else "auto",
        )
        files = dict(_role(item) for item in args.file)

        if args.color == "auto" or is_charge(args.color):
            plot_charges(files, args.software, charge=args.color,
                         protons=protons_from_text(args.protons), **options)
        else:
            # anything else is the same view with another quantity on it, and
            # without the unit and the legend of a charge
            structure = structure_of(files, args.software)
            quantity = None if args.color == "element" else args.color
            view_molecule(structure, quantity, **options)
    except (LookupError, OSError, TypeError, ValueError) as error:
        # the everyday mistakes: wrong path, wrong role, no charge in the file.
        # args[0] rather than str(), which quotes the message of a KeyError.
        print(f"error: {error.args[0] if error.args else error}", file=sys.stderr)
        return 1

    return 0


def _role(item: str) -> tuple[str, str]:
    """Split a '-f role=path' argument."""
    role, sep, path = item.partition("=")
    if not sep or not role or not path:
        raise ValueError(
            f"-f takes 'role=path', e.g. 'acf=ACF.dat'; got {item!r}"
        )
    return role.strip(), path.strip()


def describe_parsers() -> int:
    """Print every (code, data structure) that can be read, and its files."""
    for code, structures in available().items():
        for structure in structures:
            if structure not in ("structure", "trajectory"):
                continue
            roles = file_roles(code, structure)
            print(
                f"{code:<10} {structure:<12} "
                + " ".join(
                    f"{role}=..." if required else f"[{role}=...]"
                    for role, required in roles.items()
                )
            )
    print("\n[role] is optional.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
