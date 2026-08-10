#!/usr/bin/env python3
"""
Plot the molecular orbitals of a calculation: in 3D, or as a level diagram.

Name the code, and name each file with the role it plays:

    python plot_orbitals.py -s cp2k -f wfn=run-RESTART.wfn \\
                            -f ao=run-ao_matrices-1_0_1.Log -f topology=run.pdb
    python plot_orbitals.py ... --mo lumo+1          # another orbital
    python plot_orbitals.py ... --levels             # the eigenvalue diagram
    python plot_orbitals.py ... --list               # what the run holds
    python plot_orbitals.py ... --table              # atoms carrying the orbital

The 3D page opens in a browser, or is written where -o says; every atom is
painted by how much of the orbital sits on it, which is the coefficient
squared and normalised over the orbital (SCPA).

Nothing is guessed: the files are the ones given, in the roles they are given.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from d2d.parsers import file_roles, parse
    from d2d.plotters import plot_levels, plot_orbital
    from d2d.plotters.orbitals import weight_table
except ModuleNotFoundError:  # not installed: run against the repo it sits in
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from d2d.parsers import file_roles, parse
    from d2d.plotters import plot_levels, plot_orbital
    from d2d.plotters.orbitals import weight_table


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-f", "--file", action="append", default=[], metavar="ROLE=PATH",
        help="a file and the role it plays: 'wfn=run-RESTART.wfn', "
        "'ao=run-ao_matrices-1_0_1.Log', 'topology=run.pdb'",
    )
    parser.add_argument("-s", "--software", default="cp2k",
                        help="the code that wrote the files (default: cp2k)")
    parser.add_argument(
        "-m", "--mo", default="homo", metavar="ORBITAL",
        help="which orbital: a number, 'homo', 'lumo', or one with an offset "
        "such as 'homo-1' or 'lumo+2' (default: homo)",
    )
    parser.add_argument("--spin", type=int, default=0,
                        help="spin channel, 0 or 1 (default: 0)")
    parser.add_argument(
        "--levels", action="store_true",
        help="plot the eigenvalue diagram instead of the 3D view",
    )
    parser.add_argument(
        "--window", type=int, default=20, metavar="N",
        help="orbitals either side of the frontier in the diagram, 0 for all "
        "of them (default: 20)",
    )
    parser.add_argument(
        "--matrix", default=None, metavar="NAME",
        help="which printed AO matrix names the rows ('OVERLAP MATRIX', "
        "'DENSITY MATRIX', ...); the first there is by default",
    )
    parser.add_argument("--colormap", default="weight",
                        help="weight (default), viridis, plasma, gray, ...")
    parser.add_argument("--style", default="ball and stick",
                        help="'ball and stick' (default), 'spacefill', 'stick'")
    parser.add_argument(
        "--same-size", action="store_true",
        help="draw every atom the same size instead of by its weight",
    )
    parser.add_argument(
        "--offline", action="store_true",
        help="inline 3Dmol.js instead of taking it from the internet",
    )
    parser.add_argument("-o", "--output", default=None,
                        help="write the plot here instead of showing it")
    parser.add_argument("-t", "--title", default=None, help="title of the plot")
    parser.add_argument(
        "-l", "--list", action="store_true",
        help="describe the calculation and its frontier orbitals, and exit",
    )
    parser.add_argument(
        "--table", action="store_true",
        help="print the atoms carrying most of the orbital, and exit",
    )
    parser.add_argument("--top", type=int, default=10,
                        help="how many atoms --table prints (default: 10)")
    parser.add_argument(
        "--roles", action="store_true",
        help="list the files this parser takes, and exit",
    )
    args = parser.parse_args(argv)

    if args.roles:
        for role, required in file_roles(args.software, "atomic_orbitals").items():
            print(f"{role}=..." if required else f"[{role}=...]")
        return 0

    try:
        files = dict(_role(item) for item in args.file)
        options = {"matrix": args.matrix} if args.matrix else {}
        orbitals = parse(args.software, "atomic_orbitals", files, **options)

        if args.list:
            return describe(orbitals, args.spin)
        if args.table:
            return table(orbitals, args.mo, args.spin, args.top)

        if args.levels:
            plot_levels(orbitals, mo=args.mo, spin=args.spin,
                        window=args.window or None, title=args.title,
                        output_file=args.output)
        else:
            plot_orbital(
                orbitals, mo=args.mo, spin=args.spin,
                colormap=args.colormap, style=args.style,
                size_by_weight=not args.same_size, title=args.title,
                output_file=args.output,
                javascript="inline" if args.offline else "auto",
            )
    except (LookupError, OSError, TypeError, ValueError) as error:
        # the everyday mistakes: wrong path, wrong role, no such orbital.
        # args[0] rather than str(), which quotes the message of a KeyError.
        print(f"error: {error.args[0] if error.args else error}", file=sys.stderr)
        return 1

    return 0


def _role(item: str) -> tuple[str, str]:
    """Split a '-f role=path' argument."""
    role, sep, path = item.partition("=")
    if not sep or not role or not path:
        raise ValueError(
            f"-f takes 'role=path', e.g. 'wfn=run-RESTART.wfn'; got {item!r}"
        )
    return role.strip(), path.strip()


def describe(orbitals, spin: int) -> int:
    """Print what this calculation holds, so one knows what to ask for."""
    print(f"source    : {orbitals.metadata.get('source', '?')}")
    print(f"orbitals  : {orbitals.describe()}")
    print(f"units     : {orbitals.metadata.get('units', {})}")

    homo = orbitals.homo(spin)
    if homo is None:
        print("nothing says which orbitals are occupied")
        return 0

    print("frontier  :")
    for index in range(max(homo - 3, 0), min(homo + 5, orbitals.n_mo)):
        print(f"  {orbitals.label(index, spin):<16} "
              f"{orbitals.energy(index, spin):>10.3f} eV   "
              f"{orbitals.occupation(index, spin):>5.2f} e")
    return 0


def table(orbitals, mo, spin: int, top: int) -> int:
    """Print the atoms carrying most of one orbital."""
    index = orbitals.index(mo, spin)
    print(f"{orbitals.label(index, spin)}   "
          f"{orbitals.energy(index, spin):.3f} eV")

    shells = (orbitals.shell_weights(index, spin)
              if orbitals.ao_label is not None else {})
    for atom, species, weight in weight_table(orbitals, index, spin, top):
        split = "  ".join(f"{name} {values[atom]:.3f}"
                          for name, values in shells.items()
                          if values[atom] >= 5e-4)
        print(f"  atom {atom + 1:<5} {species:<3} {weight:>7.4f}   {split}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
