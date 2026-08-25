#!/usr/bin/env python3
"""
Line two calculations up on one energy scale, from their electrostatic
potentials, and read the band edges off against the vacuum.

Name the two volumetric files - the one that provides the reference, and the
one being aligned onto it:

    python band_alignment.py -b bulk-v_hartree-1_0.cube \\
                             -s slab-v_hartree-1_0.cube \\
                             --bulk-vbm -4.31 --bulk-cbm -1.61

    python band_alignment.py -b bulk.cube -s slab.cube \\
        --bulk-method whole --slab-method plateau --slab-vacuum right

    python band_alignment.py -s slab.cube --profile slab.dat   # cache the average
    python band_alignment.py -b bulk.cube -s slab.cube -o alignment.png

A DFT eigenvalue has no absolute meaning: each calculation puts its zero
wherever its own electrostatics fell. What transfers is a band edge measured
against the average electrostatic potential of the material around it, and that
is what this lines up. The picture is the check - if the two interiors do not
sit on top of each other after the shift, the numbers underneath mean nothing.

A cube of a converged slab is a few hundred megabytes; --profile writes the
planar average out as a '.dat' of a few kilobytes, which is what to pass next
time in place of the cube.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from d2d.analysers.alignment import METHODS, align, reference
    from d2d.parsers import parse
    from d2d.parsers.cube import write_profile
    from d2d.plotters.alignment import plot_alignment, plot_potential
except ModuleNotFoundError:  # not installed: run against the repo it sits in
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from d2d.analysers.alignment import METHODS, align, reference
    from d2d.parsers import parse
    from d2d.parsers.cube import write_profile
    from d2d.plotters.alignment import plot_alignment, plot_potential


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-b", "--bulk", default=None, metavar="CUBE",
        help="the calculation that provides the electrostatic reference: a "
        "bulk cell, or the pristine slab the other is compared against. A "
        "'.cube', or a '.dat' planar average written earlier",
    )
    parser.add_argument(
        "-s", "--slab", default=None, metavar="CUBE",
        help="the calculation being aligned onto it - the surface, the "
        "interface, the passivated slab - and the one whose vacuum level the "
        "band edges end up measured against",
    )
    parser.add_argument(
        "--axis", default="c",
        help="the surface normal, the axis the average runs along: "
        "a/b/c or x/y/z (default: c)",
    )

    for which, default in (("bulk", "whole"), ("slab", "plateau")):
        group = parser.add_argument_group(f"the {which} side")
        group.add_argument(
            f"--{which}-method", default=default, choices=METHODS,
            help=f"how its electrostatic reference is taken (default: {default}). "
            "'whole' is the mean of the cell, exact for a bulk; 'plateau' the "
            "mean between two atomic planes; 'window' the mean over --window; "
            "'macroscopic' the macroscopic average read in the middle",
        )
        group.add_argument(
            f"--{which}-window", default=None, metavar="Z0:Z1",
            help="the interior, in Angstrom, for --method window",
        )
        group.add_argument(
            f"--{which}-planes", default="1:-2", metavar="I:J",
            help="which two atomic planes --method plateau averages between "
            "(default: 1:-2, dropping the outermost on each side)",
        )
        group.add_argument(
            f"--{which}-cutoff", type=float, default=None, metavar="EV",
            help="a minimum counts as an atomic plane only below this; "
            "halfway between the profile's deepest and highest by default",
        )
        group.add_argument(
            f"--{which}-vacuum", default="auto", metavar="WHERE",
            help="where the vacuum level is read: auto (the higher face), "
            "left, right, max, a number, or 'none' for a cell with no vacuum",
        )
        group.add_argument(f"--{which}-vbm", type=float, default=None,
                           metavar="EV", help="its valence band maximum")
        group.add_argument(f"--{which}-cbm", type=float, default=None,
                           metavar="EV", help="its conduction band minimum")
        group.add_argument(f"--{which}-fermi", type=float, default=None,
                           metavar="EV", help="its Fermi level")
        group.add_argument(
            f"--{which}-gap", type=float, default=None, metavar="EV",
            help="its band gap; with --fermi and no --vbm the Fermi level is "
            "taken to sit at the valence band maximum",
        )
        group.add_argument(f"--{which}-name", default=which, metavar="NAME",
                           help=f"what to call it (default: {which})")

    parser.add_argument("-o", "--output", default=None,
                        help="write the plot here instead of showing it")
    parser.add_argument("-t", "--title", default=None, help="title of the plot")
    parser.add_argument(
        "--panels", default="both", choices=("both", "profiles", "levels"),
        help="what to draw: both (default), the potentials, or the diagram",
    )
    parser.add_argument(
        "--origin", default="centre", choices=("centre", "planes", "cell"),
        help="what the two profiles are lined up on along z, their cells "
        "rarely being the same height: the middle of each cell (default), "
        "the middle of the atomic planes found, or nothing - each left where "
        "its own calculation numbered it, which is the frame --window is "
        "typed in",
    )
    parser.add_argument(
        "--profile", default=None, metavar="PATH",
        help="write the planar average of the cube(s) out as a '.dat' here, "
        "so the next run need not read the cube again. With both sides given "
        "it is used as a stem: PATH-bulk.dat and PATH-slab.dat",
    )
    parser.add_argument("-n", "--no-plot", action="store_true",
                        help="print the numbers and draw nothing")
    args = parser.parse_args(argv)

    if args.bulk is None and args.slab is None:
        parser.error("give at least one of -b/--bulk and -s/--slab")

    try:
        sides = {which: parse("cube", "potential", {"cube": path},
                              axis=args.axis, name=getattr(args, f"{which}_name"))
                 for which, path in (("bulk", args.bulk), ("slab", args.slab))
                 if path is not None}

        if args.profile:
            for path in _write_profiles(sides, args.profile):
                print(f"  Saved -> {path}")

        made = {which: reference(potential, **_how(args, which))
                for which, potential in sides.items()}

        if len(made) == 1:
            which, only = next(iter(made.items()))
            print(only.describe())
            if not args.no_plot:
                plot_potential(only, output_file=args.output, title=args.title)
            return 0

        lineup = align(made["bulk"], made["slab"])
        print(lineup.describe())
        if not args.no_plot:
            plot_alignment(lineup, output_file=args.output, title=args.title,
                           panels=args.panels, origin=args.origin)
    except (LookupError, OSError, TypeError, ValueError) as error:
        # the everyday mistakes: wrong path, no such plane, a window outside
        # the cell. args[0] rather than str(), which quotes a KeyError message.
        print(f"error: {error.args[0] if error.args else error}", file=sys.stderr)
        return 1

    return 0


def _how(args, which: str) -> dict:
    """The `reference` options for one side, out of that side's arguments."""
    def arg(name):
        return getattr(args, f"{which}_{name}")

    return {
        "method": arg("method"),
        "window": _pair(arg("window"), float, f"--{which}-window"),
        "planes": _pair(arg("planes"), int, f"--{which}-planes") or (1, -2),
        "cutoff": arg("cutoff"),
        "vacuum": _vacuum(arg("vacuum")),
        "vbm": arg("vbm"),
        "cbm": arg("cbm"),
        "fermi": arg("fermi"),
        "band_gap": arg("gap"),
        "name": arg("name"),
    }


def _pair(text, kind, flag) -> tuple | None:
    """A 'lo:hi' argument as a pair, None when it was not given."""
    if text is None:
        return None
    parts = str(text).replace(",", ":").split(":")
    if len(parts) != 2:
        raise ValueError(f"{flag} takes two values, 'lo:hi'; got {text!r}")
    try:
        return kind(parts[0]), kind(parts[1])
    except ValueError:
        raise ValueError(
            f"{flag} takes two {kind.__name__}s, 'lo:hi'; got {text!r}"
        ) from None


def _vacuum(text):
    """The --vacuum argument: a word, a number, or None."""
    if text is None or str(text).strip().lower() in ("none", "no", ""):
        return None
    try:
        return float(text)
    except ValueError:
        return text


def _write_profiles(sides: dict, where: str) -> list[Path]:
    """The planar averages, as '.dat' files next time's run can read."""
    where = Path(where)
    written = []
    for which, potential in sides.items():
        path = where if len(sides) == 1 else where.with_name(
            f"{where.stem}-{which}{where.suffix or '.dat'}")
        written.append(write_profile(potential, path))
    return written


if __name__ == "__main__":
    raise SystemExit(main())
