"""
Plotter: thermodynamics

Plots any quantity of an MD run against any other, whatever code produced it:
the parsing layer hands over a Thermodynamics in canonical units, so the same
call works in a CP2K, LAMMPS or GROMACS folder::

    plot_thermo("potential")                      # in the run folder
    plot_thermo(["potential", "temperature"], "tests/data/cp2k")
    plot_thermo("pressure", x="step", output_file="p.png")
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from ..core.thermodynamics import Thermodynamics
from ..parsers import parse


def plot_thermo(
    quantity="potential",
    files=".",
    software: str | None = None,
    x: str = "time",
    output_file=None,
    title: str | None = None,
    **options,
):
    """
    Plot one or more thermodynamic quantities along a run.

    Parameters
    ----------
    quantity
        What to plot: a name ('potential', 'pe', 'temperature', ...) or a
        list of them, one panel each. Anything the run printed works, the
        code-specific columns included.
    files
        Run folder, file, or glob, as accepted by `parse`. An already parsed
        Thermodynamics can be passed here too.
    software
        Code that wrote the files; guessed from them when left as None.
    x
        Quantity on the x axis, usually 'time' or 'step'.
    output_file
        Save path (png/pdf/svg). None shows the figure instead.
    title
        Figure title; a description of the run is used when left as None.
    **options
        Passed on to `parse`, e.g. ``source="thermo"`` for LAMMPS.

    Returns
    -------
    The matplotlib Figure, so a caller can keep styling it.
    """
    if isinstance(files, Thermodynamics):
        thermo = files
    else:
        thermo = parse(software, "thermodynamics", files, **options)

    names = [quantity] if isinstance(quantity, str) else list(quantity)

    fig, axes = plt.subplots(
        len(names), 1, sharex=True, squeeze=False,
        figsize=(8, 2.6 * len(names)), dpi=120,
    )
    axes = axes[:, 0]

    for ax, name in zip(axes, names):
        ax.plot(thermo.get(x), thermo.get(name), lw=0.8)
        ax.set_ylabel(thermo.label(name))
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel(thermo.label(x))
    axes[0].set_title(_title(thermo) if title is None else title, fontsize=10)
    fig.tight_layout()

    if output_file:
        fig.savefig(output_file, bbox_inches="tight")
        print(f"  Saved → {output_file}")
    else:
        plt.show()

    return fig


def _title(thermo: Thermodynamics) -> str:
    """Where the numbers came from, e.g. 'CP2K - run-1.ener (2011 frames)'."""
    code = thermo.metadata.get("code", "")
    source = thermo.metadata.get("source", "")
    name = source.rsplit("/", 1)[-1]
    return f"{code} - {name} ({len(thermo)} frames)".strip(" -")
