"""
Plotter: thermodynamics

Plots any quantity of an MD run against any other, whatever code produced it:
the parsing layer hands over a Thermodynamics in canonical units, so the same
call works for a CP2K, LAMMPS or GROMACS run::

    plot_thermo("potential", {"ener": "run-1.ener"}, "cp2k")
    plot_thermo(["potential", "temperature"], {"xvg": "energy.xvg"}, "gromacs")
    plot_thermo("pressure", thermo, x="step", output_file="p.png")

The last form takes an already parsed Thermodynamics, which is what to use
when something else has already done the parsing.
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from ..core.thermodynamics import Thermodynamics
from ..parsers import parse
from .style import PLOT_STYLE


def plot_thermo(
    quantity="potential",
    data=None,
    software: str | None = None,
    x: str = "time",
    output_file=None,
    title: str | None = None,
    figure=None,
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
    data
        Either a Thermodynamics that is already parsed, or the {role: path}
        mapping to parse, in which case `software` says which code wrote it.
    software
        Code that wrote the files, e.g. 'cp2k'. Needed when `data` is a
        mapping of files rather than a parsed Thermodynamics.
    x
        Quantity on the x axis, usually 'time' or 'step'.
    output_file
        Save path (png/pdf/svg). None shows the figure instead.
    title
        Figure title; a description of the run is used when left as None.
    figure
        Draw into this Figure, cleared first, rather than making a new one.
        That is what an application embedding the plot in a window passes;
        it is then that window's business to show what was drawn.
    **options
        Passed on to `parse`, e.g. ``convert_units=False``.

    Returns
    -------
    The matplotlib Figure, so a caller can keep styling it.
    """
    if isinstance(data, Thermodynamics):
        thermo = data
    elif software is None:
        raise ValueError(
            "say which code wrote these files, e.g. "
            "plot_thermo('potential', {'ener': 'run-1.ener'}, 'cp2k'), "
            "or pass an already parsed Thermodynamics"
        )
    else:
        thermo = parse(software, "thermodynamics", data, **options)

    names = [quantity] if isinstance(quantity, str) else list(quantity)

    with plt.style.context(PLOT_STYLE):
        if figure is None:
            fig, axes = plt.subplots(
                len(names), 1, sharex=True, squeeze=False,
                figsize=(8, 2.6 * len(names)), dpi=120,
            )
        else:
            fig = figure
            fig.clear()
            axes = fig.subplots(len(names), 1, sharex=True, squeeze=False)
        axes = axes[:, 0]

        for ax, name in zip(axes, names):
            ax.plot(thermo.get(x), thermo.get(name))
            ax.set_ylabel(thermo.label(name))

        axes[-1].set_xlabel(thermo.label(x))
        axes[0].set_title(_title(thermo) if title is None else title)
        fig.tight_layout()

    if output_file:
        fig.savefig(output_file, bbox_inches="tight")
        print(f"  Saved → {output_file}")
    elif figure is None:
        plt.show()

    return fig


def _title(thermo: Thermodynamics) -> str:
    """Where the numbers came from, e.g. 'CP2K - run-1.ener (2011 frames)'."""
    code = thermo.metadata.get("code", "")
    source = thermo.metadata.get("source", "")
    name = source.rsplit("/", 1)[-1]
    return f"{code} - {name} ({len(thermo)} frames)".strip(" -")
