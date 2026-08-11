"""
Plotter: convergence

The picture that goes with `analysers.convergence`: for every quantity, the
run itself on the left and what it settled into on the right::

    plot_convergence(thermo)                      # temperature and potential
    plot_convergence(thermo, ["temperature"], output_file="check.png")
    plot_convergence(report, thermo)              # an analysis already done

The left panel is the quantity along the run, with the equilibration point
marked and the mean and its spread drawn over what follows it. The right panel
is the distribution of that part, with the bell curve of the same mean and
spread over it: a settled run fills that curve, and one that has not settled
is skewed, double-humped, or still sliding along.

It draws into a Figure like every other plotter here, so the window puts it in
a panel and a script saves it.
"""
from __future__ import annotations

import numpy as np

from ..analysers.convergence import Convergence, convergence

OCCUPIED = "#3465a4"     # the part of the run that counts
DISCARDED = "#b0b0b0"    # what equilibration ate
CURVE = "#c00000"        # the bell curve a settled run should fill


def plot_convergence(
    data=None,
    thermo=None,
    quantities=("temperature", "potential"),
    *,
    x: str = "time",
    cut="auto",
    end=None,
    bins: int = 40,
    figure=None,
    output_file=None,
    title: str | None = None,
):
    """
    Draw the convergence of a run: the series, and what it settled into.

    Parameters
    ----------
    data
        A Thermodynamics to look at, or a Convergence already worked out - in
        which case `thermo` is the run it came from, since the numbers alone
        cannot be drawn.
    thermo
        The run, when `data` is an analysis.
    quantities, x, cut, end
        As in `analysers.convergence`, when the analysis is done here.
    bins
        How many bars the distribution is drawn with.
    figure
        Draw into this Figure, cleared first, rather than making a new one.
    output_file
        Save path (png/pdf/svg). None shows the figure instead.
    title
        Heading; the run and the verdict by default.

    Returns
    -------
    The matplotlib Figure.
    """
    import matplotlib.pyplot as plt

    report, thermo = _both(data, thermo, quantities, x, cut, end)
    axis = _axis(thermo, report.x)
    rows = list(report)

    if figure is None:
        fig, axes = plt.subplots(
            len(rows), 2, squeeze=False, figsize=(9.5, 2.6 * len(rows)),
            dpi=120, gridspec_kw={"width_ratios": [3, 1]},
        )
    else:
        fig = figure
        fig.clear()
        axes = fig.subplots(len(rows), 2, squeeze=False,
                            gridspec_kw={"width_ratios": [3, 1]})

    for (series, distribution), quantity in zip(axes, rows):
        values = np.asarray(thermo.get(quantity.name), dtype=float)
        _draw_series(series, axis, values, quantity, report)
        _draw_distribution(distribution, values[quantity.cut:quantity.end],
                           quantity, bins)

    axes[-1][0].set_xlabel(_label(report.x, report.x_unit))
    axes[-1][1].set_xlabel("counts")
    fig.suptitle(title if title is not None else _title(report), fontsize=10)
    fig.tight_layout()

    if output_file:
        fig.savefig(output_file, bbox_inches="tight")
        print(f"  Saved → {output_file}")
    elif figure is None:
        plt.show()

    return fig


def _draw_series(axis, along, values, quantity, report) -> None:
    """One quantity along the run, with what was thrown away greyed out."""
    cut = quantity.cut
    end = len(values) if quantity.end is None else quantity.end
    axis.plot(along[:cut + 1], values[:cut + 1], lw=0.7, color=DISCARDED)
    axis.plot(along[cut:end], values[cut:end], lw=0.7, color=OCCUPIED)
    axis.plot(along[end - 1:], values[end - 1:], lw=0.7, color=DISCARDED)

    axis.axhline(quantity.mean, color=CURVE, lw=1.0)
    axis.axhspan(quantity.mean - quantity.std, quantity.mean + quantity.std,
                 color=CURVE, alpha=0.10)
    if cut:
        axis.axvline(quantity.cut_at, color="#444444", lw=0.8, ls="--")
        share = quantity.cut / max(quantity.frames or end, 1)
        axis.annotate(f"equilibrated  {share:.0%}",
                      (quantity.cut_at, axis.get_ylim()[1]), fontsize=7,
                      va="top", ha="left", color="#444444")
    if quantity.end_at is not None:
        axis.axvline(quantity.end_at, color="#444444", lw=0.8, ls="--")

    axis.set_ylabel(_label(quantity.name, quantity.unit))
    axis.grid(alpha=0.25)


def _draw_distribution(axis, tail, quantity, bins: int) -> None:
    """
    What the settled part of the run looks like, against a bell curve.

    Drawn sideways, so that the axis it shares with the run beside it is the
    same axis: a hump at the height the series sits at.
    """
    axis.hist(tail, bins=bins, orientation="horizontal", density=True,
              color=OCCUPIED, alpha=0.65)

    if quantity.std > 0:
        grid = np.linspace(tail.min(), tail.max(), 200)
        bell = np.exp(-0.5 * ((grid - quantity.mean) / quantity.std) ** 2) \
            / (quantity.std * np.sqrt(2.0 * np.pi))
        axis.plot(bell, grid, color=CURVE, lw=1.2)

    axis.axhline(quantity.mean, color=CURVE, lw=1.0)
    axis.set_title(
        f"{'gaussian-like' if quantity.gaussian else 'not gaussian'}"
        f"  (skew {quantity.skew:+.2f})", fontsize=8,
        color="#444444" if quantity.gaussian else CURVE,
    )
    axis.set_xticks([])
    axis.grid(alpha=0.2)


def _both(data, thermo, quantities, x, cut, end=None):
    """The analysis and the run behind it, whichever of them was given."""
    if isinstance(data, Convergence):
        if thermo is None:
            raise ValueError(
                "an analysis has no values to draw: pass the run it came "
                "from as well, plot_convergence(report, thermo)"
            )
        return data, thermo

    run = data if thermo is None else thermo
    if run is None:
        raise ValueError("there is no run to look at")
    return convergence(run, quantities, x=x, cut=cut, end=end), run


def _axis(thermo, x: str) -> np.ndarray:
    if thermo.has(x):
        return np.asarray(thermo.get(x), dtype=float)
    return np.arange(len(thermo), dtype=float)


def _label(name: str, unit: str) -> str:
    return f"{name} ({unit})" if unit else name


def _title(report: Convergence) -> str:
    """The run and what became of it, in one line."""
    source = report.metadata.get("source", "")
    name = source.rsplit("/", 1)[-1]
    verdict = "converged" if report.converged else "not settled yet"
    return f"{report.metadata.get('code', '')} {name} - {verdict}".strip()
