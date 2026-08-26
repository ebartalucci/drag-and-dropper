"""
Plotter: equilibration

The picture that goes with `analysers.equilibration`: for every quantity, the
run itself on the left and what it settled into on the right::

    plot_equilibration(thermo)                      # temperature and potential
    plot_equilibration(thermo, ["temperature"], output_file="check.png")
    plot_equilibration(report, thermo)              # an analysis already done

The left panel is the quantity along the run: the discarded equilibration
shaded out in grey, a labelled dashed line at the frame the average starts
from (and another where it stops, when it is not the end of the run), and the
mean and its spread drawn over what lies between. The right panel is the
distribution of exactly that stretch - never of the whole run, and its title
says which frames went into it - with the bell curve of the same mean and
spread over it: a settled run fills that curve, and one that has not settled
is skewed, double-humped, or still sliding along.

It draws into a Figure like every other plotter here, so the window puts it in
a panel and a script saves it.
"""
from __future__ import annotations

import numpy as np

from ..analysers.equilibration import Equilibration, equilibration

OCCUPIED = "#3465a4"     # the part of the run that counts
DISCARDED = "#b0b0b0"    # what equilibration ate
CURVE = "#c00000"        # the bell curve a settled run should fill
MARK = "#444444"         # where the averaged stretch begins and ends


def plot_equilibration(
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
    Draw the equilibration check of a run: the series, and what it
    settled into.

    Parameters
    ----------
    data
        A Thermodynamics to look at, or an Equilibration already worked out - in
        which case `thermo` is the run it came from, since the numbers alone
        cannot be drawn.
    thermo
        The run, when `data` is an analysis.
    quantities, x, cut, end
        As in `analysers.equilibration`, when the analysis is done here.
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

    for row, ((series, distribution), quantity) in enumerate(zip(axes, rows)):
        values = np.asarray(thermo.get(quantity.name), dtype=float)
        _draw_series(series, axis, values, quantity, report, legend=not row)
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


def _draw_series(axis, along, values, quantity, report, legend=False) -> None:
    """
    One quantity along the run, with the stretch that counted marked out.

    What was thrown away is grey and shaded over, what was averaged is drawn
    in colour, and a dashed line sits where the two meet - labelled with the
    frame it falls on, so that a guessed cut can be read off the picture and
    given back by hand when it looks wrong.
    """
    cut = quantity.cut
    end = len(values) if quantity.end is None else quantity.end

    axis.plot(along[:cut + 1], values[:cut + 1], lw=0.7, color=DISCARDED)
    axis.plot(along[cut:end], values[cut:end], lw=0.7, color=OCCUPIED)
    axis.plot(along[end - 1:], values[end - 1:], lw=0.7, color=DISCARDED)

    axis.axhline(quantity.mean, color=CURVE, lw=1.0)
    axis.axhspan(quantity.mean - quantity.std, quantity.mean + quantity.std,
                 color=CURVE, alpha=0.10)

    if cut:
        axis.axvspan(along[0], quantity.cut_at, color=DISCARDED, alpha=0.35,
                     lw=0)
        share = cut / max(quantity.frames or end, 1)
        _mark(axis, quantity.cut_at, along,
              f"equilibrated from frame {cut}"
              f"  ({_at(quantity.cut_at, report.x_unit)}, {share:.0%} in)")
    else:
        # nothing dropped is a verdict too, and the one that puzzles: say it
        # rather than leaving an unmarked plot to be read as an unmarked plot
        _mark(axis, along[0], along,
              "averaged from frame 0 - no equilibration dropped", line=False)
    if quantity.end_at is not None:
        axis.axvspan(quantity.end_at, along[-1], color=DISCARDED, alpha=0.35,
                     lw=0)
        _mark(axis, quantity.end_at, along,
              f"averaged to frame {quantity.end}"
              f"  ({_at(quantity.end_at, report.x_unit)})")

    axis.set_ylabel(_label(quantity.name, quantity.unit))
    axis.grid(alpha=0.25)
    if legend:
        _key(axis)


def _key(axis) -> None:
    """
    What the three colours mean, once, above the top panel.

    A key rather than a reading: each row has its own cut, and the numbers
    that go with it are on its mark and in the title of its histogram. It sits
    outside the axes, where it cannot land on those labels.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    axis.legend(
        handles=[
            Line2D([], [], color=OCCUPIED, lw=1.2, label="averaged"),
            Patch(facecolor=DISCARDED, alpha=0.35,
                  label="discarded (equilibration)"),
            Line2D([], [], color=CURVE, lw=1.2, label="mean \u00b1 spread"),
        ],
        fontsize=7, ncol=3, frameon=False,
        loc="lower left", bbox_to_anchor=(0.0, 1.0),
    )


def _mark(axis, where, along, text, line: bool = True) -> None:
    """
    A dashed line across the run, labelled with the frame it falls on.

    The label goes inside the axes on whichever side of the line has room,
    boxed, so that it is read rather than lost against the run behind it.
    `line=False` writes the label alone, for saying where a stretch starts
    when that is the first frame and there is no edge to draw.
    """
    if line:
        axis.axvline(where, color=MARK, lw=1.1, ls="--")

    span = float(along[-1] - along[0]) if len(along) > 1 else 0.0
    late = span > 0 and (where - along[0]) / span > 0.6
    axis.annotate(
        text, xy=(where, 1.0), xycoords=("data", "axes fraction"),
        xytext=(-5 if late else 5, -5), textcoords="offset points",
        fontsize=7, color=MARK, va="top", ha="right" if late else "left",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=MARK, lw=0.5,
                  alpha=0.85),
    )


def _at(value, unit: str) -> str:
    """Where that is on the run's own axis, with its unit when it has one."""
    return f"{value:.4g} {unit}".strip()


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
        f"frames {quantity.cut}-{quantity.cut + quantity.n}\n"
        f"{'gaussian-like' if quantity.gaussian else 'not gaussian'}"
        f"  (skew {quantity.skew:+.2f})", fontsize=8,
        color=MARK if quantity.gaussian else CURVE,
    )
    axis.set_xticks([])
    axis.grid(alpha=0.2)


def _both(data, thermo, quantities, x, cut, end=None):
    """The analysis and the run behind it, whichever of them was given."""
    if isinstance(data, Equilibration):
        if thermo is None:
            raise ValueError(
                "an analysis has no values to draw: pass the run it came "
                "from as well, plot_equilibration(report, thermo)"
            )
        return data, thermo

    run = data if thermo is None else thermo
    if run is None:
        raise ValueError("there is no run to look at")
    return equilibration(run, quantities, x=x, cut=cut, end=end), run


def _axis(thermo, x: str) -> np.ndarray:
    if thermo.has(x):
        return np.asarray(thermo.get(x), dtype=float)
    return np.arange(len(thermo), dtype=float)


def _label(name: str, unit: str) -> str:
    return f"{name} ({unit})" if unit else name


def _title(report: Equilibration) -> str:
    """The run and what became of it, in one line."""
    source = report.metadata.get("source", "")
    name = source.rsplit("/", 1)[-1]
    verdict = "equilibrated" if report.equilibrated else "not settled yet"
    return f"{report.metadata.get('code', '')} {name} - {verdict}".strip()
