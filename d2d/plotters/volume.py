"""
Plotter: volume

The picture that goes with `analysers.volume`: the quantity along the run, and
the snapshots that were picked out of it::

    plot_volume(report, trajectory)
    plot_volume(report, trajectory, output_file="snapshots.png")

The left panel is the quantity frame by frame - the volume unless the report
was made of something else - with the equilibration greyed out, the average
and its spread drawn over the rest, and every chosen snapshot marked where it
falls, which is what shows at a glance whether they are spread over the run or
huddled in one moment of it. The right panel is the distribution of the
settled part, with the same average on it.

What the frames are drawn along - their number, their step, their time - is
whatever the report was worked out with; nothing is chosen here.
"""
from __future__ import annotations

import numpy as np

OCCUPIED = "#3465a4"     # the part of the run the average was taken over
DISCARDED = "#b0b0b0"    # what equilibration ate
AVERAGE = "#c00000"      # the average, and the snapshots that match it


def plot_volume(
    report,
    trajectory=None,
    *,
    figure=None,
    output_file=None,
    title: str | None = None,
    bins: int = 40,
):
    """
    Draw what a run settled about and the snapshots taken from it.

    Parameters
    ----------
    report
        An AverageReport, as `analysers.volume.closest_to_average` returns.
    trajectory
        The run, when the report was made without one being kept; only its
        length is needed, so the report alone is usually enough.
    figure
        Draw into this Figure, cleared first, rather than making a new one.
    output_file
        Save path (png/pdf/svg). None shows the figure instead.
    title
        Heading; the run and its average by default.
    bins
        How many bars the distribution is drawn with.

    Returns
    -------
    The matplotlib Figure.
    """
    import matplotlib.pyplot as plt

    values = report.series
    if values is None and trajectory is not None:
        from ..analysers.volume import frame_values

        values = frame_values(trajectory, quantity=report.quantity)
    if values is None:
        raise ValueError(
            f"there are no {report.quantity} values to draw: run "
            "closest_to_average, which keeps them, or pass the trajectory"
        )

    along = report.axis
    if along is None or len(along) != len(values):
        along = np.arange(len(values), dtype=float)

    if figure is None:
        fig, axes = plt.subplots(
            1, 2, squeeze=True, figsize=(9.5, 3.2), dpi=120,
            gridspec_kw={"width_ratios": [3, 1]},
        )
    else:
        fig = figure
        fig.clear()
        axes = fig.subplots(1, 2, squeeze=True,
                            gridspec_kw={"width_ratios": [3, 1]})

    _draw_run(axes[0], along, values, report)
    _draw_distribution(axes[1], values, report, bins)

    fig.suptitle(title if title is not None else _title(report), fontsize=10)
    fig.tight_layout()

    if output_file:
        fig.savefig(output_file, bbox_inches="tight")
        print(f"  Saved → {output_file}")
    elif figure is None:
        plt.show()

    return fig


def _draw_run(axis, along, values, report) -> None:
    """The quantity along the run, with the snapshots marked where they fall."""
    first = _first(values, report)
    last = _last(values, report)

    axis.plot(along[:first + 1], values[:first + 1], lw=0.7, color=DISCARDED)
    axis.plot(along[first:last], values[first:last], lw=0.7, color=OCCUPIED)
    axis.plot(along[last - 1:], values[last - 1:], lw=0.7, color=DISCARDED)

    axis.axhline(report.average, color=AVERAGE, lw=1.0)
    axis.axhspan(report.average - report.std, report.average + report.std,
                 color=AVERAGE, alpha=0.10)
    if first:
        axis.axvline(along[first], color="#444444", lw=0.8, ls="--")
    if last < len(values):
        axis.axvline(along[last], color="#444444", lw=0.8, ls="--")

    if report.snapshots:
        picked = [snapshot.frame for snapshot in report.snapshots]
        axis.plot(along[picked], values[picked], "o", ms=5, color=AVERAGE,
                  markerfacecolor="none", markeredgewidth=1.2,
                  label=f"{len(picked)} snapshots")
        axis.legend(fontsize=8, loc="lower right")

    axis.set_xlabel(_label(report.x, report.x_unit))
    axis.set_ylabel(report.label)
    axis.grid(alpha=0.25)


def _draw_distribution(axis, values, report, bins: int) -> None:
    """What the run settled into, on the same axis as the run beside it."""
    first = _first(values, report)
    tail = values[first:_last(values, report)]

    axis.hist(tail, bins=bins, orientation="horizontal", density=True,
              color=OCCUPIED, alpha=0.65)
    axis.axhline(report.average, color=AVERAGE, lw=1.0)

    for snapshot in report.snapshots:
        axis.axhline(snapshot.value, color=AVERAGE, lw=0.5, alpha=0.5)

    axis.set_title(f"{report.average:.1f} ± {report.std:.1f}", fontsize=8,
                   color="#444444")
    axis.set_xticks([])
    axis.grid(alpha=0.2)


def _first(values, report) -> int:
    """The first frame that counted, whatever the cut was measured on."""
    if report.snapshots:
        return min(int(report.cut), min(s.frame for s in report.snapshots))
    return min(int(report.cut), max(len(values) - 1, 0))


def _last(values, report) -> int:
    """One past the last frame that counted, the whole run when there is no end."""
    if report.end is None:
        return len(values)
    if report.snapshots:
        return max(int(report.end), max(s.frame for s in report.snapshots) + 1)
    return min(int(report.end), len(values))


def _label(name: str, unit: str) -> str:
    return f"{name} ({unit})" if unit else name


def _title(report) -> str:
    source = report.metadata.get("source", "")
    name = source.rsplit("/", 1)[-1]
    return (f"{report.metadata.get('code', '')} {name} - average "
            f"{report.quantity} {report.average:.1f} {report.unit}").strip()
