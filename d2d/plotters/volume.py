"""
Plotter: volume

The picture that goes with `analysers.volume`: the box along the run, and the
snapshots that were picked out of it::

    plot_volume(report, trajectory)
    plot_volume(report, trajectory, output_file="snapshots.png")

The left panel is the volume frame by frame, with the equilibration greyed
out, the average and its spread drawn over the rest, and every chosen snapshot
marked where it falls - which is what shows at a glance whether they are
spread over the run or huddled in one moment of it. The right panel is the
distribution of the settled part, with the same average on it.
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
    Draw the volume of a run and the snapshots taken from it.

    Parameters
    ----------
    report
        A VolumeReport, as `analysers.volume.closest_to_average` returns.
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

    volumes = report.volumes
    if volumes is None and trajectory is not None:
        from ..analysers.volume import frame_volumes

        volumes = frame_volumes(trajectory)
    if volumes is None:
        raise ValueError(
            "there are no volumes to draw: run closest_to_average, which "
            "keeps them, or pass the trajectory"
        )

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

    _draw_run(axes[0], volumes, report)
    _draw_distribution(axes[1], volumes, report, bins)

    fig.suptitle(title if title is not None else _title(report), fontsize=10)
    fig.tight_layout()

    if output_file:
        fig.savefig(output_file, bbox_inches="tight")
        print(f"  Saved → {output_file}")
    elif figure is None:
        plt.show()

    return fig


def _draw_run(axis, volumes, report) -> None:
    """The box along the run, with the snapshots marked where they fall."""
    frames = np.arange(len(volumes))
    first = _first(volumes, report)
    last = _last(volumes, report)

    axis.plot(frames[:first + 1], volumes[:first + 1], lw=0.7, color=DISCARDED)
    axis.plot(frames[first:last], volumes[first:last], lw=0.7, color=OCCUPIED)
    axis.plot(frames[last - 1:], volumes[last - 1:], lw=0.7, color=DISCARDED)

    axis.axhline(report.average, color=AVERAGE, lw=1.0)
    axis.axhspan(report.average - report.std, report.average + report.std,
                 color=AVERAGE, alpha=0.10)
    if first:
        axis.axvline(first, color="#444444", lw=0.8, ls="--")
    if last < len(volumes):
        axis.axvline(last, color="#444444", lw=0.8, ls="--")

    if report.snapshots:
        picked = [snapshot.frame for snapshot in report.snapshots]
        axis.plot(picked, volumes[picked], "o", ms=5, color=AVERAGE,
                  markerfacecolor="none", markeredgewidth=1.2,
                  label=f"{len(picked)} snapshots")
        axis.legend(fontsize=8, loc="lower right")

    axis.set_xlabel("frame")
    axis.set_ylabel(f"volume ({report.unit})")
    axis.grid(alpha=0.25)


def _draw_distribution(axis, volumes, report, bins: int) -> None:
    """What the box settled into, on the same axis as the run beside it."""
    first = _first(volumes, report)
    tail = volumes[first:_last(volumes, report)]

    axis.hist(tail, bins=bins, orientation="horizontal", density=True,
              color=OCCUPIED, alpha=0.65)
    axis.axhline(report.average, color=AVERAGE, lw=1.0)

    for snapshot in report.snapshots:
        axis.axhline(snapshot.volume, color=AVERAGE, lw=0.5, alpha=0.5)

    axis.set_title(f"{report.average:.1f} ± {report.std:.1f}", fontsize=8,
                   color="#444444")
    axis.set_xticks([])
    axis.grid(alpha=0.2)


def _first(volumes, report) -> int:
    """The first frame that counted, whatever the cut was measured on."""
    if report.snapshots:
        return min(int(report.cut), min(s.frame for s in report.snapshots))
    return min(int(report.cut), max(len(volumes) - 1, 0))


def _last(volumes, report) -> int:
    """One past the last frame that counted, the whole run when there is no end."""
    if report.end is None:
        return len(volumes)
    if report.snapshots:
        return max(int(report.end), max(s.frame for s in report.snapshots) + 1)
    return min(int(report.end), len(volumes))


def _title(report) -> str:
    source = report.metadata.get("source", "")
    name = source.rsplit("/", 1)[-1]
    return (f"{report.metadata.get('code', '')} {name} - average volume "
            f"{report.average:.1f} {report.unit}").strip()
