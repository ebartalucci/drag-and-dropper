"""
Analyser: volume, and any other series a run settles about

What an NpT box settled to, and which snapshots of the run look like it::

    report = average_volume(trajectory, thermo)
    report = closest_to_average(trajectory, thermo, n=10)
    for snapshot in report.snapshots:
        print(snapshot.frame, snapshot.value)

The volume is what this is for and what it does when it is told nothing else,
but none of the arithmetic is about volumes: `quantity=` takes any series the
run carries - the potential energy, the temperature, a column the code
invented - and the snapshots are then the frames sitting at its average::

    report = closest_to_average(trajectory, thermo, quantity="potential")

It works off the core data structures and nothing else. The volume of a frame
is its cell (`Structure.volume`), and the average comes from the run's own
volume series - the Thermodynamics when it carries one, the frames themselves
when it does not, since a CP2K '.ener' has no volume column and its '.cell'
file gives the frames one instead. Every other quantity is the
thermodynamics', and is read at the frames of the trajectory - the two are
rarely printed as often as each other - by the step or the time both of them
say.

Two things it takes care of, both of which change which structures come out:

* the average is taken over the equilibrated part of the run, found the same
  way `analysers.equilibration` finds it, so a box still relaxing does not drag
  the average - and `cut` says where by hand when that is wanted;
* the frames closest to that average are, left alone, consecutive: neighbours
  in an MD run have almost the same volume, so the ten best are ten views of
  one moment. They are therefore spaced by the correlation time of the series
  itself, which is what makes them independent structures.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.quantities import canonical_name
from ..core.units import canonical_unit
from .equilibration import (
    averaging_end,
    burn_in,
    equilibration_cut,
    settles,
    statistical_inefficiency,
)

VOLUME_UNIT = "Angstrom^3"


@dataclass
class Snapshot:
    """One frame of the run, and how far it is from the average."""

    frame: int                  # which frame of the trajectory it is
    value: float                # what the quantity is there
    difference: float           # how far from the average, in its own unit
    step: int | None = None     # what the file called this frame, when it did
    time: float | None = None

    def describe(self) -> str:
        where = f"step {self.step}" if self.step is not None else ""
        return (f"frame {self.frame:<6} {self.value:12.2f}  "
                f"({self.difference:+.2f})  {where}").rstrip()


@dataclass
class AverageReport:
    """What the run settled about, and which frames look most like it."""

    quantity: str = "volume"    # what was averaged
    average: float = 0.0
    std: float = 0.0
    error: float = 0.0          # of the mean, counting correlated frames
    unit: str = VOLUME_UNIT

    cut: int = 0                # frames of the run dropped as equilibration
    cut_at: float | None = None # where that is on the run's own axis
    end: int | None = None      # where the average stops, None for the end
    end_at: float | None = None # where that is on the run's own axis
    # the cut and the end on every axis the series has ('time', 'step'), so
    # frames that carry only one of them are matched on that one
    cut_marks: dict = field(default_factory=dict)
    end_marks: dict = field(default_factory=dict)
    n: int = 0                  # frames the average was taken over
    series_length: int = 0      # frames the series holds altogether
    source: str = ""            # what the series came from
    settled: bool = True        # whether what was averaged holds still

    series: np.ndarray | None = None   # the quantity at every frame of the run
    axis: np.ndarray | None = None     # where each frame sits, along `x`
    x: str = "frame"            # what the frames are counted along
    x_unit: str = ""
    snapshots: list[Snapshot] = field(default_factory=list)
    spacing: int = 1            # frames kept between one snapshot and the next
    asked: int = 0              # how many snapshots were asked for
    metadata: dict = field(default_factory=dict)

    @property
    def frames(self) -> list[int]:
        """Which frames of the trajectory were chosen, closest first."""
        return [snapshot.frame for snapshot in self.snapshots]

    @property
    def label(self) -> str:
        """What the quantity is called on an axis, with its unit."""
        return f"{self.quantity} ({self.unit})" if self.unit else self.quantity

    def summary(self) -> str:
        """The whole thing as text, for a terminal or a panel."""
        source = self.metadata.get("source", "")
        lines = [
            f"{self.metadata.get('code', '')} {source}".strip(),
            f"average {self.quantity}  {self.average:.2f} +/- {self.std:.2f} "
            f"{self.unit}   (mean to within {self.error:.2f})",
            f"                over {self.n} frames after the first {self.cut}"
            + (f", up to frame {self.end}" if self.end is not None else "")
            + f", from the {self.source}",
        ]
        if not self.settled:
            lines.append(
                f"                the {self.quantity} is still moving, so "
                "these snapshots are of a run that has not settled"
            )
        if self.snapshots:
            lines += [
                "",
                f"{len(self.snapshots)} of {self.asked} snapshots closest to it"
                + (f", kept {self.spacing} frames apart" if self.spacing > 1
                   else ""),
                "",
            ]
            lines += ["  " + snapshot.describe() for snapshot in self.snapshots]
        return "\n".join(lines)


def frame_volumes(trajectory) -> np.ndarray:
    """
    The volume of every frame of a run, from the cell each one carries.

    Raises when the frames have no cell, which is a run whose box was never
    written down - and then there is no volume to speak of.
    """
    volumes = [frame.volume for frame in trajectory]
    if not volumes or any(volume is None for volume in volumes):
        raise LookupError(
            "these frames have no cell, so they have no volume: an NpT run "
            "needs the file its box was written to (a CP2K '.cell', a '.dcd' "
            "with its box records)"
        )
    return np.asarray(volumes, dtype=float)


def frame_values(trajectory, thermo=None, quantity: str = "volume") -> np.ndarray:
    """
    The quantity at every frame of the run, which is what a snapshot is picked on.

    The volume is the frames' own cells, and anything else is the
    thermodynamics' - read at the frames when the two were not printed as
    often as each other. A frame that carries the quantity itself (an '.xyz'
    with its energy in the comment) is taken as it is.
    """
    if canonical_name(quantity) == "volume":
        try:
            return frame_volumes(trajectory)
        except LookupError:
            # a box the frames do not carry may still be in the thermodynamics
            if thermo is None or not thermo.has("volume"):
                raise

    if thermo is not None and thermo.has(quantity):
        return _onto_frames(trajectory, thermo, quantity)

    if trajectory is not None and trajectory.has(quantity):
        return np.asarray(trajectory.get(quantity), dtype=float).ravel()

    raise LookupError(
        f"neither the frames nor the thermodynamics hold {quantity!r}: this "
        f"run has {', '.join(_available(trajectory, thermo)) or 'nothing'}"
    )


def frame_axis(trajectory, thermo=None, x: str = "frame") -> tuple[np.ndarray, str]:
    """
    Where every frame of the run sits, and in what unit.

    'frame' is the frame number, which every run has; anything else - the step,
    the time - is what the frames themselves say, since the picture is drawn
    frame by frame and a thermodynamics printed more often has no say in it.
    """
    if not x or x == "frame":
        return np.arange(len(trajectory), dtype=float), ""

    marks = [_of(frame, x) for frame in trajectory]
    if any(mark is None for mark in marks):
        raise LookupError(
            f"the frames of this run do not say their {x}, so they cannot be "
            f"drawn along it: use the frame number"
        )
    return np.asarray(marks, dtype=float), _x_unit(thermo, x)


def average_of(trajectory=None, thermo=None, *, quantity: str = "volume",
               cut="auto", end=None) -> AverageReport:
    """
    What the run settled to.

    Parameters
    ----------
    trajectory
        The run, whose frames carry the cell. Needed for the snapshots; the
        average alone can come from `thermo`.
    thermo
        The run's thermodynamics. Its series is used when it has one, being
        usually the denser of the two - and the only one to hold anything but
        the volume.
    quantity
        What to average: the volume by default, or any series the run carries
        ('potential', 'temperature', a column of the code's own).
    cut
        Where equilibration ends: 'auto' (default) finds it, a fraction of the
        run (0.2), or a frame of the series it is taken over.
    end
        Where the averaging stops: None (default) is the end of the run, a
        fraction of it (0.8), or a frame of the series. Together with `cut` it
        is the range the average - and so the snapshots - come from.

    Returns
    -------
    AverageReport, without snapshots; `closest_to_average` adds those.
    """
    series, axis, source, metadata, unit = _series(trajectory, thermo, quantity)
    marks = _marks(thermo) if source == "thermodynamics" else {}
    stop = averaging_end(series, end)
    start = _cut_of(series[:stop], cut)
    tail = series[start:stop]

    if not len(tail):
        raise ValueError(
            f"nothing is left of this run between a cut of {cut!r} and an end "
            f"of {end!r}: it has {len(series)} frames"
        )

    independent = max(len(tail) / statistical_inefficiency(tail), 1.0)
    return AverageReport(
        quantity=quantity,
        settled=settles(tail),
        average=float(np.mean(tail)),
        std=float(np.std(tail)),
        error=float(np.std(tail)) / np.sqrt(independent),
        unit=unit,
        cut=int(start),
        cut_at=float(axis[start]) if axis is not None else None,
        end=None if stop >= len(series) else int(stop),
        end_at=(float(axis[stop - 1])
                if axis is not None and stop < len(series) else None),
        cut_marks={name: float(along[start]) for name, along in marks.items()},
        end_marks=({name: float(along[stop - 1]) for name, along in marks.items()}
                   if stop < len(series) else {}),
        n=len(tail),
        series_length=len(series),
        source=source,
        metadata=metadata,
    )


def average_volume(trajectory=None, thermo=None, *, cut="auto",
                   end=None) -> AverageReport:
    """What the box settled to: `average_of` on the volume, which is the usual ask."""
    return average_of(trajectory, thermo, quantity="volume", cut=cut, end=end)


def closest_to_average(
    trajectory,
    thermo=None,
    *,
    quantity: str = "volume",
    x: str = "frame",
    n: int = 10,
    cut="auto",
    end=None,
    spacing="auto",
) -> AverageReport:
    """
    The `n` frames whose value is closest to the average of the run.

    Parameters
    ----------
    trajectory
        The run to take the snapshots from.
    thermo
        Its thermodynamics, when there is one; see `average_of`.
    quantity
        What the snapshots are at the average of: the volume by default, or
        any series the run carries.
    x
        What the run is drawn along afterwards - 'frame' (default), 'step',
        'time'. It changes no number, only where they are put.
    n
        How many snapshots to pick.
    cut
        Where equilibration ends; snapshots are taken only after it.
    end
        Where the run stops counting; snapshots are taken only before it.
    spacing
        How far apart the snapshots must be, in frames: 'auto' (default) uses
        the correlation time of the series, so that no two are views of the
        same moment; 1 allows neighbours; a number says it exactly.

    Returns
    -------
    AverageReport, its `snapshots` closest first. When `spacing` leaves too few
    frames to choose from it is relaxed rather than the list left short, and
    what was used ends up in `spacing`.
    """
    report = average_of(trajectory, thermo, quantity=quantity, cut=cut, end=end)
    values = frame_values(trajectory, thermo, quantity)

    first = _first_frame(trajectory, report)
    last = _last_frame(trajectory, report)
    eligible = np.arange(first, min(last, len(values)))
    if not len(eligible):
        raise ValueError(
            "no frame is left between the cut and the end of the range: "
            "give a smaller cut, or a later end"
        )

    apart = _spacing(values[first:last], spacing)
    chosen, apart = _spread(eligible, np.abs(values[eligible] - report.average),
                            n, apart)

    report.series = values
    report.axis, report.x_unit = frame_axis(trajectory, thermo, x)
    report.x = x or "frame"
    report.spacing = apart
    report.asked = n
    report.snapshots = [
        Snapshot(
            frame=int(frame),
            value=float(values[frame]),
            difference=float(values[frame] - report.average),
            step=_of(trajectory[frame], "step"),
            time=_of(trajectory[frame], "time"),
        )
        for frame in chosen
    ]
    return report


# --- the small print -------------------------------------------------------


def _series(trajectory, thermo, quantity: str):
    """
    The quantity along the run, where it came from, and in what unit.

    The thermodynamics when it holds it - a LAMMPS or GROMACS run has its
    volume there - and the frames themselves otherwise, which is what a CP2K
    run gives, its '.ener' having no volume column and its '.cell' file
    filling the frames.
    """
    if thermo is not None and thermo.has(quantity):
        axis = None
        for name in ("time", "step"):
            if thermo.has(name):
                axis = np.asarray(thermo.get(name), dtype=float)
                break
        return (np.asarray(thermo.get(quantity), dtype=float), axis,
                "thermodynamics", dict(getattr(thermo, "metadata", {})),
                _unit_of(thermo, quantity))

    if trajectory is None:
        raise ValueError(
            f"there is no {quantity} here: give a run whose frames carry it, "
            f"or a thermodynamics holding it"
        )

    values = frame_values(trajectory, None, quantity)
    axis = np.array([_of(frame, "time") or index
                     for index, frame in enumerate(trajectory)], dtype=float)
    unit = VOLUME_UNIT if canonical_name(quantity) == "volume" else ""
    return values, axis, "trajectory", dict(getattr(trajectory, "metadata", {})), unit


def _marks(thermo) -> dict:
    """The axes a thermodynamics has that frames may carry too."""
    return {name: np.asarray(thermo.get(name), dtype=float)
            for name in ("time", "step") if thermo.has(name)}


def _onto_frames(trajectory, thermo, quantity: str) -> np.ndarray:
    """
    A thermodynamics series read at the frames of the trajectory.

    An MD run prints its numbers more often than its structures, so the two
    are matched on what both of them say - the time, or the step - and each
    frame takes the row nearest to it. As many rows as frames is the run that
    needs no matching at all.
    """
    series = np.asarray(thermo.get(quantity), dtype=float)
    if len(series) == len(trajectory):
        return series

    for name in ("time", "step"):
        marks = [_of(frame, name) for frame in trajectory]
        if thermo.has(name) and all(mark is not None for mark in marks):
            rows = np.asarray(thermo.get(name), dtype=float)
            return series[_nearest(rows, np.asarray(marks, dtype=float))]

    raise LookupError(
        f"the {quantity} was printed {len(series)} times and this run has "
        f"{len(trajectory)} frames, and nothing says which goes with which: "
        "the frames carry neither a step nor a time"
    )


def _nearest(rows: np.ndarray, marks: np.ndarray) -> np.ndarray:
    """For every mark, the row of `rows` closest to it."""
    if len(rows) < 2:
        return np.zeros(len(marks), dtype=int)

    order = np.argsort(rows, kind="stable")
    sorted_rows = rows[order]
    right = np.clip(np.searchsorted(sorted_rows, marks), 1, len(sorted_rows) - 1)
    left = right - 1
    closer = np.abs(marks - sorted_rows[left]) <= np.abs(sorted_rows[right] - marks)
    return order[np.where(closer, left, right)]


def _cut_of(series, cut) -> int:
    """
    Where equilibration ends: worked out, or said by whoever asked.

    Worked out, it is the later of the two things that can be meant by it: the
    frame from which the run samples efficiently, and the end of the ramp it
    started with. The second matters here in a way it does not for a plain
    average: a box on its way up passes through its own final volume, and a
    structure taken from that moment matches the average by coincidence while
    being nothing like the settled box.
    """
    if isinstance(cut, str):
        if cut.strip().lower() != "auto":
            raise ValueError(f"cut is 'auto', a fraction or a frame, not {cut!r}")
        return max(equilibration_cut(series), burn_in(series))

    if isinstance(cut, float) and 0.0 <= cut < 1.0:
        return int(len(series) * cut)
    return max(int(cut), 0)


def _first_frame(trajectory, report: AverageReport) -> int:
    """
    The first frame of the trajectory the snapshots may come from.

    The cut was found on the series, which is not always the frames: a
    thermodynamics is usually printed more often than a trajectory. So it is
    carried over on what both of them say - the time, or the step - and only
    on the frame number when neither is there.
    """
    if report.cut_at is None or report.source == "trajectory":
        return min(report.cut, max(len(trajectory) - 1, 0))

    for name, cut_at in _on_axes(report.cut_marks, report.cut_at):
        marks = [_of(frame, name) for frame in trajectory]
        if all(mark is not None for mark in marks):
            after = [index for index, mark in enumerate(marks)
                     if mark >= cut_at]
            return after[0] if after else max(len(trajectory) - 1, 0)

    # nothing says when a frame happened: fall back on the same fraction
    fraction = report.cut / max(report.series_length or report.cut + report.n, 1)
    return int(len(trajectory) * fraction)


def _on_axes(marks: dict, at: float):
    """
    (axis, value) pairs to match frames on: the value on each axis the series
    had, time first. A report made without them (by hand, or saved before
    they were kept) has one value, read on whichever axis the frames carry.
    """
    if marks:
        return [(name, marks[name]) for name in ("time", "step") if name in marks]
    return [(name, at) for name in ("time", "step")]


def _last_frame(trajectory, report: AverageReport) -> int:
    """
    One past the last frame of the trajectory the snapshots may come from.

    The mirror of `_first_frame`, and carried over the same way. A range left
    open at the top is the whole run, which is what it was before there was a
    range at all.
    """
    if report.end is None:
        return len(trajectory)
    if report.end_at is None or report.source == "trajectory":
        return min(report.end, len(trajectory))

    for name, end_at in _on_axes(report.end_marks, report.end_at):
        marks = [_of(frame, name) for frame in trajectory]
        if all(mark is not None for mark in marks):
            beyond = [index for index, mark in enumerate(marks)
                      if mark > end_at]
            return beyond[0] if beyond else len(trajectory)

    fraction = report.end / max(report.series_length, 1)
    return max(int(len(trajectory) * fraction), 1)


def _spacing(values, spacing) -> int:
    """How many frames to keep between snapshots."""
    if isinstance(spacing, str):
        if spacing.strip().lower() != "auto":
            raise ValueError(f"spacing is 'auto' or a number, not {spacing!r}")
        return max(int(round(statistical_inefficiency(values))), 1)
    return max(int(spacing), 1)


def _spread(frames, distance, n: int, apart: int) -> tuple[list[int], int]:
    """
    The `n` closest frames, no two of them within `apart` of each other.

    Taken closest first, each one accepted only if it stands far enough from
    those already taken. A run too short to give `n` that way is not given a
    short list: the distance is halved and it is tried again, and what worked
    is handed back so that it can be said out loud.
    """
    order = frames[np.argsort(distance, kind="stable")]

    while True:
        chosen: list[int] = []
        for frame in order:
            if all(abs(frame - taken) >= apart for taken in chosen):
                chosen.append(int(frame))
            if len(chosen) == n:
                return chosen, apart

        if apart <= 1:
            return chosen, 1
        apart = max(apart // 2, 1)


def _available(trajectory, thermo) -> list[str]:
    """Everything this run could be averaged over, for saying what it has."""
    names = list(trajectory.available()) if trajectory is not None else []
    if thermo is not None:
        names += [name for name in thermo.available() if name not in names]
    return names


def _unit_of(thermo, name: str) -> str:
    unit_of = getattr(thermo, "unit_of", None)
    return (unit_of(name) if unit_of else "") or ""


def _x_unit(thermo, x: str) -> str:
    """The unit the frames are counted in: the run's own, or the canonical one."""
    unit = _unit_of(thermo, x) if thermo is not None else ""
    return unit or (canonical_unit("time") if x == "time" else "")


def _of(frame, name: str):
    """What a frame says it is: its step, its time, or nothing."""
    value = frame.info.get(name)
    if value is None:
        return None
    return int(value) if name == "step" else float(value)
