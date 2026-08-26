"""
Analyser: volume

What an NpT box settled to, and which snapshots of the run look like it::

    report = average_volume(trajectory, thermo)
    report = closest_to_average(trajectory, thermo, n=10)
    for snapshot in report.snapshots:
        print(snapshot.frame, snapshot.volume)

It works off the core data structures and nothing else. The volume of a frame
is its cell (`Structure.volume`), and the average comes from the run's own
volume series - the Thermodynamics when it carries one, the frames themselves
when it does not, since a CP2K '.ener' has no volume column and its '.cell'
file gives the frames one instead.

Two things it takes care of, both of which change which structures come out:

* the average is taken over the equilibrated part of the run, found the same
  way `analysers.equilibration` finds it, so a box still relaxing does not drag
  the average - and `cut` says where by hand when that is wanted;
* the frames closest to that average are, left alone, consecutive: neighbours
  in an MD run have almost the same volume, so the ten best are ten views of
  one moment. They are therefore spaced by the correlation time of the volume
  itself, which is what makes them independent structures.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .equilibration import (
    averaging_end,
    burn_in,
    equilibration_cut,
    settles,
    statistical_inefficiency,
)


@dataclass
class Snapshot:
    """One frame of the run, and how far it is from the average."""

    frame: int                  # which frame of the trajectory it is
    volume: float
    difference: float           # how far from the average, in Angstrom^3
    step: int | None = None     # what the file called this frame, when it did
    time: float | None = None

    def describe(self) -> str:
        where = f"step {self.step}" if self.step is not None else ""
        return (f"frame {self.frame:<6} {self.volume:12.2f}  "
                f"({self.difference:+.2f})  {where}").rstrip()


@dataclass
class VolumeReport:
    """What the box did, and which frames look most like its average."""

    average: float = 0.0
    std: float = 0.0
    error: float = 0.0          # of the mean, counting correlated frames
    unit: str = "Angstrom^3"

    cut: int = 0                # frames of the run dropped as equilibration
    cut_at: float | None = None # where that is on the run's own axis
    end: int | None = None      # where the average stops, None for the end
    end_at: float | None = None # where that is on the run's own axis
    n: int = 0                  # frames the average was taken over
    series_length: int = 0      # frames the volume series holds altogether
    source: str = ""            # what the volume series came from
    settled: bool = True        # whether what was averaged holds still

    volumes: np.ndarray | None = None   # one per frame of the trajectory
    snapshots: list[Snapshot] = field(default_factory=list)
    spacing: int = 1            # frames kept between one snapshot and the next
    asked: int = 0              # how many snapshots were asked for
    metadata: dict = field(default_factory=dict)

    @property
    def frames(self) -> list[int]:
        """Which frames of the trajectory were chosen, closest first."""
        return [snapshot.frame for snapshot in self.snapshots]

    def summary(self) -> str:
        """The whole thing as text, for a terminal or a panel."""
        source = self.metadata.get("source", "")
        lines = [
            f"{self.metadata.get('code', '')} {source}".strip(),
            f"average volume  {self.average:.2f} +/- {self.std:.2f} {self.unit}"
            f"   (mean to within {self.error:.2f})",
            f"                over {self.n} frames after the first {self.cut}"
            + (f", up to frame {self.end}" if self.end is not None else "")
            + f", from the {self.source}",
        ]
        if not self.settled:
            lines.append(
                "                the box is still moving, so these snapshots "
                "are of a run that has not settled"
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


def average_volume(trajectory=None, thermo=None, *, cut="auto",
                   end=None) -> VolumeReport:
    """
    What the box settled to.

    Parameters
    ----------
    trajectory
        The run, whose frames carry the cell. Needed for the snapshots; the
        average alone can come from `thermo`.
    thermo
        The run's thermodynamics. Its volume series is used when it has one,
        being usually the denser of the two.
    cut
        Where equilibration ends: 'auto' (default) finds it, a fraction of the
        run (0.2), or a frame of the series it is taken over.
    end
        Where the averaging stops: None (default) is the end of the run, a
        fraction of it (0.8), or a frame of the series. Together with `cut` it
        is the range the average - and so the snapshots - come from.

    Returns
    -------
    VolumeReport, without snapshots; `closest_to_average` adds those.
    """
    series, axis, source, metadata = _series(trajectory, thermo)
    stop = averaging_end(series, end)
    start = _cut_of(series[:stop], cut)
    tail = series[start:stop]

    if not len(tail):
        raise ValueError(
            f"nothing is left of this run between a cut of {cut!r} and an end "
            f"of {end!r}: it has {len(series)} frames"
        )

    independent = max(len(tail) / statistical_inefficiency(tail), 1.0)
    return VolumeReport(
        settled=settles(tail),
        average=float(np.mean(tail)),
        std=float(np.std(tail)),
        error=float(np.std(tail)) / np.sqrt(independent),
        cut=int(start),
        cut_at=float(axis[start]) if axis is not None else None,
        end=None if stop >= len(series) else int(stop),
        end_at=(float(axis[stop - 1])
                if axis is not None and stop < len(series) else None),
        n=len(tail),
        series_length=len(series),
        source=source,
        metadata=metadata,
    )


def closest_to_average(
    trajectory,
    thermo=None,
    *,
    n: int = 10,
    cut="auto",
    end=None,
    spacing="auto",
) -> VolumeReport:
    """
    The `n` frames whose volume is closest to the average of the run.

    Parameters
    ----------
    trajectory
        The run to take the snapshots from.
    thermo
        Its thermodynamics, when there is one; see `average_volume`.
    n
        How many snapshots to pick.
    cut
        Where equilibration ends; snapshots are taken only after it.
    end
        Where the run stops counting; snapshots are taken only before it.
    spacing
        How far apart the snapshots must be, in frames: 'auto' (default) uses
        the correlation time of the volume, so that no two are views of the
        same moment; 1 allows neighbours; a number says it exactly.

    Returns
    -------
    VolumeReport, its `snapshots` closest first. When `spacing` leaves too few
    frames to choose from it is relaxed rather than the list left short, and
    what was used ends up in `spacing`.
    """
    report = average_volume(trajectory, thermo, cut=cut, end=end)
    volumes = frame_volumes(trajectory)

    first = _first_frame(trajectory, report)
    last = _last_frame(trajectory, report)
    eligible = np.arange(first, min(last, len(volumes)))
    if not len(eligible):
        raise ValueError(
            "no frame is left between the cut and the end of the range: "
            "give a smaller cut, or a later end"
        )

    apart = _spacing(volumes[first:last], spacing)
    chosen, apart = _spread(eligible, np.abs(volumes[eligible] - report.average),
                            n, apart)

    report.volumes = volumes
    report.spacing = apart
    report.asked = n
    report.snapshots = [
        Snapshot(
            frame=int(frame),
            volume=float(volumes[frame]),
            difference=float(volumes[frame] - report.average),
            step=_of(trajectory[frame], "step"),
            time=_of(trajectory[frame], "time"),
        )
        for frame in chosen
    ]
    return report


# --- the small print -------------------------------------------------------


def _series(trajectory, thermo):
    """
    The volume along the run, and where it came from.

    The thermodynamics when it holds a volume - a LAMMPS or GROMACS run does -
    and the frames themselves otherwise, which is what a CP2K run gives, its
    '.ener' having no volume column and its '.cell' file filling the frames.
    """
    if thermo is not None and thermo.has("volume"):
        axis = None
        for name in ("time", "step"):
            if thermo.has(name):
                axis = np.asarray(thermo.get(name), dtype=float)
                break
        return (np.asarray(thermo.get("volume"), dtype=float), axis,
                "thermodynamics", dict(getattr(thermo, "metadata", {})))

    if trajectory is None:
        raise ValueError(
            "there is no volume here: give a run whose frames carry a cell, "
            "or a thermodynamics holding a volume"
        )

    volumes = frame_volumes(trajectory)
    axis = np.array([_of(frame, "time") or index
                     for index, frame in enumerate(trajectory)], dtype=float)
    return volumes, axis, "trajectory", dict(getattr(trajectory, "metadata", {}))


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


def _first_frame(trajectory, report: VolumeReport) -> int:
    """
    The first frame of the trajectory the snapshots may come from.

    The cut was found on the volume series, which is not always the frames: a
    thermodynamics is usually printed more often than a trajectory. So it is
    carried over on what both of them say - the time, or the step - and only
    on the frame number when neither is there.
    """
    if report.cut_at is None or report.source == "trajectory":
        return min(report.cut, max(len(trajectory) - 1, 0))

    for name in ("time", "step"):
        marks = [_of(frame, name) for frame in trajectory]
        if all(mark is not None for mark in marks):
            after = [index for index, mark in enumerate(marks)
                     if mark >= report.cut_at]
            return after[0] if after else max(len(trajectory) - 1, 0)

    # nothing says when a frame happened: fall back on the same fraction
    fraction = report.cut / max(report.series_length or report.cut + report.n, 1)
    return int(len(trajectory) * fraction)


def _last_frame(trajectory, report: VolumeReport) -> int:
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

    for name in ("time", "step"):
        marks = [_of(frame, name) for frame in trajectory]
        if all(mark is not None for mark in marks):
            beyond = [index for index, mark in enumerate(marks)
                      if mark > report.end_at]
            return beyond[0] if beyond else len(trajectory)

    fraction = report.end / max(report.series_length, 1)
    return max(int(len(trajectory) * fraction), 1)


def _spacing(volumes, spacing) -> int:
    """How many frames to keep between snapshots."""
    if isinstance(spacing, str):
        if spacing.strip().lower() != "auto":
            raise ValueError(f"spacing is 'auto' or a number, not {spacing!r}")
        return max(int(round(statistical_inefficiency(volumes))), 1)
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


def _of(frame, name: str):
    """What a frame says it is: its step, its time, or nothing."""
    value = frame.info.get(name)
    return None if value is None else float(value) if name == "time" else int(value)
