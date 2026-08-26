"""
Workflow: snapshots at the average value

An NpT box breathes about a volume; the structures worth carrying into the
next calculation are the ones sitting at it. Point this at the folder a run is
in and it gives them::

    result = average_volume_snapshots("runs/npt", n=10)
    print(result.summary)
    result.frames                      # the Structures themselves
    result.save("snapshots", format="xyz")   # snapshots_frame0512.xyz, ...

It reads the trajectory and, when there is one, the thermodynamics: the volume
of a frame is its own cell, and the average comes from whichever of the two
carries the volume series - a CP2K '.ener' has no volume column and its
'.cell' file gives the frames one, a LAMMPS or GROMACS run has both.

The volume is only the default. `quantity=` takes any series the run carries -
the potential energy, the temperature - and the snapshots are then the frames
at its average; `x=` says what they are drawn along, the frame number unless
the run says its step or its time::

    average_volume_snapshots("runs/npt", quantity="potential", x="time")

The average is taken over the equilibrated part of the run, and `cut` says
where by hand when that is wanted. The frames are spaced by the correlation
time of the series, so that ten snapshots are ten different structures rather
than ten views of one moment; `spacing=1` turns that off.

Nothing is written unless it is asked for: the frames come back first, and
`result.save(...)` puts them where they should go.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..analysers.volume import closest_to_average
from ..writers.structures import write_frames
from .base_workflow import Result


@dataclass
class SnapshotResult(Result):
    """A Result that also holds the structures it picked out."""

    frames: list = field(default_factory=list)   # the Structures themselves
    report: object = None                        # the AverageReport behind them


def average_volume_snapshots(
    folder=None,
    *,
    files: dict | None = None,
    software=None,
    trajectory=None,
    thermodynamics=None,
    quantity: str = "volume",
    x: str = "frame",
    n: int = 10,
    cut="auto",
    end=None,
    spacing="auto",
    force_parse: bool = False,
    output_file=None,
    save_as=None,
    name: str | None = None,
    format: str = "xyz",
    one_file: bool = False,
    **options,
):
    """
    Find what an NpT run settled about and the frames that match it.

    Parameters
    ----------
    folder
        Where the run is; the trajectory and the thermodynamics in it are
        found on their own.
    files, software
        The files and what wrote them, when they are not to be guessed:
        ``files={"trajectory": {"pos": ..., "cell": ...}}``.
    trajectory, thermodynamics
        Runs already parsed, when the reading is done elsewhere.
    quantity
        What the snapshots are taken at the average of: the volume by default,
        or any series the run carries ('potential', 'temperature', ...).
    x
        What the run is drawn along: 'frame' by default, 'step' or 'time' when
        the frames say theirs. It changes no number, only the picture.
    n
        How many snapshots to pick.
    cut, end
        The range the average - and so the snapshots - come from: where
        equilibration ends ('auto', a fraction, or a frame number) and where
        the run stops counting (None for its end, a fraction, or a frame).
    spacing
        How far apart the snapshots must be, in frames: 'auto' uses the
        correlation time of the series, 1 allows neighbours.
    force_parse
        Read the code's own files even when a saved run is there.
    output_file
        Save the picture here (png/pdf/svg).
    save_as
        Write the snapshots out straight away, to this name; the same as
        calling `result.save(...)` afterwards.
    name, format, one_file
        How they are written: the base name, 'xyz' or 'pdb', and whether they
        go in one file or one each.

    Returns
    -------
    A `Result` whose `.frames` are the snapshots, `.save(...)` writes them,
    `.summary` says it in words and `.draw(figure)` draws it.
    """
    from .base_workflow import WORKFLOWS, read_runs

    if trajectory is None:
        read = read_runs(WORKFLOWS["snapshots"], folder, files, software,
                         force_parse, **options)
        runs = read["runs"]
        trajectory = runs["trajectory"]
        thermodynamics = thermodynamics or runs.get("thermodynamics")
        where, codes = read["files"], read["software"]
    else:
        where = {"trajectory": {}}
        codes = {"trajectory": _code_of(trajectory)}

    report = closest_to_average(trajectory, thermodynamics, quantity=quantity,
                                x=x, n=n, cut=cut, end=end, spacing=spacing)
    frames = [trajectory[snapshot.frame] for snapshot in report.snapshots]
    numbers = [snapshot.frame for snapshot in report.snapshots]

    def draw(figure=None, **drawing):
        from ..plotters.volume import plot_volume

        return plot_volume(report, trajectory, figure=figure, **drawing)

    def save(path, *, format=format, one_file=one_file, name=name):
        """Write the snapshots out, and say which files were written."""
        return write_frames(frames, path, format=format, indices=numbers,
                            one_file=one_file, name=name)

    if output_file:
        draw(output_file=output_file)
    if save_as:
        save(save_as)

    return SnapshotResult(
        workflow="snapshots",
        data=trajectory,
        summary=report.summary(),
        values=_numbers(report),
        draw=draw,
        save=save,
        files={role: path for structure in where.values()
               for role, path in structure.items()},
        software=codes.get("trajectory", ""),
        runs={"trajectory": trajectory, "thermodynamics": thermodynamics},
        # what this workflow is for: the structures themselves, before
        # anything has been written anywhere
        frames=frames,
        report=report,
    )


def _numbers(report) -> dict:
    """The report as plain numbers, for whatever wants them rather than words."""
    return {
        "quantity": report.quantity,
        "average": report.average,
        "std": report.std,
        "error": report.error,
        "unit": report.unit,
        "cut": report.cut,
        "end": report.end,
        "n_averaged": report.n,
        "source": report.source,
        "spacing": report.spacing,
        "frames": [snapshot.frame for snapshot in report.snapshots],
        "values": [snapshot.value for snapshot in report.snapshots],
        "steps": [snapshot.step for snapshot in report.snapshots],
    }


def _code_of(run) -> str:
    return getattr(run, "metadata", {}).get("code", "")
