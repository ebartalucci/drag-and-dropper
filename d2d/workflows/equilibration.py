"""
Workflow: check equilibration

Point it at the folder a run is in and it says whether the run has settled::

    result = check_equilibration("runs/npt")
    print(result.summary)

It finds the files itself (see detect), reads them, looks at the temperature
and the potential energy, and gives back both the verdict and the picture that
goes with it. When the guessing gets it wrong, or there is nothing to guess
from, the files can be named instead::

    check_equilibration(files={"ener": "run-1.ener"}, software="cp2k")

A run this library has already parsed and saved is used in preference to the
files it came from, since it holds the same thing and loads in a moment.
`force_parse=True` ignores it and reads the code's own files again, which is
what to do when the run has grown since it was saved.
"""
from __future__ import annotations

from pathlib import Path

from ..analysers.equilibration import equilibration

QUANTITIES = ("temperature", "potential")


def check_equilibration(
    folder=None,
    *,
    files: dict | None = None,
    software: str | None = None,
    data=None,
    quantities=QUANTITIES,
    x: str = "time",
    cut="auto",
    end=None,
    force_parse: bool = False,
    output_file=None,
    **options,
):
    """
    Say whether a run has settled, and draw it.

    Parameters
    ----------
    folder
        Where the run is; its files are worked out. Left out when `files` or
        `data` says what to look at.
    files, software
        The files and what wrote them, when they are not to be guessed.
    data
        A Thermodynamics already parsed, when the reading is done elsewhere.
    quantities
        What to look at; the temperature and the potential energy by default.
    x
        What the run is measured along, 'time' by default.
    cut, end
        The range the average is taken over: where equilibration ends
        ('auto', a fraction, or a frame number) and where the run stops
        counting (None for its end, a fraction, or a frame number).
    force_parse
        Read the code's own files even when a saved run is there. What to use
        when the run has grown since it was saved.
    output_file
        Save the picture here (png/pdf/svg); nothing is drawn when left out
        and nothing asks for the figure.
    **options
        Passed on to `parse`, e.g. ``convert_units=False``.

    Returns
    -------
    A `Result`: `.summary` says it in words, `.values` holds the numbers,
    `.draw(figure)` puts the picture in a figure, and `.data` is the run.
    """
    from .base_workflow import Result          # its registry imports this file

    thermo, files, software = _run_to_look_at(
        folder, files, software, data, force_parse, options
    )
    report = equilibration(thermo, quantities, x=x, cut=cut, end=end)

    def draw(figure=None, **drawing):
        from ..plotters.equilibration import plot_equilibration

        return plot_equilibration(report, thermo, figure=figure, **drawing)

    if output_file:
        draw(output_file=output_file)

    return Result(
        workflow="equilibration",
        data=thermo,
        summary=report.summary(),
        values=_numbers(report),
        draw=draw,
        files=files,
        software=software,
    )


def _run_to_look_at(folder, files, software, data, force_parse, options):
    """
    The run to look at: the one given, the files named, or what a folder holds.

    Returns it along with where it came from, which the window shows and a
    script prints, so that a guess is never silent.
    """
    from .base_workflow import WORKFLOWS, read_runs

    if data is not None:
        return data, {}, getattr(data, "metadata", {}).get("code", "")

    if files and software is None:
        raise ValueError(
            "say what wrote these files, e.g. "
            "check_equilibration(files={'ener': 'run-1.ener'}, "
            "software='cp2k'), or give a folder to look in"
        )
    if not files and folder is None:
        raise ValueError(
            "there is nothing to look at: give a folder, the files "
            "themselves, or a run already parsed"
        )

    read = read_runs(WORKFLOWS["equilibration"], folder, files, software,
                     force_parse, **options)
    return (read["runs"]["thermodynamics"],
            read["files"].get("thermodynamics", {}),
            read["software"].get("thermodynamics", ""))


def _numbers(report) -> dict:
    """The report as plain numbers, for whatever wants them rather than words."""
    return {
        "equilibrated": report.equilibrated,
        "quantities": {
            quantity.name: {
                "mean": quantity.mean,
                "std": quantity.std,
                "error": quantity.error,
                "drift_per_ps": quantity.drift,
                "cut": quantity.cut,
                "cut_at": quantity.cut_at,
                "end": quantity.end,
                "n": quantity.n,
                "independent": quantity.independent,
                "skew": quantity.skew,
                "kurtosis": quantity.kurtosis,
                "settled": quantity.settled,
                "drifting": quantity.drifting,
                "gaussian": quantity.gaussian,
                "unit": quantity.unit,
            }
            for quantity in report
        },
    }
