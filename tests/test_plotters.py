"""
Tests for the plotting layer.

The point of these is the same as for the parsers: one plotter has to serve
every code, so most tests run the identical call against each reference run
and check the figure describes what the parser actually read.

Nothing here opens a window: the Agg backend is forced and `plt.show` is
replaced, so the suite is safe to run over ssh or in CI.
"""
from pathlib import Path

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib", reason="plotting needs matplotlib")
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (must follow matplotlib.use)

from d2d.core.thermodynamics import Thermodynamics  # noqa: E402
from d2d.parsers import parse  # noqa: E402
from d2d.plotters import plot_thermo  # noqa: E402

DATA = Path(__file__).parent / "data"

# One reference run per code, as in test_parsers.py: {role: exact path}.
RUNS = {
    "cp2k": {"ener": DATA / "cp2k" / "FAPbI3_4x4x4-pbe-npt-1.ener"},
    "lammps": {"log": DATA / "lammps" / "log.lammps"},
    "gromacs": {"xvg": DATA / "gromacs" / "energy_md55.xvg"},
}


@pytest.fixture(autouse=True)
def no_window(monkeypatch):
    """Swallow `plt.show`, and report whether the plotter called it."""
    shown = []
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: shown.append(1))
    yield shown
    plt.close("all")


def files_of(software):
    files = RUNS[software]
    for path in files.values():
        if not path.exists():
            pytest.skip(f"reference data for {software} is not available")
    return files


def load(software):
    return parse(software, "thermodynamics", files_of(software))


@pytest.mark.parametrize("software", sorted(RUNS))
def test_the_same_call_plots_every_code(software, tmp_path):
    """`plot_thermo("potential", files, software)` works whatever wrote it."""
    files = files_of(software)
    output = tmp_path / f"{software}.png"

    figure = plot_thermo("potential", files, software, output_file=output)

    assert output.exists() and output.stat().st_size > 0
    assert len(figure.axes) == 1

    # what was drawn is what the parser read
    thermo = load(software)
    x, y = figure.axes[0].lines[0].get_data()
    assert np.allclose(x, thermo.time)
    assert np.allclose(y, thermo.potential)


@pytest.mark.parametrize("software", sorted(RUNS))
def test_axis_labels_come_from_the_data(software):
    """Labels follow the run, and always say the canonical unit."""
    thermo = load(software)
    figure = plot_thermo("potential", thermo)

    axis = figure.axes[0]
    assert axis.get_ylabel() == "Potential energy (eV)"
    assert axis.get_xlabel() == "Time (fs)"
    assert thermo.metadata["code"] in axis.get_title()


def test_a_list_of_quantities_gives_one_panel_each():
    thermo = load("lammps")
    names = ["potential", "temperature", "pressure"]

    figure = plot_thermo(names, thermo)

    assert len(figure.axes) == len(names)
    for axis, name in zip(figure.axes, names):
        assert axis.get_ylabel() == thermo.label(name)
    # one shared x axis, labelled once at the bottom
    assert figure.axes[0].get_xlabel() == ""
    assert figure.axes[-1].get_xlabel() == thermo.label("time")


def test_quantities_can_be_named_by_alias():
    thermo = load("cp2k")
    for alias in ("potential", "pe", "epot", "energy"):
        figure = plot_thermo(alias, thermo)
        assert figure.axes[0].get_ylabel() == "Potential energy (eV)"


def test_code_specific_columns_are_plottable():
    """Columns with no canonical field of their own are kept and plottable."""
    thermo = load("lammps")

    figure = plot_thermo("evdwl", thermo, x="step")

    axis = figure.axes[0]
    assert axis.get_xlabel() == "Step"
    assert np.allclose(axis.lines[0].get_xdata(), thermo.step)
    assert np.allclose(axis.lines[0].get_ydata(), thermo.get("evdwl"))


def test_files_without_a_software_are_refused():
    """The plotter parses what it is told to parse, it does not guess."""
    with pytest.raises(ValueError, match="which code"):
        plot_thermo("potential", files_of("cp2k"))


def test_options_reach_the_parser():
    """A keyword the parser understands is passed straight through."""
    files = files_of("lammps")
    figure = plot_thermo("potential", files, "lammps", convert_units=False)
    native = parse("lammps", "thermodynamics", files, convert_units=False)

    assert np.allclose(figure.axes[0].lines[0].get_ydata(), native.potential)
    assert figure.axes[0].get_ylabel() == "Potential energy (kcal/mol)"


def test_a_title_can_be_overridden():
    figure = plot_thermo("potential", files_of("cp2k"), "cp2k", title="my run")
    assert figure.axes[0].get_title() == "my run"


def test_it_shows_only_when_nothing_is_saved(no_window, tmp_path):
    thermo = load("cp2k")
    plot_thermo("potential", thermo)
    assert len(no_window) == 1, "should have shown the figure"

    plot_thermo("potential", thermo, output_file=tmp_path / "e.png")
    assert len(no_window) == 1, "should have saved instead of showing"


def test_it_draws_into_a_given_figure(no_window):
    """What an embedding window passes is what gets drawn on, and no window."""
    from matplotlib.figure import Figure

    thermo = load("cp2k")
    figure = Figure()

    returned = plot_thermo(["potential", "temperature"], thermo, figure=figure)

    assert returned is figure
    assert len(figure.axes) == 2
    assert np.allclose(figure.axes[0].lines[0].get_ydata(), thermo.potential)
    assert not no_window, "an embedded figure is shown by whoever holds it"


def test_a_given_figure_is_cleared_before_being_drawn_on():
    """Plotting twice into a panel replaces the plot, it does not stack."""
    from matplotlib.figure import Figure

    thermo = load("cp2k")
    figure = Figure()

    plot_thermo(["potential", "temperature", "kinetic"], thermo, figure=figure)
    plot_thermo("potential", thermo, figure=figure)

    assert len(figure.axes) == 1


def test_an_unknown_quantity_says_what_the_run_has():
    thermo = load("cp2k")
    with pytest.raises(KeyError, match="potential"):
        plot_thermo("bandgap", thermo)


def test_it_plots_a_hand_built_object():
    """The plotter only needs a Thermodynamics, not a file."""
    thermo = Thermodynamics(
        time=np.arange(10.0),
        potential=np.linspace(-5.0, -6.0, 10),
        metadata={"code": "TEST"},
    )
    figure = plot_thermo("potential", thermo)
    assert np.allclose(figure.axes[0].lines[0].get_ydata(), thermo.potential)
