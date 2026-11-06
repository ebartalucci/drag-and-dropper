"""
Tests for a series of runs: what was varied is found, each run becomes one
value with its error, and a kink or a convergence is said.
"""
import numpy as np
import pytest

from d2d.core.structure import Structure
from d2d.core.thermodynamics import Thermodynamics
from d2d.core.trajectory import Trajectory
from d2d.workflows.series import (
    compare_series,
    parameters_of,
    run_value,
    write_manifest,
)


@pytest.mark.parametrize("path, expected", [
    ("01.temperature300", {"temperature": 300}),
    ("01.temperature300-pw_cutoff600", {"temperature": 300, "pw_cutoff": 600}),
    ("02.structure_water", {"structure": "water"}),
    ("01.temperature300/02.pw_cutoff600", {"temperature": 300, "pw_cutoff": 600}),
    ("plain_folder", {}),
])
def test_what_was_varied_is_read_off_the_folder_names(tmp_path, path, expected):
    folder = tmp_path / path
    folder.mkdir(parents=True)
    assert parameters_of(folder) == expected


def test_the_manifest_is_believed_over_the_name(tmp_path):
    folder = tmp_path / "01.temperature300"
    folder.mkdir()
    write_manifest(folder, {"temperature": 300.5, "phase": "cubic"})
    assert parameters_of(folder) == {"temperature": 300.5, "phase": "cubic"}


def lattice_run(a, n=150, seed=0):
    rng = np.random.default_rng(seed)
    return Trajectory([Structure(species=["Pb"], positions=[[0, 0, 0]],
                                 cell=np.eye(3) * (a + rng.normal(0, 0.003)),
                                 info={"time": 10.0 * t}) for t in range(n)])


def test_a_lattice_parameter_has_a_mean_and_an_error():
    value, error, settled, unit = run_value(lattice_run(6.3), "a")
    assert value == pytest.approx(6.3, abs=0.002)
    assert 0 < error < 0.002 and unit == "Å"


def test_a_change_of_slope_is_flagged_where_it_is():
    runs = []
    for i, t in enumerate((150, 200, 250, 300, 350, 400, 450)):
        a = 6.25 + 4e-4 * min(t, 300) + 1.2e-3 * max(t - 300, 0)
        runs.append((f"T{t}", lattice_run(a, seed=i), {"temperature": t}))
    result = compare_series(runs, quantity="a")
    assert result.parameter == "temperature"
    assert list(result.x) == [150, 200, 250, 300, 350, 400, 450]
    assert result.transition["at"] == pytest.approx(300)
    assert "transition" in result.summary


def test_a_straight_line_has_no_transition():
    runs = [(f"T{t}", lattice_run(6.25 + 4e-4 * t, seed=i), {"temperature": t})
            for i, t in enumerate(range(100, 500, 50))]
    assert compare_series(runs, quantity="a").transition == {}


def test_convergence_is_where_every_value_stays_close_to_the_last():
    runs = [(f"c{c}", Thermodynamics(step=np.arange(2),
                                     potential=np.array([0.0, -100 - 5 * np.exp(-c / 100)])),
             {"cutoff": c}) for c in (200, 300, 400, 500, 600, 800, 1000)]
    result = compare_series(runs, quantity="potential", reduce="last",
                            mode="convergence", tolerance=0.02)
    assert result.converged_at == 600
    assert "from cutoff = 600" in result.summary


def test_labels_rather_than_numbers_keep_their_order(tmp_path):
    runs = [(n, lattice_run(a), {"phase": n})
            for n, a in (("cubic", 6.3), ("tetragonal", 6.25))]
    result = compare_series(runs, quantity="volume")
    assert result.x is None and result.labels == ["cubic", "tetragonal"]


def test_a_run_without_the_parameter_is_said():
    runs = [("a", lattice_run(6.3), {"temperature": 300}),
            ("b", lattice_run(6.3), {"cutoff": 400})]
    with pytest.raises(ValueError, match="share no parameter"):
        compare_series(runs, quantity="a")
