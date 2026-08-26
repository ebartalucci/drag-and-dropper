"""
Tests for the workflow layer: what a folder holds, and the equilibration check.

Detection is tested against folders built here rather than against the
reference data, so that what is being checked is the rule and not one code's
habits; the equilibration arithmetic is tested against runs whose answer is
known by construction - white noise settles at once, a run with a transient
does not - and then against the reference runs, which have to come out
sensible whatever code wrote them.
"""
from pathlib import Path

import numpy as np
import pytest

from d2d.analysers.equilibration import (
    equilibration,
    drift,
    equilibration_cut,
    settles,
    statistical_inefficiency,
)
from d2d.core.thermodynamics import Thermodynamics
from d2d.workflows import (
    available,
    detect,
    detect_one,
    role_files,
    run_workflow,
)

DATA = Path(__file__).parent / "data"


def folder_with(tmp_path, *names) -> Path:
    """A folder holding files of these names, and nothing in them."""
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    return tmp_path


def noise(n=4000, mean=300.0, spread=5.0, seed=0) -> np.ndarray:
    """A run that is settled from its first frame."""
    return np.random.default_rng(seed).normal(mean, spread, n)


def with_transient(n=4000, settle=800, seed=0) -> np.ndarray:
    """The same, after climbing to it: what equilibration looks like."""
    values = noise(n, seed=seed)
    climb = np.arange(n) / settle
    values[:settle] -= 100.0 * (1.0 - climb[:settle])
    return values


def run_of(values, step=10.0) -> Thermodynamics:
    return Thermodynamics(
        time=np.arange(len(values)) * step,
        temperature=values,
        potential=values / 10.0 - 500.0,
        metadata={"code": "test", "source": "made up"},
    )


# --- what a folder holds ---------------------------------------------------


def test_a_folder_says_which_code_wrote_it(tmp_path):
    found = detect_one(folder_with(tmp_path, "run-1.ener"), "thermodynamics")

    assert found.software == "cp2k"
    assert found.files["ener"].name == "run-1.ener"
    assert found.complete


@pytest.mark.parametrize("name,software", [
    ("run-1.ener", "cp2k"),
    ("log.lammps", "lammps"),
    ("energy.xvg", "gromacs"),
])
def test_each_code_is_recognised_by_what_it_leaves(tmp_path, name, software):
    found = detect_one(folder_with(tmp_path, name), "thermodynamics")

    assert found.software == software


def test_a_log_of_another_code_is_not_taken_for_lammps(tmp_path):
    """GROMACS writes md.log; only LAMMPS writes log.lammps."""
    found = detect_one(folder_with(tmp_path, "md55.log", "energy.xvg"),
                       "thermodynamics")

    assert found.software == "gromacs"


def test_a_file_recognised_by_name_beats_one_recognised_by_extension(tmp_path):
    """'ACF.dat' says more about a folder than '*.pdb' does."""
    found = detect_one(folder_with(tmp_path, "ACF.dat", "system.pdb"),
                       "structure")

    assert found.software == "bader"
    assert set(found.files) == {"acf", "topology"}


def test_an_optional_file_is_taken_when_it_is_there(tmp_path):
    without = detect_one(folder_with(tmp_path, "log.lammps"), "thermodynamics")
    assert set(without.files) == {"log"}

    with_it = detect_one(folder_with(tmp_path, "log.lammps", "thermo.out"),
                         "thermodynamics")
    assert set(with_it.files) == {"log", "thermo"}


def test_a_folder_holding_only_an_optional_file_is_not_a_candidate(tmp_path):
    """A lone .pdb does not make a folder a Bader analysis."""
    found = detect(folder_with(tmp_path, "system.pdb"), "structure")

    assert all(candidate.software != "bader" for candidate in found)


def test_the_newest_file_is_the_one_taken(tmp_path):
    import os
    import time

    folder = folder_with(tmp_path, "old-1.ener", "new-1.ener")
    old = folder / "old-1.ener"
    os.utime(old, (time.time() - 3600, time.time() - 3600))

    assert detect_one(folder, "thermodynamics").files["ener"].name == "new-1.ener"


def test_a_folder_of_several_runs_offers_each_of_them(tmp_path):
    """
    A folder need not be one run. Two '.ener' side by side are two runs, and
    a menu offering only the newer of them cannot be asked for the other.
    """
    folder = folder_with(tmp_path, "first-1.ener", "second-1.ener")
    _age(folder / "first-1.ener")

    found = [c for c in detect(folder, "thermodynamics") if c.software == "cp2k"]

    assert [c.files["ener"].name for c in found] == ["second-1.ener",
                                                     "first-1.ener"]
    # newest first, which is the one anything wanting a single run takes
    assert detect_one(folder, "thermodynamics").files["ener"].name == "second-1.ener"


def test_only_the_main_file_makes_a_run_of_its_own(tmp_path):
    """
    One candidate per file of *every* role would be their product, and a
    folder of two logs and two thermo files is not four runs. The main file -
    the first the parser requires - is what a run is counted by; the rest are
    filled with the newest match, as they always were, and `role_files` is
    what corrects that guess.
    """
    folder = folder_with(tmp_path, "log.first", "log.second",
                         "old.thermo.out", "new.thermo.out")
    _age(folder / "old.thermo.out")

    found = [c for c in detect(folder, "thermodynamics") if c.software == "lammps"]

    assert len(found) == 2
    assert {c.files["log"].name for c in found} == {"log.first", "log.second"}
    assert {c.files["thermo"].name for c in found} == {"new.thermo.out"}


def test_a_folder_of_frames_does_not_become_a_folder_of_menus(tmp_path):
    """
    '*.xyz' cannot tell a folder of several runs from a folder of one run's
    frames, so how many a parser may be offered as is capped rather than
    guessed at. The ones left out are the oldest.
    """
    folder = folder_with(tmp_path, *[f"frame_{i:03d}.xyz" for i in range(40)])

    assert len([c for c in detect(folder, "structure")
                if c.software == "xyz"]) == 25
    assert len([c for c in detect(folder, "structure", most=3)
                if c.software == "xyz"]) == 3
    assert len(role_files(folder, "xyz", "structure", "xyz")) == 40


def test_a_run_missing_its_main_file_is_still_said_to_be_missing_it(tmp_path):
    """A candidate with nothing to be the run is still one, and says so."""
    folder = folder_with(tmp_path, "system.pdb", "run-ao_matrices-1_0_1.Log")

    found = [c for c in detect(folder, "atomic_orbitals") if c.software == "cp2k"]

    assert len(found) == 1
    assert found[0].missing == ["wfn"]
    assert not found[0].complete


def _age(path: Path, seconds: int = 3600) -> None:
    """Make a file look older than the rest, so 'newest' means something."""
    import os
    import time

    when = time.time() - seconds
    os.utime(path, (when, when))


def test_the_files_a_role_was_chosen_from_are_all_offered(tmp_path):
    """
    The guess is one of several files; the others are what corrects it.

    A cp2k run writing more than one '.pdb' is read as the newest of them,
    which is a guess and sometimes the wrong one - so whoever offers a way of
    changing it has to be able to ask what else was there.
    """
    import os
    import time

    folder = folder_with(tmp_path, "wanted.pdb", "written-last.pdb", "notes.txt")
    old = folder / "wanted.pdb"
    os.utime(old, (time.time() - 3600, time.time() - 3600))

    offered = role_files(folder, "cp2k", "atomic_orbitals", "topology")

    # newest first: the first is the one the guessing takes, the rest are the
    # answer to 'no, that one'
    assert [path.name for path in offered] == ["written-last.pdb", "wanted.pdb"]


def test_a_role_no_file_here_could_play_offers_nothing(tmp_path):
    folder = folder_with(tmp_path, "notes.txt")

    assert role_files(folder, "cp2k", "thermodynamics", "ener") == []
    assert role_files(folder, "cp2k", "thermodynamics", "no-such-role") == []
    assert role_files(tmp_path / "nowhere", "cp2k", "thermodynamics", "ener") == []


def test_a_saved_run_is_offered_first_and_can_be_refused(tmp_path):
    from d2d.parsers import parse
    from d2d.writers import save

    folder = tmp_path
    (folder / "run-1.ener").write_text(
        (DATA / "cp2k" / "FAPbI3_4x4x4-pbe-npt-1.ener").read_text()
        if (DATA / "cp2k" / "FAPbI3_4x4x4-pbe-npt-1.ener").exists()
        else pytest.skip("reference data for cp2k is not available")
    )
    save(parse("cp2k", "thermodynamics", {"ener": folder / "run-1.ener"}), folder)

    preferred = detect(folder, "thermodynamics")
    assert preferred[0].saved and preferred[0].software == "d2d"

    forced = detect(folder, "thermodynamics", saved_first=False)
    assert forced[0].software == "cp2k"


def test_a_folder_with_nothing_in_it_says_so(tmp_path):
    with pytest.raises(LookupError, match="looks like a run"):
        detect_one(folder_with(tmp_path, "notes.txt"), "thermodynamics")


def test_something_that_is_not_a_folder_is_refused(tmp_path):
    with pytest.raises(NotADirectoryError):
        detect(tmp_path / "nowhere")


def test_the_patterns_come_from_the_parsers_themselves():
    """Adding a code must not mean editing the detector."""
    from d2d.parsers import file_patterns

    assert file_patterns("cp2k", "thermodynamics") == {"ener": ("*.ener",)}
    assert file_patterns("bader", "structure")["acf"] == ("ACF.dat",)


# --- the arithmetic of equilibration -----------------------------------------


def test_white_noise_is_settled_from_the_start():
    assert equilibration_cut(noise()) == 0
    assert settles(noise())


def test_a_transient_is_found_and_thrown_away():
    cut = equilibration_cut(with_transient(settle=800))

    assert 100 < cut < 1600, f"the transient was not found (cut {cut})"


def test_a_short_transient_in_a_wandering_run_is_still_cut():
    """
    The case `equilibration_cut` alone gets wrong, and 'auto' must not.

    A sharp ramp over 3% of a long run that wanders slowly costs nothing in
    independent samples to keep, so the sampling criterion keeps it - and an
    average over it is wrong all the same. 'auto' takes the later of that
    criterion and `burn_in`, which is what catches this.
    """
    rng = np.random.default_rng(4)
    n, ramp = 5000, 150
    values = 300.0 + np.cumsum(rng.normal(0, 0.15, n))       # a slow wander
    values -= values.mean() - 300.0
    values += rng.normal(0, 6.0, n)                          # frame-to-frame noise
    values[:ramp] -= 60.0 * (1.0 - np.arange(ramp) / ramp)   # a short transient

    assert equilibration_cut(values) == 0, "the premise: the criterion keeps it"

    report = equilibration(run_of(values), ["temperature"])

    assert report["temperature"].cut >= ramp


def test_what_is_left_after_the_cut_is_the_settled_part():
    values = with_transient(settle=800)
    cut = equilibration_cut(values)

    assert np.mean(values[cut:]) == pytest.approx(300.0, abs=2.0)
    assert settles(values[cut:])


def test_a_run_that_never_settles_says_so():
    climbing = np.arange(2000, dtype=float) + noise(2000, mean=0.0)

    assert not settles(climbing)


def test_independent_samples_are_counted_honestly():
    """Noise is its own sample; a smooth walk is worth far fewer."""
    assert statistical_inefficiency(noise()) == pytest.approx(1.0, abs=0.5)

    walk = np.cumsum(noise(4000, mean=0.0, spread=1.0))
    assert statistical_inefficiency(walk) > 20


def test_a_drift_is_measured_per_picosecond():
    time = np.arange(1000, dtype=float)          # fs
    values = 300.0 + 0.001 * time                # 1 K per 1000 fs

    assert drift(time, values) == pytest.approx(1.0)


def test_the_report_reads_the_run_it_was_given():
    report = equilibration(run_of(with_transient()))

    assert set(report.quantities) == {"temperature", "potential"}
    assert report["temperature"].mean == pytest.approx(300.0, abs=2.0)
    assert report["temperature"].unit == "K"
    assert report["temperature"].cut > 0
    assert report["temperature"].gaussian


def test_a_settled_run_is_called_equilibrated():
    report = equilibration(run_of(noise()))

    assert report.equilibrated
    assert "equilibrated" in report.summary()


def test_a_drifting_run_is_not():
    time = np.arange(2000, dtype=float) * 10.0
    values = 300.0 + 0.01 * time + noise(2000, mean=0.0, spread=1.0)
    report = equilibration(Thermodynamics(time=time, temperature=values))

    assert report["temperature"].drifting
    assert not report.equilibrated


def test_the_cut_can_be_said_rather_than_found():
    values = with_transient()
    report = equilibration(run_of(values), ["temperature"], cut=0.5)

    assert report["temperature"].cut == len(values) // 2


def test_the_end_of_the_range_can_be_said_as_well():
    """The average is taken over a stretch, not only from a point on."""
    values = noise(n=1000)

    report = equilibration(run_of(values), ["temperature"], cut=100, end=400)
    quantity = report["temperature"]

    assert (quantity.cut, quantity.end, quantity.n) == (100, 400, 300)
    assert quantity.frames == 1000, "how long the run is is still said"
    assert quantity.mean == pytest.approx(values[100:400].mean())


@pytest.mark.parametrize("end, stops_at", [(None, None), (0.8, 800),
                                           (-200, 800), (800, 800)])
def test_the_end_is_read_as_a_fraction_a_frame_or_a_count_back(end, stops_at):
    report = equilibration(run_of(noise(n=1000)), ["temperature"], cut=0,
                         end=end)

    assert report["temperature"].end == stops_at


def test_a_range_that_leaves_nothing_is_refused():
    with pytest.raises(ValueError, match="nothing of temperature is left"):
        equilibration(run_of(noise(n=1000)), ["temperature"], cut=600, end=400)


def test_a_quantity_the_run_does_not_hold_is_skipped():
    report = equilibration(run_of(noise()), ["temperature", "pressure"])

    assert set(report.quantities) == {"temperature"}


def test_a_run_holding_none_of_them_says_what_it_holds():
    with pytest.raises(KeyError, match="temperature"):
        equilibration(Thermodynamics(time=np.arange(10.0), volume=np.ones(10)))


# --- the workflow ----------------------------------------------------------


def test_the_workflows_are_listed_with_what_they_answer():
    assert "equilibration" in available()
    assert "settled" in available()["equilibration"]


@pytest.mark.parametrize("folder,software", [
    ("cp2k", "cp2k"), ("lammps", "lammps"), ("gromacs", "gromacs"),
])
def test_a_reference_run_is_found_and_checked(folder, software):
    """One call, one folder, whatever code wrote it."""
    where = DATA / folder
    if not where.is_dir():
        pytest.skip(f"reference data for {software} is not available")

    result = run_workflow("equilibration", where)

    assert result.software == software
    assert result.values["quantities"]["temperature"]["n"] > 0
    assert "temperature" in result.summary
    assert result.data is not None


def test_the_files_can_be_named_instead_of_found():
    from d2d.workflows import check_equilibration

    ener = DATA / "cp2k" / "FAPbI3_4x4x4-pbe-npt-1.ener"
    if not ener.exists():
        pytest.skip("reference data for cp2k is not available")

    result = check_equilibration(files={"ener": ener}, software="cp2k")
    assert result.values["quantities"]["potential"]["mean"] < 0


def test_naming_files_without_a_code_is_refused():
    from d2d.workflows import check_equilibration

    with pytest.raises(ValueError, match="what wrote these files"):
        check_equilibration(files={"ener": "run-1.ener"})


def test_a_workflow_that_does_not_exist_says_which_do():
    with pytest.raises(LookupError, match="equilibration"):
        run_workflow("guess the answer", DATA)


def test_the_workflow_draws_into_a_figure_it_is_given():
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    where = DATA / "cp2k"
    if not where.is_dir():
        pytest.skip("reference data for cp2k is not available")

    result = run_workflow("equilibration", where)
    figure = Figure()
    result.draw(figure=figure)

    assert len(figure.axes) == 4          # two quantities, series and spread
    assert figure.axes[0].get_ylabel() == "temperature (K)"


def test_it_needs_something_to_look_at():
    from d2d.workflows import check_equilibration

    with pytest.raises(ValueError, match="nothing to look at"):
        check_equilibration()
