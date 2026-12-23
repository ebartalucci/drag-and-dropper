"""
Tests for the average-volume snapshots: the analysis, the structure writers
and the workflow that ties them together.

The arithmetic is tested against runs built here, whose answer is known by
construction - a box breathing about a known volume, a box still expanding -
and then against the reference CP2K run, which has to come out sensible. The
writers are tested by reading back what they wrote: a frame written as .xyz or
.pdb and parsed again has to be the frame that went in.
"""
from pathlib import Path

import numpy as np
import pytest

from d2d.analysers.equilibration import burn_in
from d2d.analysers.volume import (
    average_volume,
    closest_to_average,
    frame_volumes,
)
from d2d.core.structure import Structure
from d2d.core.thermodynamics import Thermodynamics
from d2d.core.trajectory import Trajectory
from d2d.parsers import parse
from d2d.workflows import average_volume_snapshots, run_workflow
from d2d.writers import write_frames, write_pdb, write_xyz

DATA = Path(__file__).parent / "data"
CP2K = {"pos": DATA / "cp2k" / "FAPbI3_4x4x4-pbe-npt-pos-1.xyz",
        "cell": DATA / "cp2k" / "FAPbI3_4x4x4-pbe-npt-1.cell"}
needs_cp2k = pytest.mark.skipif(not CP2K["pos"].is_file(),
                                reason="reference data for cp2k is not available")


def breathing(n=600, volume=1000.0, spread=10.0, seed=0, ramp=0) -> Trajectory:
    """
    A run whose box breathes about `volume`, after climbing to it.

    The cell is cubic, so the volume is the cube of its side and there is
    nothing to work out by hand.
    """
    rng = np.random.default_rng(seed)
    volumes = rng.normal(volume, spread, n)
    if ramp:
        volumes[:ramp] -= 10.0 * spread * (1.0 - np.arange(ramp) / ramp)

    frames = []
    for index, value in enumerate(volumes):
        side = float(value) ** (1 / 3)
        frames.append(Structure(
            species=["Ar", "Ar"],
            positions=[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
            cell=np.diag([side, side, side]),
            info={"step": index * 5, "time": index * 5.0},
        ))
    return Trajectory(frames, {"code": "test", "source": "made up"})


def reference() -> Trajectory:
    for path in CP2K.values():
        if not path.exists():
            pytest.skip("reference data for cp2k is not available")
    return parse("cp2k", "trajectory", CP2K)


# --- the volume of a run ---------------------------------------------------


def test_the_volume_of_every_frame_comes_from_its_cell():
    run = breathing(n=10, volume=1000.0, spread=0.0)

    assert frame_volumes(run) == pytest.approx(np.full(10, 1000.0))


def test_a_run_without_a_cell_has_no_volume():
    run = Trajectory([Structure(positions=[[0.0, 0.0, 0.0]])])

    with pytest.raises(LookupError, match="no cell"):
        frame_volumes(run)


def test_the_average_is_the_average_of_the_box():
    report = average_volume(breathing(volume=1000.0, spread=10.0))

    assert report.average == pytest.approx(1000.0, abs=2.0)
    assert report.std == pytest.approx(10.0, abs=2.0)
    assert report.source == "trajectory"


def test_a_thermodynamics_holding_the_volume_is_used_for_the_average():
    """A LAMMPS or GROMACS run has it; a CP2K one has not."""
    run = breathing(volume=1000.0)
    thermo = Thermodynamics(time=np.arange(600.0) * 5.0,
                            volume=np.full(600, 900.0))

    assert average_volume(run, thermo).source == "thermodynamics"
    assert average_volume(run, thermo).average == pytest.approx(900.0)
    assert average_volume(run).source == "trajectory"


def test_the_ramp_a_box_starts_with_is_left_out_of_the_average():
    run = breathing(n=800, volume=1000.0, spread=5.0, ramp=200)

    assert average_volume(run).average == pytest.approx(1000.0, abs=3.0)
    assert average_volume(run, cut=0).average < 1000.0    # the ramp drags it


def test_a_ramp_is_found_and_a_settled_run_is_left_alone():
    assert burn_in(np.random.default_rng(0).normal(100.0, 1.0, 2000)) == 0

    ramp = np.concatenate([np.linspace(50.0, 100.0, 300),
                           np.random.default_rng(1).normal(100.0, 1.0, 1700)])
    assert burn_in(ramp) == pytest.approx(300, abs=100)


def test_the_cut_can_be_said_by_hand():
    run = breathing(n=600)

    assert average_volume(run, cut=0.5).n == 300
    assert average_volume(run, cut=100).cut == 100


def test_a_cut_that_leaves_nothing_is_refused():
    with pytest.raises(ValueError, match="nothing is left"):
        average_volume(breathing(n=100), cut=200)


def test_the_end_of_the_range_can_be_said_too():
    """A run whose tail should not count - a job killed, a restart appended."""
    run = breathing(n=600)
    volumes = frame_volumes(run)

    report = average_volume(run, cut=100, end=400)

    assert (report.cut, report.end, report.n) == (100, 400, 300)
    assert report.average == pytest.approx(volumes[100:400].mean())
    assert average_volume(run, cut=0, end=None).end is None


def test_the_snapshots_come_from_inside_the_range():
    run = breathing(n=600)

    report = closest_to_average(run, n=5, cut=100, end=400, spacing=1)

    assert report.snapshots, "a range that holds frames gives snapshots"
    assert all(100 <= snapshot.frame < 400 for snapshot in report.snapshots)


def test_a_range_that_leaves_no_frame_is_refused():
    with pytest.raises(ValueError, match="between a cut of 402 and an end"):
        closest_to_average(breathing(n=600), n=5, cut=402, end=401)


# --- choosing the snapshots ------------------------------------------------


def test_the_snapshots_are_the_frames_closest_to_the_average():
    report = closest_to_average(breathing(n=600, spread=10.0), n=5)

    assert len(report.snapshots) == 5
    for snapshot in report.snapshots:
        assert abs(snapshot.value - report.average) < 2.0
    # closest first
    differences = [abs(s.difference) for s in report.snapshots]
    assert differences == sorted(differences)


def test_the_snapshots_are_spread_out_rather_than_neighbours():
    """Ten views of one moment are not ten structures."""
    report = closest_to_average(breathing(n=2000, spread=10.0), n=8)

    chosen = sorted(report.frames)
    gaps = np.diff(chosen)
    assert (gaps >= report.spacing).all(), f"{chosen} are not {report.spacing} apart"


def test_the_spacing_can_be_turned_off():
    report = closest_to_average(breathing(n=600), n=5, spacing=1)

    assert report.spacing == 1
    assert len(report.snapshots) == 5


def test_the_spacing_is_relaxed_rather_than_the_list_left_short():
    """A short run still gives the number of snapshots that was asked for."""
    report = closest_to_average(breathing(n=60), n=10, spacing=25)

    assert len(report.snapshots) == 10
    assert report.spacing < 25


def test_the_snapshots_come_from_after_the_ramp():
    report = closest_to_average(breathing(n=800, spread=5.0, ramp=200), n=6)

    assert min(report.frames) >= report.cut
    assert min(report.frames) > 100


def test_a_snapshot_says_which_frame_of_the_run_it_is():
    report = closest_to_average(breathing(n=600), n=3)
    snapshot = report.snapshots[0]

    assert snapshot.step == snapshot.frame * 5
    assert snapshot.time == pytest.approx(snapshot.frame * 5.0)


# --- writing them out ------------------------------------------------------


def test_a_frame_written_as_xyz_reads_back_the_same(tmp_path):
    frame = breathing(n=3)[0]
    path = write_xyz(frame, tmp_path / "one.xyz")

    back = parse("xyz", "structure", {"xyz": path})
    assert back.species == frame.species
    assert np.allclose(back.positions, frame.positions)
    assert np.allclose(back.cell, frame.cell)


def test_a_frame_written_as_pdb_reads_back_the_same(tmp_path):
    frame = breathing(n=3)[0]
    path = write_pdb(frame, tmp_path / "one.pdb")

    back = parse("pdb", "structure", {"pdb": path})
    assert back.species == frame.species
    assert np.allclose(back.positions, frame.positions, atol=1e-3)
    assert np.allclose(back.cell, frame.cell, atol=1e-3)


def test_frames_are_named_after_the_frame_they_came_from(tmp_path):
    frames = list(breathing(n=5))[:3]
    written = write_frames(frames, tmp_path / "avgvol", indices=[7, 512, 1204])

    assert [path.name for path in written] == [
        "avgvol_frame0007.xyz", "avgvol_frame0512.xyz", "avgvol_frame1204.xyz",
    ]


def test_they_can_go_in_one_file_instead(tmp_path):
    frames = list(breathing(n=5))[:3]

    together = write_frames(frames, tmp_path / "all", indices=[1, 2, 3],
                            one_file=True)
    assert len(together) == 1
    assert len(parse("xyz", "trajectory", {"xyz": together[0]})) == 3

    as_pdb = write_frames(frames, tmp_path / "all", format="pdb",
                          indices=[1, 2, 3], one_file=True)
    assert "MODEL" in as_pdb[0].read_text()
    assert len(parse("pdb", "trajectory", {"pdb": as_pdb[0]})) == 3


def test_a_format_nothing_writes_is_refused(tmp_path):
    with pytest.raises(ValueError, match="xyz or pdb"):
        write_frames(list(breathing(n=2)), tmp_path / "x", format="cif")


def test_the_bonds_of_a_structure_survive_a_pdb(tmp_path):
    frame = Structure(species=["O", "H", "H"],
                      positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                      bonds=[[0, 1], [0, 2]])
    path = write_pdb(frame, tmp_path / "water.pdb")

    back = parse("pdb", "structure", {"pdb": path})
    assert back.bonds is not None
    assert {tuple(sorted(bond)) for bond in back.bonds} == {(0, 1), (0, 2)}


def test_the_format_follows_the_name(tmp_path):
    from d2d.writers import save

    frame = breathing(n=2)[0]
    assert save(frame, tmp_path / "a.xyz").read_text().startswith("2")
    assert "CRYST1" in save(frame, tmp_path / "a.pdb").read_text()
    assert save(frame, tmp_path / "a").suffix == ".npz"


# --- the workflow ----------------------------------------------------------


@needs_cp2k
def test_the_workflow_finds_the_run_and_returns_the_frames():
    result = run_workflow("snapshots", DATA / "cp2k", n=4)

    assert len(result.frames) == 4
    assert all(isinstance(frame, Structure) for frame in result.frames)
    assert result.values["average"] > 0
    assert len(result.values["frames"]) == 4
    assert "average volume" in result.summary


@needs_cp2k
def test_the_workflow_reads_both_runs_of_the_folder():
    """The trajectory for the frames, the thermodynamics when there is one."""
    result = run_workflow("snapshots", DATA / "cp2k", n=2)

    assert result.runs["trajectory"] is not None
    assert result.runs["thermodynamics"] is not None


def test_the_frames_are_the_ones_the_report_names():
    run = reference()
    result = average_volume_snapshots(trajectory=run, n=3)

    for frame, number in zip(result.frames, result.values["frames"]):
        assert frame is run[number]


@needs_cp2k
def test_the_workflow_writes_them_where_it_is_told(tmp_path):
    result = run_workflow("snapshots", DATA / "cp2k", n=3)

    written = result.save(tmp_path / "avgvol", format="xyz")
    assert len(written) == 3
    for path, number in zip(written, result.values["frames"]):
        assert str(number) in path.name
        assert path.exists()


@needs_cp2k
def test_nothing_is_written_until_it_is_asked_for(tmp_path):
    run_workflow("snapshots", DATA / "cp2k", n=3)

    assert not list(tmp_path.iterdir())


@needs_cp2k
def test_the_files_can_be_named_instead_of_found():
    result = average_volume_snapshots(
        files={"trajectory": CP2K}, software={"trajectory": "cp2k"}, n=2,
    )

    assert len(result.frames) == 2
    assert result.runs["thermodynamics"] is None    # none was given


def test_a_run_already_parsed_is_taken_as_it_is():
    result = average_volume_snapshots(trajectory=breathing(n=400), n=3)

    assert len(result.frames) == 3
    assert result.values["source"] == "trajectory"


@needs_cp2k
def test_the_workflow_draws_into_a_figure_it_is_given():
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    result = run_workflow("snapshots", DATA / "cp2k", n=3)
    figure = Figure()
    result.draw(figure=figure)

    assert len(figure.axes) == 2
    assert figure.axes[0].get_xlabel() == "frame"


def test_frames_that_carry_only_a_step_are_cut_where_the_thermo_was():
    """
    A LAMMPS log prints the time and the step, a dcd frame only the step: the
    cut, placed on the log's time, must land on the frame of the same step -
    not on the frame whose step number equals that time.
    """
    from d2d.analysers.volume import closest_to_average
    from d2d.core.structure import Structure
    from d2d.core.thermodynamics import Thermodynamics
    from d2d.core.trajectory import Trajectory

    steps = np.arange(0, 1000, 10)                   # 2 fs a step
    volume = 1000 + np.r_[np.linspace(-50, 0, 30),
                          np.random.default_rng(0).normal(0, 1, 70)]
    thermo = Thermodynamics(step=steps, time=steps * 2.0, volume=volume)
    frames = Trajectory([Structure(species=["H"], positions=[[0, 0, 0]],
                                   cell=np.eye(3) * np.cbrt(v), pbc=True,
                                   info={"step": int(s)})
                         for s, v in zip(steps, volume)], {})

    report = closest_to_average(frames, thermo, cut=40, n=3)
    assert report.cut_marks == {"time": 800.0, "step": 400.0}
    assert min(snapshot.frame for snapshot in report.snapshots) >= 40
    assert min(snapshot.frame for snapshot in report.snapshots) < 80
