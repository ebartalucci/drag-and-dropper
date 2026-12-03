"""ASE Atoms in and out of the core data structures, and the files ASE reads."""
import numpy as np
import pytest

ase = pytest.importorskip("ase")
from ase import Atoms  # noqa: E402
from ase.calculators.singlepoint import SinglePointCalculator  # noqa: E402
from ase.io import write  # noqa: E402

from d2d.analysers.octahedra import framework_descriptors  # noqa: E402
from d2d.core.structure import Structure  # noqa: E402
from d2d.core.trajectory import Trajectory  # noqa: E402
from d2d.parsers import parse  # noqa: E402
from d2d.parsers.ase_io import EV_PER_A3_IN_GPA, read_ase  # noqa: E402


def cubic(shift=0.0):
    a = 6.3
    atoms = Atoms("PbI3Cs", positions=[[0, 0, 0], [a / 2 + shift, 0, 0], [0, a / 2, 0],
                                        [0, 0, a / 2], [a / 2] * 3],
                  cell=np.eye(3) * a, pbc=True)
    atoms.info["time"] = 10.0
    return atoms


def test_an_atoms_becomes_a_structure_with_what_its_calculator_holds():
    atoms = cubic()
    atoms.calc = SinglePointCalculator(atoms, energy=-1.5, forces=np.ones((5, 3)),
                                       stress=[1, 2, 3, 0.1, 0.2, 0.3])
    s = Structure.from_ase(atoms)
    assert s.species == ["Pb", "I", "I", "I", "Cs"] and s.pbc == (True,) * 3
    assert np.allclose(s.cell, atoms.cell) and np.allclose(s.positions, atoms.positions)
    assert s.energy == -1.5 and np.allclose(s.forces, 1)
    assert np.allclose(s.stress[0, 1], 0.3 * EV_PER_A3_IN_GPA)
    assert s.info["time"] == 10.0


def test_a_traj_file_reads_back_as_a_trajectory(tmp_path):
    path = tmp_path / "md.traj"
    write(path, [cubic(0.05 * k) for k in range(4)])
    run = read_ase(path)
    assert isinstance(run, Trajectory) and run.n_frames == 4
    assert np.allclose(run.positions[2, 1, 0], 6.3 / 2 + 0.1)
    assert read_ase(path, step=2).n_frames == 2
    same = parse("ase", "trajectory", {"file": path})
    assert np.allclose(same.positions, run.positions)
    found = framework_descriptors(run)
    assert np.allclose(found.time, 10.0)                  # info['time'] reaches the series
    assert len(found.series()["delta_beta"]) == 4


def test_a_list_of_atoms_is_a_trajectory():
    assert Trajectory.from_ase([cubic(), cubic()]).n_frames == 2
