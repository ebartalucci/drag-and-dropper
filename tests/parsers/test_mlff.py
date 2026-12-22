"""
MACE extended xyz and DeePMD npy sets: read, written, and read back the same.

The labels are what a potential is trained on, so what matters is that
nothing moves on the way through: energies, forces, the stress and its sign,
and the order of the atoms.
"""
from pathlib import Path

import numpy as np
import pytest

from d2d.core.structure import Structure
from d2d.core.trajectory import Trajectory
from d2d.parsers import parse
from d2d.parsers.mlff import EV_PER_A3_IN_GPA, stress_tensor
from d2d.writers import save, write_deepmd, write_mace
from d2d.workflows.detect import detect_one


def frames(n=4, seed=0):
    rng = np.random.default_rng(seed)
    species = ["Pb", "I", "I", "I", "N", "H"]
    out = []
    for i in range(n):
        cell = np.diag([6.3, 6.4, 12.9]) + 0.05 * rng.standard_normal((3, 3))
        stress = rng.standard_normal((3, 3)) * 0.3
        out.append(Structure(
            species=list(species),
            positions=rng.random((6, 3)) * 6.0,
            cell=cell, pbc=(True, True, True),
            energy=-123.4 - 0.01 * i,
            forces=rng.standard_normal((6, 3)),
            stress=(stress + stress.T) / 2,          # GPa, symmetric
            info={"time_fs": 0.5 * i, "system": "MAPbI3"},
        ))
    return Trajectory(out)


def same(a, b, stress=True):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x.species == y.species
        np.testing.assert_allclose(x.positions, y.positions, atol=1e-9)
        np.testing.assert_allclose(x.cell, y.cell, atol=1e-9)
        assert x.energy == pytest.approx(y.energy, abs=1e-8)
        np.testing.assert_allclose(x.forces, y.forces, atol=1e-9)
        if stress:
            np.testing.assert_allclose(x.stress, y.stress, atol=1e-8)


# --- MACE ----------------------------------------------------------------------


def test_mace_round_trip(tmp_path):
    run = frames()
    path = write_mace(run, tmp_path / "train.xyz")
    back = parse("mace", "trajectory", {"xyz": path})
    same(run, back)
    assert back.metadata["labels"] == "REF_"
    assert back[1].info["time_fs"] == 0.5 and back[1].info["system"] == "MAPbI3"


def test_mace_header_is_what_mace_reads(tmp_path):
    path = write_mace(frames(1), tmp_path / "train.xyz", info={"config_type": "aimd"})
    header = path.read_text().splitlines()[1]
    for key in ("Lattice=", "Properties=species:S:1:pos:R:3:REF_forces:R:3",
                "REF_energy=", "REF_stress=", "config_type=aimd", 'pbc="T T T"'):
        assert key in header


def test_the_stress_is_written_in_eV_per_A3_with_its_sign(tmp_path):
    run = frames(1)
    path = write_mace(run, tmp_path / "train.xyz")
    header = path.read_text().splitlines()[1]
    written = header.split('REF_stress="')[1].split('"')[0]
    np.testing.assert_allclose(stress_tensor(written) * EV_PER_A3_IN_GPA,
                               run[0].stress, atol=1e-8)


def test_ase_json_and_voigt_stresses_are_read():
    full = np.array([[1, 6, 5], [6, 2, 4], [5, 4, 3]], dtype=float)
    assert np.array_equal(stress_tensor("_JSON [[1, 6, 5], [6, 2, 4], [5, 4, 3]]"), full)
    assert np.array_equal(stress_tensor("1 2 3 4 5 6"), full)
    assert np.array_equal(stress_tensor(full.ravel()), full)
    with pytest.raises(ValueError):
        stress_tensor("1 2 3")


def test_predictions_and_references_in_one_file_are_both_kept(tmp_path):
    run = frames(2)
    path = write_mace(run, tmp_path / "test_eval.xyz")
    # a file mace_eval_configs writes holds MACE_* next to the REF_* labels
    text = path.read_text().replace("REF_energy=", "MACE_energy=0.0 REF_energy=")
    path.write_text(text)

    ref = parse("mace", "trajectory", {"xyz": path})
    assert ref.metadata["labels"] == "REF_"
    assert ref[0].energy == pytest.approx(run[0].energy)
    assert ref[0].info["MACE_energy"] == 0.0

    pred = parse("mace", "trajectory", {"xyz": path}, labels="MACE_")
    assert pred[0].energy == 0.0


def test_plain_energy_and_forces_are_read_without_a_prefix(tmp_path):
    path = tmp_path / "plain.extxyz"
    path.write_text(
        '2\nLattice="5 0 0 0 5 0 0 0 5" Properties=species:S:1:pos:R:3:forces:R:3 '
        'energy=-1.5 pbc="T T T"\n'
        "H 0 0 0 0.1 0 0\nH 0 0 0.74 -0.1 0 0\n")
    run = parse("mace", "trajectory", {"xyz": path})
    assert run.metadata["labels"] == ""
    assert run[0].energy == -1.5
    assert run[0].forces[0, 0] == pytest.approx(0.1)


def test_frames_without_labels_are_refused_unless_asked(tmp_path):
    run = frames(2)
    run[1].forces = None
    with pytest.raises(ValueError, match="frame 1 has no forces"):
        write_mace(run, tmp_path / "train.xyz")
    write_mace(run, tmp_path / "train.xyz", require=False)


def test_append_adds_frames(tmp_path):
    path = tmp_path / "train.xyz"
    write_mace(frames(2, seed=1), path)
    write_mace(frames(3, seed=2), path, append=True)
    assert len(parse("mace", "trajectory", {"xyz": path})) == 5


# --- DeePMD --------------------------------------------------------------------


def test_deepmd_round_trip(tmp_path):
    run = frames()
    folder = write_deepmd(run, tmp_path / "sys", type_map=["H", "I", "N", "Pb"])
    back = parse("deepmd", "trajectory", {"types": folder / "type.raw"})
    same(run, back)


def test_deepmd_layout_and_virial_sign(tmp_path):
    run = frames(3)
    folder = write_deepmd(run, tmp_path / "sys", type_map=["H", "I", "N", "Pb"],
                          set_size=2)
    assert (folder / "type_map.raw").read_text().split() == ["H", "I", "N", "Pb"]
    assert np.loadtxt(folder / "type.raw", dtype=int).tolist() == [3, 1, 1, 1, 2, 0]
    assert sorted(p.name for p in folder.glob("set.*")) == ["set.000", "set.001"]

    virial = np.load(folder / "set.000" / "virial.npy")[0].reshape(3, 3)
    volume = abs(np.linalg.det(run[0].cell))
    np.testing.assert_allclose(virial, -volume * run[0].stress / EV_PER_A3_IN_GPA)


def test_one_deepmd_system_is_one_composition(tmp_path):
    run = frames(2)
    run[1].species = ["Pb", "Br", "Br", "Br", "N", "H"]
    with pytest.raises(ValueError, match="one composition"):
        write_deepmd(run, tmp_path / "sys")


def test_a_type_map_missing_an_element_is_refused(tmp_path):
    with pytest.raises(ValueError, match="type_map has no"):
        write_deepmd(frames(1), tmp_path / "sys", type_map=["Pb", "I"])


def test_deepmd_does_not_write_over_a_system(tmp_path):
    write_deepmd(frames(1), tmp_path / "sys")
    with pytest.raises(FileExistsError):
        write_deepmd(frames(1), tmp_path / "sys")


def test_save_writes_training_sets_when_asked(tmp_path):
    run = frames(2)
    save(run, tmp_path / "train.xyz", format="mace")
    save(run, tmp_path / "dp", format="deepmd")
    same(run, parse("mace", "trajectory", {"xyz": tmp_path / "train.xyz"}))
    same(run, parse("deepmd", "trajectory", {"types": tmp_path / "dp" / "type.raw"}))


def test_a_deepmd_folder_is_detected(tmp_path):
    folder = write_deepmd(frames(2), tmp_path / "sys")
    found = detect_one(folder, "trajectory")
    assert found.software == "deepmd"
    assert len(found.load()) == 2


def test_mace_to_deepmd_keeps_every_label(tmp_path):
    run = frames()
    xyz = write_mace(run, tmp_path / "train.xyz")
    folder = write_deepmd(parse("mace", "trajectory", {"xyz": xyz}),
                          tmp_path / "sys")
    same(run, parse("deepmd", "trajectory", {"types": folder / "type.raw"}))


# --- a real training set, where there is one -----------------------------------

REAL = Path("/share/lcbcsrv9/lcbcdata/bartaluc/Projects/CISS_MLFF/01.data/"
            "refined_2dcpdat/data")


@pytest.mark.skipif(not (REAL / "train.xyz").is_file(), reason="no CISS_MLFF data here")
def test_a_real_training_set_converts_as_its_own_converter_did(tmp_path):
    run = parse("mace", "trajectory", {"xyz": REAL / "train.xyz"}, stop=60)
    traj = run[0].info["traj"]
    part = [f for f in run if f.info["traj"] == traj]
    reference = REAL / "dp" / run[0].info["split"] / traj
    type_map = (reference / "type_map.raw").read_text().split()

    folder = write_deepmd(part, tmp_path / "sys", type_map=type_map)
    for name in ("coord", "box", "energy", "force", "virial"):
        ours = np.load(folder / "set.000" / f"{name}.npy")
        theirs = np.load(reference / "set.000" / f"{name}.npy")[:len(ours)]
        np.testing.assert_allclose(ours, theirs, atol=1e-7)
