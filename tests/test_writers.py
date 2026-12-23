"""
Tests for the writing layer and the reader that takes its files back.

The point of a saved file is that nothing is lost: what comes back has to be
the structure that went in, field for field, so most of these are round trips.
They run on the reference data where it is there, and on structures built here
where it is not, so the suite says something on any machine.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from d2d.core.atomic_orbitals import AtomicOrbitals
from d2d.core.structure import Structure
from d2d.core.thermodynamics import Thermodynamics
from d2d.core.trajectory import Trajectory
from d2d.parsers import parse
from d2d.parsers.saved import read_saved
from d2d.writers import available, kind_of, save, write

DATA = Path(__file__).parent / "data"

RUNS = {
    "thermodynamics": ("cp2k", {"ener": DATA / "cp2k" / "FAPbI3_4x4x4-pbe-npt-1.ener"}),
    "structure": ("mol2", {"mol2": DATA / "mol2" / "benzene_water.mol2"}),
    "trajectory": ("mol2", {"mol2": DATA / "mol2" / "benzene_water.mol2"}),
}


def reference(kind: str):
    """One parsed reference run, skipping where its files are not there."""
    software, files = RUNS[kind]
    for path in files.values():
        if not path.exists():
            pytest.skip(f"reference data for {software} is not available")
    return parse(software, kind, files)


def water() -> Structure:
    """A structure holding one of everything a Structure can hold."""
    return Structure(
        species=["O", "H", "H"],
        positions=[[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.76, 0.59, 0.0]],
        labels=["OW", "HW1", "HW2"],
        cell=np.diag([10.0, 10.0, 10.0]),
        pbc=True,
        charge=-1.0,
        multiplicity=2,
        space_group="P1",
        energy=-76.4,
        forces=np.zeros((3, 3)),
        bonds=[[0, 1], [0, 2]],
        bond_orders=["1", "1"],
        arrays={"charge": np.array([-0.8, 0.4, 0.4]),
                "residue_name": np.array(["SOL", "SOL", "SOL"])},
        info={"step": 7, "time": 3.5, "comment": "a frame"},
        metadata={"source": "water.xyz", "code": "test"},
    )


def orbitals() -> AtomicOrbitals:
    return AtomicOrbitals(
        coefficients=[[[1.0, 0.0], [0.0, 2.0]]],
        eigenvalues=[[-10.0, 1.0]],
        occupations=[[2.0, 0.0]],
        ao_atom=[0, 1],
        ao_label=["2s", "2s"],
        ao_species=["C", "H"],
        structure=water(),
        info={"n_electron": [2]},
        metadata={"source": "run-RESTART.wfn", "code": "CP2K"},
    )


def same_structure(back: Structure, first: Structure) -> None:
    """Everything a Structure holds, compared the way each part has to be."""
    assert back.species == first.species
    assert back.labels == first.labels
    assert np.allclose(back.positions, first.positions)
    assert (back.cell is None) == (first.cell is None)
    if first.cell is not None:
        assert np.allclose(back.cell, first.cell)
    assert back.pbc == first.pbc
    assert back.charge == first.charge
    assert back.multiplicity == first.multiplicity
    assert back.space_group == first.space_group
    assert back.energy == first.energy
    assert (back.forces is None) == (first.forces is None)
    assert back.bond_orders == first.bond_orders
    if first.bonds is not None:
        assert np.array_equal(back.bonds, first.bonds)
    assert set(back.arrays) == set(first.arrays)
    for name, values in first.arrays.items():
        assert np.array_equal(back.arrays[name], values), name
    assert back.info == first.info
    assert back.metadata == first.metadata


# --- what the format is ----------------------------------------------------


def test_a_saved_file_says_what_it_holds(tmp_path):
    path = save(water(), tmp_path / "water")
    held = read_saved(path)

    assert held["header"]["format"] == "d2d"
    assert held["header"]["structure"] == "structure"
    assert held["header"]["version"] >= 1
    assert held["metadata"]["source"] == "water.xyz"


def test_it_is_a_plain_numpy_archive(tmp_path):
    """Nothing but numpy is needed to look inside one."""
    path = save(water(), tmp_path / "water")

    with np.load(path) as archive:
        assert "positions" in archive.files
        assert "arrays/charge" in archive.files
        assert archive["positions"].shape == (3, 3)
        assert json.loads(str(archive["__d2d__"]))["structure"] == "structure"


def test_the_suffix_is_added_when_a_name_has_none(tmp_path):
    assert save(water(), tmp_path / "water").name == "water.d2d.npz"
    assert save(water(), tmp_path / "named.npz").name == "named.npz"


def test_a_folder_is_taken_as_a_project_to_save_into(tmp_path):
    """What a project has already parsed lives in its own '.d2d' folder."""
    path = save(water(), tmp_path)

    assert path.parent == tmp_path / ".d2d"
    assert path.name == "water.d2d.npz"


def test_what_cannot_be_written_says_so(tmp_path):
    with pytest.raises(TypeError, match="core data structure"):
        save({"positions": [[0, 0, 0]]}, tmp_path / "no")


def test_the_writers_are_listed_and_named():
    assert available() == ["atomic_orbitals", "structure", "thermodynamics",
                           "trajectory"]
    assert kind_of(water()) == "structure"
    assert kind_of(Trajectory([water()])) == "trajectory"


def test_a_structure_can_be_named_rather_than_worked_out(tmp_path):
    path = write(water(), tmp_path / "said", "structure")

    assert read_saved(path)["header"]["structure"] == "structure"
    with pytest.raises(LookupError, match="atomic_orbitals"):
        write(water(), tmp_path / "no", "wavefunction")


# --- round trips -----------------------------------------------------------


def test_a_structure_comes_back_as_it_went_in(tmp_path):
    first = water()

    same_structure(parse("d2d", "structure", {"file": save(first, tmp_path / "w")}),
                   first)


def test_a_structure_that_holds_almost_nothing_survives(tmp_path):
    """A .dcd gives positions and nothing else; that has to save too."""
    first = Structure(positions=[[0.0, 0.0, 0.0]])

    back = parse("d2d", "structure", {"file": save(first, tmp_path / "bare")})
    assert back.species is None and back.cell is None
    assert np.allclose(back.positions, first.positions)


def test_a_trajectory_of_one_kind_of_frame_is_stacked(tmp_path):
    """An MD run goes in as one array per quantity, which is what it is."""
    frames = [
        Structure(species=["O", "H"], positions=np.full((2, 3), step),
                  cell=np.diag([9.0, 9.0, 9.0]),
                  arrays={"charge": np.array([-0.4, 0.4])},
                  info={"step": step, "time": 0.5 * step})
        for step in range(4)
    ]
    path = save(Trajectory(frames, {"code": "test"}), tmp_path / "run")

    held = read_saved(path)
    assert held["header"]["frames"] == "stacked"
    assert held["values"]["positions"].shape == (4, 2, 3)
    assert held["values"]["cells"].shape == (4, 3, 3)

    back = parse("d2d", "trajectory", {"file": path})
    assert len(back) == 4
    assert back.metadata == {"code": "test"}
    for index, frame in enumerate(back):
        same_structure(frame, frames[index])


def test_a_trajectory_whose_frames_differ_is_written_frame_by_frame(tmp_path):
    """A mol2 of two molecules is a trajectory too, and cannot be stacked."""
    frames = [Structure(species=["O", "H"], positions=np.zeros((2, 3))),
              Structure(species=["C"], positions=np.ones((1, 3)))]
    path = save(Trajectory(frames), tmp_path / "mixed")

    assert read_saved(path)["header"]["frames"] == "one by one"

    back = parse("d2d", "trajectory", {"file": path})
    assert [frame.n_atoms for frame in back] == [2, 1]
    assert back[1].species == ["C"]


def test_an_empty_trajectory_survives(tmp_path):
    back = parse("d2d", "trajectory",
                 {"file": save(Trajectory([]), tmp_path / "none")})

    assert len(back) == 0


def test_a_thermodynamics_comes_back_with_its_units(tmp_path):
    first = Thermodynamics(
        step=np.arange(5), time=np.linspace(0, 2, 5),
        temperature=np.full(5, 300.0), potential=np.zeros(5),
        extra={"c_msd": np.ones(5)},
        metadata={"source": "log.lammps", "code": "LAMMPS"},
    )
    back = parse("d2d", "thermodynamics", {"file": save(first, tmp_path / "t")})

    assert back.available() == first.available()
    for name in first.available():
        assert np.allclose(back.get(name), first.get(name)), name
    assert back.units == first.units
    assert back.metadata == first.metadata
    assert back.unit_of("temperature") == "K"


def test_orbitals_come_back_with_the_geometry_they_belong_to(tmp_path):
    first = orbitals()
    back = parse("d2d", "atomic_orbitals", {"file": save(first, tmp_path / "o")})

    assert np.allclose(back.coefficients, first.coefficients)
    assert np.allclose(back.eigenvalues, first.eigenvalues)
    assert back.ao_label == first.ao_label
    assert back.ao_species == first.ao_species
    assert np.array_equal(back.ao_atom, first.ao_atom)
    assert back.info == first.info
    assert back.homo() == first.homo()
    assert np.allclose(back.weights("homo"), first.weights("homo"))
    same_structure(back.structure, first.structure)


def test_orbitals_without_a_geometry_survive(tmp_path):
    first = orbitals()
    first.structure = None

    back = parse("d2d", "atomic_orbitals", {"file": save(first, tmp_path / "o")})
    assert back.structure is None
    assert back.n_mo == 2


# --- the same, on what the parsers actually read ---------------------------


@pytest.mark.parametrize("kind", sorted(RUNS))
def test_a_reference_run_survives_being_saved(kind, tmp_path):
    first = reference(kind)
    back = parse("d2d", kind, {"file": save(first, tmp_path / kind)})

    if kind == "thermodynamics":
        assert back.available() == first.available()
        for name in first.available():
            assert np.allclose(back.get(name), first.get(name)), name
    elif kind == "structure":
        same_structure(back, first)
    else:
        assert len(back) == len(first)
        for one, other in zip(back, first):
            same_structure(one, other)


def test_a_saved_run_is_read_by_the_parsing_layer_like_any_other(tmp_path):
    """'d2d' is a software like the others, with one file in one role."""
    from d2d.parsers import available as parsers_available
    from d2d.parsers import file_roles

    assert parsers_available()["d2d"] == ["atomic_orbitals", "structure",
                                          "thermodynamics", "trajectory"]
    assert file_roles("d2d", "trajectory") == {"file": True}


# --- what goes wrong -------------------------------------------------------


def test_asking_for_the_wrong_structure_says_which_it_is(tmp_path):
    path = save(water(), tmp_path / "w")

    with pytest.raises(LookupError, match="holds a structure, not a trajectory"):
        parse("d2d", "trajectory", {"file": path})


def test_a_file_that_is_not_ours_is_refused(tmp_path):
    other = tmp_path / "other.npz"
    np.savez(other, positions=np.zeros((3, 3)))

    with pytest.raises(ValueError, match="not one d2d wrote"):
        parse("d2d", "structure", {"file": other})


def test_something_that_is_not_an_archive_at_all_is_refused(tmp_path):
    text = tmp_path / "run.d2d.npz"
    text.write_text("this is not a numpy archive")

    with pytest.raises(ValueError, match="cannot be read"):
        read_saved(text)


def test_a_file_from_a_newer_d2d_is_refused_rather_than_misread(tmp_path):
    path = save(water(), tmp_path / "w")
    held = read_saved(path)

    ahead = tmp_path / "ahead.d2d.npz"
    header = dict(held["header"], version=held["header"]["version"] + 1)
    np.savez(ahead, __d2d__=np.array(json.dumps(header)), **held["values"])

    with pytest.raises(ValueError, match="newer d2d"):
        read_saved(ahead)


def test_a_pdb_of_a_rotated_cell_puts_the_atoms_where_they_were(tmp_path):
    """
    CRYST1 gives lengths and angles only; a reader lays the cell out with a
    along x. A primitive fcc cell is not laid out that way: its atoms have to be
    written in that frame or they come back in the wrong place.
    """
    from d2d.core.structure import Structure
    from d2d.parsers import parse
    from d2d.writers import write_pdb

    a = 5.64
    cell = np.array([[0, a / 2, a / 2], [a / 2, 0, a / 2], [a / 2, a / 2, 0]])
    fractional = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    structure = Structure(species=["Na", "Cl"], positions=fractional @ cell,
                          cell=cell, pbc=(True, True, True))
    path = write_pdb(structure, tmp_path / "rocksalt.pdb")
    back = parse("pdb", "structure", {"pdb": path})

    found = back.positions @ np.linalg.inv(back.cell)
    np.testing.assert_allclose(found, fractional, atol=2e-3)
