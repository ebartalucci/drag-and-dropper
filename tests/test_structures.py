"""
Tests for the Structure and Trajectory data structures, and for the parsers
that fill them.

The conformance test is the important one: it walks every parser that builds a
structure or a trajectory and checks they all come back the same shape, in
Angstrom, whatever format or code they read. A new format that gets a column
or a unit wrong fails here.

Every call names the file of every role, as everywhere else in this suite: the
parsers do not look for files.
"""
from pathlib import Path

import numpy as np
import pytest

from d2d.core.elements import guess_symbol, symbol
from d2d.core.structure import Structure, cell_from_parameters, cell_parameters
from d2d.core.trajectory import Trajectory
from d2d.parsers import PARSERS, file_roles, parse
from d2d.parsers.structures import (
    read_dcd,
    read_mol2,
    read_pdb,
    read_structure,
    read_trajectory,
    read_xyz,
)

DATA = Path(__file__).parent / "data"

PDB = DATA / "cp2k" / "FAPbI3_4x4x4.pdb"
XYZ = DATA / "cp2k" / "FAPbI3_4x4x4-pbe-npt-pos-1.xyz"
CELL = DATA / "cp2k" / "FAPbI3_4x4x4-pbe-npt-1.cell"
MOL2 = DATA / "mol2" / "benzene_water.mol2"
MOL2_GAFF = DATA / "mol2" / "gaff_types.mol2"
DCD = DATA / "lammps" / "out.1.dcd"
DCD_TOPOLOGY = DATA / "lammps" / "alpha_FAPbI3_6x6x6.pdb"
PDB_NO_ELEMENTS = DATA / "lammps" / "random.pdb"
ACF = DATA / "bader" / "ACF.dat"
ACF_TOPOLOGY = DATA / "bader" / "DMPES.pdb"
CONTCAR = DATA / "vasp" / "CONTCAR"
XDATCAR = DATA / "vasp" / "XDATCAR"

# One reference run per parser that builds a structure or a trajectory.
RUNS = {
    ("pdb", "structure"): {"pdb": PDB},
    ("pdb", "trajectory"): {"pdb": PDB},
    ("xyz", "structure"): {"xyz": XYZ},
    ("xyz", "trajectory"): {"xyz": XYZ},
    ("mol2", "structure"): {"mol2": MOL2},
    ("mol2", "trajectory"): {"mol2": MOL2},
    ("dcd", "structure"): {"dcd": DCD, "topology": DCD_TOPOLOGY},
    ("dcd", "trajectory"): {"dcd": DCD, "topology": DCD_TOPOLOGY},
    ("cp2k", "structure"): {"pos": XYZ, "cell": CELL},
    ("cp2k", "trajectory"): {"pos": XYZ, "cell": CELL},
    ("lammps", "trajectory"): {"dcd": DCD, "topology": DCD_TOPOLOGY},
    ("bader", "structure"): {"acf": ACF, "topology": ACF_TOPOLOGY},
    # the awkward corners of these two are covered without reference data in
    # test_vasp_geometry.py; this is the shape every parser has to come back in
    ("vasp", "structure"): {"pos": CONTCAR},
    ("vasp", "trajectory"): {"pos": XDATCAR},
}


def files_of(key):
    files = RUNS[key]
    for path in files.values():
        if not path.exists():
            pytest.skip(f"reference data for {key[0]} is not available")
    return files


def load(key, **options):
    """Parse a reference run, reading a few frames of it at most."""
    if key[1] == "trajectory":
        options.setdefault("stop", 3)
    return parse(*key, files_of(key), **options)


def needs(path):
    if not path.exists():
        pytest.skip(f"{path.name} is not available")
    return path


# --- what every parser has to produce -------------------------------------


@pytest.mark.parametrize("key", sorted(RUNS))
def test_conformance(key):
    """Whatever the format, an analyser gets the same thing out of `parse`."""
    parsed = load(key)

    if key[1] == "trajectory":
        assert isinstance(parsed, Trajectory)
        assert len(parsed) > 0
        frames = list(parsed)
    else:
        assert isinstance(parsed, Structure)
        frames = [parsed]

    for frame in frames:
        assert frame.n_atoms > 0
        assert frame.positions.shape == (frame.n_atoms, 3)
        assert np.all(np.isfinite(frame.positions))
        # Angstrom, so a molecule is a few of them across and not a few hundred
        assert 0.1 < np.abs(frame.positions).max() < 1000.0

        if frame.cell is not None:
            assert frame.cell.shape == (3, 3)
            assert frame.volume > 0.0
        for name, values in frame.arrays.items():
            assert len(values) == frame.n_atoms, name

        assert frame.metadata["source"]


@pytest.mark.parametrize("key", sorted(RUNS))
def test_species_are_chemical_symbols(key):
    """A file that names its atoms gets them named the same way everywhere."""
    parsed = load(key)
    frame = parsed[0] if isinstance(parsed, Trajectory) else parsed

    if frame.species is None:      # a dcd without a topology, say
        return
    for name in set(frame.species):
        assert symbol(name) == name, f"{name!r} is not a chemical symbol"


def test_every_structure_parser_is_reachable():
    """The registry and the roles agree, for the new parsers as for the old."""
    for key in RUNS:
        assert key in PARSERS
        roles = file_roles(*key)
        assert set(RUNS[key]) <= set(roles)


# --- the data structures themselves ---------------------------------------


def test_a_structure_expects_nothing():
    """No file has to give more than it has; an empty one is still a Structure."""
    empty = Structure()
    assert empty.n_atoms == 0
    assert empty.cell is None and empty.volume is None
    assert empty.get("charge") is None
    assert empty.formula == ""


def test_per_atom_data_is_checked_against_the_atoms():
    with pytest.raises(ValueError, match="3 atoms"):
        Structure(positions=np.zeros((3, 3)), arrays={"charge": [1.0, 2.0]})

    structure = Structure(positions=np.zeros((2, 3)))
    with pytest.raises(ValueError, match="2 atoms"):
        structure.set_array("charge", [1.0, 2.0, 3.0])


def test_positions_are_cartesian_and_convert_both_ways():
    cell = cell_from_parameters(4.0, 4.0, 4.0, 90.0, 90.0, 120.0)
    fractional = [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]

    structure = Structure.from_fractional(fractional, cell, species=["Na", "Cl"])

    assert np.allclose(structure.positions[1], np.sum(cell, axis=0) / 2)
    assert np.allclose(structure.fractional, fractional)
    assert structure.pbc == (True, True, True)


def test_a_cell_can_be_given_the_way_a_file_writes_it():
    parameters = (5.0, 6.0, 7.0, 80.0, 95.0, 110.0)
    from_parameters = Structure(cell=parameters).cell
    assert np.allclose(cell_parameters(from_parameters), parameters)

    assert np.allclose(Structure(cell=[3.0, 4.0, 5.0]).cell, np.diag([3.0, 4.0, 5.0]))


def test_a_trajectory_is_a_sequence_of_structures():
    frames = [Structure(positions=[[float(i), 0.0, 0.0]], species=["C"],
                        info={"step": i, "time": 0.5 * i})
              for i in range(5)]
    run = Trajectory(frames)

    assert len(run) == 5
    assert isinstance(run[0], Structure)
    assert isinstance(run[1:4], Trajectory) and len(run[1:4]) == 3
    assert [frame.info["step"] for frame in run] == [0, 1, 2, 3, 4]

    assert run.positions.shape == (5, 1, 3)
    assert np.allclose(run.get("time"), [0.0, 0.5, 1.0, 1.5, 2.0])
    assert run.has("step") and not run.has("energy")
    assert "step" in run.available()

    with pytest.raises(KeyError, match="energy"):
        run.get("energy")

    with pytest.raises(TypeError, match="Structures"):
        Trajectory([Structure(), "not a structure"])


def test_a_cell_read_apart_can_be_put_on_the_frames():
    """What a CP2K '.cell' file is for: a box the position file does not hold."""
    run = Trajectory([Structure(positions=np.zeros((1, 3))) for _ in range(3)])
    run.set_cells([np.diag([10.0, 10.0, 10.0]),
                   np.diag([11.0, 11.0, 11.0]),
                   np.diag([12.0, 12.0, 12.0])])

    assert [frame.volume for frame in run] == pytest.approx([1000.0, 1331.0, 1728.0])
    assert all(frame.pbc == (True, True, True) for frame in run)

    # one cell for the whole run, and the six parameters a file may give
    run.set_cells([5.0, 5.0, 5.0, 90.0, 90.0, 90.0])
    assert [frame.volume for frame in run] == pytest.approx([125.0] * 3)

    with pytest.raises(ValueError, match="2 cells for 3 frames"):
        run.set_cells(np.zeros((2, 3, 3)))


def test_an_element_is_read_when_stated_and_guessed_otherwise():
    assert symbol("PB") == "Pb" and symbol("Hnn") is None
    assert guess_symbol("Hnn") == "H"
    assert guess_symbol("CL1") == "Cl"
    assert guess_symbol("C.ar") == "C"
    assert guess_symbol("X") is None


# --- .pdb -----------------------------------------------------------------


def test_pdb_reads_the_cell_the_atoms_and_the_residues():
    structure = read_structure(needs(PDB))

    assert structure.n_atoms == 768
    assert structure.formula == "C64H320I192N128Pb64"
    assert np.allclose(structure.cell_parameters(),
                       (25.408, 25.952, 26.012, 90.0, 90.0, 90.0))
    assert structure.space_group == "P 1"
    assert np.allclose(structure.positions[0], [1.696, 3.244, 4.561])
    assert structure.labels[5] == "PB" and structure.species[5] == "Pb"
    assert set(structure.arrays["residue_name"]) == {"UNL"}
    assert structure.metadata["species_guessed"] is False


def test_pdb_guesses_the_element_when_the_column_is_blank():
    structure = read_structure(needs(PDB_NO_ELEMENTS))

    assert structure.labels[3] == "Hc" and structure.species[3] == "H"
    assert structure.metadata["species_guessed"] is True
    # a triclinic CRYST1, which the lattice matrix has to keep
    assert np.allclose(structure.cell_parameters(),
                       (37.405, 37.779, 37.911, 89.29, 90.59, 89.80))


def test_pdb_reads_what_a_code_writes_above_a_frame():
    structure = read_structure(needs(ACF_TOPOLOGY))
    assert structure.info["step"] == 530
    assert structure.info["E"] == pytest.approx(-75.7950172952)


def test_pdb_reads_models_and_conect(tmp_path):
    path = tmp_path / "two_models.pdb"
    path.write_text(_two_model_pdb())

    run = read_pdb(path)

    assert len(run) == 2
    assert [frame.info["model"] for frame in run] == [1, 2]
    assert run[0].species == ["O", "H", "H"]
    assert np.allclose(run[1].positions[0], [1.0, 0.0, 0.0])
    assert run[0].bonds.tolist() == [[0, 1], [0, 2]]
    assert np.allclose(run[0].arrays["occupancy"], 1.0)


# --- .xyz -----------------------------------------------------------------


def test_xyz_reads_the_comment_cp2k_writes():
    run = read_xyz(needs(XYZ), stop=3)

    assert len(run) == 3 and run.n_atoms == 768
    assert run[0].info == {"step": 0, "time": 0.0, "E": pytest.approx(-4268.1889595482)}
    assert np.allclose(run.get("time"), [0.0, 2.5, 5.0])
    assert run[0].species[:2] == ["H", "H"]
    assert run[0].cell is None       # an xyz carries no box


def test_xyz_reads_part_of_a_run_without_reading_all_of_it():
    run = read_xyz(needs(XYZ), start=2, stop=11, step=4)

    assert [frame.info["step"] for frame in run] == [10, 30, 50]
    assert run.metadata["n_frames"] == 3
    assert run.metadata["n_frames_seen"] == 11


def test_extended_xyz_columns_and_lattice(tmp_path):
    path = tmp_path / "frame.xyz"
    path.write_text(
        "2\n"
        'Lattice="10.0 0.0 0.0 0.0 10.0 0.0 0.0 0.0 10.0" pbc="T T F" '
        "Properties=species:S:1:pos:R:3:forces:R:3:charge:R:1 "
        "energy=-12.5 time=3.0\n"
        "C 0.0 0.0 0.0 0.1 0.2 0.3 -0.5\n"
        "O 1.2 0.0 0.0 -0.1 -0.2 -0.3 0.5\n"
    )

    structure = read_structure(path)

    assert structure.species == ["C", "O"]
    assert np.allclose(structure.cell, np.diag([10.0, 10.0, 10.0]))
    assert structure.pbc == (True, True, False)     # as the comment says
    assert np.allclose(structure.forces[0], [0.1, 0.2, 0.3])
    assert np.allclose(structure.arrays["charge"], [-0.5, 0.5])
    assert structure.energy == -12.5        # eV, as an extended xyz writes it
    assert structure.info["time"] == 3.0


def test_a_plain_xyz_keeps_the_columns_nobody_named(tmp_path):
    path = tmp_path / "plain.xyz"
    path.write_text("1\na comment\nC 0.0 0.0 0.0 1.5\n")

    structure = read_structure(path)

    assert structure.species == ["C"]
    assert structure.info["comment"] == "a comment"
    assert np.allclose(structure.arrays["extra"], [[1.5]])


# --- .mol2 ----------------------------------------------------------------


def test_mol2_reads_every_molecule_with_its_bonds_and_charges():
    run = read_mol2(needs(MOL2))

    assert len(run) == 2
    benzene, water = run[0], run[1]

    assert benzene.formula == "C6H6"
    assert benzene.info["name"] == "benzene"
    assert benzene.info["charge_type"] == "GASTEIGER"
    assert benzene.labels[0] == "C1" and benzene.species[0] == "C"
    assert benzene.arrays["atom_type"][0] == "C.ar"
    assert benzene.arrays["charge"].sum() == pytest.approx(0.0, abs=1e-9)
    assert len(benzene.bonds) == 12 and benzene.bond_orders[0] == "ar"
    assert benzene.cell is None

    assert water.formula == "H2O"
    assert np.allclose(water.cell_parameters(), (10.0, 10.0, 10.0, 90.0, 90.0, 90.0))
    assert water.bonds.tolist() == [[0, 1], [0, 2]]


def test_mol2_reads_a_force_fields_own_types_as_the_elements_they_are():
    """
    A GAFF type is not a symbol, however much it reads as one.

    What antechamber writes in the type column is its own atom type: 'na' is
    an aromatic nitrogen and not sodium, 'cd' an aromatic carbon and not
    cadmium, 'os' an ester oxygen and not osmium. Taken as symbols they turn a
    molecule into a heavy-metal complex, drawn with the wrong radii and the
    wrong colours; the atom name is what says the element in such a file. A
    type spelt as SYBYL spells one ('Na') is still read as the element it is.
    """
    structure = read_mol2(needs(MOL2_GAFF))[0]

    assert structure.species == ["N", "C", "C", "H", "O", "Na"]
    assert structure.formula == "C2HNNaO"
    # the type itself is kept as it was written, for whoever wants it
    assert list(structure.arrays["atom_type"]) == [
        "na", "cc", "cd", "h4", "os", "Na"
    ]


# --- .dcd -----------------------------------------------------------------


def test_dcd_reads_positions_the_box_and_its_bookkeeping():
    run = read_dcd(needs(DCD), topology=needs(DCD_TOPOLOGY), stop=2)

    assert len(run) == 2 and run.n_atoms == 2592
    assert run.species[:3] == ["C", "N", "N"]
    assert run.metadata["every"] == 2000
    assert [frame.info["step"] for frame in run] == [0, 2000]

    # the first frame is the pdb the run started from, up to the atoms LAMMPS
    # wrapped to the other side of the box
    topology = read_structure(DCD_TOPOLOGY)
    box = np.diag(run[0].cell)
    apart = np.abs(run[0].positions - topology.positions) % box
    assert np.minimum(apart, box - apart).max() < 1e-3

    # an orthogonal box, whose angles the file writes as cosines
    assert np.allclose(run[0].cell_parameters()[3:], (90.0, 90.0, 90.0))
    assert run[1].cell_parameters()[0] == pytest.approx(38.2614, abs=1e-3)


def test_dcd_without_a_topology_holds_positions_alone():
    run = read_dcd(needs(DCD), stop=1)

    assert run[0].species is None
    assert run[0].n_atoms == 2592
    assert run[0].positions.shape == (2592, 3)


def test_dcd_refuses_a_topology_of_other_atoms():
    with pytest.raises(ValueError, match="atoms"):
        read_dcd(needs(DCD), topology=needs(PDB), stop=1)


# --- CP2K, which needs two files ------------------------------------------


def test_cp2k_puts_the_cell_file_on_the_frames_of_the_xyz():
    run = parse("cp2k", "trajectory",
                {"pos": needs(XYZ), "cell": needs(CELL)}, stop=3)

    assert [frame.info["step"] for frame in run] == [0, 5, 10]
    assert run.cells.shape == (3, 3, 3)
    # the first frame is the cell the run started from
    assert np.allclose(run[0].cell_parameters()[:3], (25.408, 25.952, 26.012))
    # an NPT run, so the box moves
    assert not np.allclose(run[0].cell, run[2].cell)
    assert all(frame.pbc == (True, True, True) for frame in run)


def test_cp2k_converts_the_energy_of_the_xyz_comment():
    run = parse("cp2k", "trajectory", {"pos": needs(XYZ)}, stop=1)
    native = parse("cp2k", "trajectory", {"pos": XYZ}, stop=1, convert_units=False)

    assert run[0].energy == pytest.approx(-4268.1889595482 * 27.211386245988)
    assert native[0].energy == pytest.approx(-4268.1889595482)
    assert "E" not in run[0].info      # it became the energy, in eV


def test_cp2k_reads_a_trajectory_printed_as_a_pdb():
    """MOTION%PRINT%TRAJECTORY%FORMAT PDB, which is not an xyz at all."""
    structure = parse("cp2k", "structure", {"pos": needs(ACF_TOPOLOGY)})

    assert structure.n_atoms == 26
    assert structure.info["step"] == 530
    # the REMARK energy is in Hartree, like the one an xyz comment carries
    assert structure.energy == pytest.approx(-75.7950172952 * 27.211386245988)
    assert np.allclose(structure.cell_parameters()[:3], (45.0, 45.0, 45.0))


def test_a_file_given_to_the_wrong_parser_says_which_one_reads_it():
    with pytest.raises(ValueError, match="not an xyz file"):
        parse("xyz", "structure", {"xyz": needs(PDB)})

    with pytest.raises(ValueError, match="read_pdb"):
        read_xyz(PDB)


def test_cp2k_can_be_asked_for_a_single_frame():
    structure = parse("cp2k", "structure",
                      {"pos": needs(XYZ), "cell": needs(CELL)}, index=2)

    assert isinstance(structure, Structure)
    assert structure.info["step"] == 10
    assert structure.cell is not None


def test_lammps_trajectory_says_where_it_comes_from():
    run = parse("lammps", "trajectory",
                {"dcd": needs(DCD), "topology": needs(DCD_TOPOLOGY)}, stop=1)

    assert run.metadata["code"] == "LAMMPS"
    assert run.species[0] == "C"


# --- Bader ----------------------------------------------------------------


def test_bader_reads_the_charges_and_finds_its_length_unit():
    structure = parse("bader", "structure",
                      {"acf": needs(ACF), "topology": needs(ACF_TOPOLOGY)})

    # this ACF.dat came from a cube file, so it is in Bohr, which nothing in
    # the file says: it is found by putting it next to the .pdb
    assert structure.metadata["positions_unit"] == "Bohr"
    assert structure.n_atoms == 26
    assert structure.formula == "C10H15S"

    reference = read_structure(ACF_TOPOLOGY)
    assert np.allclose(structure.positions, reference.positions, atol=1e-2)

    assert structure.arrays["bader_charge"].sum() == pytest.approx(60.0002, abs=1e-3)
    assert structure.info["n_electrons"] == pytest.approx(60.0002)
    # the Bader volumes fill the cell they were computed in
    assert structure.arrays["bader_volume"].sum() == pytest.approx(45.0 ** 3, rel=1e-4)


def test_bader_charges_need_the_valences():
    files = {"acf": needs(ACF), "topology": needs(ACF_TOPOLOGY)}

    without = parse("bader", "structure", files)
    assert "charge" not in without.arrays

    with_valence = parse("bader", "structure", files,
                         valence={"C": 4, "H": 1, "S": 6})
    net = with_valence.arrays["charge"]
    assert net[0] == pytest.approx(4 - 4.116736)
    assert with_valence.charge == pytest.approx(net.sum())

    with pytest.raises(LookupError, match="no valence given for 'S'"):
        parse("bader", "structure", files, valence={"C": 4, "H": 1})


def test_bader_refuses_a_structure_of_other_atoms():
    with pytest.raises(ValueError, match="atoms"):
        parse("bader", "structure", {"acf": needs(ACF), "topology": needs(PDB)})


# --- reading any of them --------------------------------------------------


def test_a_file_is_read_by_its_extension():
    assert isinstance(read_trajectory(needs(MOL2)), Trajectory)
    assert isinstance(read_structure(needs(PDB)), Structure)

    with pytest.raises(LookupError, match="no reader for"):
        read_trajectory(DATA / "cp2k" / "energy.inp")


def test_a_pdb_that_ignores_the_columns_is_still_read(tmp_path):
    """Codes write their own PDBs, and not all of them count columns."""
    path = tmp_path / "loose.pdb"
    path.write_text("ATOM 1 C 1.0 2.0 3.0\nATOM 2 O 1.0 2.0 4.5\nEND\n")

    structure = read_structure(path)

    assert structure.species == ["C", "O"]
    assert np.allclose(structure.positions[1], [1.0, 2.0, 4.5])


def test_a_cryst1_of_another_width_is_still_a_cell(tmp_path):
    """Codes write the six numbers in columns of their own, not the standard's."""
    path = tmp_path / "narrow.pdb"
    path.write_text(
        "CRYST1   25.891  25.980  75.000  89.00  90.75  89.23 P 1           1\n"
        "ATOM      1  H         1       1.881   5.254    21.719"
        "  0.00  0.00           H\n"
        "END\n"
    )

    structure = read_structure(path)

    assert np.allclose(structure.cell_parameters(),
                       (25.891, 25.980, 75.0, 89.0, 90.75, 89.23))
    assert structure.space_group == "P 1"
    assert np.allclose(structure.positions[0], [1.881, 5.254, 21.719])


def test_a_file_that_stops_halfway_says_so(tmp_path):
    xyz = tmp_path / "cut.xyz"
    xyz.write_text("3\ncomment\nC 0.0 0.0 0.0\n")
    with pytest.raises(ValueError, match="announces 3 atoms"):
        read_xyz(xyz)

    dcd = tmp_path / "not.dcd"
    dcd.write_bytes(b"\x54\x00\x00\x00nope")
    with pytest.raises(ValueError, match="not a dcd file"):
        read_dcd(dcd)


def test_a_frame_can_be_asked_for_by_index():
    first = read_structure(needs(XYZ))
    third = read_structure(XYZ, index=2)
    last = read_structure(MOL2, index=-1)

    assert first.info["step"] == 0
    assert third.info["step"] == 10
    assert last.formula == "H2O"


def _two_model_pdb() -> str:
    """A two-model pdb, written where the standard puts every column."""
    def atom(serial, name, element, x, y, z):
        return (
            f"ATOM  {serial:>5} {name:<4}{'':1}{'HOH':>3} {'A':1}{1:>4}{'':4}"
            f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{0.0:6.2f}{'':10}{element:>2}"
        )

    cryst = ("CRYST1   10.000   10.000   10.000  90.00  90.00  90.00 "
             "P 1           1")
    lines = []
    for model, shift in ((1, 0.0), (2, 1.0)):
        lines += [f"MODEL     {model:>4}", cryst,
                  atom(1, "O", "O", shift, 0.0, 0.0),
                  atom(2, "H1", "H", shift + 0.957, 0.0, 0.0),
                  atom(3, "H2", "H", shift - 0.240, 0.927, 0.0),
                  "CONECT    1    2    3", "ENDMDL"]
    return "\n".join(lines) + "\nEND\n"
