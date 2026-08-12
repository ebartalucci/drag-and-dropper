"""
Tests for the orbital layer: the AtomicOrbitals structure, the CP2K parser
that fills it, and the two plotters that draw it.

The reference calculation lives on the group storage rather than in the repo,
so everything that needs a real wavefunction skips where that is not mounted.
What can be checked without one - the arithmetic of the weights, how orbitals
are named, what the level diagram draws - is checked against structures built
here, so the suite still says something on any machine.
"""
from pathlib import Path

import numpy as np
import pytest

from d2d.core.atomic_orbitals import AtomicOrbitals, shell_of
from d2d.core.structure import Structure

# One CP2K single point with everything an orbital view needs.
CALCULATION = Path(
    "/share/lcbcsrv9/lcbcdata/vasey/01.daint/06.viologen/09.coupling/"
    "12.ecoupling_project/00.data/01.random_pairs/"
    "01.cen01_vio142_vio_142_302/01.no_counterions/01.A"
)
FILES = {
    "wfn": CALCULATION / "monomer_A-sp-RESTART.wfn",
    "ao": CALCULATION / "monomer_A-sp-ao_matrices-1_0_1.Log",
    "topology": CALCULATION / "monomer_A.pdb",
}


def files_of(*roles) -> dict:
    """The reference files, skipping the test where they cannot be read."""
    wanted = {role: FILES[role] for role in (roles or FILES)}
    for path in wanted.values():
        if not path.exists():
            pytest.skip(f"the reference CP2K calculation is not mounted here "
                        f"({CALCULATION})")
    return wanted


def loaded(**options):
    from d2d.parsers import parse

    return parse("cp2k", "atomic_orbitals", files_of(), **options)


def made_up() -> AtomicOrbitals:
    """
    Two atoms, three basis functions, three orbitals, and nothing to read.

    The first orbital sits entirely on atom 0, the second entirely on atom 1,
    the third is shared; that is enough to check every weight by hand.
    """
    return AtomicOrbitals(
        coefficients=[[[1.0, 0.0, 1.0],       # atom 0, 2s
                       [0.0, 0.0, 1.0],       # atom 0, 2px
                       [0.0, 2.0, 0.0]]],     # atom 1, 2s
        eigenvalues=[[-10.0, -5.0, 1.0]],
        occupations=[[2.0, 2.0, 0.0]],
        ao_atom=[0, 0, 1],
        ao_label=["2s", "2px", "2s"],
        ao_species=["C", "C", "H"],
        structure=Structure(species=["C", "H"],
                            positions=[[0.0, 0.0, 0.0], [1.1, 0.0, 0.0]]),
    )


# --- the core structure ----------------------------------------------------


def test_it_holds_what_a_calculation_gives():
    orbitals = made_up()

    assert (orbitals.n_spin, orbitals.n_mo, orbitals.n_ao) == (1, 3, 3)
    assert orbitals.n_atoms == 2
    assert len(orbitals) == 3


def test_a_closed_shell_run_need_not_write_out_its_one_spin_channel():
    """(n_ao, n_mo) and (1, n_ao, n_mo) are the same calculation."""
    flat = AtomicOrbitals(coefficients=[[1.0, 0.0], [0.0, 1.0]])

    assert flat.coefficients.shape == (1, 2, 2)
    assert flat.n_spin == 1


def test_the_weights_of_an_orbital_add_up_to_one():
    orbitals = made_up()

    assert orbitals.weights(0) == pytest.approx([1.0, 0.0])
    assert orbitals.weights(1) == pytest.approx([0.0, 1.0])
    assert orbitals.weights(2) == pytest.approx([1.0, 0.0])
    assert orbitals.weights(2).sum() == pytest.approx(1.0)


def test_the_weights_are_the_squares_of_the_coefficients():
    """SCPA: c², normalised over the orbital, and no overlap matrix anywhere."""
    orbitals = AtomicOrbitals(coefficients=[[[3.0], [4.0]]], ao_atom=[0, 1])

    assert orbitals.weights(0) == pytest.approx([0.36, 0.64])


def test_the_homo_comes_from_the_occupations():
    orbitals = made_up()

    assert orbitals.homo() == 1
    assert orbitals.lumo() == 2


def test_a_smeared_occupation_does_not_move_the_homo():
    """What is occupied is what the occupations say, not what a header says."""
    orbitals = AtomicOrbitals(occupations=[[2.0, 1.6, 0.4, 0.0]])

    assert orbitals.homo() == 1


def test_orbitals_can_be_named_by_where_they_are():
    orbitals = made_up()

    assert orbitals.index("homo") == 1
    assert orbitals.index("lumo") == 2
    assert orbitals.index("homo-1") == 0
    assert orbitals.index("LUMO") == 2
    assert orbitals.index(-1) == 2


def test_a_name_that_means_nothing_says_what_the_names_are():
    with pytest.raises(ValueError, match="'homo', 'lumo'"):
        made_up().index("the blue one")


def test_an_orbital_says_what_it_is_called():
    orbitals = made_up()

    assert orbitals.label(1) == "MO 1 (HOMO)"
    assert orbitals.label(0) == "MO 0 (HOMO-1)"
    assert orbitals.label(2) == "MO 2 (LUMO)"


def test_the_weights_can_be_split_by_shell():
    shells = made_up().shell_weights(2)

    assert set(shells) == {"s", "p"}
    assert shells["s"] == pytest.approx([0.5, 0.0])
    assert shells["p"] == pytest.approx([0.5, 0.0])


@pytest.mark.parametrize("name,shell", [
    ("2s", "s"), ("3py", "p"), ("4d-2", "d"), ("5f+3", "f"), ("x", "other"),
])
def test_an_atomic_orbital_says_which_shell_it_is(name, shell):
    assert shell_of(name) == shell


def test_asking_for_weights_without_coefficients_says_so():
    with pytest.raises(LookupError, match="no coefficients"):
        AtomicOrbitals(eigenvalues=[[-1.0]]).weights(0)


def test_a_mismatched_label_count_is_refused():
    with pytest.raises(ValueError, match="atomic orbitals"):
        AtomicOrbitals(coefficients=[[[1.0], [0.0]]], ao_atom=[0, 1, 1])


# --- the CP2K parser -------------------------------------------------------


def test_a_cp2k_calculation_is_read_whole():
    orbitals = loaded()

    assert orbitals.n_ao == 270
    assert orbitals.n_mo == 270
    assert orbitals.n_atoms == 30
    assert orbitals.n_spin == 1
    assert orbitals.structure.n_atoms == 30


def test_the_ao_rows_are_named_by_the_matrix_print():
    orbitals = loaded()

    assert orbitals.ao_label[:3] == ["2s", "3s", "3py"]
    assert orbitals.ao_species[0] == "N"
    assert orbitals.ao_atom[0] == 0
    assert orbitals.ao_atom.max() == orbitals.n_atoms - 1


def test_the_energies_come_out_in_electronvolts():
    """CP2K writes Hartree; everything in the core is in eV."""
    from d2d.parsers.cp2k import read_wfn

    orbitals = loaded()
    raw = read_wfn(FILES["wfn"])

    assert orbitals.eigenvalues[0] == pytest.approx(
        raw["eigenvalues"][0] * 27.211386245988
    )
    assert orbitals.metadata["units"]["energy"] == "eV"


def test_the_occupied_orbitals_are_the_electrons_of_the_run():
    orbitals = loaded()

    filled = (orbitals.occupations[0] > 0.5).sum()
    assert 2 * filled == orbitals.info["n_electron"][0]
    assert orbitals.homo() == filled - 1


def test_the_weight_of_the_homo_adds_up_over_the_atoms():
    orbitals = loaded()

    assert orbitals.weights(orbitals.homo()).sum() == pytest.approx(1.0)


def test_the_units_can_be_left_as_cp2k_wrote_them():
    orbitals = loaded(convert_units=False)

    assert orbitals.eigenvalues.min() > -50.0        # Hartree, not eV
    assert orbitals.metadata["units"]["energy"] == "Hartree"


def test_files_from_different_runs_are_refused():
    from d2d.parsers import parse

    files = files_of()
    other = CALCULATION.parent / "05.AB" / "dimer-sp-ao_matrices-1_0_1.Log"
    if not other.exists():
        pytest.skip("the second reference calculation is not there")

    with pytest.raises(ValueError, match="different runs"):
        parse("cp2k", "atomic_orbitals",
              {"wfn": files["wfn"], "ao": other, "topology": files["topology"]})


def test_the_structure_is_optional():
    """The orbitals are read even with nothing to draw them on."""
    from d2d.parsers import parse

    orbitals = parse("cp2k", "atomic_orbitals", files_of("wfn", "ao"))

    assert orbitals.structure is None
    assert orbitals.n_mo == 270


def test_a_file_that_is_not_a_wavefunction_is_reported(tmp_path):
    from d2d.parsers.cp2k import read_wfn

    fake = tmp_path / "not.wfn"
    fake.write_bytes(b"\x04\x00\x00\x00abcd\x04\x00\x00\x00")

    with pytest.raises(ValueError, match="does not begin like"):
        read_wfn(fake)


def test_an_ao_matrix_that_is_not_there_lists_the_ones_that_are():
    from d2d.parsers.cp2k import read_ao_labels

    files = files_of("ao")
    with pytest.raises(ValueError, match="MATRIX"):
        read_ao_labels(files["ao"], "OVERLAP MATRIX")


# --- the plotters ----------------------------------------------------------


def test_an_orbital_is_drawn_in_3d():
    from d2d.plotters import plot_orbital

    html = plot_orbital(made_up(), mo="homo", show=False, javascript="cdn")

    assert "MO 1 (HOMO)" in html
    assert "weight in MO 1 (HOMO)" in html
    assert "-5.00 eV" in html and "2.00 e" in html


def test_the_3d_view_says_what_each_atom_contributes():
    """The hover carries the s/p/d split, which is what one reads it for."""
    from d2d.plotters import plot_orbital

    html = plot_orbital(made_up(), mo=2, show=False, javascript="cdn")

    assert "s 0.500" in html and "p 0.500" in html


def test_an_orbital_given_where_the_code_goes_is_reported():
    """`plot_orbital(orbitals, "homo")` is the easy slip; it must not be silent."""
    from d2d.plotters import plot_orbital

    with pytest.raises(ValueError, match="mo='homo'"):
        plot_orbital(made_up(), "homo", show=False, javascript="cdn")


def test_an_orbital_without_a_structure_cannot_be_drawn():
    from d2d.plotters import plot_orbital

    orbitals = made_up()
    orbitals.structure = None

    with pytest.raises(ValueError, match="nowhere to draw"):
        plot_orbital(orbitals, show=False, javascript="cdn")


def test_the_level_diagram_draws_one_line_per_orbital():
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    from d2d.plotters import plot_levels

    figure = plot_levels(made_up(), mo="homo", output_file=None,
                         figure=Figure())

    axis = figure.axes[0]
    assert len(axis.collections) == 3
    assert axis.get_ylabel() == "orbital energy (eV)"
    assert "gap" in axis.get_xlabel()


def test_the_level_diagram_can_be_narrowed_to_the_frontier():
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    from d2d.plotters import plot_levels

    orbitals = AtomicOrbitals(
        eigenvalues=[np.linspace(-20.0, 5.0, 100)],
        occupations=[[2.0] * 50 + [0.0] * 50],
    )
    figure = plot_levels(orbitals, window=3, figure=Figure())

    assert len(figure.axes[0].collections) == 8      # 49-1 .. 49+3+1


def test_an_open_shell_run_gets_a_column_per_channel():
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    from d2d.plotters import plot_levels

    orbitals = AtomicOrbitals(
        eigenvalues=[[-5.0, -1.0], [-4.5, -0.5]],
        occupations=[[1.0, 0.0], [1.0, 0.0]],
    )
    figure = plot_levels(orbitals, figure=Figure())

    assert len(figure.axes) == 2
    assert figure.axes[0].get_title() == "spin α"


def test_the_atoms_carrying_an_orbital_can_be_listed():
    from d2d.plotters.orbitals import weight_table

    top = weight_table(made_up(), "homo", top=2)

    assert top[0][:2] == (1, "H")
    assert top[0][2] == pytest.approx(1.0)


def test_the_reference_calculation_is_drawn_from_its_files():
    """The whole way through, as the window does it."""
    from d2d.plotters import plot_orbital

    html = plot_orbital(files_of(), "cp2k", mo="homo", show=False,
                        javascript="cdn")

    assert "HOMO" in html and "weight in" in html
