"""
Tests for the 3D viewer and the charge plotter built on it.

What comes out is a page, so the checks are on what the page holds: the atoms
that went in, the colour every atom was given, the ends of the scale, the
legend. The drawing itself is 3Dmol.js's business and is not tested here; what
is tested is that everything it needs was worked out in Python and handed over.

Nothing opens a browser: `show=False` everywhere, and `webbrowser.open` is
replaced in the one test about showing.
"""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from d2d.core.structure import Structure
from d2d.parsers import parse
from d2d.plotters.charges import plot_charges
from d2d.plotters.molecule3d import CDN, molecule_html, view_molecule

DATA = Path(__file__).parent / "data"

MOL2 = DATA / "mol2" / "benzene_water.mol2"
ACF = DATA / "bader" / "ACF.dat"
TOPOLOGY = DATA / "bader" / "DMPES.pdb"


def water():
    """A structure that expects nothing of the reference data."""
    return Structure(
        species=["O", "H", "H"],
        positions=[[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.76, 0.59, 0.0]],
        arrays={"charge": np.array([-0.8, 0.4, 0.4])},
        bonds=[[0, 1], [0, 2]],
        bond_orders=["1", "1"],
    )


def loaded(files, software, **options):
    for path in files.values():
        if not Path(path).exists():
            pytest.skip(f"reference data for {software} is not available")
    return parse(software, "structure", files, **options)


def data_of(html):
    """The DATA the page was given, which is everything Python decided."""
    found = re.search(r"const DATA = (\{.*\});", html)
    assert found, "the page carries no data"
    return json.loads(found.group(1))


# --- the general viewer ----------------------------------------------------


def test_every_atom_is_in_the_page():
    data = data_of(molecule_html(water(), javascript="cdn"))

    assert data["xyz"].splitlines()[0] == "3"
    assert data["xyz"].splitlines()[2].startswith("O ")
    assert len(data["info"]) == 3
    assert sum(len(group["atoms"]) for group in data["groups"]) == 3


def test_a_structure_without_positions_is_refused():
    with pytest.raises(ValueError, match="no positions"):
        molecule_html(Structure(species=["H"]), javascript="cdn")


def test_the_atoms_are_coloured_by_the_quantity_asked_for():
    data = data_of(molecule_html(water(), "charge", javascript="cdn"))

    negative, positive, _ = data["colors"]
    assert negative != positive
    assert data["info"][0].startswith("#1   O (O)")
    assert "charge = -0.800" in data["info"][0]


def test_without_a_quantity_the_atoms_are_left_to_the_viewer():
    """No scale means no colour worked out here: 3Dmol.js colours by element."""
    html = molecule_html(water(), javascript="cdn")

    assert data_of(html)["colors"] is None
    assert "coloured by element" in html


def test_a_quantity_the_structure_does_not_have_says_what_it_has():
    with pytest.raises(KeyError, match="positions"):
        molecule_html(water(), "spin", javascript="cdn")


def test_a_quantity_of_the_wrong_length_is_refused():
    with pytest.raises(ValueError, match="2 values but the structure has 3"):
        molecule_html(water(), [0.1, 0.2], javascript="cdn")


def test_a_quantity_that_is_not_a_number_is_refused():
    structure = water()
    structure.set_array("kind", np.array(["a", "b", "c"]))

    with pytest.raises(ValueError, match="not a number per atom"):
        molecule_html(structure, "kind", javascript="cdn")


def test_a_quantity_can_be_given_as_an_array():
    """Anything worked out elsewhere paints the atoms, not only what a file said."""
    data = data_of(molecule_html(water(), [0.0, 1.0, 2.0], javascript="cdn"))

    assert len({tuple(c) for c in data["colors"]}) == 3


def test_the_scale_is_centred_on_zero_when_the_values_have_both_signs():
    html = molecule_html(water(), "charge", javascript="cdn")

    assert "-0.8" in html and "+0.8" in html   # not -0.8 .. +0.4


def test_the_scale_is_not_centred_when_the_values_have_one_sign():
    """An electron count is not a charge; nothing about 0 means anything."""
    structure = water()
    structure.set_array("electrons", np.array([6.2, 0.4, 0.4]))

    html = molecule_html(structure, "electrons", javascript="cdn")
    assert "+0.4" in html and "+6.2" in html


def test_the_ends_of_the_scale_can_be_given():
    html = molecule_html(water(), "charge", vmin=-2.0, vmax=2.0,
                         center=None, javascript="cdn")

    assert "-2" in html and "+2" in html


def test_an_atom_without_a_value_is_grey_rather_than_an_error():
    structure = water()
    structure.set_array("charge", np.array([-0.8, np.nan, 0.4]))

    data = data_of(molecule_html(structure, "charge", javascript="cdn"))
    assert data["colors"][1] == "#bfbfbf"
    assert data["text"][1] == ""


def test_a_colour_map_can_be_turned_round():
    """The same value, the colour from the other end of the ramp."""
    one = data_of(molecule_html(water(), "charge", colormap="bwr",
                                javascript="cdn"))
    other = data_of(molecule_html(water(), "charge", colormap="bwr_r",
                                  javascript="cdn"))

    assert one["colors"][0] == "#0000ff"      # the most negative atom
    assert other["colors"][0] == "#ff0000"


def test_an_unknown_colour_map_says_which_there_are():
    with pytest.raises(ValueError, match="viridis"):
        molecule_html(water(), "charge", colormap="not a map", javascript="cdn")


def test_the_bonds_of_the_file_are_used_when_asked_for():
    data = data_of(molecule_html(water(), bonds="file", javascript="cdn"))

    assert data["bonds"] == [[0, 1, 1], [0, 2, 1]]


def test_the_bonds_are_left_to_the_viewer_by_default():
    """None in the page means 3Dmol.js bonds by distance, as viewers do."""
    assert data_of(molecule_html(water(), javascript="cdn"))["bonds"] is None
    assert data_of(molecule_html(water(), bonds="none", javascript="cdn"))["bonds"] == []


def test_the_cell_is_drawn_as_its_twelve_edges():
    structure = water()
    structure.cell = np.diag([10.0, 10.0, 10.0])

    assert len(data_of(molecule_html(structure, javascript="cdn"))["lines"]) == 12
    assert data_of(molecule_html(structure, show_cell=False,
                                 javascript="cdn"))["lines"] == []


def test_the_atoms_can_be_sized_by_a_quantity():
    """One group of atoms per size, so a big system stays a few calls."""
    groups = data_of(molecule_html(water(), "charge", size_by="charge",
                                   javascript="cdn"))["groups"]

    radii = {group["style"]["sphere"]["radius"] for group in groups}
    assert len(radii) == 2                      # 0.8 once, 0.4 twice
    assert sum(len(group["atoms"]) for group in groups) == 3


def test_a_style_that_does_not_exist_says_which_do():
    with pytest.raises(ValueError, match="spacefill"):
        molecule_html(water(), style="cartoon", javascript="cdn")


def test_the_javascript_comes_from_the_cdn_or_from_a_file(tmp_path):
    assert CDN in molecule_html(water(), javascript="cdn")

    local = tmp_path / "3Dmol-min.js"
    local.write_text("/* a local 3Dmol */")
    html = molecule_html(water(), javascript=str(local))
    assert "/* a local 3Dmol */" in html and CDN not in html


def test_a_javascript_file_that_is_not_there_is_reported():
    with pytest.raises(FileNotFoundError, match="not there"):
        molecule_html(water(), javascript="/no/such/3Dmol-min.js")


def test_it_writes_the_page_where_it_is_asked_to(tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr("webbrowser.open", lambda url: opened.append(url))

    out = tmp_path / "view.html"
    html = view_molecule(water(), "charge", output_file=out, javascript="cdn")

    assert out.read_text() == html
    assert not opened                      # what is saved is not also shown


def test_it_shows_the_page_when_nothing_is_saved(tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr("webbrowser.open", lambda url: opened.append(url))

    view_molecule(water(), javascript="cdn")

    assert len(opened) == 1 and opened[0].startswith("file://")


# --- the charges -----------------------------------------------------------


def test_the_charges_of_a_mol2_are_found_on_their_own():
    """The same call whatever the charges came from: nothing is named here."""
    structure = loaded({"mol2": MOL2}, "mol2")
    data = data_of(plot_charges(structure, show=False, javascript="cdn"))

    assert len(data["colors"]) == structure.n_atoms
    assert data["text"][0].endswith(" e")


def test_a_bader_analysis_is_plotted_by_its_electron_count():
    """ACF.dat holds electrons, not charges, and the legend says so."""
    structure = loaded({"acf": ACF, "topology": TOPOLOGY}, "bader")
    html = plot_charges(structure, show=False, javascript="cdn")

    assert "electrons in the Bader volume" in html
    assert data_of(html)["info"][0].startswith("#1   C (C)")


def test_the_net_charges_of_a_bader_analysis_are_preferred_to_the_electrons():
    structure = loaded({"acf": ACF, "topology": TOPOLOGY}, "bader",
                       valence={"C": 4, "H": 1, "S": 6})
    html = plot_charges(structure, show=False, javascript="cdn")

    assert "charge (e)" in html
    assert "electrons in the Bader volume" not in html


def test_the_charges_can_be_read_from_the_files_themselves(monkeypatch):
    monkeypatch.setattr("webbrowser.open", lambda url: None)
    if not MOL2.exists():
        pytest.skip("reference data for mol2 is not available")

    html = plot_charges({"mol2": MOL2}, "mol2", show=False, javascript="cdn")
    assert "charge (e)" in html


def test_files_without_a_software_are_refused():
    with pytest.raises(ValueError, match="what wrote these files"):
        plot_charges({"mol2": MOL2}, show=False)


def test_a_structure_without_charges_says_what_it_holds():
    structure = Structure(species=["H"], positions=[[0.0, 0.0, 0.0]])

    with pytest.raises(KeyError, match="no charge to plot"):
        plot_charges(structure, show=False, javascript="cdn")


def test_a_charge_can_be_named_when_a_code_calls_it_something_else():
    structure = water()
    structure.set_array("resp", np.array([-0.8, 0.4, 0.4]))

    html = plot_charges(structure, charge="resp", show=False, javascript="cdn")
    assert "resp" in html


def test_negative_charges_are_red_by_default():
    """The convention of an electrostatic map, which 'bwr' would turn round."""
    data = data_of(plot_charges(water(), show=False, javascript="cdn"))

    red, _, blue = data["colors"]
    assert red.startswith("#ff") and blue.endswith("ff")


# --- putting the protons back ----------------------------------------------


def electrons():
    """What a Bader analysis gives: electron counts, and no charge at all."""
    return Structure(
        species=["C", "H", "H"],
        positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        arrays={"bader_charge": np.array([4.5, 0.8, 0.8])},
    )


def test_the_valences_of_the_pseudopotentials_make_the_charges():
    from d2d.plotters.charges import net_charges

    charges = net_charges(electrons(), {"C": 4, "H": 1})

    assert charges == pytest.approx([-0.5, 0.2, 0.2])
    assert charges.sum() == pytest.approx(-0.1)


def test_every_proton_of_the_atom_makes_them_for_an_all_electron_run():
    """'Z' takes the atomic number from the table; nothing is written out."""
    from d2d.plotters.charges import net_charges

    assert net_charges(electrons(), "Z") == pytest.approx([1.5, 0.2, 0.2])


def test_one_number_can_stand_for_every_atom():
    from d2d.plotters.charges import net_charges

    assert net_charges(electrons(), 1) == pytest.approx([-3.5, 0.2, 0.2])


def test_a_species_left_out_of_the_protons_is_reported():
    from d2d.plotters.charges import net_charges

    with pytest.raises(LookupError, match="no proton count given for H"):
        net_charges(electrons(), {"C": 4})


def test_the_protons_need_the_atoms_to_be_named():
    from d2d.plotters.charges import net_charges

    nameless = Structure(positions=[[0.0, 0.0, 0.0]],
                         arrays={"bader_charge": np.array([4.0])})
    with pytest.raises(ValueError, match="once the atoms are named"):
        net_charges(nameless, "Z")


def test_plotting_with_the_protons_gives_a_charge_and_says_so():
    plain = plot_charges(electrons(), show=False, javascript="cdn")
    assert "electrons in the Bader volume" in plain

    charged = plot_charges(electrons(), protons={"C": 4, "H": 1}, show=False,
                           javascript="cdn")
    assert "charge (e)" in charged
    assert "electrons in the Bader volume" not in charged
    assert data_of(charged)["text"][0] == "-0.500 e"


def test_the_atoms_can_be_sized_by_the_charge_just_worked_out():
    """'size by charge' means the one the protons made, not an array there."""
    html = plot_charges(electrons(), protons={"C": 4, "H": 1}, size_by="charge",
                        show=False, javascript="cdn")

    radii = {group["style"]["sphere"]["radius"]
             for group in data_of(html)["groups"]}
    assert len(radii) == 2          # -0.5 once, +0.2 twice


def test_the_protons_are_refused_where_the_charge_is_already_one():
    with pytest.raises(ValueError, match="is a charge already"):
        plot_charges(water(), protons="Z", show=False, javascript="cdn")


@pytest.mark.parametrize("typed,wanted", [
    ("", None),
    ("Z", "Z"),
    ("full", "Z"),
    ("6", 6.0),
    ("C=4 H=1", {"C": 4.0, "H": 1.0}),
    ("C=4, H=1", {"C": 4.0, "H": 1.0}),
])
def test_the_protons_can_be_typed_into_a_field(typed, wanted):
    from d2d.plotters.charges import protons_from_text

    assert protons_from_text(typed) == wanted


def test_a_field_filled_in_wrongly_says_what_it_takes():
    from d2d.plotters.charges import protons_from_text

    with pytest.raises(ValueError, match="'C=4 H=1'"):
        protons_from_text("carbon four")


def test_a_bader_analysis_of_the_reference_run_comes_out_as_a_charge():
    """The whole way through, on the run in tests/data."""
    from d2d.plotters.charges import net_charges

    structure = loaded({"acf": ACF, "topology": TOPOLOGY}, "bader")
    charges = net_charges(structure, {"C": 4, "H": 1, "S": 6})

    assert len(charges) == structure.n_atoms
    # DMPES is a cation: the electrons counted come to one less than the
    # valence the pseudopotentials brought
    assert charges.sum() == pytest.approx(1.0, abs=0.01)


# --- a run of several frames -----------------------------------------------


def test_one_frame_of_a_run_is_drawn():
    trajectory = parse("mol2", "trajectory", {"mol2": MOL2}) if MOL2.exists() \
        else pytest.skip("reference data for mol2 is not available")

    benzene = data_of(molecule_html(trajectory, frame=0, javascript="cdn"))
    water_frame = data_of(molecule_html(trajectory, frame=1, javascript="cdn"))

    assert benzene["xyz"].splitlines()[0] == "12"
    assert water_frame["xyz"].splitlines()[0] == "3"


def test_a_run_with_no_frame_is_refused():
    from d2d.core.trajectory import Trajectory

    with pytest.raises(ValueError, match="no frames"):
        molecule_html(Trajectory([]), javascript="cdn")


def test_something_that_is_not_a_structure_is_refused():
    with pytest.raises(TypeError, match="Structure or a Trajectory"):
        molecule_html({"charge": [1, 2]}, javascript="cdn")
