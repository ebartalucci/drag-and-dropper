"""
Tests for band alignment: reading an electrostatic potential off a volumetric
file, reducing it to the two numbers an alignment needs, and putting two
calculations on one energy scale.

The cube files are written here rather than kept as fixtures - a cube is a
short header and a list of numbers, and writing one out is the shortest way to
say what the parser is being asked to cope with - and the profiles are built
from a slab whose answers are known in advance, so every number the analyser
produces can be checked against the one it was constructed to have.
"""
from pathlib import Path

import numpy as np
import pytest

from d2d.analysers.alignment import (
    Alignment,
    align,
    layer_spacing,
    macroscopic_average,
    plane_minima,
    reference,
)
from d2d.core.electronic import ElectrostaticPotential
from d2d.parsers import parse
from d2d.parsers.cube import potential, read_cube, read_profile, write_profile

BOHR = 0.529177210903
HARTREE = 27.211386245988


# ------------------------------------------------------------------- fixtures


def write_cube(path: Path, values, *, shape, voxel=(0.2, 0.2, 0.2),
               atoms=((1, 1.0, 0.0, 0.0, 0.0),)) -> Path:
    """One Gaussian cube, in the units and the ordering CP2K writes them."""
    nx, ny, nz = shape
    lines = ["-Quickstep-", "HARTREE POTENTIAL",
             f"{len(atoms):5d}    0.000000    0.000000    0.000000"]
    for n, step in zip(shape, voxel):
        row = [0.0, 0.0, 0.0]
        row[len(lines) - 3] = step
        lines.append(f"{n:5d} {row[0]:11.6f} {row[1]:11.6f} {row[2]:11.6f}")
    for number, charge, x, y, z in atoms:
        lines.append(f"{number:5d} {charge:11.6f} {x:11.6f} {y:11.6f} {z:11.6f}")

    flat = np.asarray(values, dtype=float).reshape(nx * ny * nz)
    for start in range(0, len(flat), 6):
        lines.append(" ".join(f"{v:12.5E}" for v in flat[start:start + 6]))
    path.write_text("\n".join(lines) + "\n")
    return path


def slab_profile(n_points=800, height=40.0, n_planes=8, spacing=3.0,
                 depth=8.0, dipole=0.0, offset=0.0):
    """
    A slab's planar potential, made to order: `n_planes` Gaussian wells
    `spacing` apart in the middle of the cell, vacuum either side, and the
    outer vacuum raised by `dipole` so the two faces disagree by exactly that
    much while the interior the reference is taken from is untouched - which is
    what a surface dipole does.
    """
    z = np.linspace(0.0, height, n_points, endpoint=False)
    centre = height / 2
    planes = centre + (np.arange(n_planes) - (n_planes - 1) / 2) * spacing
    profile = np.zeros(n_points)
    for plane in planes:
        profile -= depth * np.exp(-((z - plane) / 0.35) ** 2)
    profile[z > planes[-1] + spacing] += dipole
    return z, profile + offset, planes


def make_potential(**how) -> ElectrostaticPotential:
    z, profile, _ = slab_profile(**how)
    height = how.get("height", 40.0)
    return ElectrostaticPotential(
        profile=profile, coordinates=z, axis=2,
        cell=np.diag([10.0, 10.0, height]),
        shape=(10, 10, len(z)), name="slab",
    )


# --------------------------------------------------------------- the cube file


def test_read_cube_gives_the_planar_average(tmp_path):
    """
    The profile is the mean over the plane at each point of the third axis,
    and its units are eV and Angstrom whatever the file was written in.
    """
    shape = (3, 4, 5)
    grid = np.arange(np.prod(shape), dtype=float).reshape(shape)
    write_cube(tmp_path / "v.cube", grid, shape=shape)

    raw = read_cube(tmp_path / "v.cube")
    assert raw["shape"] == shape
    assert raw["units"] == {"energy": "eV", "length": "Angstrom"}
    np.testing.assert_allclose(raw["profile"], grid.mean(axis=(0, 1)) * HARTREE,
                               rtol=1e-6)
    # the voxel came out of the file in Bohr and is Angstrom now
    np.testing.assert_allclose(np.diag(raw["voxel"]), 0.2 * BOHR, rtol=1e-9)


def test_the_blocked_read_matches_the_whole_one(tmp_path):
    """
    The third axis is averaged a block at a time, so that a file too big to
    hold is still read; it must give what holding it would have.
    """
    from d2d.parsers import cube as cube_module

    shape = (6, 7, 8)
    rng = np.random.default_rng(0)
    grid = rng.normal(size=shape)
    write_cube(tmp_path / "v.cube", grid, shape=shape)

    blocked = read_cube(tmp_path / "v.cube")["profile"]
    kept = read_cube(tmp_path / "v.cube", keep_grid=True)
    np.testing.assert_allclose(blocked, kept["profile"], rtol=1e-6)
    np.testing.assert_allclose(kept["grid"] / HARTREE, grid, rtol=1e-4)

    # and again with a block small enough to fall inside a plane
    old, cube_module._BLOCK_BYTES = cube_module._BLOCK_BYTES, 64
    try:
        np.testing.assert_allclose(read_cube(tmp_path / "v.cube")["profile"],
                                   blocked, rtol=1e-6)
    finally:
        cube_module._BLOCK_BYTES = old


def test_columns_that_run_together_are_still_read(tmp_path):
    """
    A cube is written in Fortran's E13.5, which is one character too narrow for
    '-1.23456E-260': such a value runs into the column before it and there is
    no whitespace left to split on. It is still six numbers.
    """
    values = np.array([-2.24928E-260, -2.39325E-254, -2.16285E-248,
                       -1.0, 2.5, -3.5, 0.5, -0.25, 1.0, 2.0, -1.5, 0.0])
    header = ["comment", "HARTREE POTENTIAL",
              "    1    0.0 0.0 0.0", "    1    0.2 0.0 0.0",
              "    2    0.0 0.2 0.0", "    6    0.0 0.0 0.2",
              "    1    1.0 0.0 0.0 0.0"]
    body = ["".join(f"{v:13.5E}" for v in values[start:start + 6])
            for start in (0, 6)]
    (tmp_path / "tight.cube").write_text("\n".join(header + body) + "\n")

    raw = read_cube(tmp_path / "tight.cube")
    np.testing.assert_allclose(raw["profile"] / HARTREE,
                               values.reshape(1, 2, 6).mean(axis=(0, 1)),
                               rtol=1e-6)


def test_a_truncated_cube_says_so(tmp_path):
    shape = (2, 2, 4)
    write_cube(tmp_path / "v.cube", np.zeros(shape), shape=shape)
    text = (tmp_path / "v.cube").read_text().splitlines()
    (tmp_path / "v.cube").write_text("\n".join(text[:-1]) + "\n")

    with pytest.raises(ValueError, match="2x2x4"):
        read_cube(tmp_path / "v.cube")


def test_the_atoms_come_along(tmp_path):
    write_cube(tmp_path / "v.cube", np.zeros((2, 2, 2)), shape=(2, 2, 2),
               atoms=((82, 4.0, 1.0, 2.0, 3.0), (53, 7.0, 0.0, 0.0, 0.0)))
    pot = potential(tmp_path / "v.cube")
    assert pot.structure.species == ["Pb", "I"]
    np.testing.assert_allclose(pot.structure.positions[0], np.array([1, 2, 3]) * BOHR,
                               rtol=1e-9)


def test_the_profile_file_is_a_round_trip(tmp_path):
    """
    A cube read once is written out as a '.dat' planar average and read back
    as the same curve - the point being that the second read is instant.
    """
    z, profile, _ = slab_profile(n_points=64, height=12.8)
    pot = ElectrostaticPotential(profile=profile, coordinates=z,
                                 cell=np.diag([5.0, 5.0, 12.8]),
                                 shape=(4, 4, 64), name="slab")
    write_profile(pot, tmp_path / "slab.dat")

    back = potential(tmp_path / "slab.dat")
    np.testing.assert_allclose(back.profile, pot.profile, atol=1e-4)
    np.testing.assert_allclose(back.coordinates, pot.coordinates, atol=1e-4)
    assert back.shape == pot.shape
    assert read_profile(tmp_path / "slab.dat")["units"]["energy"] == "eV"


def test_parse_reaches_the_cube(tmp_path):
    write_cube(tmp_path / "run-v_hartree-1_0.cube", np.zeros((2, 2, 4)),
               shape=(2, 2, 4))
    pot = parse("cube", "potential",
                {"cube": tmp_path / "run-v_hartree-1_0.cube"})
    assert pot.n_points == 4
    assert parse("cube", "structure",
                 {"cube": tmp_path / "run-v_hartree-1_0.cube"}).species == ["H"]


def test_the_height_is_the_interlayer_spacing_not_the_vector():
    """
    A sheared cell's third vector is longer than the distance between the
    planes the average is taken over; the profile runs over the distance.
    """
    cell = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [3.0, 4.0, 20.0]])
    pot = ElectrostaticPotential(profile=np.zeros(10), coordinates=np.zeros(10),
                                 axis=2, cell=cell)
    assert np.linalg.norm(cell[2]) > 20.0
    assert pot.height == pytest.approx(20.0)
    assert pot.spacing == pytest.approx(2.0)


# ------------------------------------------------------------- finding the slab


def test_the_atomic_planes_are_found_where_they_were_put():
    pot = make_potential(n_planes=8, spacing=3.0)
    _, _, planes = slab_profile(n_planes=8, spacing=3.0)

    found = pot.coordinates[plane_minima(pot)]
    assert len(found) == 8
    np.testing.assert_allclose(found, planes, atol=pot.spacing)
    assert layer_spacing(pot) == pytest.approx(3.0, abs=0.05)


def test_a_bumpy_well_still_counts_once():
    """One minimum per excursion below the cutoff, not one per wobble."""
    z = np.linspace(0, 10, 400)
    profile = np.where((z > 4) & (z < 6), -5 + 0.05 * np.sin(z * 40), 0.0)
    pot = ElectrostaticPotential(profile=profile, coordinates=z,
                                 cell=np.diag([1.0, 1.0, 10.0]))
    assert len(plane_minima(pot, cutoff=-1.0)) == 1


def test_the_macroscopic_average_flattens_the_oscillation():
    """
    Averaged over exactly one period, a periodic profile comes out flat - which
    is the whole reason for doing it.
    """
    z = np.linspace(0, 12, 600, endpoint=False)
    profile = 2.0 * np.cos(2 * np.pi * z / 3.0) - 1.5
    pot = ElectrostaticPotential(profile=profile, coordinates=z,
                                 cell=np.diag([1.0, 1.0, 12.0]))

    smoothed = macroscopic_average(pot, period=3.0)
    assert np.ptp(smoothed) < 0.05
    assert smoothed.mean() == pytest.approx(-1.5, abs=1e-2)


# --------------------------------------------------- reducing one calculation


def test_the_whole_cell_average_is_the_mean():
    z = np.linspace(0, 10, 100)
    profile = np.sin(z)
    pot = ElectrostaticPotential(profile=profile, coordinates=z,
                                 cell=np.diag([1.0, 1.0, 10.0]))
    got = reference(pot, method="whole", vbm=-4.0, band_gap=1.5, name="bulk")
    assert got.average == pytest.approx(profile.mean())
    assert got.vacuum is None            # a bulk cell has no vacuum to read
    assert got.cbm == pytest.approx(-2.5)
    assert got.band_gap == pytest.approx(1.5)


def test_a_window_average_covers_what_it_was_asked_for():
    pot = make_potential()
    got = reference(pot, method="window", window=(15.0, 25.0))
    inside = (pot.coordinates >= 15.0) & (pot.coordinates <= 25.0)
    assert got.average == pytest.approx(pot.profile[inside].mean())
    assert got.window == (15.0, 25.0)


def test_the_plateau_runs_between_the_planes_it_was_given():
    pot = make_potential(n_planes=8, spacing=3.0)
    planes = pot.coordinates[plane_minima(pot)]

    got = reference(pot, method="plateau", planes=(1, -2))
    assert got.window[0] == pytest.approx(planes[1])
    assert got.window[1] == pytest.approx(planes[-2])


def test_asking_for_a_plane_that_is_not_there_says_which_are():
    pot = make_potential(n_planes=4)
    with pytest.raises(IndexError, match="only 4 atomic planes"):
        reference(pot, method="plateau", planes=(0, 9))


def test_the_two_faces_are_read_separately():
    """
    A slab with a dipole across it puts the vacuum at a different height on
    each side, and which one is wanted depends on which face is being asked
    about - so both are kept and neither is chosen for the caller.
    """
    pot = make_potential(dipole=0.6)
    got = reference(pot, method="plateau", vacuum="auto")

    assert got.vacuum_left == pytest.approx(0.0, abs=1e-6)
    assert got.vacuum_right == pytest.approx(0.6, abs=1e-6)
    assert got.dipole == pytest.approx(0.6, abs=1e-6)
    assert got.vacuum == pytest.approx(0.6)                  # the higher face
    assert reference(pot, vacuum="left").vacuum == pytest.approx(0.0, abs=1e-6)
    assert reference(pot, vacuum=1.25).vacuum == pytest.approx(1.25)
    assert reference(pot, vacuum=None).vacuum is None


def test_the_work_function_is_the_vacuum_above_the_fermi_level():
    pot = make_potential(dipole=0.0)
    got = reference(pot, method="plateau", vacuum="auto", fermi=-4.5)
    assert got.work_function == pytest.approx(4.5, abs=1e-6)


def test_an_unknown_method_says_what_the_methods_are():
    with pytest.raises(ValueError, match="whole"):
        reference(make_potential(), method="guess")


def test_reference_reads_an_electronic_structure(make_electronic_structure):
    run = make_electronic_structure()
    run.vbm, run.cbm = -4.0, -2.0
    got = reference(make_potential(), levels=run)
    assert (got.vbm, got.cbm) == (-4.0, -2.0)
    assert got.fermi == pytest.approx(run.fermi_level)
    # anything passed explicitly wins over the run
    assert reference(make_potential(), levels=run, vbm=-3.0).vbm == -3.0


# ------------------------------------------------------------- the alignment


def test_the_shift_is_the_difference_between_the_references():
    """
    Two identical calculations whose potentials differ by a constant are the
    same physics on two zeros: the alignment must find exactly that constant
    and nothing else.
    """
    bulk = reference(make_potential(offset=0.0), method="plateau",
                     vbm=-4.0, cbm=-2.0, name="bulk")
    slab = reference(make_potential(offset=1.7), method="plateau",
                     vbm=-2.3, cbm=-0.3, name="slab")

    lineup = align(bulk, slab)
    assert lineup.delta_v == pytest.approx(-1.7, abs=1e-6)
    # the edges were moved by the same 1.7, so there is no real offset
    assert lineup.valence_offset == pytest.approx(0.0, abs=1e-6)
    assert lineup.conduction_offset == pytest.approx(0.0, abs=1e-6)
    assert lineup.delta_p == pytest.approx(0.0, abs=1e-6)


def test_a_real_offset_survives_the_shift():
    bulk = reference(make_potential(offset=0.0), method="plateau",
                     vbm=-4.0, cbm=-2.0, name="bulk")
    slab = reference(make_potential(offset=1.7), method="plateau",
                     vbm=-2.3 - 0.4, cbm=-0.3 + 0.25, name="slab")

    lineup = align(bulk, slab)
    assert lineup.valence_offset == pytest.approx(-0.4, abs=1e-6)
    assert lineup.conduction_offset == pytest.approx(0.25, abs=1e-6)


def test_the_ionization_potential_is_the_vbm_below_the_slabs_vacuum():
    """
    The bulk VBM sits 4.0 eV below the bulk's own average potential; the slab
    puts its vacuum 0.6 eV above its own. Aligned, the electron has to climb
    4.6 eV, wherever the two calculations happened to put their zeros.
    """
    bulk = reference(make_potential(offset=0.0), method="whole",
                     vbm=make_potential().profile.mean() - 4.0, name="bulk")
    slab_pot = make_potential(offset=12.0)
    slab = reference(slab_pot, method="whole",
                     vacuum=slab_pot.profile.mean() + 0.6, name="slab")

    lineup = align(bulk, slab)
    assert lineup.ionization_potential == pytest.approx(4.6, abs=1e-6)
    assert lineup.vbm_vs_vacuum == pytest.approx(-4.6, abs=1e-6)


def test_the_vacuum_moves_by_what_the_surface_does_to_it():
    """
    Two slabs of the same material, one with something on its surface: on the
    common reference the whole of the difference is where they put the vacuum,
    which is the change in work function.
    """
    pristine = reference(make_potential(offset=0.0), method="plateau",
                         vacuum="right", fermi=-5.0, name="pristine")
    passivated = reference(make_potential(offset=2.0, dipole=0.35),
                           method="plateau", vacuum="right", name="passivated")

    lineup = align(pristine, passivated)
    assert lineup.delta_p == pytest.approx(0.35, abs=1e-6)
    assert lineup.delta_work_function == pytest.approx(0.35, abs=1e-6)


def test_the_work_function_change_is_delta_p_when_that_is_all_there_is():
    """
    With only the potentials, the change in work function is the change in
    vacuum level - two slabs of the same material share an interior, so on the
    common reference their Fermi levels coincide. That is what the
    plot_hartree_cube.py scripts reported, and it is what comes out here.
    """
    lineup = align(make_potential(offset=0.0), make_potential(offset=2.0, dipole=0.35),
                   method="plateau", vacuum="right")

    assert lineup.delta_work_function == pytest.approx(lineup.delta_p)
    assert not lineup.from_fermi_levels
    assert lineup.fermi_offset is None
    assert "(= delta_P)" in lineup.describe()


def test_two_fermi_levels_give_the_stronger_answer_and_say_how_far_off_it_is():
    """
    Given both Fermi levels, the work function of each side is had inside its
    own calculation and no alignment is needed for it. That is the stronger
    statement, and it differs from delta_P by exactly how far apart the two
    Fermi levels sit once aligned - which is the check on the assumption
    delta_P makes.
    """
    lineup = align(make_potential(offset=0.0), make_potential(offset=2.0, dipole=0.35),
                   method="plateau", vacuum="right",
                   bulk_fermi=-6.571, slab_fermi=-5.210)

    assert lineup.from_fermi_levels
    assert lineup.delta_work_function == pytest.approx(
        lineup.slab.work_function - lineup.bulk.work_function
    )
    # delta_P + what the alignment says the Fermi levels do
    assert lineup.delta_work_function == pytest.approx(
        lineup.delta_p - lineup.fermi_offset
    )
    assert "(from both Fermi levels)" in lineup.describe()


def test_two_sides_that_really_do_share_an_interior_agree(tmp_path):
    """
    When the Fermi levels do sit at the same place relative to their own
    reference - which is what delta_P assumes - the two ways of asking give
    the same number, and the offset between them is zero.
    """
    bulk = reference(make_potential(offset=0.0), method="plateau",
                     vacuum="right", fermi=-6.571, name="bulk")
    # the same Fermi level, moved by exactly what the potential was moved by
    slab = reference(make_potential(offset=2.0, dipole=0.35), method="plateau",
                     vacuum="right", fermi=-6.571 + 2.0, name="slab")

    lineup = align(bulk, slab)
    assert lineup.fermi_offset == pytest.approx(0.0, abs=1e-6)
    assert lineup.delta_work_function == pytest.approx(lineup.delta_p, abs=1e-6)


def test_align_makes_the_references_itself():
    """
    Given raw potentials, `align` reduces each side for you, and the two sides
    can be told apart with a `bulk_`/`slab_` prefix.
    """
    lineup = align(make_potential(offset=0.0), make_potential(offset=1.7),
                   method="plateau", bulk_vbm=-4.0, slab_vacuum="right")
    assert lineup.bulk.method == "plateau"
    assert lineup.slab.method == "plateau"
    assert lineup.bulk.name == "bulk" and lineup.slab.name == "slab"
    assert lineup.bulk.vbm == -4.0 and lineup.slab.vbm is None
    assert lineup.delta_v == pytest.approx(-1.7, abs=1e-6)


def test_a_ready_made_reference_is_not_configured_again():
    made = reference(make_potential(), method="whole", name="bulk")
    with pytest.raises(TypeError, match="already a PotentialReference"):
        align(made, make_potential(), bulk_method="plateau")


def test_the_aligned_profile_is_the_slab_moved_onto_the_bulk():
    lineup = align(make_potential(offset=0.0), make_potential(offset=1.7),
                   bulk_method="whole", slab_method="whole")
    moved = lineup.aligned_profile()
    np.testing.assert_allclose(moved.profile,
                               lineup.slab.potential.profile + lineup.delta_v)


def test_what_is_missing_comes_back_as_none_not_as_an_error():
    """Nothing is required: a side that says nothing about its levels simply
    contributes nothing to the report."""
    lineup = align(make_potential(offset=0.0), make_potential(offset=1.0),
                   bulk_method="whole", slab_method="whole", slab_vacuum=None)
    assert lineup.ionization_potential is None
    assert lineup.delta_p is None
    assert lineup.valence_offset is None
    assert isinstance(lineup.describe(), str)
    assert set(lineup.values) >= {"delta_v", "delta_p", "ionization_potential"}


def test_describe_says_the_numbers_it_found():
    lineup = align(make_potential(offset=0.0), make_potential(offset=1.7),
                   bulk_method="whole", bulk_vbm=-4.0, bulk_cbm=-2.0,
                   slab_method="plateau", slab_vacuum="right")
    text = lineup.describe()
    assert "delta_V" in text and "ionization potential" in text
    assert f"{lineup.delta_v:9.3f}" in text


# ------------------------------------------------------------------ the picture


class TestDrawing:
    """The figures, drawn headless: they must run and put something on the axes."""

    @pytest.fixture(autouse=True)
    def _agg(self):
        matplotlib = pytest.importorskip("matplotlib",
                                         reason="plotting needs matplotlib")
        matplotlib.use("Agg")

    @pytest.fixture
    def lineup(self) -> Alignment:
        return align(make_potential(offset=0.0), make_potential(offset=1.7, dipole=0.4),
                     bulk_method="whole", bulk_vbm=-4.0, bulk_cbm=-2.0,
                     slab_method="plateau", slab_vacuum="right",
                     slab_vbm=-2.1, slab_cbm=-0.2)

    def test_the_potential_draws(self):
        from d2d.plotters.alignment import build_potential_figure

        got = reference(make_potential(), method="macroscopic", name="slab")
        fig = build_potential_figure(got)
        assert fig.axes[0].get_xlabel() == "z (Å)"
        assert len(fig.axes[0].lines) >= 2      # the profile and its macroscopic

    def test_both_panels_draw(self, lineup):
        from d2d.plotters.alignment import build_alignment_figure

        fig = build_alignment_figure(lineup)
        assert len(fig.axes) == 2
        assert len(fig.axes[0].lines) >= 2      # one profile per side

    def test_two_cells_of_different_heights_are_lined_up_along_z(self):
        """
        A passivator makes one cell taller than the other. Drawn each from its
        own zero the two slabs sit side by side and the superposition that is
        the whole check cannot be seen, so z = 0 goes to the middle of each.
        """
        from d2d.plotters.alignment import build_alignment_figure

        lineup = align(make_potential(height=40.0),
                       make_potential(height=52.0, offset=1.7),
                       method="plateau")

        drawn = _curves(build_alignment_figure(lineup, panels="profiles"))
        assert _span(drawn["bulk"])[0] == pytest.approx(-20.0, abs=0.2)
        assert _span(drawn["slab"])[0] == pytest.approx(-26.0, abs=0.2)
        assert _span(drawn["slab"])[1] == pytest.approx(26.0, abs=0.2)
        # and both slabs, centred in their cells, end up on top of each other
        assert _first_plane(drawn["bulk"]) == pytest.approx(_first_plane(drawn["slab"]),
                                                        abs=0.2)

    def test_the_cells_own_numbering_can_be_kept(self):
        """
        'cell' is the frame a window is typed in, so the drawing can be put
        back in it - and the axis says which frame it is either way.
        """
        from d2d.plotters.alignment import build_alignment_figure

        lineup = align(make_potential(height=40.0),
                       make_potential(height=52.0, offset=1.7),
                       method="plateau")

        figure = build_alignment_figure(lineup, panels="profiles", origin="cell")
        assert _span(_curves(figure)["bulk"])[0] == pytest.approx(0.0, abs=0.2)
        assert figure.axes[0].get_xlabel() == "z (Å)"

        centred = build_alignment_figure(lineup, panels="profiles")
        assert "middle of the cell" in centred.axes[0].get_xlabel()

    def test_a_slab_that_is_not_centred_lines_up_on_its_planes(self):
        """
        'centre' assumes the slab sits in the middle of its cell. When it does
        not, 'planes' lines the two up on the atoms themselves instead.
        """
        from d2d.plotters.alignment import build_alignment_figure

        centred = make_potential(height=40.0)
        # the same slab, with the vacuum all on one side
        z, profile, _ = slab_profile(height=40.0)
        rolled = ElectrostaticPotential(
            profile=np.roll(profile, -150) + 1.7, coordinates=z, axis=2,
            cell=np.diag([10.0, 10.0, 40.0]), shape=(10, 10, len(z)),
        )

        lineup = align(centred, rolled, method="plateau")

        figure = build_alignment_figure(lineup, panels="profiles",
                                        origin="planes")
        drawn = _curves(figure)
        assert "middle of the slab" in figure.axes[0].get_xlabel()
        assert _first_plane(drawn["bulk"]) == pytest.approx(_first_plane(drawn["slab"]),
                                                        abs=0.2)

        # the middle of the cell would not have done it: the slab is not there
        by_cell = _curves(build_alignment_figure(lineup, panels="profiles"))
        assert abs(_first_plane(by_cell["bulk"])
                   - _first_plane(by_cell["slab"])) == pytest.approx(7.5, abs=0.2)

    def test_an_unknown_origin_says_what_the_origins_are(self, lineup):
        from d2d.plotters.alignment import build_alignment_figure

        with pytest.raises(ValueError, match="not a place to put"):
            build_alignment_figure(lineup, origin="middle")

    def test_one_panel_at_a_time(self, lineup):
        from d2d.plotters.alignment import build_alignment_figure

        assert len(build_alignment_figure(lineup, panels="profiles").axes) == 1
        assert len(build_alignment_figure(lineup, panels="levels").axes) == 1

    def test_the_levels_panel_survives_having_no_levels(self):
        from d2d.plotters.alignment import build_alignment_figure

        bare = align(make_potential(), make_potential(offset=1.0),
                     bulk_method="whole", slab_method="whole", slab_vacuum=None)
        build_alignment_figure(bare, panels="levels")

    def test_a_reference_without_a_potential_says_so(self):
        from d2d.plotters.alignment import build_potential_figure

        got = reference(np.linspace(-5, 0, 50), method="whole", name="bare")
        with pytest.raises(ValueError, match="did not keep its potential"):
            build_potential_figure(got)

    def test_the_plotter_reaches_through_the_package(self, lineup, tmp_path):
        from d2d.plotters import plot_alignment

        plot_alignment(lineup, output_file=tmp_path / "alignment.png")
        assert (tmp_path / "alignment.png").is_file()


# ------------------------------------------------------------------- the window


@pytest.fixture(scope="module")
def qt_app():
    """One QApplication for the whole module; Qt allows no more than one."""
    pytest.importorskip("PyQt5", reason="the window needs PyQt5")
    from PyQt5.QtWidgets import QApplication

    yield QApplication.instance() or QApplication([])


class TestInTheWindow:
    """
    The Analysis panel doing an alignment, driven as a user would drive it.

    It is the first analysis wanting two runs of the *same* kind, so what is
    checked here is mostly that: two menus, told apart by name rather than by
    structure, reaching the drawing call as the two sides it asked for.
    """

    @pytest.fixture(autouse=True)
    def _headless(self):
        import os

        pytest.importorskip("PyQt5", reason="the window needs PyQt5")
        matplotlib = pytest.importorskip("matplotlib",
                                         reason="the window needs matplotlib")
        matplotlib.use("Agg")
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    @pytest.fixture
    def folder(self, tmp_path) -> Path:
        """A folder holding two potential cubes, as a run that wrote them."""
        for name, offset in (("pristine", 0.0), ("passivated", 1.7)):
            z, profile, _ = slab_profile(n_points=40, height=8.0, n_planes=4,
                                         spacing=1.2, offset=offset)
            # a cube of one column of grid points is still a cube, and its
            # planar average is the profile itself
            write_cube(tmp_path / f"{name}-v_hartree-1_0.cube",
                       profile / HARTREE, shape=(1, 1, 40),
                       voxel=(0.2, 0.2, 8.0 / 40 / BOHR))
        return tmp_path

    @pytest.fixture
    def panel(self, qt_app, folder, tmp_path):
        """
        The panel set to Band alignment, pointed at the folder.

        Nothing is read here: both cubes are offered as runs the folder holds
        and nothing has read, and choosing one is what reads it - which is the
        path a user takes, and the one worth testing.
        """
        from d2d.gui.main_window import MainWindow
        from d2d.gui.session import Session
        from d2d.projects import Projects

        session = Session(folder, projects=Projects(tmp_path / "projects.json"))
        window = MainWindow(session)
        panel = window.centralWidget().widget(1).panels[0]
        labels = [panel.kind.itemText(i) for i in range(panel.kind.count())]
        panel.kind.setCurrentIndex(labels.index("Band alignment"))
        panel.refresh_sources()
        yield panel
        window.close()

    @staticmethod
    def _choose(panel, which: int, saying: str) -> None:
        combo = panel.source.combos[which]
        for index in range(combo.count()):
            if saying in combo.itemText(index):
                combo.setCurrentIndex(index)
                return
        raise AssertionError(
            f"no run saying {saying!r} in menu {which}: "
            + ", ".join(combo.itemText(i) for i in range(combo.count()))
        )

    def test_the_analysis_is_on_the_menu(self, panel):
        assert panel.analysis.key == "alignment"
        assert panel.analysis.structures == ("potential", "potential")
        assert len(panel.source.combos) == 2

    def test_every_cube_in_the_folder_is_offered_in_both_menus(self, panel):
        """
        Both of them, not the newer one: a folder holding the potentials of
        two slabs holds two runs, which is the usual shape of an alignment.
        """
        for combo in panel.source.combos:
            offered = [combo.itemText(i) for i in range(combo.count())]
            assert any("pristine" in text for text in offered), offered
            assert any("passivated" in text for text in offered), offered

    def test_the_bulk_menu_can_be_left_empty(self, panel):
        """It is optional, so its menu offers nothing as its first entry."""
        assert panel.source.combos[1].itemData(0) is None
        assert panel.source.combos[0].itemData(0) is not None

    def test_two_runs_of_one_kind_reach_the_drawing_as_two_sides(self, panel):
        """
        The thing this analysis needed that no other did: `runs` keyed by the
        slot's name, so that the second potential does not overwrite the first.
        """
        self._choose(panel, 0, "passivated")
        self._choose(panel, 1, "pristine")

        runs = panel.source.runs()
        assert set(runs) == {"slab", "bulk"}
        assert "passivated" in runs["slab"].name
        assert "pristine" in runs["bulk"].name

    def test_a_menu_keeps_its_choice_when_another_run_is_read(self, panel):
        """
        Reading one side tells every panel, and every menu rebuilds itself.
        The other side's choice has to survive that: it is the same entry, but
        a rebuilt menu holds a new object for it, so a menu matching by
        identity would quietly fall back to its first entry - and with the
        bulk slot optional, that entry is 'none'.
        """
        self._choose(panel, 0, "passivated")
        self._choose(panel, 1, "pristine")
        before = panel.source.combos[1].currentText()

        panel.session.load_found(
            panel.session.found[panel.source.combos[0].currentData()[1]]
        )

        assert panel.source.combos[1].currentText() == before

    def test_running_it_draws_and_says_what_it_found(self, panel):
        self._choose(panel, 0, "passivated")
        self._choose(panel, 1, "pristine")
        panel.processing.currentWidget().slab.method.setCurrentText("window")
        panel.processing.currentWidget().slab.where.setText("2:6")
        panel.processing.currentWidget().bulk.method.setCurrentText("window")
        panel.processing.currentWidget().bulk.where.setText("2:6")
        panel.processing.currentWidget().levels.setText("bulk vbm=-4.0 cbm=-2.0")

        panel.run()

        assert len(panel.figure.axes) == 2
        summary = panel.summary.toPlainText()
        assert "delta_V" in summary
        assert "1.700" in summary          # the two profiles differ by exactly this

    def test_one_potential_alone_draws_that_one(self, panel):
        """The bulk side is optional: with only a slab, its profile is drawn."""
        self._choose(panel, 0, "passivated")

        panel.run()

        assert len(panel.figure.axes) == 1
        assert "average potential" in panel.summary.toPlainText()

    def test_no_potential_at_all_is_refused_rather_than_drawn(self, panel, monkeypatch):
        said = []
        monkeypatch.setattr(
            "d2d.gui.analysis_tab.QMessageBox.critical",
            lambda *args, **how: said.append(args[2]),
        )
        panel.source.combos[0].setCurrentIndex(-1)
        panel.run()
        assert said and "slab" in said[0]

    def test_a_mistyped_level_says_what_a_level_looks_like(self, panel, monkeypatch):
        said = []
        monkeypatch.setattr(
            "d2d.gui.analysis_tab.QMessageBox.critical",
            lambda *args, **how: said.append(args[2]),
        )
        self._choose(panel, 0, "passivated")
        panel.processing.currentWidget().levels.setText("bulk vbm=nonsense")
        panel.run()
        assert said and "number in eV" in said[0]

    def test_a_side_read_from_another_folder_is_still_offered(
        self, panel, tmp_path, folder
    ):
        """
        The two sides of an alignment are two calculations, and they need not
        be in one folder. A run already read stays loaded when the folder
        being looked at changes, so the second one joins the first in both
        menus rather than replacing it.
        """
        self._choose(panel, 0, "passivated")
        panel.source.runs()                    # choosing it is what reads it

        elsewhere = tmp_path / "another run"
        elsewhere.mkdir()
        z, profile, _ = slab_profile(n_points=40, height=8.0, n_planes=4,
                                     spacing=1.2, offset=-3.0)
        write_cube(elsewhere / "elsewhere-v_hartree-1_0.cube", profile / HARTREE,
                   shape=(1, 1, 40), voxel=(0.2, 0.2, 8.0 / 40 / BOHR))

        panel.session.project_dir = elsewhere
        panel.refresh_sources()

        offered = [panel.source.combos[0].itemText(i)
                   for i in range(panel.source.combos[0].count())]
        assert any("passivated" in text for text in offered), offered
        assert any("elsewhere" in text for text in offered), offered


def _curves(figure) -> dict:
    """The named curves of a profiles panel, by the side each belongs to."""
    return {line.get_label().split(" (")[0]: line
            for line in figure.axes[0].lines
            if not line.get_label().startswith("_")}


def _span(line) -> tuple:
    x = line.get_xdata()
    return float(x[0]), float(x[-1])


def _first_plane(line) -> float:
    """Where along z this profile's first atomic plane is drawn."""
    x, y = line.get_xdata(), line.get_ydata()
    return float(x[plane_minima(y)[0]])
