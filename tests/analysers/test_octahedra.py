"""
Tests for the framework descriptors, on structures whose answer is known by
construction: a cubic perovskite, an a0a0c- one tilted by a chosen angle (in
its own cell and in one turned 45 degrees), a single layer, a vacancy, and
the five-atom unit cell, whose octahedron is linked only to its own images.
"""
import numpy as np
import pytest

from d2d.analysers.octahedra import framework_descriptors
from d2d.core.structure import Structure
from d2d.core.trajectory import Trajectory

A = 6.3


def perovskite(phi=0.0, n=2, layer=False, turned=False, apical=1.0):
    """
    CsPbI3 with the octahedra turned by +-phi about c, alternating from each
    octahedron to the next: a0a0c-. `layer` keeps one sheet in a tall cell
    (apical iodides not shared); `turned` gives the same crystal in a cell
    rotated 45 degrees about c.
    """
    t = np.tan(np.radians(phi))
    species, positions = [], []
    for i in range(n):
        for j in range(n):
            for k in range(1 if layer else n):
                c = np.array([i, j, k]) * A
                s = (-1) ** (i + j + k)
                species += ["Pb", "I", "I", "I"]
                positions += [c, c + [A / 2, s * A / 2 * t, 0],
                              c + [-s * A / 2 * t, A / 2, 0],
                              c + [0, 0, A / 2 * apical]]
                species.append("I" if layer else "Cs")
                positions.append(c - [0, 0, A / 2] if layer else c + A / 2)
    cell = np.diag([n * A, n * A, 30.0 if layer else n * A])
    positions = np.array(positions)
    if turned:
        r = np.array([[1, 1, 0], [-1, 1, 0], [0, 0, np.sqrt(2)]]) / np.sqrt(2)
        positions, cell = positions @ r.T, cell @ r.T
    fractional = positions @ np.linalg.inv(cell)
    fractional -= np.floor(fractional)
    return Structure(species=species, positions=fractional @ cell, cell=cell,
                     pbc=True)


def first(structure, **options):
    return framework_descriptors(structure, **options).frames[0]


def test_a_cubic_perovskite_is_undistorted_untilted_and_3d():
    frame = first(perovskite())
    assert frame.m == 8 and (frame.n == 6).all()
    assert np.allclose(frame.bond_length_distortion, 0)
    assert np.allclose(frame.angle_variance, 0, atol=1e-8)
    assert np.allclose(frame.quadratic_elongation, 1)
    assert np.allclose(frame.tilt_angle, 0, atol=1e-6)
    assert np.allclose(frame.bridge_angles, 180)
    assert frame.sharing == {"corner": 24, "edge": 0, "face": 0}
    assert frame.dimensionality == 3


@pytest.mark.parametrize("turned", [False, True])
def test_an_a0a0c_minus_tilt_is_found_about_c_whatever_the_cell(turned):
    found = framework_descriptors(perovskite(8.0, turned=turned))
    frame = found.frames[0]
    assert np.allclose(np.abs(frame.tilt[:, 2]), 8.0, atol=1e-6)
    assert np.allclose(frame.tilt[:, :2], 0, atol=1e-6)
    assert set(np.sign(frame.tilt[:, 2])) == {-1.0, 1.0}   # alternating
    # in-plane links bend by twice the tilt, the apical ones stay straight
    assert sorted(set(np.round(frame.bridge_angles, 6))) == [164.0, 180.0]
    assert np.allclose(np.abs(found.axes[2]), [0, 0, 1], atol=1e-9)


def test_a_rigid_rotation_does_not_distort():
    frame = first(perovskite(8.0, turned=True))
    assert np.allclose(frame.angle_variance, 0, atol=1e-8)


def test_a_stretched_apical_bond_is_a_distortion_not_a_tilt():
    frame = first(perovskite(apical=1.1))
    assert (frame.bond_length_distortion > 1e-3).all()
    assert (frame.quadratic_elongation > 1.0).all()
    assert np.allclose(frame.tilt_angle, 0, atol=1e-6)


def test_a_layer_is_2d_and_its_tilt_is_in_plane():
    frame = first(perovskite(8.0, layer=True))
    assert frame.dimensionality == 2
    assert np.allclose(np.abs(frame.layer_normal), [0, 0, 1])
    assert np.allclose(frame.in_plane_rotation, 8.0, atol=1e-6)
    assert np.allclose(frame.out_of_plane_tilt, 0, atol=1e-6)


def test_isolated_octahedra_are_0d():
    s = perovskite()
    keep = [i for i, sp in enumerate(s.species) if sp != "Cs"]
    lone = Structure(species=["Pb"] + ["I"] * 6,
                     positions=[[0, 0, 0], [3, 0, 0], [-3, 0, 0], [0, 3, 0],
                                [0, -3, 0], [0, 0, 3], [0, 0, -3]],
                     cell=np.eye(3) * 20, pbc=True)
    frame = first(lone)
    assert frame.dimensionality == 0 and not frame.links
    assert len(keep) == 32


def test_a_vacancy_leaves_two_five_fold_polyhedra_with_partial_numbers():
    s = perovskite()
    gone = 1                                    # an equatorial iodide
    v = Structure(species=[x for i, x in enumerate(s.species) if i != gone],
                  positions=np.delete(s.positions, gone, 0), cell=s.cell, pbc=True)
    frame = first(v)
    five = frame.n == 5
    assert five.sum() == 2
    assert np.isnan(frame.angle_variance[five]).all()
    assert np.isfinite(frame.bond_length_distortion[five]).all()
    assert frame.sharing["corner"] == 23


def test_the_unit_cell_links_an_octahedron_to_its_own_images():
    cell = Structure(species=["Pb", "Cs", "I", "I", "I"],
                     positions=[[0, 0, 0], [A / 2] * 3, [A / 2, 0, 0],
                                [0, A / 2, 0], [0, 0, A / 2]],
                     cell=np.eye(3) * A, pbc=True)
    frame = first(cell)
    assert frame.n.tolist() == [6]
    assert frame.sharing["corner"] == 3 and frame.dimensionality == 3


def test_a_run_gives_series_and_a_thermodynamics_to_check():
    rng = np.random.default_rng(0)
    base = perovskite(5.0)
    frames = [Structure(species=base.species,
                        positions=base.positions + rng.normal(0, 0.05, base.positions.shape),
                        cell=base.cell, pbc=True, info={"time": 10.0 * t})
              for t in range(6)]
    found = framework_descriptors(Trajectory(frames))
    series = found.series()
    assert len(series["angle_variance"]) == 6
    assert np.allclose(series["tilt_c"], 5.0, atol=1.5)
    thermo = found.as_thermodynamics()
    assert np.allclose(thermo.get("time"), 10.0 * np.arange(6))
    assert np.allclose(thermo.get("tilt_angle"), series["tilt_angle"])
    assert "tilt" in found.summary and "3D" in found.summary


def test_a_value_per_octahedron_goes_on_its_metal():
    frame = first(perovskite(8.0))
    on_atoms = frame.per_atom("tilt_angle")
    assert len(on_atoms) == 40
    assert np.isfinite(on_atoms[frame.centers]).all()
    assert np.isnan(np.delete(on_atoms, frame.centers)).all()


# --- inter-octahedral: beta, Delta beta ------------------------------------------


def chiral_layer(d1=0.0, d2=0.0, out_of_plane=False, noise=0.0, rng=None):
    """
    One 2x2 sheet of PbI6 in a tall cell. The equatorial iodides of the a
    chains are pushed sideways (in the plane along b, or out of it along c)
    by d1 between octahedra 0 and 1 and by d2 between 1 and the next 0: each
    octahedron is bent by beta_1 on one side and beta_2 on the other, with
    beta = 180 - 2 atan(2 d / A). The b links stay straight.
    """
    push = np.array([0, 0, 1.0]) if out_of_plane else np.array([0, 1.0, 0])
    species, positions = [], []
    for i in range(2):
        for j in range(2):
            c = np.array([i * A, j * A, 0.0])
            species += ["Pb", "I", "I", "I", "I"]
            positions += [c, c + [A / 2, 0, 0] + (d1 if i == 0 else d2) * push,
                          c + [0, A / 2, 0], c + [0, 0, A / 2], c - [0, 0, A / 2]]
    positions = np.array(positions)
    if noise:
        positions = positions + rng.normal(0, noise, positions.shape)
    cell = np.diag([2 * A, 2 * A, 30.0])
    fractional = positions @ np.linalg.inv(cell)
    return Structure(species=species, positions=(fractional - np.floor(fractional)) @ cell,
                     cell=cell, pbc=True)


def beta_of(d):
    return 180.0 - 2 * np.degrees(np.arctan(2 * d / A))


def test_a_straight_layer_has_no_delta_beta():
    frame = first(chiral_layer())
    assert frame.dimensionality == 2
    assert frame.bridge_equatorial.all() and len(frame.bridge_angles) == 8
    assert np.allclose(frame.bridge_angles, 180) and np.allclose(frame.bridge_in, 180)
    for name in ("delta_beta", "delta_beta_in", "delta_beta_out", "delta_beta_cis"):
        assert np.allclose(getattr(frame, name), 0, atol=1e-8)


def test_an_in_plane_bend_is_delta_beta_in():
    frame = first(chiral_layer(0.4, 0.1))
    expected = abs(beta_of(0.4) - beta_of(0.1))
    assert np.allclose(frame.delta_beta, expected, atol=1e-6)
    assert np.allclose(frame.delta_beta_in, expected, atol=1e-6)
    assert np.allclose(frame.delta_beta_out, 0, atol=1e-6)
    # cis: the most bent a link against a straight b link
    assert np.allclose(frame.delta_beta_cis, 180 - beta_of(0.4), atol=1e-6)


def test_an_out_of_plane_bend_is_delta_beta_out():
    frame = first(chiral_layer(0.4, 0.1, out_of_plane=True))
    expected = abs(beta_of(0.4) - beta_of(0.1))
    assert np.allclose(frame.delta_beta_out, expected, atol=1e-6)
    assert np.allclose(frame.delta_beta_in, 0, atol=1e-6)


def test_delta_beta_does_not_care_how_the_crystal_is_turned():
    s = chiral_layer(0.4, 0.1)
    turn = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]
    turn *= np.sign(np.linalg.det(turn))
    moved = Structure(species=s.species, positions=s.positions @ turn.T,
                      cell=s.cell @ turn.T, pbc=True)
    a, b = first(s), first(moved)
    for name in ("delta_beta", "delta_beta_in", "delta_beta_out"):
        assert np.allclose(getattr(a, name), getattr(b, name), atol=1e-4)   # arccos near 180


def test_a_3d_framework_has_delta_beta_but_no_in_or_out():
    frame = first(perovskite(8.0))
    assert np.allclose(frame.delta_beta, 0, atol=1e-6)    # a0a0c-: both sides alike
    assert np.isnan(frame.delta_beta_in).all() and np.isnan(frame.delta_beta_out).all()


def test_the_static_delta_beta_removes_the_thermal_floor():
    rng = np.random.default_rng(1)
    for d1, d2 in ((0.0, 0.0), (0.4, 0.1)):
        run = Trajectory([chiral_layer(d1, d2, noise=0.08, rng=rng) for _ in range(60)])
        found = framework_descriptors(run)
        along_run = np.nanmean(found.series()["delta_beta"])
        static = found.static_delta_beta()["delta_beta"]
        expected = abs(beta_of(d1) - beta_of(d2))
        if expected == 0:
            assert along_run > 2.0                         # the floor is there ...
        assert abs(static - expected) < 1.0                # ... and gone, unbiased (1/sqrt N left)


def test_one_frame_static_is_that_frame():
    found = framework_descriptors(chiral_layer(0.4, 0.1))
    assert np.isclose(found.static_delta_beta()["delta_beta"],
                      found.series()["delta_beta"][0])


def test_the_chiral_descriptors_get_the_run_means():
    from d2d.analysers.octahedra import to_chiral_descriptors
    found = framework_descriptors(chiral_layer(0.4, 0.1))
    d = to_chiral_descriptors(found)
    assert np.isclose(d.delta_beta, abs(beta_of(0.4) - beta_of(0.1)))
    assert np.isclose(d.delta_beta_in, d.delta_beta) and abs(d.delta_beta_out) < 1e-6
    assert d.bond_angle_variance is not None and d.bridge_angle < 180
    assert "delta_beta_cis" in d.metadata["octahedra"]["mean"]
    assert "Δβ" in found.summary


def test_an_off_centred_metal_keeps_its_long_bonds():
    # a lone-pair Sn: pushed 0.9 A along a, so one bond is ~4.05 A, past the old 3.8 cutoff
    s = perovskite()
    moved = s.positions.copy()
    moved[0] += [0.9, 0, 0]
    shifted = Structure(species=s.species, positions=moved, cell=s.cell, pbc=True)
    frame = first(shifted)
    assert (frame.n == 6).all() and frame.dimensionality == 3
    assert frame.bond_length_distortion[0] > 1e-3
    old = first(shifted, nearest=None)                 # every halide within 3.8 A
    assert (old.n == 5).sum() == 1
