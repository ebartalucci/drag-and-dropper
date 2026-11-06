"""
Tests for the framework view: the coordination polyhedra, the box that follows
an NPT run, and the atoms left out of the picture.

As for the rest of the 3D viewer, what is checked is what Python handed the
page, not the drawing 3Dmol.js makes of it.
"""
import json
import re

import numpy as np
import pytest

from d2d.analysers.polyhedra import coordination_polyhedra, coordination_summary
from d2d.core.structure import Structure
from d2d.core.trajectory import Trajectory
from d2d.plotters.molecule3d import _hull, molecule_html


def data_of(html):
    found = re.search(r"const DATA = (\{.*\});", html)
    assert found, "the page carries no data"
    return json.loads(found.group(1))


def cspbi3(a=6.3, n=2, drop=(), noise=0.0, seed=0):
    """A cubic CsPbI3 supercell, wrapped into its box, less the atoms in `drop`."""
    species, positions = [], []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                o = np.array([i, j, k]) * a
                species += ["Pb", "Cs", "I", "I", "I"]
                positions += [o, o + a / 2, o + [a / 2, 0, 0],
                              o + [0, a / 2, 0], o + [0, 0, a / 2]]
    positions = np.array(positions)
    if noise:
        positions += np.random.default_rng(seed).normal(0, noise, positions.shape)
    keep = [i for i in range(len(species)) if i not in drop]
    return Structure(species=[species[i] for i in keep],
                     positions=positions[keep] % (n * a),
                     cell=np.eye(3) * n * a, pbc=True)


# --- the analyser ----------------------------------------------------------


def test_every_lead_of_a_perovskite_has_its_octahedron():
    polyhedra = coordination_polyhedra(cspbi3())
    assert len(polyhedra) == 8
    assert coordination_summary(polyhedra) == {6: 8}
    # the six iodides, each at half a lattice constant
    assert np.allclose([p.distances for p in polyhedra], 3.15)


def test_an_octahedron_across_the_box_comes_out_whole():
    structure = cspbi3()
    for polyhedron in coordination_polyhedra(structure):
        spread = polyhedron.positions - structure.positions[polyhedron.center]
        # next to its centre, not split onto the far side of the box
        assert np.abs(spread).max() == pytest.approx(3.15)


def test_a_vacancy_leaves_two_incomplete_octahedra():
    # atom 2 is the iodide between the lead of cell 0 and the next one along x
    counts = coordination_summary(coordination_polyhedra(cspbi3(drop=(2,))))
    assert counts == {5: 2, 6: 6}


def test_centres_and_corners_can_be_named():
    structure = cspbi3()
    assert coordination_polyhedra(structure, centers="Cs", vertices="I",
                                  cutoff=4.6)[0].n == 12
    assert coordination_polyhedra(structure, centers=["Sn"]) == []


def test_a_structure_with_no_halide_has_no_polyhedra():
    water = Structure(species=["O", "H", "H"],
                      positions=[[0, 0, 0], [0.76, 0.59, 0], [-0.76, 0.59, 0]])
    assert coordination_polyhedra(water) == []


# --- the faces -------------------------------------------------------------

OCTAHEDRON = np.array([[0, 0, 0], [3, 0, 0], [-3, 0, 0], [0, 3, 0],
                       [0, -3, 0], [0, 0, 3], [0, 0, -3]], dtype=float)


def outward(points, triangles):
    middle = points.mean(axis=0)
    return all(np.cross(points[b] - points[a], points[c] - points[a])
               @ (points[a] - middle) > 0 for a, b, c in triangles)


@pytest.mark.parametrize("corners, triangles, edges", [
    (range(7), 8, 12),                 # whole: the centre is inside
    ([0, 1, 2, 3, 4, 5], 6, 8),        # five: a square pyramid
    ([0, 1, 3, 5], 4, 6),              # three: the centre closes it
])
def test_the_faces_of_a_polyhedron(corners, triangles, edges):
    points = OCTAHEDRON[list(corners)]
    found, sides = _hull(points)
    assert (len(found), len(sides)) == (triangles, edges)
    assert outward(points, found)


def test_a_flat_square_shows_from_both_sides():
    found, sides = _hull(OCTAHEDRON[[0, 1, 2, 3, 4]])
    assert len(found) == 4 and len(sides) == 4      # two triangles, each way
    assert 0 not in {i for t in found for i in t}   # the centre is not a corner


def test_a_bent_octahedron_keeps_its_faces():
    bent = OCTAHEDRON + np.random.default_rng(3).normal(0, 0.15, OCTAHEDRON.shape)
    found, sides = _hull(bent)
    assert (len(found), len(sides)) == (8, 12)
    assert outward(bent, found)


# --- the page --------------------------------------------------------------


def test_the_page_has_the_polyhedra_only_when_asked():
    assert data_of(molecule_html(cspbi3(), javascript="cdn"))["polyhedra"] is None

    data = data_of(molecule_html(cspbi3(drop=(2,)), polyhedra=True,
                                 polyhedra_opacity=0.3, javascript="cdn"))
    (frame,) = data["polyhedra"]
    assert len(frame) == 8
    assert sorted(len(p["t"]) // 3 for p in frame)[-1] == 8
    assert {p["e"] for p in frame} == {"Pb"}
    assert data["polyhedra_style"]["opacity"] == 0.3


def npt(n_frames=6):
    """A run whose box breathes, as an NPT one does."""
    return Trajectory([cspbi3(a=6.3 * (1 + 0.02 * np.sin(t)), noise=0.05, seed=t)
                       for t in range(n_frames)])


def test_the_box_follows_the_frames_of_an_npt_run():
    data = data_of(molecule_html(npt(), animate=True, javascript="cdn"))
    assert data["animated"]
    assert len(data["frame_lines"]) == data["nframes"] == 6
    lengths = [frame[0]["end"]["x"] for frame in data["frame_lines"]]
    assert len(set(lengths)) > 1                # not the first box throughout


def test_a_box_that_does_not_change_is_given_once():
    run = Trajectory([cspbi3(noise=0.05, seed=t) for t in range(4)])
    data = data_of(molecule_html(run, animate=True, javascript="cdn"))
    assert data["frame_lines"] is None and len(data["lines"]) == 12


def test_the_polyhedra_follow_the_frames():
    data = data_of(molecule_html(npt(), animate=True, polyhedra=True,
                                 javascript="cdn"))
    assert len(data["polyhedra"]) == 6
    assert data["polyhedra"][0][0]["v"] != data["polyhedra"][1][0]["v"]


def test_elements_can_be_hidden():
    data = data_of(molecule_html(cspbi3(), hide="Cs", javascript="cdn"))
    hidden = data["groups"][-1]
    assert hidden["style"] == {} and len(hidden["atoms"]) == 8
    shown = {atom for group in data["groups"][:-1] for atom in group["atoms"]}
    assert not shown & set(hidden["atoms"])


def test_the_playback_speed_is_handed_over():
    data = data_of(molecule_html(npt(), animate=True, frame_interval=40,
                                 javascript="cdn"))
    assert data["interval"] == 40
