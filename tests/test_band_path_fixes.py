"""
The k-path of a band structure, and what is measured along it.

Each test pins one thing that used to be wrong:

- VASP's reciprocal vectors carry 2*pi, like every other k-axis in d2d,
  so a Rashba alpha, k0 and m* from VASP match the same bands from CP2K;
- a relaxation's bands are those of its last ionic step;
- the labels of a line-mode path come from the KPOINTS beside vasprun.xml;
- a path that jumps (X|U) is broken there, with no distance across the gap;
- a Rashba arm never runs on into another segment;
- an RDF of overlapping selections drops each atom's pair with itself only.
"""
import numpy as np
import pytest

from d2d.analysers.dynamics import rdf
from d2d.analysers.rashba import _arm_indices, rashba_split
from d2d.core.electronic import BandStructure
from d2d.core.structure import Structure
from d2d.core.trajectory import Trajectory
from d2d.parsers.vasp import read_bands, read_kpoints_path

A = 6.0                     # cubic cell, Angstrom
N = 11                      # points per segment
# Gamma -> X, then a jump to M -> Gamma
CORNERS = [((0, 0, 0), "GAMMA"), ((0.5, 0, 0), "X"),
           ((0.5, 0.5, 0), "M"), ((0, 0, 0), "GAMMA")]


def path_points():
    points = []
    for (a, _), (b, _) in zip(CORNERS[0::2], CORNERS[1::2]):
        a, b = np.array(a, float), np.array(b, float)
        points += [a + (b - a) * t for t in np.linspace(0, 1, N)]
    return np.array(points)


def vasprun_xml(eigenvalue_sets, kpoints):
    """A vasprun.xml cut down to what read_bands reads."""
    def v(row):
        return "<v>" + " ".join(f"{x:.8f}" for x in row) + "</v>"

    basis = np.eye(3) * A
    rec = np.eye(3) / A                         # VASP: no 2*pi
    calcs = []
    for energy, eig in eigenvalue_sets:
        ks = "".join(
            f'<set comment="kpoint {i + 1}">'
            + "".join(f"<r>{e:.6f} 1.0</r>" for e in row) + "</set>"
            for i, row in enumerate(eig))
        calcs.append(
            "<calculation><energy>"
            f'<i name="e_fr_energy">{energy}</i></energy>'
            f'<eigenvalues><array><set><set comment="spin 1">{ks}</set>'
            "</set></array></eigenvalues></calculation>")
    return (
        "<modeling>"
        '<parameters><i name="ISPIN">1</i><i name="NELM">60</i></parameters>'
        '<kpoints><varray name="kpointlist">'
        + "".join(v(k) for k in kpoints)
        + '</varray><varray name="weights">'
        + "".join(f"<v>{1 / len(kpoints):.8f}</v>" for _ in kpoints)
        + "</varray></kpoints>"
        '<atominfo><array name="atoms"><set><rc><c>Pb</c><c>1</c></rc>'
        "</set></array></atominfo>"
        '<structure name="finalpos"><crystal>'
        '<varray name="basis">' + "".join(v(r) for r in basis) + "</varray>"
        '<varray name="rec_basis">' + "".join(v(r) for r in rec) + "</varray>"
        '</crystal><varray name="positions"><v>0 0 0</v></varray></structure>'
        + "".join(calcs)
        + '<i name="efermi">0.5</i>'
        "</modeling>"
    )


KPOINTS = (
    "path\n"
    f"{N}\n"
    "line-mode\n"
    "reciprocal\n"
    "0.0 0.0 0.0 ! \\Gamma\n0.5 0.0 0.0 ! X\n\n"
    "0.5 0.5 0.0 1 M\n0.0 0.0 0.0 1 GAMMA\n"
)


def free_bands(points, mass_shift=0.0):
    """Two parabolic bands, E = hbar^2 k^2 / 2m, on the cubic cell."""
    k = points @ (2 * np.pi * np.eye(3) / A)
    k2 = np.sum(k ** 2, axis=1)
    return np.stack([3.81 * k2 + mass_shift, 3.81 * k2 + 1.0], axis=1)


@pytest.fixture
def run(tmp_path):
    points = path_points()
    xml = vasprun_xml([(-10.0, free_bands(points) + 5.0),      # first ionic step
                       (-12.0, free_bands(points))], points)   # last one
    (tmp_path / "vasprun.xml").write_text(xml)
    (tmp_path / "KPOINTS").write_text(KPOINTS)
    return tmp_path


def test_the_reciprocal_lattice_carries_two_pi(run):
    es = read_bands(run / "vasprun.xml")
    np.testing.assert_allclose(es.structure.reciprocal_lattice,
                               2 * np.pi * np.eye(3) / A)
    # Gamma -> X is pi/a long
    bs = es.band_structure
    assert bs.k_distances[N - 1] == pytest.approx(np.pi / A)


def test_the_bands_are_those_of_the_last_ionic_step(run):
    es = read_bands(run / "vasprun.xml")
    assert es.energy == -12.0
    assert es.band_structure.eigenvalues[0, 0, 0] == pytest.approx(0.0)


def test_labels_come_from_the_kpoints_file(run):
    bs = read_bands(run / "vasprun.xml").band_structure
    assert bs.k_labels == {0: "Γ", N - 1: "X", N: "M", 2 * N - 1: "Γ"}
    assert bs.tick_labels == ["Γ", "X|M", "Γ"]


def test_no_kpoints_file_means_no_labels_not_wrong_ones(run):
    (run / "KPOINTS").unlink()
    assert read_bands(run / "vasprun.xml").band_structure.k_labels == {}


def test_a_kpoints_file_of_another_path_gives_no_labels(run):
    (run / "KPOINTS").write_text(KPOINTS.replace("0.5 0.5 0.0 1 M", "0.5 0.5 0.5 1 R"))
    assert read_bands(run / "vasprun.xml").band_structure.k_labels == {}


def test_a_jump_in_the_path_is_a_break_with_no_distance(run):
    bs = read_bands(run / "vasprun.xml").band_structure
    assert N in bs.segment_breaks
    assert bs.k_distances[N] == pytest.approx(bs.k_distances[N - 1])
    # M -> Gamma is sqrt(2) pi / a long
    assert bs.k_distances[-1] - bs.k_distances[N] == pytest.approx(
        np.sqrt(2) * np.pi / A)


def test_the_effective_mass_of_a_free_band_is_one(run):
    bs = read_bands(run / "vasprun.xml").band_structure
    fit = rashba_split(bs, 0, hs_kindex=0, toward_kindex=5, window=0.3)
    # E = 3.81 k^2 eV A^2 is hbar^2 k^2 / 2 m_e: m* = 1 only with the 2 pi
    assert fit.branches[0].eff_mass == pytest.approx(1.0, rel=2e-3)
    assert fit.hs_label == "Γ"


def test_kpoints_reader_takes_both_label_styles(tmp_path):
    path = tmp_path / "KPOINTS"
    path.write_text(KPOINTS)
    per_segment, reciprocal, corners = read_kpoints_path(path)
    assert per_segment == N and reciprocal
    assert [label for _, label in corners] == ["Γ", "X", "M", "Γ"]
    path.write_text("auto\n0\nGamma\n4 4 4\n")
    assert read_kpoints_path(path) is None


# --- a Rashba arm stays on its segment ------------------------------------------------


def test_a_backward_arm_stops_where_its_segment_starts():
    kdist = np.array([0.0, 0.1, 0.2, 0.2, 0.3, 0.4])   # corner written twice at 2/3
    breaks = [0, 3]
    assert _arm_indices(kdist, 3, 0, 1.0, breaks) == [3]
    assert _arm_indices(kdist, 2, 0, 1.0, breaks) == [0, 1, 2]
    assert _arm_indices(kdist, 3, 5, 1.0, breaks) == [3, 4, 5]
    assert _arm_indices(kdist, 2, 5, 1.0, breaks) == [2]


def test_a_backward_fit_from_a_corner_uses_the_segment_ending_there():
    # Gamma -> X then X -> M, X written twice; fit backward from the second X
    k = np.linspace(0, 0.5, N)
    points = np.vstack([np.c_[k, 0 * k, 0 * k], np.c_[0.5 + 0 * k, k, 0 * k]])
    recip = 2 * np.pi * np.eye(3) / A
    bs = BandStructure(k_points=points,
                       eigenvalues=free_bands(points)[None],
                       weights=np.zeros(len(points)))
    bs.build_kpath(recip)
    fit = rashba_split(bs, 0, hs_kindex=N, toward_kindex=N - 3, window=0.3)
    assert fit.branches[0].n_points >= 3
    # along Gamma -> X near X the band is a parabola about Gamma: it curves up
    assert fit.branches[0].poly[0] > 0


# --- RDF ------------------------------------------------------------------------------


def lattice_run():
    rng = np.random.default_rng(1)
    species = ["I"] * 8 + ["Br"] * 8
    frames = [Structure(species=species, positions=rng.random((16, 3)) * 10.0,
                        cell=np.eye(3) * 10.0, pbc=(True, True, True))
              for _ in range(3)]
    return Trajectory(frames)


def test_an_rdf_of_one_species_is_what_it_was():
    run = lattice_run()
    g = rdf(run, "I", "I", bins=20)
    # brute force: every I-I pair but the self pairs, minimum image
    counts, n = np.zeros(20), 0
    for frame in run:
        x = frame.positions[:8]
        d = x[None] - x[:, None]
        d -= 10.0 * np.round(d / 10.0)
        r = np.sqrt((d ** 2).sum(-1))[~np.eye(8, dtype=bool)]
        counts += np.histogram(r, bins=np.linspace(0, 5.0, 21))[0]
    assert np.allclose(np.cumsum(counts / (3 * 8)), g.coordination)


def test_overlapping_selections_drop_only_the_self_pairs():
    run = lattice_run()
    g = rdf(run, "I", "I Br", bins=20)
    assert g.coordination[0] == 0.0          # nothing at r = 0
    # 'I' against 'I Br' is 'I-I' plus 'I-Br', atom for atom
    total = rdf(run, "I", "I", bins=20).coordination + \
        rdf(run, "I", "Br", bins=20).coordination
    assert np.allclose(g.coordination, total)
