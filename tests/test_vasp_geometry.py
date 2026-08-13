"""
Tests for the VASP geometry files: POSCAR, CONTCAR and XDATCAR.

These formats are small enough to write out in full, so every test builds the
file it reads. Nothing here needs reference data, which means the awkward
cases - a VASP 4 file that names no species, a negative scaling factor, a cell
that moves from frame to frame - are all actually exercised rather than
skipped for want of a run that happens to have one.

What the numbers should be is worked out by hand in each test: a scaling
factor of 3.57 on a lattice of 0.5 makes 1.785, and a fractional 0.25 of that
makes 0.8925.
"""
from __future__ import annotations

import numpy as np
import pytest

from d2d.core.structure import Structure
from d2d.core.trajectory import Trajectory
from d2d.parsers import parse
from d2d.parsers.vasp import read_poscar, read_vasp, read_xdatcar

# A VASP 5 POSCAR: two atoms, named species, selective dynamics, direct
# coordinates. The lattice is the face-centred one of cubic BN.
POSCAR = """\
Cubic BN
   3.57
 0.0 0.5 0.5
 0.5 0.0 0.5
 0.5 0.5 0.0
   B N
   1 1
Selective dynamics
Direct
 0.00 0.00 0.00 T T T
 0.25 0.25 0.25 F F F
"""

# The same cell as an XDATCAR of three ionic steps, one atom walking along a.
XDATCAR = """\
Cubic BN
   3.57
 0.0 0.5 0.5
 0.5 0.0 0.5
 0.5 0.5 0.0
   B N
   1 1
Direct configuration=     1
 0.00000000 0.00000000 0.00000000
 0.25000000 0.25000000 0.25000000
Direct configuration=     2
 0.01000000 0.00000000 0.00000000
 0.26000000 0.25000000 0.25000000
Direct configuration=     3
 0.02000000 0.00000000 0.00000000
 0.27000000 0.25000000 0.25000000
"""

# A run whose cell moves writes its whole header again above every frame.
XDATCAR_MOVING_CELL = """\
Cubic BN
   3.57
 1.0 0.0 0.0
 0.0 1.0 0.0
 0.0 0.0 1.0
   B N
   1 1
Direct configuration=     1
 0.00000000 0.00000000 0.00000000
 0.50000000 0.50000000 0.50000000
Cubic BN
   3.60
 1.0 0.0 0.0
 0.0 1.0 0.0
 0.0 0.0 1.0
   B N
   1 1
Direct configuration=     2
 0.00000000 0.00000000 0.00000000
 0.50000000 0.50000000 0.50000000
"""


def written(tmp_path, name: str, text: str):
    """A VASP file of its own name, which is how these formats are told apart."""
    path = tmp_path / name
    path.write_text(text)
    return path


# --- POSCAR and CONTCAR ----------------------------------------------------


def test_a_poscar_is_one_structure(tmp_path):
    run = read_poscar(written(tmp_path, "POSCAR", POSCAR))

    assert isinstance(run, Trajectory)
    assert len(run) == 1
    assert run[0].n_atoms == 2


def test_the_scaling_factor_multiplies_the_lattice(tmp_path):
    frame = read_poscar(written(tmp_path, "POSCAR", POSCAR))[0]

    assert frame.cell == pytest.approx(3.57 * np.array([[0.0, 0.5, 0.5],
                                                        [0.5, 0.0, 0.5],
                                                        [0.5, 0.5, 0.0]]))


def test_direct_coordinates_come_back_cartesian(tmp_path):
    frame = read_poscar(written(tmp_path, "POSCAR", POSCAR))[0]

    # 0.25 along each of three vectors summing to (3.57, 3.57, 3.57)
    assert frame.positions == pytest.approx(np.array([[0.0, 0.0, 0.0],
                                                      [0.8925] * 3]))


def test_cartesian_coordinates_are_scaled_too(tmp_path):
    text = POSCAR.replace("   3.57", "   2.0").replace("Direct", "Cartesian")
    frame = read_poscar(written(tmp_path, "POSCAR", text))[0]

    assert frame.positions == pytest.approx(np.array([[0.0, 0.0, 0.0],
                                                      [0.5, 0.5, 0.5]]))


def test_the_species_are_expanded_over_their_counts(tmp_path):
    text = POSCAR.replace("   1 1", "   1 3").replace(
        " 0.25 0.25 0.25 F F F",
        " 0.25 0.25 0.25 F F F\n 0.30 0.30 0.30\n 0.40 0.40 0.40",
    )
    frame = read_poscar(written(tmp_path, "POSCAR", text))[0]

    assert frame.species == ["B", "N", "N", "N"]
    assert frame.formula == "BN3"


def test_a_potential_name_is_read_as_its_element(tmp_path):
    """'Li_sv' is a potential; the atom it stands for is lithium."""
    text = POSCAR.replace("   B N", "   Li_sv N_h")
    frame = read_poscar(written(tmp_path, "POSCAR", text))[0]

    assert frame.species == ["Li", "N"]
    # what the file actually wrote is kept, since it says which potential
    assert frame.labels == ["Li_sv", "N_h"]


def test_selective_dynamics_flags_are_kept(tmp_path):
    frame = read_poscar(written(tmp_path, "POSCAR", POSCAR))[0]

    assert frame.arrays["selective_dynamics"].tolist() == [[True] * 3,
                                                           [False] * 3]


def test_without_selective_dynamics_there_are_no_flags(tmp_path):
    text = POSCAR.replace("Selective dynamics\n", "").replace(" T T T", "") \
                 .replace(" F F F", "")
    frame = read_poscar(written(tmp_path, "POSCAR", text))[0]

    assert "selective_dynamics" not in frame.arrays


def test_a_vasp_4_file_leaves_the_species_unsaid(tmp_path):
    """
    No species line, and a comment that is not the species either.

    'Cubic BN' would be read as copper by anything willing to guess at it, so
    nothing is: the atoms come back unnamed, which is what the file says.
    """
    text = POSCAR.replace("   B N\n", "")
    frame = read_poscar(written(tmp_path, "POSCAR", text))[0]

    assert frame.species is None
    assert frame.n_atoms == 2
    assert frame.positions.shape == (2, 3)


def test_a_vasp_4_comment_that_is_exactly_the_species_is_taken(tmp_path):
    text = POSCAR.replace("Cubic BN", "B N").replace("   B N\n   1 1", "   1 1")
    frame = read_poscar(written(tmp_path, "POSCAR", text))[0]

    assert frame.species == ["B", "N"]


def test_a_negative_scaling_factor_is_the_volume_asked_for(tmp_path):
    text = POSCAR.replace("   3.57", "   -64.0").replace(
        " 0.0 0.5 0.5\n 0.5 0.0 0.5\n 0.5 0.5 0.0",
        " 1.0 0.0 0.0\n 0.0 1.0 0.0\n 0.0 0.0 1.0",
    )
    frame = read_poscar(written(tmp_path, "POSCAR", text))[0]

    assert frame.volume == pytest.approx(64.0)
    assert np.diag(frame.cell) == pytest.approx([4.0, 4.0, 4.0])


def test_a_scaling_factor_per_lattice_vector(tmp_path):
    text = POSCAR.replace("   3.57", "   1.0 2.0 3.0").replace(
        " 0.0 0.5 0.5\n 0.5 0.0 0.5\n 0.5 0.5 0.0",
        " 1.0 0.0 0.0\n 0.0 1.0 0.0\n 0.0 0.0 1.0",
    )
    frame = read_poscar(written(tmp_path, "POSCAR", text))[0]

    assert np.diag(frame.cell) == pytest.approx([1.0, 2.0, 3.0])


# --- XDATCAR ---------------------------------------------------------------


def test_an_xdatcar_holds_every_ionic_step(tmp_path):
    run = read_xdatcar(written(tmp_path, "XDATCAR", XDATCAR))

    assert len(run) == 3
    assert [frame.info["step"] for frame in run] == [1, 2, 3]


def test_every_frame_of_an_xdatcar_has_the_header_s_cell(tmp_path):
    run = read_xdatcar(written(tmp_path, "XDATCAR", XDATCAR))

    for frame in run:
        assert frame.species == ["B", "N"]
        assert frame.cell == pytest.approx(run[0].cell)


def test_the_atoms_move_from_frame_to_frame(tmp_path):
    run = read_xdatcar(written(tmp_path, "XDATCAR", XDATCAR))

    # 0.01 along a = 0.01 * (0, 1.785, 1.785)
    assert run[1].positions[0] == pytest.approx([0.0, 0.01785, 0.01785])
    assert not np.allclose(run[0].positions, run[2].positions)


def test_a_moving_cell_is_read_per_frame(tmp_path):
    run = read_xdatcar(written(tmp_path, "XDATCAR", XDATCAR_MOVING_CELL))

    assert len(run) == 2
    assert run[0].volume == pytest.approx(3.57 ** 3)
    assert run[1].volume == pytest.approx(3.60 ** 3)


def test_part_of_a_run_can_be_read(tmp_path):
    path = written(tmp_path, "XDATCAR", XDATCAR)

    assert [f.info["step"] for f in read_xdatcar(path, stop=2)] == [1, 2]
    assert [f.info["step"] for f in read_xdatcar(path, start=1)] == [2, 3]
    assert [f.info["step"] for f in read_xdatcar(path, step=2)] == [1, 3]


def test_the_frames_walked_over_are_counted(tmp_path):
    run = read_xdatcar(written(tmp_path, "XDATCAR", XDATCAR), start=2)

    assert run.metadata["n_frames"] == 1
    assert run.metadata["n_frames_seen"] == 3


# --- which reader takes which file -----------------------------------------


@pytest.mark.parametrize("name", ["POSCAR", "CONTCAR", "CONTCAR.relax2",
                                  "POSCAR.vasp", "run1_CONTCAR"])
def test_a_poscar_shaped_file_is_recognised_by_its_name(tmp_path, name):
    assert len(read_vasp(written(tmp_path, name, POSCAR))) == 1


@pytest.mark.parametrize("name", ["XDATCAR", "XDATCAR_run1", "xdatcar"])
def test_an_xdatcar_is_recognised_by_its_name(tmp_path, name):
    assert len(read_vasp(written(tmp_path, name, XDATCAR))) == 3


def test_a_file_that_is_not_a_vasp_geometry_says_so(tmp_path):
    with pytest.raises(LookupError, match="XDATCAR"):
        read_vasp(written(tmp_path, "OUTCAR", POSCAR))


# --- through parse ---------------------------------------------------------


def test_parse_builds_a_structure(tmp_path):
    frame = parse("vasp", "structure", {"pos": written(tmp_path, "CONTCAR",
                                                       POSCAR)})

    assert isinstance(frame, Structure)
    assert frame.formula == "BN"
    assert frame.metadata["source"]


def test_parse_builds_a_trajectory(tmp_path):
    run = parse("vasp", "trajectory", {"pos": written(tmp_path, "XDATCAR",
                                                      XDATCAR)})

    assert isinstance(run, Trajectory)
    assert len(run) == 3
    assert run.metadata["code"] == "VASP"


def test_a_frame_of_an_xdatcar_is_a_structure(tmp_path):
    """A relaxation's last step is as good a structure as a CONTCAR."""
    path = written(tmp_path, "XDATCAR", XDATCAR)
    frame = parse("vasp", "structure", {"pos": path}, index=2)

    assert frame.info["step"] == 3


def test_asking_for_a_frame_that_is_not_there_says_so(tmp_path):
    path = written(tmp_path, "XDATCAR", XDATCAR)

    with pytest.raises(ValueError, match="frame"):
        parse("vasp", "structure", {"pos": path}, index=99)


# --- what a broken file says -----------------------------------------------


def test_a_file_that_is_not_a_poscar_at_all(tmp_path):
    path = written(tmp_path, "POSCAR", "hello\nthere\nyou\n")

    with pytest.raises(ValueError, match="not a VASP geometry file"):
        read_poscar(path)


def test_an_empty_file_says_it_is_empty(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        read_poscar(written(tmp_path, "POSCAR", ""))


def test_a_frame_cut_short_says_where_it_ended(tmp_path):
    text = XDATCAR.rsplit("\n", 2)[0] + "\n"     # last atom line removed

    with pytest.raises(ValueError, match="atoms"):
        read_xdatcar(written(tmp_path, "XDATCAR", text))


def test_more_species_than_counts_is_refused(tmp_path):
    text = POSCAR.replace("   B N", "   B N O")

    with pytest.raises(ValueError, match="species"):
        read_poscar(written(tmp_path, "POSCAR", text))
