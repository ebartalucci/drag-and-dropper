"""
Tests for CP2K projected DOS: reading a run's `.pdos` files and drawing them.

A run writes one file per projection it was asked for - one per atomic kind,
one per 'list' of atoms, and both spin channels of each when the run is
spin-polarised - so the point of most of these is that all of them are read and
that each ends up as its own curve.

The files are written here rather than kept as fixtures: a `.pdos` is a header
and a table, and writing it out is the shortest way to say what the parser is
being asked to cope with.
"""
from pathlib import Path

import numpy as np
import pytest

from d2d.analysers.dos import gaussian_smear
from d2d.parsers.cp2k_electronic import read_pdos

matplotlib = pytest.importorskip("matplotlib", reason="plotting needs matplotlib")
matplotlib.use("Agg")

from d2d.plotters.dos import build_dos_figure  # noqa: E402  (must follow matplotlib.use)

HARTREE_TO_EV = 27.211386245988
FERMI_AU = -0.176080

# the eigenvalues every projection of one spin-restricted run shares
EIGENVALUES_AU = np.linspace(-0.5, 0.2, 12)


def write_pdos(folder: Path, name: str, projection: str, orbitals, weights,
               *, step: int = 0, eigenvalues=EIGENVALUES_AU) -> Path:
    """
    One `.pdos` file, as CP2K writes it: two '#' lines and a table.

    `projection` is the phrase its header names, verbatim - 'atomic kind Pb',
    or 'list 1 of 8 atoms,' with the comma CP2K puts after a list.
    """
    path = folder / name
    lines = [
        f"# Projected DOS for {projection} at iteration step i = {step}, "
        f"E(Fermi) = {FERMI_AU:12.6f} a.u.",
        "#     MO Eigenvalue [a.u.]      Occupation" + "".join(
            f"{orbital:>18}" for orbital in orbitals
        ),
    ]
    for i, energy in enumerate(eigenvalues):
        row = f"{i + 1:8d}{energy:18.6f}{2.0:16.6f}"
        lines.append(row + "".join(f"{w[i]:18.8f}" for w in weights))
    path.write_text("\n".join(lines) + "\n")
    return path


def constant(value, n=len(EIGENVALUES_AU)):
    return np.full(n, float(value))


@pytest.fixture
def run(tmp_path) -> Path:
    """A folder as a CP2K run leaves it: two kinds, and two lists of atoms."""
    write_pdos(tmp_path, "run-k1-1.pdos", "atomic kind H",
               ["s", "py", "pz", "px"],
               [constant(1), constant(2), constant(2), constant(2)])
    write_pdos(tmp_path, "run-k2-1.pdos", "atomic kind Pb",
               ["s", "py", "pz", "px", "d-2", "d-1", "d0", "d+1", "d+2"],
               [constant(3)] + [constant(4)] * 3 + [constant(5)] * 5)
    write_pdos(tmp_path, "run-list1-1.pdos", "list 1 of 8 atoms,",
               ["s", "py", "pz", "px"],
               [constant(6), constant(7), constant(7), constant(7)])
    write_pdos(tmp_path, "run-list2-1.pdos", "list 2 of 4 atoms,",
               ["s", "py", "pz", "px"],
               [constant(8), constant(9), constant(9), constant(9)])
    return tmp_path


def test_every_pdos_file_of_a_run_is_read(run):
    """Both atomic kinds and both lists of atoms, not just the file pointed at."""
    dos = read_pdos(run / "run-k1-1.pdos")
    assert sorted(dos.projected) == ["H", "Pb", "list1", "list2"]


def test_a_folder_of_pdos_files_reads_the_same_as_one_of_them(run):
    assert sorted(read_pdos(run).projected) == sorted(read_pdos(run / "run-k2-1.pdos").projected)


def test_a_source_keeps_its_orbital_columns(run):
    dos = read_pdos(run)
    assert list(dos.projected["Pb"]) == ["s", "py", "pz", "px",
                                         "d-2", "d-1", "d0", "d+1", "d+2"]
    assert dos.projected["H"]["s"].shape == (1, len(EIGENVALUES_AU))


def test_energies_and_fermi_come_back_in_eV(run):
    dos = read_pdos(run)
    assert dos.fermi_energy == pytest.approx(FERMI_AU * HARTREE_TO_EV)
    # to whatever the six decimals of a .pdos file say the eigenvalues are
    assert dos.energies == pytest.approx(EIGENVALUES_AU * HARTREE_TO_EV, abs=1e-4)


def test_the_total_leaves_the_fragments_out(run):
    """list1 and list2 cover atoms the per-kind files already count."""
    dos = read_pdos(run)
    kinds = sum(sum(orbitals.values())
                for label, orbitals in dos.projected.items()
                if not label.startswith("list"))
    assert dos.total == pytest.approx(kinds)


def test_the_last_print_of_a_projection_wins(tmp_path):
    """A run printing its PDOS every step leaves several files per kind."""
    write_pdos(tmp_path, "run-k1-1.pdos", "atomic kind H", ["s"], [constant(1)],
               step=0)
    write_pdos(tmp_path, "run-k1-2.pdos", "atomic kind H", ["s"], [constant(9)],
               step=5)
    dos = read_pdos(tmp_path)
    assert list(dos.projected) == ["H"]
    assert dos.projected["H"]["s"] == pytest.approx(constant(9)[None, :])


def test_columns_of_the_same_name_are_summed(tmp_path):
    """A basis printing one angular momentum twice is one orbital, not one column."""
    write_pdos(tmp_path, "run-k1-1.pdos", "atomic kind H", ["s", "s"],
               [constant(1), constant(2)])
    dos = read_pdos(tmp_path)
    assert dos.projected["H"]["s"] == pytest.approx(constant(3)[None, :])


def test_the_two_spin_channels_are_one_source(tmp_path):
    """ALPHA and BETA files of a kind are its two channels, not two kinds."""
    beta_au = EIGENVALUES_AU + 0.05          # a spin channel has its own MOs
    write_pdos(tmp_path, "run-ALPHA_k1-1.pdos", "atomic kind H", ["s"],
               [constant(1)])
    write_pdos(tmp_path, "run-BETA_k1-1.pdos", "atomic kind H", ["s"],
               [constant(2)], eigenvalues=beta_au)

    dos = read_pdos(tmp_path)
    assert list(dos.projected) == ["H"]
    assert dos.n_spin == 2
    # both sets of eigenvalues are on the axis, each weighed by its own channel
    assert dos.energies.size == 2 * len(EIGENVALUES_AU)
    up, down = dos.projected["H"]["s"]
    assert up.sum() == pytest.approx(1 * len(EIGENVALUES_AU))
    assert down.sum() == pytest.approx(2 * len(EIGENVALUES_AU))
    assert not np.any(up * down)             # neither weighs the other's MOs


def test_per_atom_files_are_dropped_when_the_kinds_are_there(tmp_path):
    write_pdos(tmp_path, "run-k1-1.pdos", "atomic kind H", ["s"], [constant(1)])
    write_pdos(tmp_path, "run-a1-1.pdos", "atomic kind H1", ["s"], [constant(1)])
    assert list(read_pdos(tmp_path).projected) == ["H"]


def test_a_folder_with_no_pdos_says_so(tmp_path):
    with pytest.raises(ValueError, match="No .pdos files"):
        read_pdos(tmp_path)


# --- what the plotter makes of them ----------------------------------------


def curves_of(figure):
    """The labelled curves an axes holds, as {label: line}."""
    axes = figure.axes[0]
    return {line.get_label(): line for line in axes.get_lines()
            if not line.get_label().startswith("_")}


def curve(figure, name):
    """One curve by name, however the legend went on to annotate it."""
    curves = curves_of(figure)
    found = [line for label, line in curves.items() if label.split(" (")[0] == name]
    assert found, f"no curve called {name!r}, only {list(curves)}"
    return found[0]


@pytest.mark.parametrize("projection, expected", [
    ("element", ["H", "Pb"]),
    ("orbital", ["s", "p", "d"]),
    ("fragment", ["list1", "list2"]),
])
def test_each_projection_draws_its_own_curves(run, projection, expected):
    """One-letter elements included: 'H' used to be an IndexError, not a curve."""
    figure = build_dos_figure(read_pdos(run), projection=projection, smear=True,
                              smear_width=0.1)
    assert list(curves_of(figure)) == expected
    matplotlib.pyplot.close(figure)


def test_a_total_is_drawn_as_one_curve(run):
    figure = build_dos_figure(read_pdos(run), projection="total", smear=True)
    assert len(figure.axes[0].get_lines()) == 2      # the DOS and the Fermi line
    matplotlib.pyplot.close(figure)


def test_the_smearing_grid_covers_the_window_finely(run):
    """The drawn window, not the whole eigenvalue range, sets the resolution."""
    dos = read_pdos(run)
    figure = build_dos_figure(dos, projection="element", smear=True,
                              smear_width=0.1, elim=(-2, 2))
    x = curves_of(figure)["H"].get_xdata()
    assert np.diff(x).max() < 0.1 / 4
    assert x.min() <= -2 and x.max() >= 2
    matplotlib.pyplot.close(figure)


# --- moving and renaming a curve -------------------------------------------


def test_a_curve_can_be_renamed(run):
    figure = build_dos_figure(read_pdos(run), projection="fragment", smear=True,
                              names={"list1": "perovskite"})
    assert list(curves_of(figure)) == ["perovskite", "list2"]
    matplotlib.pyplot.close(figure)


def test_a_shift_moves_the_valence_and_the_conduction_states(run):
    """The scissor: down by 0.4 below E_F, up by 0.8 above it."""
    dos = read_pdos(run)
    plain = build_dos_figure(dos, projection="fragment", elim=None)
    moved = build_dos_figure(dos, projection="fragment", elim=None,
                             shifts={"list1": (-0.4, 0.8)})

    was = curve(plain, "list1").get_xdata()
    now = curve(moved, "list1").get_xdata()
    assert now[was <= 0] == pytest.approx(was[was <= 0] - 0.4)
    assert now[was > 0] == pytest.approx(was[was > 0] + 0.8)
    # the other curve stays where the run put it
    assert (curve(moved, "list2").get_xdata()
            == pytest.approx(curve(plain, "list2").get_xdata()))
    matplotlib.pyplot.close("all")


def test_one_number_moves_a_whole_curve(run):
    dos = read_pdos(run)
    plain = build_dos_figure(dos, projection="fragment", elim=None)
    moved = build_dos_figure(dos, projection="fragment", elim=None,
                             shifts={"list1": 0.5})
    assert (curve(moved, "list1").get_xdata()
            == pytest.approx(curve(plain, "list1").get_xdata() + 0.5))
    matplotlib.pyplot.close("all")


def test_a_shifted_curve_says_so_in_the_legend(run):
    figure = build_dos_figure(read_pdos(run), projection="fragment",
                              names={"list1": "perovskite"},
                              shifts={"perovskite": (-0.4, 0.8)})
    assert list(curves_of(figure)) == ["perovskite (-0.4/+0.8 eV)", "list2"]
    matplotlib.pyplot.close(figure)


@pytest.mark.parametrize("wrong", [
    {"shifts": {"list9": 0.5}},              # a curve that is not drawn
    {"names": {"H": "hydrogen"}},            # not drawn by this projection
    {"shifts": {"list1": (1, 2, 3)}},        # a band edge too many
])
def test_a_shift_or_a_name_for_nothing_drawn_is_refused(run, wrong):
    with pytest.raises(ValueError):
        build_dos_figure(read_pdos(run), projection="fragment", **wrong)


# --- the smearing itself ---------------------------------------------------


def test_a_smeared_delta_keeps_its_weight():
    grid = np.linspace(-5, 5, 4001)
    _, smeared = gaussian_smear([0.0], [2.0], width=0.2, grid=grid)
    assert np.trapezoid(smeared, grid) == pytest.approx(2.0, rel=1e-3)


def test_smearing_works_per_spin_channel():
    grid = np.linspace(-2, 2, 501)
    weights = np.array([[1.0, 0.0], [0.0, 3.0]])
    _, smeared = gaussian_smear([-1.0, 1.0], weights, width=0.2, grid=grid)
    assert smeared.shape == (2, grid.size)
    assert smeared[0].argmax() < smeared[1].argmax()


def test_eigenvalues_far_from_the_grid_do_not_move_it():
    """The cutoff drops what a Gaussian cannot reach; the curve is unchanged."""
    grid = np.linspace(-1, 1, 201)
    near = gaussian_smear([0.0], [1.0], width=0.1, grid=grid)[1]
    with_far = gaussian_smear([0.0, 500.0], [1.0, 1e6], width=0.1, grid=grid)[1]
    assert with_far == pytest.approx(near)


def test_a_smearing_width_of_zero_is_refused_not_divided_by():
    """A width typed as 0 in the window used to end in a ZeroDivisionError."""
    import numpy as np
    import pytest
    from d2d.analysers.dos import gaussian_smear

    for width in (0.0, -0.1):
        with pytest.raises(ValueError, match="above zero"):
            gaussian_smear(np.array([0.0, 1.0]), np.array([1.0, 1.0]), width=width)
