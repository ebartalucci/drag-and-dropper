"""
The QE noncollinear spin path: read_bands attaches real k-vectors and the
<Sx>,<Sy>,<Sz> projections from a `.gnu`'s raw filband siblings (`X.dat` and
`X.dat.1/.2/.3`), so a QE run feeds the same spin-texture analyser as VASP.

Uses a tiny hand-written filband set (2 bands, 3 k-points) - no real QE run.
"""
import numpy as np
import pytest

from d2d.parsers import qe

GNU = """\
0.0  -1.0
0.5  -0.9
1.0  -0.8

0.0   1.0
0.5   1.1
1.0   1.2
"""

MAIN = """\
 &plot nbnd=   2, nks=    3 /
   0.00 0.00 0.00
  -1.0  1.0
   0.10 0.00 0.00
  -0.9  1.1
   0.20 0.00 0.00
  -0.8  1.2
"""


def _spin_file(v00, v01, v10, v11, v20, v21):
    return (" &plot nbnd=   2, nks=    3 /\n"
            f"   0.00 0.00 0.00\n   {v00}  {v01}\n"
            f"   0.10 0.00 0.00\n   {v10}  {v11}\n"
            f"   0.20 0.00 0.00\n   {v20}  {v21}\n")


def _write_run(tmp_path):
    (tmp_path / "run.dat.gnu").write_text(GNU)
    (tmp_path / "run.dat").write_text(MAIN)
    (tmp_path / "run.dat.1").write_text(_spin_file(0.5, -0.5, 0.4, -0.4, 0.3, -0.3))
    (tmp_path / "run.dat.2").write_text(_spin_file(0.0, 0.0, 0.1, -0.1, 0.2, -0.2))
    (tmp_path / "run.dat.3").write_text(_spin_file(1.0, -1.0, 0.9, -0.9, 0.8, -0.8))
    return tmp_path / "run.dat.gnu"


def test_read_bands_attaches_kvectors_and_spin(tmp_path):
    bs = qe.read_bands(_write_run(tmp_path))

    # real k-vectors came from the filband, not zeros
    np.testing.assert_allclose(bs.k_points[:, 0], [0.0, 0.10, 0.20])

    sp = bs.spin_projections
    assert sp is not None and sp.shape == (3, 2, 3)     # (Nk, Nband, 3)
    np.testing.assert_allclose(sp[:, 0, 0], [0.5, 0.4, 0.3])   # <Sx> of band 0
    np.testing.assert_allclose(sp[:, 1, 2], [-1.0, -0.9, -0.8])  # <Sz> of band 1


def test_missing_spin_siblings_leave_projections_none(tmp_path):
    # only the eigenvalue files: no .1/.2/.3, so no projections attached
    (tmp_path / "run.dat.gnu").write_text(GNU)
    (tmp_path / "run.dat").write_text(MAIN)
    bs = qe.read_bands(tmp_path / "run.dat.gnu")
    assert bs.spin_projections is None
    np.testing.assert_allclose(bs.k_points[:, 0], [0.0, 0.10, 0.20])  # k still filled


def test_read_filband_shapes(tmp_path):
    (tmp_path / "run.dat").write_text(MAIN)
    kvecs, values = qe.read_filband(tmp_path / "run.dat")
    assert kvecs.shape == (3, 3)
    assert values.shape == (3, 2)
    np.testing.assert_allclose(values[:, 0], [-1.0, -0.9, -0.8])


def test_a_spin_polarised_dos_keeps_both_channels(tmp_path):
    """dos.x with nspin=2 writes E, up, down, integrated: down is not dropped."""
    unpolarised = tmp_path / "a.dos"
    unpolarised.write_text("#  E (eV)   dos(E)     Int dos(E) EFermi =    1.000 eV\n"
                           " -1.0  2.0  0.0\n  0.0  4.0  1.0\n  1.0  6.0  2.0\n")
    polarised = tmp_path / "b.dos"
    polarised.write_text("#  E (eV)   dosup(E)   dosdw(E)  Int dos(E) EFermi =  1.000 eV\n"
                         " -1.0  1.0  3.0  0.0\n  0.0  1.0  3.0  1.0\n  1.0  1.0  3.0  2.0\n")

    one = qe.read_dos(unpolarised)
    assert one.total.shape == (1, 3) and one.fermi_energy == 1.0
    np.testing.assert_allclose(one.total[0], [2.0, 4.0, 6.0])

    two = qe.read_dos(polarised)
    assert two.total.shape == (2, 3)
    np.testing.assert_allclose(two.total, [[1, 1, 1], [3, 3, 3]])


def test_the_k_axis_is_turned_from_2pi_over_alat_into_inverse_angstrom(tmp_path):
    """bands.x writes k in 2*pi/alat: with the scf output it comes out in 1/A."""
    (tmp_path / "x.dat.gnu").write_text(GNU)
    (tmp_path / "x.dat").write_text(MAIN)
    (tmp_path / "x.scf.out").write_text(
        "     lattice parameter (alat)  =      10.0000  a.u.\n"
        "     the Fermi energy is     0.5000 ev\n")
    factor = 2 * np.pi / (10.0 * 0.529177210903)

    plain = qe.electronic(bands=tmp_path / "x.dat.gnu")
    scaled = qe.electronic(bands=tmp_path / "x.dat.gnu", scf_out=tmp_path / "x.scf.out")

    assert plain.metadata["k_units"] == "2pi/alat"
    assert scaled.metadata["k_units"] == "1/Angstrom"
    np.testing.assert_allclose(scaled.band_structure.k_distances,
                               plain.band_structure.k_distances * factor)
    np.testing.assert_allclose(scaled.band_structure.k_points,
                               plain.band_structure.k_points * factor)
    assert scaled.band_structure.k_points[1, 0] == pytest.approx(0.1 * factor)
