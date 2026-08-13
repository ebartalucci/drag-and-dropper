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
