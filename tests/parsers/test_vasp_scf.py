"""vasp.read_eigenval / read_outcar / scf and analysers.band_edges on a tiny SOC run."""
import numpy as np

from d2d.analysers.band_edges import band_edges
from d2d.core.electronic import SpinType
from d2d.parsers import vasp

EIGENVAL = """  1  1  1  1
  0.1E+02  0.1E-08  0.1E-08  0.2E-08  0.5E-15
   1.0E-004
  CAR
 test
      4      2      6

  0.0000000E+00  0.0000000E+00  0.0000000E+00  0.5000000E+00
    1   -2.0   1.0
    2   -1.0   1.0
    3    0.0   1.0
    4    0.2   1.0
    5    2.0   0.0
    6    3.0   0.0

  0.5000000E+00  0.0000000E+00  0.0000000E+00  0.5000000E+00
    1   -2.0   1.0
    2   -1.0   1.0
    3   -0.1   1.0
    4    0.5   1.0
    5    1.8   0.0
    6    3.0   0.0
"""

OUTCAR = """   NBANDS=      6
   ISPIN  =      1    spin polarized calculation?
   LNONCOLLINEAR =      T non collinear calculations
   NELECT =       4.0000    total number of electrons
--------------------------------------- Iteration      1(   1)  ---------------------------------------
--------------------------------------- Iteration      1(   2)  ---------------------------------------
------------------------ aborting loop because EDIFF is reached ----------------------------------------
  free  energy   TOTEN  =       -12.34500000 eV
 E-fermi :   0.4000     XC(G=0):  -7.6056     alpha+bet : -6.1644
 General timing and accounting informations for this job:
"""


def _run(tmp_path):
    (tmp_path / "EIGENVAL").write_text(EIGENVAL)
    (tmp_path / "OUTCAR").write_text(OUTCAR)
    return tmp_path


def test_read_outcar(tmp_path):
    info = vasp.read_outcar(_run(tmp_path) / "OUTCAR")
    assert info["finished"] and info["converged"]
    assert info["scf_steps"] == 2 and info["n_electrons"] == 4 and info["n_bands"] == 6
    assert info["fermi_level"] == 0.4 and info["energy"] == -12.345
    assert info["spin_type"] == SpinType.NONCOLLINEAR


def test_scf_and_band_edges(tmp_path):
    es = vasp.scf(_run(tmp_path))
    bs = es.band_structure
    assert bs.eigenvalues.shape == (1, 2, 6) and bs.occupations.shape == (1, 2, 6)
    e = band_edges(bs, es.n_electrons, es.spin_type)
    assert np.isclose(e.vbm, 0.5) and np.isclose(e.cbm, 1.8)
    assert np.isclose(e.gap, 1.3) and np.isclose(e.direct_gap, 1.3)
    assert e.kind == "direct" and e.i_vbm == 1
    # same answer from the electron count alone (noncollinear: one electron per band)
    bs.occupations = None
    assert np.isclose(band_edges(bs, 4, SpinType.NONCOLLINEAR).gap, 1.3)


def test_unfinished_run_has_no_bands(tmp_path):
    (tmp_path / "OUTCAR").write_text(OUTCAR.replace(" General timing", ""))
    es = vasp.scf(tmp_path)
    assert es.band_structure is None and not es.converged and not es.metadata["finished"]
