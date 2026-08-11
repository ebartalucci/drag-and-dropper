"""
Tests for d2d.parsers.vasp.read_dos (total DOS + projected/partial DOS).

The synthetic-XML test below needs nothing external and always runs - it's
the only coverage for the <partial> (PDOS) branch, since the real fixture
file (raw_data/vasprun.xml, LORBIT=0) has no PDOS. The real-file test is
skipped unless VASPRUN_PATH is set:

    VASPRUN_PATH=/path/to/vasprun.xml pytest tests/vasp_dos -v -s
"""
import os
from pathlib import Path

import numpy as np
import pytest

from d2d.core.electronic import SpinType
from d2d.parsers.vasp import read_dos

VASPRUN_PATH = Path(os.environ.get("VASPRUN_PATH", Path(__file__).parent / "vasprun.xml"))

# Minimal-but-valid vasprun.xml: ISPIN=1, 2 ions (Fe, O), total + partial DOS
# with LORBIT=11-style fields (s, p_y, p_z, p_x). One "*" overflow marker is
# injected into the total block's "integrated" column, mirroring the real
# VASP fixed-width formatting quirk seen on raw_data/vasprun.xml.
_FAKE_VASPRUN_XML = """<?xml version="1.0" encoding="ISO-8859-1"?>
<modeling>
 <parameters>
  <separator name="electronic">
   <i type="int" name="ISPIN">1</i>
  </separator>
 </parameters>
 <atominfo>
  <array name="atoms">
   <set>
    <rc><c>Fe</c><c>1</c></rc>
    <rc><c>O</c><c>-1</c></rc>
   </set>
  </array>
 </atominfo>
 <structure name="finalpos">
  <crystal>
   <varray name="basis">
    <v>1.0 0.0 0.0</v>
    <v>0.0 1.0 0.0</v>
    <v>0.0 0.0 1.0</v>
   </varray>
  </crystal>
  <varray>
   <v>0.0 0.0 0.0</v>
   <v>0.5 0.5 0.5</v>
  </varray>
 </structure>
 <calculation>
  <dos>
   <i name="efermi">0.5</i>
   <total>
    <array>
     <field>energy</field>
     <field>total</field>
     <field>integrated</field>
     <set>
      <set comment="spin 1">
       <r>  -1.0   0.10 0.0</r>
       <r>   0.0   0.50 **********</r>
       <r>   1.0   0.20 0.5</r>
      </set>
     </set>
    </array>
   </total>
   <partial>
    <array>
     <field>energy</field>
     <field>s</field>
     <field>p_y</field>
     <field>p_z</field>
     <field>p_x</field>
     <set>
      <set comment="ion 1">
       <set comment="spin 1">
        <r>  -1.0  0.05 0.01 0.01 0.01</r>
        <r>   0.0  0.20 0.05 0.05 0.05</r>
        <r>   1.0  0.10 0.02 0.02 0.02</r>
       </set>
      </set>
      <set comment="ion 2">
       <set comment="spin 1">
        <r>  -1.0  0.02 0.00 0.00 0.00</r>
        <r>   0.0  0.10 0.01 0.01 0.01</r>
        <r>   1.0  0.05 0.01 0.01 0.01</r>
       </set>
      </set>
     </set>
    </array>
   </partial>
  </dos>
 </calculation>
</modeling>
"""


def test_read_dos_total_and_partial(tmp_path):
    vasprun = tmp_path / "vasprun.xml"
    vasprun.write_text(_FAKE_VASPRUN_XML)

    es = read_dos(vasprun)
    dos = es.dos

    assert es.spin_type == SpinType.NONSPINPOLARIZED
    np.testing.assert_allclose(dos.energies, [-1.0, 0.0, 1.0])
    assert dos.total.shape == (1, 3)
    np.testing.assert_allclose(dos.total[0], [0.10, 0.50, 0.20])
    assert dos.fermi_energy == pytest.approx(0.5)

    assert set(dos.projected) == {"Fe1", "O2"}
    assert set(dos.projected["Fe1"]) == {"s", "p_y", "p_z", "p_x"}
    assert dos.projected["Fe1"]["s"].shape == (1, 3)
    np.testing.assert_allclose(dos.projected["Fe1"]["s"][0], [0.05, 0.20, 0.10])
    np.testing.assert_allclose(dos.projected["O2"]["s"][0], [0.02, 0.10, 0.05])


def test_read_dos_tolerates_column_overflow_marker(tmp_path):
    """VASP's fixed-width DOS output can overflow a column into '*'s (seen on
    the "integrated" column of the real fixture) - that must not crash
    parsing of the columns we actually read (energy/total)."""
    vasprun = tmp_path / "vasprun.xml"
    vasprun.write_text(_FAKE_VASPRUN_XML)

    es = read_dos(vasprun)
    assert not np.isnan(es.dos.total).any()  # overflow was in "integrated", never touched


@pytest.mark.skipif(not VASPRUN_PATH.exists(), reason=f"no vasprun.xml at {VASPRUN_PATH}")
def test_read_dos_from_real_file():
    es = read_dos(VASPRUN_PATH)
    dos = es.dos

    assert dos.energies.ndim == 1
    assert dos.total.shape[0] >= 1
    assert dos.total.shape[1] == dos.energies.shape[0]
    assert dos.fermi_energy is not None
    # this fixture has LORBIT=0 -> no per-atom projections
    assert dos.projected == {}
