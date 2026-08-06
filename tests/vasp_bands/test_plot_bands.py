"""
Manual test for VASP band-structure plotting.

Either drop a vasprun.xml into this folder, or point VASPRUN_PATH at one:

    VASPRUN_PATH=/path/to/vasprun.xml pytest tests/vasp_bands -v -s
"""
import os
from pathlib import Path

import pytest

from d2d.plotters.vasp_plotbands import plot_bandstructure

VASPRUN_PATH = Path(os.environ.get("VASPRUN_PATH", Path(__file__).parent / "vasprun.xml"))


@pytest.mark.skipif(not VASPRUN_PATH.exists(), reason=f"no vasprun.xml at {VASPRUN_PATH}")
def test_plot_bandstructure(tmp_path):
    out_file = tmp_path / "bands.png"
    plot_bandstructure(VASPRUN_PATH, output_file=out_file)
    assert out_file.exists()
