"""
Tests for the LAMMPS thermo reader, over the shapes a log actually comes in.

Every log here is written out by the test itself rather than kept under
tests/data, which is local-only: these are small enough to read, and a reader
whose tests skip when the data is missing is a reader nobody is testing. The
numbers are made up but the layout is verbatim LAMMPS.
"""
from pathlib import Path

import numpy as np
import pytest

from d2d.core.units import convert
from d2d.parsers import parse
from d2d.parsers.lammps import read_thermo


# --- the logs -------------------------------------------------------------

# The default: one row per step, under a header naming the columns.
TABLE_LOG = """\
LAMMPS (2 Aug 2023 - Update 3)
units		metal
timestep	0.001
thermo_style	custom step temp pe ke etotal press vol
thermo		100
run		300
Per MPI rank memory allocation (min/avg/max) = 3.3 | 3.3 | 3.3 Mbytes
Step Temp PotEng KinEng TotEng Press Volume
       0    300.0000   -1000.5000      50.2500    -950.2500     1000.00     8000.00
     100    298.4000   -1001.1000      49.9800    -951.1200      950.00     8001.00
     200    301.2000    -999.8000      50.4400    -949.3600     1010.00     7999.00
     300    299.9000   -1000.2000      50.2000    -950.0000      990.00     8000.50
Loop time of 4.2 on 4 procs for 300 steps with 1000 atoms
Total wall time: 0:00:04
"""

# `thermo_modify line multi`: a rule per frame, then the values as pairs,
# three to a line.  The style is custom, so Step is among the pairs.
MULTI_LOG = """\
LAMMPS (2 Aug 2023 - Update 3)
units		real
timestep	2.0
thermo_style	custom step temp vol press pe ke etotal density
thermo_modify	line multi
thermo		1000
run		3000
Per MPI rank memory allocation (min/avg/max) = 25.3 | 25.4 | 25.6 Mbytes
---------------- Step        0 ----- CPU =      0.0000 (sec) ----------------
Step     = 0            Temp     = 300.4470     Volume   = 809149.8866
Press    = -123.4567    PotEng   = -650338.2531 KinEng   = 38165.7855
TotEng   = -612172.4676 Density  = 0.99871234
---------------- Step     1000 ----- CPU =     12.3456 (sec) ----------------
Step     = 1000         Temp     = 300.1437     Volume   = 809150.1234
Press    = -110.9876    PotEng   = -650300.1234 KinEng   = 38160.4321
TotEng   = -612139.6913 Density  = 0.99870012
---------------- Step     2000 ----- CPU =     24.6912 (sec) ----------------
Step     = 2000         Temp     = 299.8712     Volume   = 809148.7777
Press    = -1.2345678e-05 PotEng = -650280.9999 KinEng   = 38155.1111
TotEng   = -612125.8888 Density  = 0.99872345
Loop time of 24.6912 on 8 procs for 2000 steps with 4000 atoms
Total wall time: 0:00:25
"""

# The built-in `thermo_style multi`, whose pairs do not include the step: the
# only place it is written is the rule opening the frame.
BUILTIN_MULTI_LOG = """\
LAMMPS (2 Aug 2023 - Update 3)
units		real
timestep	1.0
thermo_style	multi
thermo		500
run		1000
Per MPI rank memory allocation (min/avg/max) = 25.3 | 25.4 | 25.6 Mbytes
---------------- Step        0 ----- CPU =      0.0000 (sec) ----------------
TotEng   = -612172.4676 KinEng   = 38165.7855   Temp     = 300.4470
PotEng   = -650338.2531 E_bond   = 1234.5678    E_angle  = 2345.6789
E_dihed  = 345.6789     E_impro  = 45.6789      E_vdwl   = -12345.6789
E_coul   = 123456.7890  E_long   = -234567.8901 Press    = -123.4567
---------------- Step      500 ----- CPU =      6.1234 (sec) ----------------
TotEng   = -612150.1111 KinEng   = 38160.0000   Temp     = 300.1000
PotEng   = -650310.1111 E_bond   = 1230.0000    E_angle  = 2340.0000
E_dihed  = 344.0000     E_impro  = 45.0000      E_vdwl   = -12340.0000
E_coul   = 123450.0000  E_long   = -234560.0000 Press    = -110.0000
---------------- Step     1000 ----- CPU =     12.3456 (sec) ----------------
TotEng   = -612139.6913 KinEng   = 38160.4321   Temp     = 300.1437
PotEng   = -650300.1234 E_bond   = 1231.0000    E_angle  = 2341.0000
E_dihed  = 343.0000     E_impro  = 44.0000      E_vdwl   = -12341.0000
E_coul   = 123451.0000  E_long   = -234561.0000 Press    = -95.0000
Loop time of 12.3456 on 8 procs for 1000 steps with 4000 atoms
Total wall time: 0:00:12
"""


@pytest.fixture
def log(tmp_path):
    """Write one of the logs above out, and give back its path."""
    def write(text: str, name: str = "log.lammps") -> Path:
        path = tmp_path / name
        path.write_text(text)
        return path
    return write


def thermo_of(path, **options):
    return parse("lammps", "thermodynamics", {"log": path}, **options)


# --- the shapes a log comes in --------------------------------------------


@pytest.mark.parametrize(
    "text, steps",
    [
        (TABLE_LOG, [0, 100, 200, 300]),
        (MULTI_LOG, [0, 1000, 2000]),
        (BUILTIN_MULTI_LOG, [0, 500, 1000]),
    ],
    ids=["table", "line-multi", "builtin-multi"],
)
def test_every_thermo_layout_gives_the_same_kind_of_run(log, text, steps):
    """A table and a multi block are two ways of writing one thing."""
    thermo = thermo_of(log(text))

    assert list(thermo.step) == steps
    for name in ("time", "temperature", "potential", "kinetic", "total"):
        assert thermo.has(name), f"no {name}"
    for name in thermo.available():
        assert len(thermo.get(name)) == len(steps)
    assert np.all(np.isfinite(thermo.potential))


def test_a_multi_log_used_to_be_unreadable(log):
    """The regression: 'line multi' output parsed as nothing at all."""
    thermo = thermo_of(log(MULTI_LOG))

    assert thermo.temperature[0] == pytest.approx(300.4470)
    assert thermo.volume[1] == pytest.approx(809150.1234)
    assert thermo.density[2] == pytest.approx(0.99872345)
    # 'real' units: the log is kcal/mol and atm, the object eV and bar
    assert thermo.potential[0] == pytest.approx(convert(-650338.2531, "kcal/mol"))
    assert thermo.pressure[0] == pytest.approx(convert(-123.4567, "atm"))


def test_the_step_of_a_builtin_multi_frame_comes_from_its_rule(log):
    """`thermo_style multi` prints no Step pair; the rule above it carries one."""
    thermo = thermo_of(log(BUILTIN_MULTI_LOG))

    assert list(thermo.step) == [0, 500, 1000]
    # and the pairs the style does print are all kept, canonical or not
    assert thermo.get("ebond")[0] == pytest.approx(convert(1234.5678, "kcal/mol"))
    assert thermo.get("elong")[2] == pytest.approx(convert(-234561.0, "kcal/mol"))


def test_values_in_exponent_form_are_read_whole(log):
    """'%-14.8g' switches to exponent form, and 1.2e-05 is not 1.2."""
    thermo = thermo_of(log(MULTI_LOG), convert_units=False)
    assert thermo.pressure[2] == pytest.approx(-1.2345678e-05)


def test_keywords_carrying_digits_are_not_cut_short(log):
    """A per-compute column is called 'c_1' or 'f_press[2]', and stays so."""
    text = MULTI_LOG.replace(
        "TotEng   = -612172.4676 Density  = 0.99871234",
        "TotEng   = -612172.4676 Density  = 0.99871234 c_myRDF[2] = 1.5",
    ).replace(
        "TotEng   = -612139.6913 Density  = 0.99870012",
        "TotEng   = -612139.6913 Density  = 0.99870012 c_myRDF[2] = 1.6",
    ).replace(
        "TotEng   = -612125.8888 Density  = 0.99872345",
        "TotEng   = -612125.8888 Density  = 0.99872345 c_myRDF[2] = 1.7",
    )
    thermo = thermo_of(log(text))
    assert np.allclose(thermo.get("c_myrdf[2]"), [1.5, 1.6, 1.7])


# --- the time axis --------------------------------------------------------


def test_time_is_worked_out_from_the_timestep(log):
    """Few decks put 'time' in their thermo_style; the step still gives one."""
    thermo = thermo_of(log(MULTI_LOG))                 # real units, 2 fs steps
    assert np.allclose(thermo.time, [0.0, 2000.0, 4000.0])
    assert thermo.unit_of("time") == "fs"
    assert thermo.metadata["time_from"] == "step x timestep"


def test_a_metal_timestep_is_in_picoseconds(log):
    """0.001 under 'metal' is a femtosecond, not a thousandth of one."""
    thermo = thermo_of(log(TABLE_LOG))
    assert np.allclose(thermo.time, [0.0, 100.0, 200.0, 300.0])


def test_a_printed_time_column_is_left_alone(log):
    """What the run printed wins over anything worked out from the step."""
    text = (TABLE_LOG
            .replace("Step Temp", "Step Time Temp")
            .replace("       0    300.0000", "       0     0.0000    300.0000")
            .replace("     100    298.4000", "     100     0.1000    298.4000")
            .replace("     200    301.2000", "     200     0.2000    301.2000")
            .replace("     300    299.9000", "     300     0.3000    299.9000"))

    thermo = thermo_of(log(text))
    assert np.allclose(thermo.time, [0.0, 100.0, 200.0, 300.0])  # ps -> fs
    assert "time_from" not in thermo.metadata


def test_no_time_is_invented_when_the_timestep_is_unknown(log):
    """A run whose step has no fixed length gets no time axis at all."""
    text = TABLE_LOG.replace("timestep\t0.001", "timestep\t0.001\ntimestep\t0.002")
    thermo = thermo_of(log(text))

    assert thermo.time is None
    assert thermo.metadata["timestep"] is None
    assert thermo.step is not None


# --- several runs in one log ----------------------------------------------


def test_the_step_repeated_between_runs_is_dropped(log):
    """A restart prints its first step, which is the last of the run before."""
    second = """\
run		200
Per MPI rank memory allocation (min/avg/max) = 3.3 | 3.3 | 3.3 Mbytes
Step Temp PotEng KinEng TotEng Press Volume
     300    299.9000   -1000.2000      50.2000    -950.0000      990.00     8000.50
     400    300.1000   -1000.3000      50.3000    -950.0000      995.00     8000.20
Loop time of 2.8 on 4 procs for 100 steps with 1000 atoms
"""
    thermo = thermo_of(log(TABLE_LOG + second))
    assert list(thermo.step) == [0, 100, 200, 300, 400]


def test_columns_that_change_between_runs_are_reduced_not_fatal(log):
    """A minimisation then an MD run: what they share is still readable."""
    minimisation = """\
LAMMPS (2 Aug 2023 - Update 3)
units		metal
timestep	0.001
minimize	1.0e-6 1.0e-8 1000 10000
Per MPI rank memory allocation (min/avg/max) = 3.3 | 3.3 | 3.3 Mbytes
Step Temp PotEng KinEng TotEng Press
       0      0.0000   -1000.0000       0.0000   -1000.0000      500.00
      50      0.0000   -1000.4000       0.0000   -1000.4000      450.00
Loop time of 1.1 on 4 procs for 50 steps with 1000 atoms
"""
    body = TABLE_LOG[TABLE_LOG.index("thermo_style"):]

    with pytest.warns(UserWarning, match="columns change between runs"):
        thermo = thermo_of(log(minimisation + body))

    assert list(thermo.step) == [0, 50, 0, 100, 200, 300]
    assert thermo.volume is None                    # only the MD run had it
    assert thermo.temperature is not None           # both runs had it


# --- what an interleaved report does not do -------------------------------


def test_a_shake_report_no_longer_truncates_a_run(log):
    """LAMMPS prints these mid-table; the rows after them are still thermo."""
    text = TABLE_LOG.replace(
        "     200    301.2000",
        "SHAKE stats (type/ave/delta/count) on step 100\n"
        "  4 1.0100000 3.4000000e-06 1500\n"
        "     200    301.2000",
    )
    thermo = thermo_of(log(text))
    assert list(thermo.step) == [0, 100, 200, 300]


# --- the fix print file ---------------------------------------------------


def test_a_thermo_file_takes_its_column_names_from_a_multi_log(log, tmp_path):
    """The names come from the log whatever shape it is in, the values do not."""
    path = log(MULTI_LOG)
    values = tmp_path / "thermo.out"
    values.write_text(
        "# step temp vol press pe ke etotal density\n"
        "0    300.4470 809149.8866 -123.4567 -650338.2531 38165.7855 -612172.4676 0.99871234\n"
        "500  300.3000 809150.0000 -120.0000 -650320.0000 38163.0000 -612157.0000 0.99870500\n"
        "1000 300.1437 809150.1234 -110.9876 -650300.1234 38160.4321 -612139.6913 0.99870012\n"
    )

    thermo = parse("lammps", "thermodynamics", {"log": path, "thermo": values})

    assert list(thermo.step) == [0, 500, 1000]      # the finer axis of the fix
    assert thermo.metadata["file_type"] == "thermo"
    assert thermo.density[1] == pytest.approx(0.99870500)


def test_a_log_with_no_thermo_output_says_so(log):
    with pytest.raises(RuntimeError, match="No thermo data found"):
        read_thermo(log("units real\nrun 0\nERROR: nothing ran\n"))
