"""
Tests for the parsing layer.

The conformance test is the important one: it walks every parser in the table
and checks they all return the same kind of object in the same units. A new
parser that gets a column or a unit wrong fails here, without anyone having to
write a test for it.

Every call names the code and the exact file of every role: the parsers do not
look for files, and this suite does not pretend they do.
"""
from pathlib import Path

import numpy as np
import pytest

from d2d.core.quantities import THERMO_FIELDS
from d2d.core.thermodynamics import Thermodynamics
from d2d.core.units import canonical_unit, convert
from d2d.parsers import PARSERS, available, file_roles, parse

DATA = Path(__file__).parent / "data"

# One reference run per code: the files it is made of, in their roles.
RUNS = {
    "cp2k": {"ener": DATA / "cp2k" / "FAPbI3_4x4x4-pbe-npt-1.ener"},
    "lammps": {"log": DATA / "lammps" / "log.lammps"},
    "gromacs": {"xvg": DATA / "gromacs" / "energy_md55.xvg"},
}


def files_of(software):
    files = RUNS[software]
    for path in files.values():
        if not path.exists():
            pytest.skip(f"reference data for {software} is not available")
    return files


def load(software, **options):
    return parse(software, "thermodynamics", files_of(software), **options)


@pytest.mark.parametrize("software", sorted(RUNS))
def test_thermodynamics_conformance(software):
    """Whatever the code, a plotter gets the same thing out of `parse`."""
    thermo = load(software)

    assert isinstance(thermo, Thermodynamics)
    assert len(thermo) > 0

    # the quantities a plotter is entitled to expect from any MD run
    for name in ("time", "temperature", "potential"):
        assert thermo.has(name), f"{software} has no {name}"

    # one frame axis for everything, extras included
    for name in thermo.available():
        assert len(thermo.get(name)) == len(thermo)

    # every canonical field is in its canonical unit
    for name, dimension in THERMO_FIELDS.items():
        if getattr(thermo, name) is not None:
            assert thermo.units[name] == canonical_unit(dimension)

    assert np.all(np.diff(thermo.time) > 0), "time must increase"
    assert np.all(np.isfinite(thermo.potential))
    assert thermo.metadata["code"]


def test_quantities_are_reachable_by_alias():
    thermo = load("cp2k")
    for alias in ("potential", "pe", "epot", "Potential Energy", "energy"):
        assert np.array_equal(thermo.get(alias), thermo.potential)
    assert thermo.label("pe") == "Potential energy (eV)"


def test_lammps_reads_its_unit_style():
    """The thermo numbers are meaningless until the units command is known."""
    thermo = load("lammps")
    assert thermo.metadata["unit_style"] == "real"

    # the log is in kcal/mol and atm, the object in eV and bar
    raw_pe, raw_press = -28545.71695171731335, -1518.3172146716465249
    assert thermo.potential[0] == pytest.approx(convert(raw_pe, "kcal/mol"))
    assert thermo.pressure[0] == pytest.approx(convert(raw_press, "atm"))


def test_gromacs_converts_to_canonical_units():
    thermo = load("gromacs")
    # gmx writes kJ/mol and nm^3
    assert thermo.potential[0] == pytest.approx(convert(-858299.812500, "kJ/mol"))
    assert thermo.volume[0] == pytest.approx(convert(1256.557495, "nm^3"))


@pytest.mark.parametrize("software", sorted(RUNS))
def test_units_are_left_alone_when_asked(software):
    """`convert_units=False` gives the code's own numbers, and says so."""
    canonical = load(software)
    native = load(software, convert_units=False)

    assert native.metadata["units"] == "native"
    assert canonical.metadata["units"] == "canonical"

    unit = native.unit_of("potential")
    assert canonical.unit_of("potential") == "eV"
    assert np.allclose(convert(native.potential, unit), canonical.potential)


# --- files and roles ------------------------------------------------------


def test_lammps_reads_its_thermo_file_when_given_one():
    """The values then come from the fix print file, the names from the log."""
    thermo_file = DATA / "lammps" / "thermo.out"
    if not thermo_file.exists():
        pytest.skip("reference data for lammps is not available")

    from_log = load("lammps")
    from_file = parse(
        "lammps",
        "thermodynamics",
        {**files_of("lammps"), "thermo": thermo_file},
    )

    assert np.allclose(from_log.potential, from_file.potential)
    assert from_file.metadata["file_type"] == "thermo"
    assert from_log.metadata["file_type"] == "log"


def test_an_optional_role_may_be_left_out_or_be_none():
    named = parse("lammps", "thermodynamics", {**files_of("lammps"), "thermo": None})
    assert np.allclose(named.potential, load("lammps").potential)


def test_file_roles_says_what_a_parser_takes():
    assert file_roles("lammps", "thermodynamics") == {"log": True, "thermo": False}
    assert file_roles("cp2k", "thermodynamics") == {"ener": True}
    # either file will do, so neither is required on its own
    assert file_roles("gromacs", "thermodynamics") == {"edr": False, "xvg": False}


def test_every_parser_declares_at_least_one_file():
    """A parser reads files it was handed, so it has to name them."""
    for software, structure in PARSERS:
        roles = file_roles(software, structure)
        assert roles, f"{software} {structure} takes no file"
        if (software, structure) in ONE_OF:
            continue                 # needs one of its files, none in particular
        assert any(roles.values()), f"{software} {structure} has no required file"


# parsers that take one of several files: GROMACS an .edr or an .xvg,
# CP2K and QE electronic any of bands, (P)DOS, output
ONE_OF = {("gromacs", "thermodynamics"), ("cp2k", "electronic"), ("qe", "electronic")}


# --- what goes wrong ------------------------------------------------------


def test_unknown_parser_says_what_is_available():
    with pytest.raises(LookupError, match="thermodynamics"):
        parse("cp2k", "vibrations", RUNS["cp2k"])

    with pytest.raises(LookupError, match="no parser for 'orca'"):
        parse("orca", "thermodynamics", RUNS["cp2k"])


def test_an_unknown_role_is_refused():
    with pytest.raises(LookupError, match="ener"):
        parse("cp2k", "thermodynamics", {"energy": RUNS["cp2k"]["ener"]})


def test_a_missing_file_is_refused():
    with pytest.raises(LookupError, match="needs the 'ener' file"):
        parse("cp2k", "thermodynamics", {})

    with pytest.raises(FileNotFoundError):
        parse("cp2k", "thermodynamics", {"ener": DATA / "cp2k" / "not-there.ener"})


def test_a_folder_is_not_a_file(tmp_path):
    """Picking a file out of a folder happens before `parse`, not inside it."""
    with pytest.raises(IsADirectoryError):
        parse("gromacs", "thermodynamics", {"xvg": tmp_path})

    with pytest.raises(TypeError, match="role -> path"):
        parse("gromacs", "thermodynamics", DATA / "gromacs")


def test_available_lists_every_code():
    catalogue = available()
    assert "thermodynamics" in catalogue["cp2k"]
    assert "thermodynamics" in catalogue["lammps"]
    assert "thermodynamics" in catalogue["gromacs"]
