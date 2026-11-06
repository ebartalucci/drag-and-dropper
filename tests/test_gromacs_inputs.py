"""
Tests for reading, changing and writing a GROMACS '.mdp'.

The third of `test_inputs.py` and `test_lammps_inputs.py`, and deliberately
parallel to both: the point of `inputs.gromacs` is that it answers the same
questions the other two do, so that everything over the three - the series,
the launcher, the run folders, the tab - is written once.

Where GROMACS is not like the others is worth its own tests, and there are
two such places: an '.mdp' names no system, so a continuation copies files in
and says the launcher picks them up; and a '.top' brings the '.itp's it
includes with it, because nothing else would.
"""
import os
from pathlib import Path

import pytest

from d2d.inputs import codes, gromacs_continuation, gromacs_derive, series
from d2d.inputs.errors import AmbiguousPath
from d2d.inputs.gromacs import Input

DATA = Path(__file__).parent / "data" / "gromacs"

MDP = """\
title                   = a small one
; Run parameters
integrator              = md        ; leap-frog
nsteps                  = 500000    ; 1 ns
dt                      = 0.002     ; 2 fs
; Temperature coupling
tcoupl                  = V-rescale
tc-grps                 = System
ref_t                   = 300       ; reference temperature
; Pressure coupling
pcoupl                  = C-rescale
ref_p                   = 1.0
; Velocity generation
gen_vel                 = yes
"""

MINIM = """\
integrator  = steep
emtol       = 1000.0
emstep      = 0.01
nsteps      = 50000
"""


@pytest.fixture
def deck():
    return Input.from_text(MDP, name="md.mdp")


@pytest.fixture
def real():
    """An '.mdp' out of a run that was actually done."""
    if not (DATA / "md.mdp").is_file():
        pytest.skip("the reference GROMACS run is not available")
    return DATA / "md.mdp"


# --- reading ----------------------------------------------------------------

def test_an_mdp_read_and_written_back_is_the_same_bytes(real):
    """
    The one promise everything else rests on.

    The comments on an '.mdp' are half of what it says - what the parameter is
    for, what the number works out to in ns - and a reader that normalised
    them away would hand back a file nobody could check.
    """
    deck = Input.read(real)

    assert deck.text() == real.read_text()


def test_a_parameter_is_read_by_its_name(deck):
    assert deck["integrator"] == "md"
    assert deck["nsteps"] == "500000"
    assert deck.get("emtol", "none") == "none"


def test_a_dash_and_an_underscore_are_the_same_character(deck):
    """
    Because they are to grompp, and one file uses both.

    'tc-grps' and 'ref_t' are the same convention written two ways; a path
    that had to guess which would be a path nobody could use.
    """
    assert deck["tc-grps"] == deck["tc_grps"] == "System"
    assert deck["REF-T"] == "300"

    deck["tc_grps"] = "Protein Water"

    # and it is written back the way the file spelt it
    assert "tc-grps                 = Protein Water" in deck.text()


def test_a_parameter_set_twice_is_refused_rather_than_guessed():
    """grompp takes the last; being told before the queue is more use."""
    deck = Input.from_text("ref_t = 300\nref_t = 400\n")

    with pytest.raises(AmbiguousPath) as raised:
        deck["ref_t"] = 350

    assert "2 times" in str(raised.value)
    assert deck["ref_t[400]"] == "400"


def test_a_line_that_is_not_a_parameter_is_kept_as_the_line_it_is():
    text = "integrator = md\nthis is not an mdp line\n"
    deck = Input.from_text(text)

    assert deck.text() == text
    assert len(deck.parameters()) == 1


# --- changing ---------------------------------------------------------------

def test_changing_one_parameter_changes_one_line(deck):
    deck["nsteps"] = 5000000

    changed = [line for line in deck.text().splitlines()
               if line not in MDP.splitlines()]
    assert len(changed) == 1
    assert changed[0].startswith("nsteps")


def test_the_comment_that_says_what_a_parameter_is_for_survives(deck):
    deck["ref_t"] = 350

    assert "; reference temperature" in deck.text()


def test_a_parameter_that_is_added_goes_at_the_end(deck):
    """An '.mdp' has no order to get wrong: grompp reads the lot first."""
    deck.add("emtol", "1000.0")

    assert deck.text().rstrip().endswith("emtol = 1000.0")
    assert deck["emtol"] == "1000.0"


def test_one_mdp_takes_the_parameters_of_another(deck, tmp_path):
    """
    How a run is made to run like another one that worked.

    In place where this file already had it, keeping the comment; added at the
    end where it did not.
    """
    block = Input.from_text(MINIM, name="minim.mdp")
    moved = deck.merge(block)

    assert deck["integrator"] == "steep"
    assert deck["emtol"] == "1000.0"
    assert deck["nsteps"] == "50000"
    assert set(moved) == {"integrator", "emtol", "emstep", "nsteps"}
    # the comment on the line it already had is still there
    assert "; 2 fs" in deck.text()


def test_merging_something_that_changes_nothing_says_so(deck):
    assert deck.merge(Input.from_text("integrator = md\n")) == []


# --- the two kinds of variable ----------------------------------------------

def test_the_define_flags_are_what_the_mdp_calls_variables():
    deck = Input.from_text("define = -DPOSRES -DFC=1000\nintegrator = md\n")

    assert deck.variables() == {"POSRES": "", "FC": "1000"}


def test_a_define_is_set_and_the_rest_of_the_line_is_left_alone():
    deck = Input.from_text("define = -DPOSRES -DFC=1000\n")
    deck.set_variable("FC", 500)

    assert deck["define"] == "-DPOSRES -DFC=500"


def test_a_define_the_file_did_not_have_is_added():
    deck = Input.from_text("integrator = md\n")
    deck.set_variable("POSRES", "")

    assert deck["define"] == "-DPOSRES"
    assert deck.variables() == {"POSRES": ""}


def test_a_placeholder_is_what_a_templated_mdp_is_waiting_on():
    """
    Not GROMACS': grompp would refuse a '${TEMP}' where it wants a number.

    But a '.mdp' that a script seds is common enough that naming what it is
    waiting on is more use than refusing to read it.
    """
    deck = Input.from_text("ref_t = ${TEMP}\nnsteps = $STEPS\n")

    assert deck.free_variables() == ["TEMP", "STEPS"]


def test_a_placeholder_is_filled_in_where_it_stands():
    """And not written into `define`, which is not what it is."""
    deck = Input.from_text("ref_t = ${TEMP}\nintegrator = md\n")
    deck.set_variable("TEMP", 350)

    assert deck["ref_t"] == "350"
    assert "define" not in deck
    assert deck.free_variables() == []


def test_an_mdp_includes_nothing_and_says_so(deck):
    assert deck.includes() == {}
    with pytest.raises(KeyError, match="includes no files"):
        deck.replace_include("anything", "somewhere")


# --- writing ----------------------------------------------------------------

def test_writing_gives_the_one_file(deck, tmp_path):
    written = deck.write(tmp_path / "run" / "md.mdp")

    assert [path.name for path in written] == ["md.mdp"]
    assert (tmp_path / "run" / "md.mdp").read_text() == MDP


def test_resolving_fills_the_placeholders_in_and_leaves_the_rest():
    deck = Input.from_text("ref_t = ${TEMP}\nref_p = ${PRESSURE}\n")
    flat = deck.resolve(TEMP=350)

    assert flat["ref_t"] == "350"
    assert flat["ref_p"] == "${PRESSURE}"


# --- what the codes registry says -------------------------------------------

def test_an_mdp_is_recognised_by_what_it_is_called():
    assert codes.for_path("md.mdp") is codes.CODES["gromacs"]
    assert codes.for_path("mdout.mdp") is codes.CODES["gromacs"]
    assert codes.for_path("topol.top") is None
    assert codes.for_path("conf.gro") is None


def test_an_mdp_names_no_system_and_the_code_says_so():
    """Which is what stops the form asking where to write one."""
    assert codes.CODES["gromacs"].coord_key() == ""
    assert codes.CODES["cp2k"].coord_key()
    assert codes.CODES["lammps"].coord_key() == "read_data"


def test_a_new_mdp_is_bare_and_readable():
    made = codes.CODES["gromacs"].new(project="water")

    assert made["integrator"] == "md"
    assert "tcoupl" not in made          # nothing scientific is shipped


# --- a topology brings its includes -----------------------------------------

@pytest.fixture
def topology(tmp_path):
    (tmp_path / "topol.top").write_text(
        '#include "amber99sb.ff/forcefield.itp"\n'   # GROMACS' own, elsewhere
        '#include "../shared/other.itp"\n'           # somebody else's folder
        '#include "vio.itp"\n'
        '#include "posre.itp"\n'
        '#include "missing.itp"\n'                   # not there
    )
    (tmp_path / "vio.itp").write_text('#include "vio_bonds.itp"\n')
    (tmp_path / "vio_bonds.itp").write_text("[ bonds ]\n")
    (tmp_path / "posre.itp").write_text("[ position_restraints ]\n")
    return tmp_path / "topol.top"


def test_a_topology_brings_the_files_beside_it_that_it_includes(topology):
    """
    A run folder holding the '.top' and not those is one grompp stops on.

    And it stops on it after the queue has been waited for, which is the
    reason this is worth doing at all.
    """
    found = gromacs_derive.brings_along(topology)

    assert sorted(path.name for path in found) == [
        "posre.itp", "vio.itp", "vio_bonds.itp"]


def test_what_a_topology_does_not_bring_is_what_is_not_beside_it(topology):
    """
    GROMACS' own force field is found in its share directory wherever the run
    happens, and somebody else's folder is somebody else's; copying either
    into the run folder would quietly fork it.
    """
    names = [path.name for path in gromacs_derive.brings_along(topology)]

    assert "forcefield.itp" not in names
    assert "other.itp" not in names
    assert "missing.itp" not in names


def test_a_file_that_is_not_a_topology_brings_nothing(tmp_path):
    plain = tmp_path / "conf.gro"
    plain.write_text('#include "posre.itp"\n')

    assert gromacs_derive.brings_along(plain) == []
    assert codes.CODES["cp2k"].extras_of(plain) == []


# --- carrying a run on ------------------------------------------------------

@pytest.fixture
def finished(tmp_path):
    """A run folder as one looks after mdrun has been through it."""
    folder = tmp_path / "02.npt"
    folder.mkdir()
    (folder / "conf.gro").write_text("what it started from\n")
    (folder / "npt.gro").write_text("what it ended on\n")
    (folder / "npt.cpt").write_bytes(b"\x00")
    (folder / "npt_prev.cpt").write_bytes(b"\x00")
    (folder / "npt.xtc").write_bytes(b"\x00")
    os.utime(folder / "conf.gro", (10 ** 8, 10 ** 8))
    os.utime(folder / "npt.gro", (10 ** 9, 10 ** 9))
    return folder


def test_a_run_is_carried_on_from_the_structure_and_the_checkpoint(deck,
                                                                   finished):
    """
    Both, because the second is what carries the state.

    The '.gro' is the geometry; the '.cpt' is the velocities, the thermostat
    and the step count, and 'grompp -t' is what brings them across.
    """
    run = gromacs_continuation.continue_from([_run(deck)], str(finished))[0]

    assert [a.name for a in run.attachments] == ["npt.gro", "npt.cpt"]
    assert any("starts from npt.gro and npt.cpt" in c for c in run.changes)


def test_the_checkpoint_taken_is_the_one_of_the_same_name(finished):
    """
    Some other run's checkpoint would start this geometry in a state that was
    never its own; and a '_prev.cpt' is the older of two.
    """
    found = gromacs_continuation.structure_of(finished)

    assert found.name == "npt.gro"
    assert gromacs_continuation.checkpoint_of(found).name == "npt.cpt"


def test_the_launcher_is_named_as_what_picks_the_structure_up(deck, finished):
    """
    Because an '.mdp' does not name one, and a folder holding a '.gro' that
    the launcher does not name runs the old system without complaining.
    """
    run = gromacs_continuation.continue_from([_run(deck)], str(finished))[0]

    assert any("grompp -c npt.gro -t npt.cpt" in note for note in run.notes)


def test_a_deck_that_would_throw_the_checkpoint_away_is_told_about(deck,
                                                                   finished):
    """'gen_vel = yes' after an equilibration discards what was just copied in."""
    run = gromacs_continuation.continue_from([_run(deck)], str(finished))[0]

    assert any("gen_vel = yes" in note for note in run.notes)
    # said, not changed: which of the two is meant is a choice about the run
    assert run.deck["gen_vel"] == "yes"


def test_a_particular_structure_can_be_named_instead(deck, finished):
    run = gromacs_continuation.continue_from(
        [_run(deck)], str(finished), positions="conf.gro")[0]

    assert [a.name for a in run.attachments] == ["conf.gro"]


def test_a_folder_with_nothing_to_carry_on_from_is_refused(deck, tmp_path):
    with pytest.raises(ValueError, match="nothing in"):
        gromacs_continuation.continue_from([_run(deck)], str(tmp_path))


def test_what_a_folder_would_be_carried_on_from_is_said_in_one_line(finished):
    said = gromacs_continuation.what_is_read(finished)

    assert said.startswith("npt.gro + npt.cpt")
    assert "1 more" in said


# --- the whole pipeline -----------------------------------------------------

def test_a_series_over_an_mdp_lands_a_folder_each(deck, finished, tmp_path):
    code = codes.CODES["gromacs"]
    runs = series.plan(deck, recipe="same", vary="ref_t = 300, 310, 320",
                       start_from=str(finished), **code.plans())

    assert [run.name for run in runs] == ["01.ref_t300", "02.ref_t310",
                                          "03.ref_t320"]
    for run in runs:
        run.write(tmp_path / "runs")

    made = tmp_path / "runs" / "02.ref_t310"
    assert sorted(path.name for path in made.iterdir()) == [
        ".d2d_series.json", "md.mdp", "npt.cpt", "npt.gro"]
    assert "ref_t                   = 310" in (made / "md.mdp").read_text()


def test_the_integrator_is_changed_with_the_parameters_that_go_with_it(
        deck, tmp_path):
    code = codes.CODES["gromacs"]
    block = tmp_path / "minim.mdp"
    block.write_text(MINIM)

    run = series.plan(deck, recipe="run_type",
                      options={"integrator": "steep", "settings": str(block),
                               "name": ""},
                      **code.plans())[0]

    assert run.name == "steep"
    assert run.deck["integrator"] == "steep"
    assert run.deck["emtol"] == "1000.0"


def test_changing_only_the_integrator_says_that_is_all_it_did(deck):
    """
    Because nothing here knows what a `steep` wants set with it.

    A table of that in this library would be it deciding how somebody's run is
    set up, so it is said instead and a file of their own is asked for.
    """
    run = gromacs_derive.run_type(deck, integrator="steep")[0]

    assert run.deck["integrator"] == "steep"
    assert any("Name an .mdp of your own" in note for note in run.notes)


def test_a_series_over_the_system_needs_no_key_for_a_deck_that_names_none(
        deck, tmp_path):
    """
    The file goes in the folder and nothing is written into the '.mdp'.

    Which is the whole of what varying the system comes to for GROMACS: the
    launch script's 'grompp -c' is what names it.
    """
    for name in ("a.gro", "b.gro"):
        (tmp_path / name).write_text("x\n")

    runs = series.plan(deck, recipe="same",
                       vary=f"@file = {tmp_path / 'a.gro'}, "
                            f"{tmp_path / 'b.gro'}",
                       **codes.CODES["gromacs"].plans())

    assert [run.name for run in runs] == ["01.system_a", "02.system_b"]
    assert runs[0].contents() == ["md.mdp", "a.gro"]
    assert runs[0].deck.text() == MDP        # nothing written into the deck


def _run(deck):
    """One `Run` over a deck, which is what a recipe would have made."""
    from d2d.inputs.derive import Run

    return Run("", deck.copy(), [], [])
