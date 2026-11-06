"""
Tests for reading, changing and writing a LAMMPS input script.

The CP2K side of this is `test_inputs.py`, and the two are deliberately
parallel: the point of `inputs.lammps` is that it answers the same questions
`inputs.cp2k` does, so that everything between them - the series, the
launcher, the run folders, the tab - is written once.

The scripts here are the small ones written inline; `tests/data/lammps` holds
a real one, and the tests that need to know a real script survives read it.
"""
from pathlib import Path

import pytest

from d2d.inputs import codes, lammps_continuation, lammps_derive, launch, series
from d2d.inputs.errors import AmbiguousPath
from d2d.inputs.lammps import Input

DATA = Path(__file__).parent / "data" / "lammps"

SCRIPT = """\
# a small one
units          real
atom_style     full
boundary       p p p

variable       temp equal 300

read_data      ${myfile}
include        in.setup

pair_coeff     1  1   0.039  3.755   # C-C
pair_coeff     2  2   0.071  1.495   # H-H

timestep       0.5
fix            1 all nvt temp ${temp} ${temp} 100.0
fix            2 all momentum 1000 linear 1 1 1
run            ${steps}
"""

SETUP = """\
variable       out_freq equal 2000
thermo         ${out_freq}
"""


@pytest.fixture
def deck():
    return Input.from_text(SCRIPT, name="lammps.in", files={"in.setup": SETUP})


@pytest.fixture
def real():
    """The script out of a run that was actually done."""
    if not (DATA / "lammps.in").is_file():
        pytest.skip("the reference LAMMPS run is not available")
    return DATA / "lammps.in"


# --- reading ----------------------------------------------------------------

def test_a_script_read_and_written_back_is_the_same_bytes(real):
    """
    The one promise everything else rests on.

    A script handed back reformatted is a script somebody has to read again
    before they trust it, and a diff full of whitespace is a diff nobody
    reads at all.
    """
    deck = Input.read(real)

    assert deck.text() == real.read_text()
    for name, file in deck.files.items():
        assert file.text() == (real.parent / name).read_text()


def test_the_files_a_script_includes_are_followed_and_kept(real):
    deck = Input.read(real)

    assert deck.main == "lammps.in"
    assert set(deck.includes()) <= set(deck.files)
    assert "in.setup" in deck.files


def test_a_command_is_read_by_its_name(deck):
    assert deck["units"] == "real"
    assert deck["atom_style"] == "full"
    assert deck["read_data"] == "${myfile}"
    assert deck.get("kspace_style", "none") == "none"


def test_a_command_in_an_included_file_is_found_where_it_runs(deck):
    """An include is walked into, so `thermo` is the script's, not a file's."""
    found = deck.find("thermo")

    assert len(found) == 1
    assert found[0].file.name == "in.setup"
    assert deck["thermo"] == "${out_freq}"


def test_a_command_that_is_in_the_script_twice_is_refused_rather_than_guessed(deck):
    """
    Three `fix` lines are the ordinary way of writing a LAMMPS run.

    So a bare 'fix' is not one of them and must not be treated as one; the
    message says where each is and how to name the one that was meant.
    """
    with pytest.raises(AmbiguousPath) as raised:
        deck["fix"] = "1 all nve"

    assert "2 times" in str(raised.value)
    assert "fix[...]" in str(raised.value)


def test_a_command_is_picked_out_by_the_start_of_its_arguments(deck):
    """Which is a fix ID, a variable name or a pair of atom types alike."""
    assert deck["fix[1]"].startswith("1 all nvt")
    assert deck["fix[2]"].startswith("2 all momentum")
    assert deck["variable[temp]"] == "temp equal 300"
    assert deck["pair_coeff[2 2]"] == "2  2   0.071  1.495"


def test_a_command_written_over_several_lines_is_one_command():
    text = ("compute  rdf all rdf 200 &\n"
            "         1 1 &\n"
            "         1 2\n"
            "run 10\n")
    deck = Input.from_text(text, follow_includes=False)

    assert deck.text() == text                     # kept as written
    assert deck["compute[rdf]"] == "rdf all rdf 200 1 1 1 2"


def test_a_hash_inside_quotes_is_not_a_comment():
    """A `fix print` says what to print, and a '#' in it is part of it."""
    text = 'fix p all print 100 "$(step) # step" file thermo.out\nrun 1\n'
    deck = Input.from_text(text, follow_includes=False)

    assert deck["fix[p]"].endswith('file thermo.out')
    assert "# step" in deck["fix[p]"]


# --- changing ---------------------------------------------------------------

def test_changing_one_command_changes_one_line(deck):
    deck["timestep"] = "0.25"

    changed = [line for line in deck.text().splitlines()
               if line not in SCRIPT.splitlines()]
    assert changed == ["timestep       0.25"]


def test_the_comment_that_says_what_a_line_is_survives_being_changed(deck):
    """A pair_coeff whose comment says which atoms it is keeps saying so."""
    deck["pair_coeff[1 1]"] = "1 1 0.050 3.800"

    assert "# C-C" in deck.text()


def test_every_one_of_a_repeated_command_can_be_changed_at_once(deck):
    assert deck.set_all("fix", "3 all nve") == 2
    assert deck.text().count("fix            3 all nve") == 2


def test_a_command_that_is_added_goes_in_before_the_run(deck):
    """
    Where order is the whole of the meaning.

    LAMMPS runs the commands in the order they are written, so a `read_data`
    appended after the `run` is a `read_data` that never happens.
    """
    deck.add("comm_modify", "cutoff 17")
    lines = [line.split()[0] for line in deck.text().splitlines() if line.strip()
             and not line.startswith("#")]

    assert lines.index("comm_modify") < lines.index("run")


def test_taking_a_command_out_takes_every_one_of_them(deck):
    assert deck.remove("fix") == 2
    assert "fix" not in deck


def test_a_file_is_named_without_losing_what_the_command_said_behind_it():
    """
    `read_data` carries options behind its file name.

    A run whose 'extra/bond/types 2' was dropped along with the file name is a
    run that will not start, and it would not be obvious why.
    """
    deck = Input.from_text(
        "read_data system.data extra/bond/types 2\nrun 1\n",
        follow_includes=False)
    deck.point_at("read_data", "start.data")

    assert deck["read_data"] == "start.data extra/bond/types 2"


# --- variables --------------------------------------------------------------

def test_the_variables_of_a_script_and_of_what_it_includes(deck):
    assert deck.variables() == {"temp": "300", "out_freq": "2000"}


def test_the_variables_a_script_never_sets_are_what_a_launcher_fills_in(deck):
    """Which is how a LAMMPS script is templated: '-var myfile ... -var steps'."""
    assert deck.free_variables() == ["myfile", "steps"]


def test_a_variable_named_inside_an_expression_counts_as_used():
    """'$(v_steps/2)' asks for `steps` as surely as '${steps}' does."""
    deck = Input.from_text("run $(v_steps/2)\n", follow_includes=False)

    assert deck.free_variables() == ["steps"]


def test_changing_a_variable_keeps_the_style_it_was_set_with(deck):
    deck.set_variable("temp", 400)

    assert "variable       temp equal 400" in deck.text()
    assert deck.variables()["temp"] == "400"


def test_a_variable_the_script_never_had_is_added_where_it_can_be_used(deck):
    deck.set_variable("myfile", "start.data")
    lines = [line for line in deck.text().splitlines() if line.strip()]

    assert "variable myfile index start.data" in lines
    assert lines.index("variable myfile index start.data") < \
        lines.index("read_data      ${myfile}")


def test_adding_a_variable_a_launcher_passes_in_says_so(deck):
    """
    The one way varying a LAMMPS variable can quietly not work.

    '-var temp 300' on the command line beats a `variable index` in the
    script, so a temperature ladder written against a variable the launcher
    also passes would run five times at the launcher's temperature. It is
    said rather than left to be found in the output.
    """
    deck.set_variable("steps", 1000)

    assert any("-var steps" in warning for warning in deck.warnings)


def test_a_variable_the_script_does_set_is_changed_without_a_word(deck):
    deck.set_variable("temp", 400)

    assert deck.warnings == []


# --- includes ---------------------------------------------------------------

def test_an_include_can_be_pointed_at_another_file(deck, tmp_path):
    other = tmp_path / "nvt.in"
    other.write_text("thermo 100\n")

    assert deck.replace_include("in.setup", other) == "nvt.in"
    assert "nvt.in" in deck.files
    assert "in.setup" not in deck.files
    assert deck["thermo"] == "100"


def test_an_include_named_by_a_variable_has_the_variable_set(tmp_path):
    """
    Because that variable is how that script says which file it wants.

    Rewriting the `include` line instead would leave a script that no longer
    says what it was written to say.
    """
    other = tmp_path / "pbe.in"
    other.write_text("pair_style lj/cut 10.0\n")
    deck = Input.from_text(
        "variable ff index in.setup\ninclude ${ff}\nrun 1\n",
        name="lammps.in", files={"in.setup": SETUP})

    deck.replace_include("in.setup", other)

    assert deck.variables()["ff"] == "pbe.in"
    assert "include ${ff}" in deck.text()
    assert "pbe.in" in deck.files


def test_an_include_that_is_not_there_is_said_rather_than_raised():
    deck = Input.from_text("include in.missing\nrun 1\n", name="lammps.in")

    assert "in.missing" in deck.warnings[0]
    assert deck.text().startswith("include in.missing")


# --- writing and resolving --------------------------------------------------

def test_writing_gives_the_script_and_everything_it_includes(deck, tmp_path):
    written = deck.write(tmp_path / "run" / "lammps.in")

    assert sorted(path.name for path in written) == ["in.setup", "lammps.in"]
    assert (tmp_path / "run" / "in.setup").read_text() == SETUP


def test_resolving_gives_the_one_file_lammps_would_see(deck):
    flat = deck.resolve(myfile="system.data")

    assert "include" not in flat
    assert flat["read_data"] == "system.data"
    assert flat["thermo"] == "2000"


def test_an_expression_is_left_for_lammps_to_work_out(deck):
    """'$(100.0*dt)' has no value until the run, so it is not given one."""
    deck.add("fix", "3 all npt temp 300 300 $(100.0*dt)")

    assert "$(100.0*dt)" in deck.resolve(dt=0.5).text()


# --- what the codes registry says -------------------------------------------

def test_a_lammps_script_is_recognised_by_what_it_is_called():
    for name in ("lammps.in", "in.setup", "in.FAPbI3", "conf.lmp"):
        assert codes.for_path(name) is codes.CODES["lammps"]
    for name in ("energy.inp", "motion.inc", "run-1.restart"):
        assert codes.for_path(name) is codes.CODES["cp2k"]
    assert codes.for_path("thermo.out") is None


def test_a_new_script_is_bare_and_readable():
    made = codes.CODES["lammps"].new(project="water")

    assert made["units"] == "real"
    assert "read_data" in made


# --- carrying a run on ------------------------------------------------------

@pytest.fixture
def finished(tmp_path):
    """A run folder as one looks after LAMMPS has been through it."""
    folder = tmp_path / "01.equilibrate"
    folder.mkdir()
    (folder / "system_alpha.data").write_text("what it started from\n")
    (folder / "out.1.dcd").write_bytes(b"\x00")
    written = folder / "equil_struct.data"
    written.write_text("what it wrote\n")
    import os
    os.utime(written, (10 ** 9, 10 ** 9))          # the newer of the two
    os.utime(folder / "system_alpha.data", (10 ** 8, 10 ** 8))
    return folder


def test_a_run_is_carried_on_from_the_system_the_last_one_wrote(deck, finished):
    """
    A LAMMPS data file, not a frame.

    A frame of the '.dcd' holds coordinates and nothing else - no atom types,
    no charges, no bonds - so it is not a system LAMMPS could read. What the
    finished run wrote is.
    """
    runs = lammps_continuation.continue_from([_run(deck)], str(finished))
    run = runs[0]

    assert run.deck["read_data"] == "equil_struct.data"
    assert [a.name for a in run.attachments] == ["equil_struct.data"]
    assert any("equil_struct.data" in change for change in run.changes)


def test_the_newest_is_taken_and_the_others_are_still_offered(finished):
    found = lammps_continuation.candidates(finished)

    assert [path.name for path in found[:2]] == ["equil_struct.data",
                                                 "system_alpha.data"]
    assert "and 1 more" in lammps_continuation.what_is_read(finished)


def test_a_particular_file_can_be_named_instead(deck, finished):
    runs = lammps_continuation.continue_from(
        [_run(deck)], str(finished), positions="system_alpha.data")

    assert runs[0].deck["read_data"] == "system_alpha.data"


def test_a_folder_with_nothing_to_carry_on_from_is_refused(deck, tmp_path):
    with pytest.raises(ValueError, match="nothing in"):
        lammps_continuation.continue_from([_run(deck)], str(tmp_path))


def test_naming_the_system_through_a_variable_warns_about_the_launcher(
        deck, finished):
    """A '-var myfile ...' would beat it, and that has to be said."""
    runs = lammps_continuation.continue_from(
        [_run(deck)], str(finished), coord_key="$myfile")

    assert any("-var myfile" in note for note in runs[0].notes)


# --- what the run script fills in -------------------------------------------

LAUNCHER = """\
#!/bin/bash -l
#SBATCH --job-name=a100K
#SBATCH --nodes=2

module add lammps/2021-09-29/intel-17.0.4-plumed
myfile="system_alpha.data"
temp=100
steps=20000000

srun lmp -in lammps.in -var myfile $myfile -var temp $temp \\
     -var steps $steps -sf gpu > lammps.out    # the one that was kept
#srun lmp -in lammps.in -var temp 900 > hot.out
"""


def test_the_values_a_script_waits_for_are_in_the_run_script_beside_it():
    """
    The other half of `free_variables`, and the point of reading a launcher.

    'read_data ${myfile}' is not an incomplete script, it is a script waiting
    for the '-var myfile ...' in the file next to it.
    """
    assert lammps_derive.launcher_variables(LAUNCHER) == {
        "myfile": "system_alpha.data",
        "temp": "100",
        "steps": "20000000",
    }


def test_a_commented_out_command_is_not_a_run_that_was_done():
    """
    A run script is four `mpirun` lines somebody tried and one they kept.

    Reading a value off one of the four would be reporting a run nobody did -
    here, 900 K rather than the 100 K that was run.
    """
    assert lammps_derive.launcher_variables(LAUNCHER)["temp"] == "100"


def test_a_value_only_the_queue_knows_is_left_out_rather_than_guessed():
    """'$TEMP' is not a temperature, and saying it was would be worse."""
    said = lammps_derive.launcher_variables(
        "srun lmp -in lammps.in -var temp $TEMP -var steps 100\n")

    assert said == {"steps": "100"}


def test_a_flag_meant_for_what_launches_lammps_is_not_lammps_own():
    """'mpirun -v' is verbose; '-v' after the executable is '-var'."""
    said = lammps_derive.launcher_variables(
        "mpirun -v -np 4 lmp_mpi -in lammps.in -v temp 300\n")

    assert said == {"temp": "300"}


def test_a_negative_value_is_a_value_and_not_the_next_flag():
    said = lammps_derive.launcher_variables(
        "lmp -in lammps.in -var bias -1.5 -var temp 300\n")

    assert said == {"bias": "-1.5", "temp": "300"}


def test_a_script_that_does_not_run_lammps_fills_in_nothing():
    """A CP2K launcher's '-i' is its input, not a LAMMPS script's variables."""
    assert lammps_derive.launcher_variables(
        "#!/bin/bash\nsrun cp2k.psmp -i energy.inp > energy.out\n") == {}


def test_the_run_scripts_of_a_real_run_fill_its_script_in(real):
    """Every launcher that run was queued with says the same four values."""
    deck = Input.read(real)
    for name in ("run_lmp.sh", "lc5_run_lmp.sh", "lc6_energy.bash"):
        script = real.parent / name
        if not script.is_file():
            continue
        said = lammps_derive.launcher_variables(script.read_text())

        assert sorted(said) == sorted(deck.free_variables())
        assert said["myfile"] == "system_alpha.data"
        assert said["dt"] == "0.5"


def test_the_script_and_its_run_script_together_are_what_lammps_runs(real):
    """Which is the whole point: nothing is left waiting once both are read."""
    deck = Input.read(real)
    said = lammps_derive.launcher_variables(
        (real.parent / "run_lmp.sh").read_text())
    whole = deck.resolve(**said)

    assert whole["read_data"] == "system_alpha.data"
    assert whole["timestep[0.5]"] == "0.5"
    assert "${myfile}" not in whole.text()
    # '$(v_steps/2)' is still left for LAMMPS to work out, which it can: the
    # same command line that says what `steps` is here says it to LAMMPS
    assert "$(v_steps/2)" in whole.text()


def test_what_a_launch_script_sets_for_itself_is_read_as_the_shell_would():
    said = launch.assignments(LAUNCHER)

    assert said["myfile"] == "system_alpha.data"      # quotes taken off
    assert "job-name" not in said                     # a comment is a comment


def test_a_launcher_that_would_override_a_varied_value_says_so(deck, tmp_path):
    """
    The one way varying a LAMMPS variable quietly does nothing.

    '-var temp 100' beats the 'variable temp' in the script, so a ladder
    written against a variable the launcher also passes would run three times
    at 100 K. It is said before the folders are written.
    """
    script = tmp_path / "run.sh"
    script.write_text(LAUNCHER)
    code = codes.CODES["lammps"]

    runs = series.plan(deck, vary="$temp = 300, 400", script=script,
                       **code.plans())

    assert any("this run would be at 100" in note for note in runs[0].notes)
    # and the launcher is still copied in exactly as it was written
    runs[0].write(tmp_path / "runs")
    assert (tmp_path / "runs" / "01.temp300" / "run.sh").read_text().count(
        "-var temp $temp") == 1


def test_a_launcher_filling_in_what_the_script_waits_for_is_quiet(deck,
                                                                  tmp_path):
    """
    A '-var myfile ...' for a script that never sets `myfile` is the launcher
    doing its job, not two files disagreeing, and is not worth a word.
    """
    script = tmp_path / "run.sh"
    script.write_text("srun lmp -in lammps.in -var myfile system.data\n")
    code = codes.CODES["lammps"]

    runs = series.plan(deck, vary="timestep = 0.5, 0.25", script=script,
                       **code.plans())

    assert runs[0].notes == []


# --- the whole pipeline -----------------------------------------------------

def test_a_series_over_a_lammps_script_lands_a_folder_each(deck, finished,
                                                           tmp_path):
    """
    Which is the whole of what the tab does, without the tab.

    A folder per temperature, each holding the script, the file it includes
    and the system the last run wrote - so a run folder stands on its own.
    """
    code = codes.CODES["lammps"]
    runs = series.plan(deck, recipe="same", vary="$temp = 300, 400, 500",
                       start_from=str(finished), **code.plans())

    assert [run.name for run in runs] == ["01.temp300", "02.temp400",
                                          "03.temp500"]
    for run in runs:
        run.write(tmp_path / "runs")

    made = tmp_path / "runs" / "02.temp400"
    assert sorted(path.name for path in made.iterdir()) == [
        ".d2d_series.json", "equil_struct.data", "in.setup", "lammps.in"]
    assert "variable       temp equal 400" in (made / "lammps.in").read_text()
    assert "read_data      equil_struct.data" in (made / "lammps.in").read_text()


def test_a_run_can_include_another_block_instead(deck, tmp_path):
    code = codes.CODES["lammps"]
    block = tmp_path / "nvt.in"
    block.write_text("thermo 100\n")

    runs = series.plan(deck, recipe="swap_include",
                       options={"include": "in.setup", "block": str(block),
                                "name": ""},
                       **code.plans())
    run = runs[0]

    assert "nvt.in" in run.contents()
    assert "in.setup" not in run.contents()
    assert run.deck["thermo"] == "100"


def test_a_script_that_includes_several_is_asked_rather_than_guessed(tmp_path):
    from d2d.inputs import lammps_derive

    block = tmp_path / "nvt.in"
    block.write_text("thermo 100\n")
    deck = Input.from_text(
        "include a.in\ninclude b.in\nrun 1\n", name="lammps.in",
        files={"a.in": "thermo 10\n", "b.in": "thermo 20\n"})

    run = lammps_derive.swap_include(deck, block=str(block))[0]

    assert any("say which of them" in note for note in run.notes)
    assert "nvt.in" not in run.contents()


def _run(deck):
    """One `Run` over a deck, which is what a recipe would have made."""
    from d2d.inputs.derive import Run

    return Run("", deck.copy(), [], [])
