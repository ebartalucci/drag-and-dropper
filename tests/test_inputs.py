"""
Tests for making a set of runs out of one deck.

What the Inputs tab does, without the tab: a template varied over a few
things, a folder per combination, the system and the launcher that go with
each, and the next run started from the frame the last one ended at.

The decks here are tiny on purpose - the reading of a deck is tested by the
CP2K reader's own tests, and what is tested here is what comes out of one:
which folders, holding what, saying what.
"""
from pathlib import Path

import pytest

from d2d.inputs import codes, continuation, cp2k, derive, launch, series
from d2d.inputs import motion as blocks

DATA = Path(__file__).parent / "data"

DECK = """\
@SET PW_CUTOFF 400

&GLOBAL
  PROJECT water
  RUN_TYPE MD
&END GLOBAL

&FORCE_EVAL
  METHOD QS
  &DFT
    &MGRID
      CUTOFF ${PW_CUTOFF}
    &END MGRID
  &END DFT
  &SUBSYS
    &CELL
      ABC 10.0 10.0 10.0
    &END CELL
    &TOPOLOGY
      COORD_FILE_NAME water.pdb
      COORD_FILE_FORMAT PDB
    &END TOPOLOGY
  &END SUBSYS
&END FORCE_EVAL

&MOTION
  &MD
    ENSEMBLE NVT
    TEMPERATURE 300
    STEPS 100
  &END MD
&END MOTION
"""

SCRIPT = """\
#!/bin/bash
#SBATCH --job-name=water-npt
#SBATCH --time=24:00:00

srun cp2k.psmp -i energy.inp
"""

# the shape their own launchers have: the deck is a template that the run
# script seds into place on the way past, which is exactly what a folder
# holding a finished deck does not want done to it
TEMPLATED = """\
#!/bin/bash
#SBATCH --job-name=water-npt

template="energy"
project_file="water"

fill_template () {
    sed -e "s/EXTERNAL_RUN_TYPE/${run_type}/g" \\
        "${template}.inp" > "${template}_run.inp"
}

run_type="MD"
fill_template
srun cp2k.psmp -i "${template}_run.inp" -o "${project_file}.out"
"""

# a deck that carries a run on: the geometry off the '.restart' the last one
# wrote, and the density off its wavefunction. Two different restarts.
RESTARTING = """\
&GLOBAL
  PROJECT water
  RUN_TYPE MD
&END GLOBAL

&FORCE_EVAL
  METHOD QS
  &DFT
    WFN_RESTART_FILE_NAME npt-RESTART.wfn
    &SCF
      SCF_GUESS RESTART
    &END SCF
  &END DFT
&END FORCE_EVAL

&MOTION
  &MD
    ENSEMBLE NVT
    TEMPERATURE 300
  &END MD
&END MOTION

&EXT_RESTART
   RESTART_FILE_NAME npt-1.restart
&END
"""

# two frames of two atoms, in the extended xyz this library reads and writes
TRAJECTORY = """\
2
Lattice="10.0 0.0 0.0 0.0 10.0 0.0 0.0 0.0 10.0" Properties=species:S:1:pos:R:3 i = 0, time = 0.0
O    0.00000000     0.00000000     0.00000000
H    1.00000000     0.00000000     0.00000000
2
Lattice="12.0 0.0 0.0 0.0 12.0 0.0 0.0 0.0 12.0" Properties=species:S:1:pos:R:3 i = 10, time = 5.0
O    0.50000000     0.00000000     0.00000000
H    1.50000000     0.00000000     0.00000000
"""


# the same two frames, saying nothing about the box they are in - which is
# how CP2K writes a trajectory, the cell going to a file of its own
PLAIN = """\
2
 i =        0, time =        0.000
O    0.00000000     0.00000000     0.00000000
H    1.00000000     0.00000000     0.00000000
2
 i =       10, time =        5.000
O    0.50000000     0.00000000     0.00000000
H    1.50000000     0.00000000     0.00000000
"""

# that file of its own: the box of each step, shrinking as an NpT run does
CELL = """\
#   Step   Time [fs]    Ax    Ay    Az    Bx    By    Bz    Cx    Cy    Cz   Volume
     0     0.000       9.0   0.0   0.0   0.0   9.0   0.0   0.0   0.0   9.0    729.0
    10     5.000       8.0   0.0   0.0   0.0   8.0   0.0   0.0   0.0   8.0    512.0
"""

MOTION_GEO_OPT = """\
&MOTION
  &GEO_OPT
    OPTIMIZER BFGS
    MAX_ITER 500
    MAX_FORCE 4.5E-4
  &END GEO_OPT
&END MOTION
"""

# the shape their own decks have: the motion kept in an .inc of its own, and
# named by a variable so that a launcher can point it somewhere else
INCLUDING = """\
@SET MOTION_FILE motion-md.inc
@include ${MOTION_FILE}

&GLOBAL
  PROJECT water
  RUN_TYPE MD
&END GLOBAL
"""

MOTION_MD = """\
&MOTION
  &MD
    ENSEMBLE NPT_F
    TIMESTEP 0.5
  &END MD
&END MOTION
"""


@pytest.fixture
def deck():
    return cp2k.Input.from_text(DECK, name="energy.inp")


@pytest.fixture
def motion(tmp_path):
    """A geometry-optimisation block, kept the way somebody would keep one."""
    path = tmp_path / "motion" / "motion-geoopt.inc"
    path.parent.mkdir()
    path.write_text(MOTION_GEO_OPT)
    return path


@pytest.fixture
def including(tmp_path):
    """A deck that keeps its motion in an include of its own."""
    (tmp_path / "deck.inp").write_text(INCLUDING)
    (tmp_path / "motion-md.inc").write_text(MOTION_MD)
    return tmp_path / "deck.inp"


@pytest.fixture
def kept(tmp_path, monkeypatch):
    """The folder saved blocks are kept in, somewhere harmless."""
    monkeypatch.setattr(blocks, "HOME", tmp_path / "home")
    return blocks.store()


@pytest.fixture
def script(tmp_path):
    path = tmp_path / "run.sh"
    path.write_text(SCRIPT)
    path.chmod(0o750)
    return path


@pytest.fixture
def templated(tmp_path):
    """A launcher that fills its deck in from a template on the way past."""
    path = tmp_path / "run.sh"
    path.write_text(TEMPLATED)
    path.chmod(0o750)
    return path


@pytest.fixture
def finished(tmp_path):
    """A folder holding a run that has already been done."""
    folder = tmp_path / "npt"
    folder.mkdir()
    (folder / "npt-pos-1.xyz").write_text(TRAJECTORY)
    return folder


@pytest.fixture
def npt(tmp_path):
    """
    A finished run of the awkward kind: two trajectories and a '.cell'.

    Which is the shape that says why a continuation is given a folder rather
    than a file - the box is not in the frames, and a run that had to be
    named file by file would be continued in the wrong one.
    """
    import os

    folder = tmp_path / "npt"
    folder.mkdir()
    (folder / "npt-second-pos-1.xyz").write_text(PLAIN.replace("0.5", "0.7"))
    (folder / "npt-pos-1.xyz").write_text(PLAIN)
    (folder / "npt-1.cell").write_text(CELL)
    # the newest file of a role is the one found, and 'newest' is not what a
    # test should leave to how fast it happens to write two files
    os.utime(folder / "npt-second-pos-1.xyz", (1, 1))
    return folder


def names(runs):
    return [run.name for run in runs]


# --- what varies, as it is written down ------------------------------------


def test_a_line_of_the_series_box_is_a_path_and_its_values():
    axis, = series.parse_axes("MOTION/MD/TEMPERATURE = 300, 400, 500")
    assert axis.key == "MOTION/MD/TEMPERATURE"
    assert axis.values == ["300", "400", "500"]
    assert axis.name == "temperature"
    assert not axis.files


def test_a_variable_is_varied_as_readily_as_a_path():
    axis, = series.parse_axes("$PW_CUTOFF = 400, 600")
    assert axis.key == "$PW_CUTOFF"
    assert axis.name == "pw_cutoff"


def test_a_label_says_what_the_folders_are_called():
    axis, = series.parse_axes("cutoff: $PW_CUTOFF = 400, 600")
    assert axis.name == "cutoff"


def test_a_file_axis_is_marked_as_one_whichever_way_round_it_is_written():
    first, second = series.parse_axes(
        "@file $PDBFILE = a.pdb, b.pdb\n"
        "system: @files FORCE_EVAL/SUBSYS/TOPOLOGY/COORD_FILE_NAME = c.pdb"
    )
    assert first.files and first.key == "$PDBFILE"
    assert second.files and second.name == "system"


def test_blank_lines_comments_and_half_written_ones_are_skipped():
    axes = series.parse_axes(
        "\n# a comment\nMOTION/MD/TEMPERATURE = 300\nnothing to vary\n"
    )
    assert len(axes) == 1


def test_what_varies_can_be_said_three_ways():
    """Axes, a mapping and the text of a box are the same thing."""
    written = series.to_axes("MOTION/MD/TEMPERATURE = 300, 400")
    mapped = series.to_axes({"MOTION/MD/TEMPERATURE": [300, 400]})
    assert [a.key for a in written] == [a.key for a in mapped]
    assert series.to_axes(written) == written
    assert series.to_axes(()) == []


def test_how_many_runs_a_set_of_axes_comes_to():
    axes = series.parse_axes("A/B = 1, 2, 3\n$C = 4, 5")
    assert series.count(axes) == 6
    assert series.describe(axes) == "3 × 2 = 6 runs"


def test_axes_taken_together_are_counted_abreast_rather_than_multiplied_out():
    axes = series.parse_axes("A/B = 1, 2, 3\n$C = 4, 5, 6")
    assert series.count(axes, together=True) == 3
    assert series.describe(axes, together=True) == "3 + 3 together = 3 runs"


# --- what the run is, and the motion that goes with it ----------------------


def test_changing_the_run_type_takes_out_the_motion_it_does_not_move_by(deck):
    """
    A GEO_OPT that keeps an &MD is a deck whose settings are not its own.

    CP2K reads the &MD and never uses it, so the run is silently governed by
    defaults while the deck still reads as the dynamics it came from.
    """
    run, = derive.run_type(deck, run_type="GEO_OPT")

    assert "MOTION/MD" not in run.deck
    assert "MOTION/GEO_OPT" in run.deck
    assert "removed MOTION/MD" in run.changes
    assert any("CP2K's own defaults" in note for note in run.notes)


def test_a_run_type_that_moves_by_nothing_takes_every_mover_out(deck):
    run, = derive.run_type(deck, run_type="ENERGY_FORCE")

    assert "MOTION/MD" not in run.deck
    assert "MOTION/GEO_OPT" not in run.deck
    assert not run.notes


def test_a_run_type_nothing_here_knows_leaves_the_motion_alone(deck):
    """Guessing which part of &MOTION a BAND run uses is worse than saying so."""
    run, = derive.run_type(deck, run_type="BAND")

    assert "MOTION/MD" in run.deck
    assert any("nothing here knows" in note for note in run.notes)


def test_the_motion_of_a_run_type_can_come_out_of_a_file(deck, motion):
    run, = derive.run_type(deck, run_type="GEO_OPT", motion=motion)

    assert run.deck["MOTION/GEO_OPT/OPTIMIZER"] == "BFGS"
    assert run.deck["MOTION/GEO_OPT/MAX_FORCE"] == "4.5E-4"
    assert "MOTION/MD" not in run.deck
    assert not run.notes            # nothing was left to CP2K to decide


def test_a_deck_that_includes_its_motion_includes_the_new_one_instead(
        including, motion, tmp_path):
    """
    The run folder should look like one somebody made by hand.

    Grafting the text in would leave a file called 'motion-md.inc' holding a
    geometry optimisation; the deck's own idiom is to include another file,
    and then the folder says what it does.
    """
    deck = cp2k.Input.read(including)
    run, = derive.run_type(deck, run_type="GEO_OPT", motion=motion)

    assert "motion-geoopt.inc" in run.contents()
    assert "motion-md.inc" not in run.contents()
    assert run.deck["MOTION/GEO_OPT/OPTIMIZER"] == "BFGS"

    run.write(tmp_path / "out")
    folder = tmp_path / "out" / run.name
    assert (folder / "motion-geoopt.inc").is_file()
    assert "motion-geoopt.inc" in (folder / "deck.inp").read_text()


def test_a_file_attached_over_one_the_deck_writes_is_refused(including,
                                                             tmp_path):
    """
    Attachments go in last, so one named after an include would land on it.

    Somebody else's copy of 'motion-md.inc' in a folder whose deck writes its
    own is a folder that looks right and runs something else, so the clash is
    said before anything is written rather than found out afterwards.
    """
    deck = cp2k.Input.read(including)
    run, = derive.same(deck)
    run.attach(derive.Attachment(name="motion-md.inc",
                                 text="&MOTION\n&END MOTION\n"))

    assert run.clashes() == ["motion-md.inc"]

    with pytest.raises(cp2k.InputError, match="motion-md.inc"):
        run.write(tmp_path / "out")

    # refused before the deck was written, not half way through it
    assert not (tmp_path / "out").exists()


def test_the_motion_can_come_out_of_a_deck_that_already_does_it(deck, tmp_path):
    """Any deck is a source: what is wanted is the &MOTION it already has."""
    other = tmp_path / "good-geoopt.inp"
    other.write_text(DECK.replace("RUN_TYPE MD", "RUN_TYPE GEO_OPT")
                         .replace("&MD\n    ENSEMBLE NVT", "&GEO_OPT\n    OPTIMIZER CG")
                         .replace("&END MD", "&END GEO_OPT"))

    run, = derive.run_type(deck, run_type="GEO_OPT", motion=other)

    assert run.deck["MOTION/GEO_OPT/OPTIMIZER"] == "CG"
    assert "MOTION/MD" not in run.deck


def test_a_motion_file_that_holds_no_motion_is_said_rather_than_raised(
        deck, tmp_path):
    empty = tmp_path / "nothing.inc"
    empty.write_text("&GLOBAL\n  PROJECT x\n&END GLOBAL\n")

    run, = derive.run_type(deck, run_type="GEO_OPT", motion=empty)

    assert any("holds no &MOTION" in note for note in run.notes)


def test_the_recipes_that_name_a_run_type_swap_the_motion_too(deck):
    optimised, = derive.geo_opt(deck)
    assert "MOTION/MD" not in optimised.deck
    assert "MOTION/GEO_OPT" in optimised.deck

    # dynamics of a deck that already does dynamics keeps what it had
    dynamics, = derive.md(deck, ensemble="NVE")
    assert dynamics.deck["MOTION/MD/STEPS"] == "100"
    assert dynamics.deck["MOTION/MD/ENSEMBLE"] == "NVE"


# --- the deck as a thing pieces can be moved in and out of ------------------


def test_a_section_can_be_taken_out_of_one_deck_and_put_in_another(deck,
                                                                   motion):
    deck.graft("MOTION", cp2k.Input.read(motion))

    assert "MOTION/MD" not in deck
    assert deck["MOTION/GEO_OPT/MAX_ITER"] == "500"


def test_a_grafted_section_goes_where_the_one_it_replaces_was(including,
                                                              motion):
    """The deck keeps its shape: a piece kept in an .inc stays in that .inc."""
    deck = cp2k.Input.read(including)
    deck.graft("MOTION", cp2k.Input.read(motion))

    assert "GEO_OPT" in deck.files["motion-md.inc"].text()
    assert "GEO_OPT" not in deck.files["deck.inp"].text()


def test_grafting_something_that_is_not_there_is_refused(deck, tmp_path):
    with pytest.raises(cp2k.InputError, match="no MOTION/BAND"):
        deck.graft("MOTION/BAND", cp2k.Input.from_text(DECK))


def test_re_pointing_an_include_reads_the_file_it_now_names(including):
    """
    An @include is followed once, when the deck is read.

    Without reading them again, a deck pointed at another piece would report
    a section it no longer has and write the old file into the run folder
    under a name the deck does not ask for - a run folder CP2K cannot run.
    """
    deck = cp2k.Input.read(including)
    assert "MOTION/MD" in deck

    (including.parent / "motion-geoopt.inc").write_text(MOTION_GEO_OPT)
    deck.set_variable("MOTION_FILE", "motion-geoopt.inc")

    assert "MOTION/MD" not in deck
    assert deck["MOTION/GEO_OPT/OPTIMIZER"] == "BFGS"
    assert sorted(deck.files) == ["deck.inp", "motion-geoopt.inc"]


def test_an_include_can_be_pointed_at_a_file_from_anywhere(including, motion):
    """A block picked out of somebody else's folder still lands in the run."""
    deck = cp2k.Input.read(including)
    name = deck.replace_include("motion-md.inc", motion)

    assert name == "motion-geoopt.inc"
    assert "MOTION/GEO_OPT" in deck
    assert "motion-geoopt.inc" in deck.files


def test_the_variables_of_a_deck_are_still_what_they_were(including, motion):
    """Swapping the include must not disturb the rest of the deck."""
    deck = cp2k.Input.read(including)
    deck.replace_include("motion-md.inc", motion)

    assert deck.variables()["MOTION_FILE"] == "motion-geoopt.inc"
    assert deck["GLOBAL/PROJECT"] == "water"


# --- the folders ------------------------------------------------------------


def test_a_folder_is_numbered_and_says_what_is_different_about_it():
    assert derive.level_name(1, "temperature", 300) == "01.temperature300"
    assert derive.level_name(2, "structure", "water") == "02.structure_water"


def test_a_series_makes_a_folder_deep_for_every_thing_varied(deck):
    runs = series.expand(
        derive.same(deck),
        series.parse_axes("MOTION/MD/TEMPERATURE = 300, 400\n$PW_CUTOFF = 400, 600"),
    )
    assert names(runs) == [
        "01.temperature300/01.pw_cutoff400",
        "01.temperature300/02.pw_cutoff600",
        "02.temperature400/01.pw_cutoff400",
        "02.temperature400/02.pw_cutoff600",
    ]


def test_each_run_of_a_series_has_its_own_values_in_its_own_deck(deck):
    runs = series.expand(
        derive.same(deck),
        series.parse_axes("MOTION/MD/TEMPERATURE = 300, 400\n$PW_CUTOFF = 400, 600"),
    )
    first, last = runs[0], runs[-1]
    assert first.deck["MOTION/MD/TEMPERATURE"] == "300"
    assert first.deck.variables()["PW_CUTOFF"] == "400"
    assert last.deck["MOTION/MD/TEMPERATURE"] == "400"
    assert last.deck.variables()["PW_CUTOFF"] == "600"
    # the template itself is untouched, so it can be varied again
    assert deck["MOTION/MD/TEMPERATURE"] == "300"


def test_a_recipe_that_names_its_runs_puts_the_series_under_it(deck):
    runs = series.plan(deck, recipe="geo_opt", options={"name": "geo-opt"},
                       vary="MOTION/MD/TEMPERATURE = 300, 400")
    assert names(runs) == ["geo-opt/01.temperature300", "geo-opt/02.temperature400"]
    assert runs[0].deck["GLOBAL/RUN_TYPE"] == "GEO_OPT"


def test_varying_nothing_leaves_the_runs_as_they_were(deck):
    runs = series.plan(deck)
    assert names(runs) == [""]
    assert runs[0].deck.text() == deck.text()


def test_an_axis_with_no_values_is_refused_rather_than_skipped(deck):
    with pytest.raises(ValueError, match="at least one value"):
        series.expand(derive.same(deck), [series.Axis("A/B", [])])


def test_things_varied_together_make_one_run_each_and_not_every_combination(deck):
    runs = series.expand(
        derive.same(deck),
        series.parse_axes("MOTION/MD/TEMPERATURE = 300, 400\n$PW_CUTOFF = 400, 600"),
        together=True,
    )
    assert names(runs) == ["01.temperature300-pw_cutoff400",
                           "02.temperature400-pw_cutoff600"]
    assert runs[0].deck["MOTION/MD/TEMPERATURE"] == "300"
    assert runs[0].deck.variables()["PW_CUTOFF"] == "400"
    assert runs[1].deck["MOTION/MD/TEMPERATURE"] == "400"
    assert runs[1].deck.variables()["PW_CUTOFF"] == "600"


def test_lines_of_different_lengths_taken_together_are_refused(deck):
    with pytest.raises(ValueError, match="same number of values"):
        series.expand(derive.same(deck),
                      series.parse_axes("A/B = 1, 2, 3\n$C = 4, 5"),
                      together=True)


def test_files_asked_for_are_copied_into_every_run_folder(deck, tmp_path):
    topology = tmp_path / "system.psf"
    topology.write_text("PSF\n")

    runs = series.plan(deck, vary="MOTION/MD/TEMPERATURE = 300, 400",
                       copy=[topology])
    assert all("system.psf" in run.contents() for run in runs)

    runs[0].write(tmp_path / "out")
    assert (tmp_path / "out" / "01.temperature300" / "system.psf").read_text() \
        == "PSF\n"


def test_a_file_asked_for_that_is_not_there_is_said_rather_than_raised(deck,
                                                                      tmp_path):
    run, = series.plan(deck, copy=[tmp_path / "gone.psf"])
    assert any("not there" in note for note in run.notes)


# --- the system each run is given -------------------------------------------


def test_a_series_over_structures_copies_each_one_into_its_own_folder(
        deck, tmp_path):
    systems = tmp_path / "systems"
    systems.mkdir()
    for name in ("a.pdb", "b.xyz"):
        (systems / name).write_text("2\n\nO 0 0 0\nH 1 0 0\n")

    runs = series.plan(deck, vary=f"@file $PDBFILE = {systems}/a.pdb, {systems}/b.xyz")
    assert names(runs) == ["01.pdbfile_a", "02.pdbfile_b"]

    written = tmp_path / "runs"
    for run in runs:
        run.write(written)

    assert (written / "01.pdbfile_a" / "a.pdb").is_file()
    assert (written / "02.pdbfile_b" / "b.xyz").is_file()
    # the deck reaches for the copy beside it, never for where it came from
    assert runs[0].deck.variables()["PDBFILE"] == "a.pdb"


def test_a_structure_put_where_the_deck_reads_coordinates_says_its_format(deck,
                                                                          tmp_path):
    (tmp_path / "a.xyz").write_text("2\n\nO 0 0 0\nH 1 0 0\n")
    runs = series.plan(
        deck, vary=f"@file {derive.PATHS['coord_file']} = {tmp_path}/a.xyz")
    assert runs[0].deck[derive.PATHS["coord_file"]] == "a.xyz"
    assert runs[0].deck[derive.PATHS["coord_format"]] == "XYZ"


def test_a_structure_that_is_not_there_is_said_rather_than_raised(deck, tmp_path):
    runs = series.plan(deck, vary=f"@file $PDBFILE = {tmp_path}/gone.pdb")
    assert "is not there" in " ".join(runs[0].notes)


# --- the launcher -----------------------------------------------------------


def test_the_launch_script_goes_into_every_folder_as_it_was_written(
        deck, script, tmp_path):
    runs = series.plan(deck, vary="MOTION/MD/TEMPERATURE = 300, 400",
                       script=script)
    for run in runs:
        run.write(tmp_path / "runs")

    written = tmp_path / "runs" / "01.temperature300" / "run.sh"
    assert written.is_file()
    assert "srun cp2k.psmp -i energy.inp" in written.read_text()
    assert written.stat().st_mode & 0o111, "an executable script stays executable"


def test_the_job_name_becomes_the_run_it_queues(deck, script, tmp_path):
    runs = series.plan(deck, vary="MOTION/MD/TEMPERATURE = 300, 400",
                       script=script)
    for run in runs:
        run.write(tmp_path / "runs")

    for folder, wanted in (("01.temperature300", "temperature300"),
                           ("02.temperature400", "temperature400")):
        text = (tmp_path / "runs" / folder / "run.sh").read_text()
        assert launch.job_name_of(text) == wanted
        # and nothing else about the script moved
        assert text.count("#SBATCH") == SCRIPT.count("#SBATCH")


def test_a_nested_run_takes_its_job_name_from_the_whole_path():
    assert derive.job_name("01.temperature300/02.pw_cutoff600") == \
        "temperature300_pw_cutoff600"


def test_a_script_with_no_job_name_is_copied_byte_for_byte(deck, tmp_path):
    plain = tmp_path / "plain.sh"
    plain.write_text("#!/bin/bash\ncp2k.psmp -i energy.inp\n")

    runs = series.plan(deck, script=plain)
    runs[0].write(tmp_path / "runs")
    assert (tmp_path / "runs" / "plain.sh").read_bytes() == plain.read_bytes()


def test_the_job_name_can_be_left_alone(deck, script, tmp_path):
    runs = launch.attach(derive.same(deck), script, job_name=False)
    runs[0].write(tmp_path / "runs")
    assert launch.job_name_of((tmp_path / "runs" / "run.sh").read_text()) == \
        "water-npt"


def test_a_launch_script_that_is_not_there_is_said_rather_than_raised(deck,
                                                                     tmp_path):
    runs = launch.attach(derive.same(deck), tmp_path / "gone.sh")
    assert "could not be read" in " ".join(runs[0].notes)


# --- the lines a copy of somebody's run should not keep ---------------------


def test_the_lines_that_call_a_shell_function_are_commented_and_not_its_own():
    text, done = launch.comment_calls(TEMPLATED, "fill_template")

    assert done == 1
    assert "\n#fill_template\n" in text
    assert "fill_template () {" in text, "the function itself stays"
    assert 'srun cp2k.psmp -i "${template}_run.inp"' in text


def test_a_call_continued_with_a_backslash_is_commented_to_its_end():
    text, done = launch.comment_calls(
        "fill_template a \\\n    b \\\n    c\necho done\n", "fill_template")

    assert done == 3
    assert text == "#fill_template a \\\n#    b \\\n#    c\necho done\n"


def test_a_script_that_never_calls_it_is_left_byte_for_byte():
    text, done = launch.comment_calls(SCRIPT, "fill_template")
    assert (text, done) == (SCRIPT, 0)


def test_commenting_the_same_call_out_twice_does_nothing_the_second_time():
    once, _ = launch.comment_calls(TEMPLATED, "fill_template")
    twice, done = launch.comment_calls(once, "fill_template")
    assert (twice, done) == (once, 0)


def test_a_commented_out_section_is_still_in_the_file_and_no_longer_in_the_deck():
    deck = cp2k.Input.from_text(RESTARTING, name="energy.inp")

    assert deck.comment_out("EXT_RESTART") == 1
    assert "EXT_RESTART" not in deck
    assert deck.text().splitlines()[-3:] == [
        "#&EXT_RESTART",
        "#   RESTART_FILE_NAME npt-1.restart",
        "#&END",
    ]


def test_what_a_commented_out_section_leaves_reads_back_as_a_comment():
    deck = cp2k.Input.from_text(RESTARTING, name="energy.inp")
    deck.comment_out("EXT_RESTART")

    again = cp2k.Input.from_text(deck.text(), name="energy.inp")
    assert again.text() == deck.text()
    assert "EXT_RESTART" not in again.resolve()


def test_commenting_a_section_out_twice_does_nothing_the_second_time():
    deck = cp2k.Input.from_text(RESTARTING, name="energy.inp")
    deck.comment_out("EXT_RESTART")
    assert deck.comment_out("EXT_RESTART") == 0


def test_the_wavefunction_restart_is_not_what_the_general_one_takes_out():
    """The two are different things, and only one of them is a continuation."""
    deck = cp2k.Input.from_text(RESTARTING, name="energy.inp")
    deck.comment_out("EXT_RESTART")

    assert deck[derive.PATHS["wfn_restart"]] == "npt-RESTART.wfn"
    assert deck[derive.PATHS["scf_guess"]] == "RESTART"


def test_a_series_comments_out_what_it_is_told_to_in_every_run(templated,
                                                              tmp_path):
    deck = cp2k.Input.from_text(RESTARTING, name="energy.inp")
    runs = series.plan(deck, vary="MOTION/MD/TEMPERATURE = 300, 400",
                       script=templated, fixes=codes.CP2K.fixes,
                       **codes.CP2K.plans())

    for run in runs:
        run.write(tmp_path / "runs")
        assert "&EXT_RESTART commented out" in run.changes

    folder = tmp_path / "runs" / "01.temperature300"
    assert "#&EXT_RESTART" in (folder / "energy.inp").read_text()

    written = (folder / "run.sh").read_text()
    assert "\n#fill_template\n" in written
    assert launch.job_name_of(written) == "temperature300", \
        "the job name still follows the folder"
    assert (folder / "run.sh").stat().st_mode & 0o111, \
        "and a launcher rewritten from its text is still executable"


def test_a_run_told_to_change_nothing_says_nothing_was_changed(deck, script):
    runs = series.plan(deck, script=script, fixes=codes.CP2K.fixes,
                       **codes.CP2K.plans())
    assert not any("commented out" in change for change in runs[0].changes)


# --- carrying on from a run that has finished -------------------------------


def test_the_last_frame_of_a_run_is_written_where_the_new_deck_looks_for_it(
        deck, finished, tmp_path):
    runs = continuation.continue_from(derive.geo_opt(deck), finished)
    run, = runs
    run.write(tmp_path / "runs")

    started = tmp_path / "runs" / "geo-opt" / "start.xyz"
    assert started.is_file()
    assert "0.50000000" in started.read_text(), "the second frame, not the first"
    assert run.deck[derive.PATHS["coord_file"]] == "start.xyz"
    assert run.deck[derive.PATHS["coord_format"]] == "XYZ"


def test_the_box_the_frame_was_in_comes_with_it(deck, finished):
    run, = continuation.continue_from(derive.same(deck), finished)
    assert run.deck[derive.PATHS["cell_abc"]].split() == \
        ["12.00000000", "12.00000000", "12.00000000"]


def test_a_deck_whose_cell_is_not_written_out_is_left_alone(finished):
    """A deck that says where its box comes from is not argued with."""
    deck = cp2k.Input.from_text(
        "&FORCE_EVAL\n  &SUBSYS\n    &CELL\n"
        "      CELL_FILE_NAME box.cell\n    &END CELL\n"
        "  &END SUBSYS\n&END FORCE_EVAL\n", name="energy.inp")
    run, = continuation.continue_from(derive.same(deck), finished)
    assert "no &CELL/ABC" in " ".join(run.notes)
    assert derive.PATHS["cell_abc"] not in run.deck


def test_the_frame_can_be_picked_by_number_or_from_the_end(deck, finished):
    first, = continuation.continue_from(derive.same(deck), finished, which=0)
    last, = continuation.continue_from(derive.same(deck), finished, which=-1)
    assert "0.00000000" in first.attachments[0].text
    assert "0.50000000" in last.attachments[0].text


def test_several_frames_make_a_run_each(deck, finished):
    runs = continuation.continue_from(derive.same(deck), finished, which="all")
    assert names(runs) == ["01.frame0", "02.frame1"]


def test_a_frame_that_is_not_in_the_run_is_refused(deck, finished):
    with pytest.raises(ValueError, match="not in a run of 2 frames"):
        continuation.continue_from(derive.same(deck), finished, which=9)


def test_a_deck_that_reaches_its_system_through_a_variable_can_say_so(
        finished):
    deck = cp2k.Input.from_text(
        "@SET PDBFILE water.pdb\n"
        "&FORCE_EVAL\n  &SUBSYS\n    &TOPOLOGY\n"
        "      COORD_FILE_NAME ${PDBFILE}\n    &END TOPOLOGY\n"
        "  &END SUBSYS\n&END FORCE_EVAL\n", name="energy.inp")
    run, = continuation.continue_from(derive.same(deck), finished,
                                      coord_key="$PDBFILE")
    assert run.deck.variables()["PDBFILE"] == "start.xyz"


def test_the_frames_of_a_file_are_counted_without_being_built(finished):
    assert continuation.count(finished / "npt-pos-1.xyz") == 2


def test_a_trajectory_file_is_found_in_a_run_folder(finished):
    assert continuation.trajectory_file(finished).name == "npt-pos-1.xyz"


def test_a_folder_says_what_it_would_be_read_as(npt, tmp_path):
    """What answers 'why the folder?' - the '.cell' is read with the frames."""
    said = continuation.what_is_read(npt)

    assert "cp2k structure" in said
    assert "npt-pos-1.xyz" in said and "npt-1.cell" in said
    assert continuation.what_is_read(tmp_path / "nowhere") == ""


def test_which_file_the_frames_come_out_of_can_be_named(deck, npt):
    """A folder holding two trajectories is not a guess to be made."""
    named, = continuation.continue_from(
        derive.same(deck), npt, positions=npt / "npt-second-pos-1.xyz")
    found, = continuation.continue_from(derive.same(deck), npt)

    assert "0.70000000" in named.attachments[0].text
    assert "0.50000000" in found.attachments[0].text


def test_naming_that_file_does_not_throw_away_the_rest_of_the_run(deck, npt):
    """
    The '.cell' is still read with it.

    Saying which of two trajectories to take frames from says nothing about
    the box the run was in, and an NpT run continued in the deck's own box is
    a different calculation from the one that was asked for.
    """
    run, = continuation.continue_from(
        derive.same(deck), npt, positions=npt / "npt-second-pos-1.xyz")

    assert run.deck[derive.PATHS["cell_abc"]].split() == \
        ["8.00000000", "8.00000000", "8.00000000"]


def test_a_file_named_on_its_own_is_all_that_is_read(deck, npt):
    """No folder, no '.cell': the deck's own box is left as it is."""
    run, = continuation.continue_from(derive.same(deck),
                                      npt / "npt-second-pos-1.xyz")

    assert "0.70000000" in run.attachments[0].text
    assert run.deck[derive.PATHS["cell_abc"]].split() == ["10.0", "10.0", "10.0"]


# --- the motion blocks somebody keeps ---------------------------------------


def test_a_block_is_kept_under_a_name_and_offered_again(kept):
    path = blocks.save("npt 350 K", text=MOTION_MD)

    assert path == kept / "npt-350-K.inc", "a name a file system can hold"
    assert blocks.offered() == [path]
    assert blocks.name_of(path) == "npt-350-K"
    assert path.read_text() == MOTION_MD


def test_a_block_can_be_kept_out_of_a_file_that_is_already_one(kept, motion):
    path = blocks.save("geometry optimisation", source=motion)

    assert path.read_text() == motion.read_text()
    assert blocks.offered() == [path]


def test_a_block_is_taken_out_of_the_deck_in_front_of_somebody(deck):
    """How the run set up by hand becomes a template."""
    text = blocks.block_of(deck)

    assert text.startswith("&MOTION")
    assert "TEMPERATURE 300" in text
    assert text.rstrip().endswith("&END MOTION")
    assert blocks.block_of(cp2k.Input.from_text("&GLOBAL\n&END GLOBAL\n")) == ""


def test_a_saved_block_stays_until_it_is_removed(kept):
    path = blocks.save("npt", text=MOTION_MD)

    assert blocks.kept(path) and not blocks.kept(Path("/elsewhere/npt.inc"))

    blocks.remove(path)

    assert blocks.offered() == []


def test_the_project_keeps_its_own_blocks_and_they_come_first(kept, tmp_path):
    """
    Two folders: the project's own, and the ones that follow you about.

    A block that belongs to this work sits in the project; one worth having
    everywhere is saved where every project sees it.
    """
    project = tmp_path / "project"
    mine = blocks.save("npt", text=MOTION_MD, folder=project / blocks.FOLDER)
    everywhere = blocks.save("geo-opt", text=MOTION_GEO_OPT)

    assert blocks.offered(project) == [mine, everywhere]
    assert blocks.offered() == [everywhere]
    assert blocks.kept(mine, project) and not blocks.kept(mine)


def test_a_block_needs_a_name_that_is_a_name(kept):
    with pytest.raises(ValueError, match="needs a name"):
        blocks.save("  ", text=MOTION_MD)
    with pytest.raises(ValueError, match="not out of both"):
        blocks.save("npt")


# --- the whole of it --------------------------------------------------------


def test_a_dynamics_becomes_a_geometry_optimisation_of_five_temperatures(
        deck, finished, script, tmp_path):
    """The two things the tab is for, at once."""
    runs = series.plan(
        deck,
        recipe="geo_opt", options={"name": "geo-opt"},
        start_from=finished, which="last",
        vary="MOTION/MD/TEMPERATURE = 100, 200, 300, 400, 500",
        script=script,
    )
    assert len(runs) == 5
    assert names(runs)[0] == "geo-opt/01.temperature100"

    written = tmp_path / "runs"
    for run in runs:
        run.write(written)

    folder = written / "geo-opt" / "05.temperature500"
    # and what was varied for it, for the Analysis tab to put the runs against
    assert sorted(p.name for p in folder.iterdir()) == \
        [".d2d_series.json", "energy.inp", "run.sh", "start.xyz"]
    from d2d.workflows.series import parameters_of
    assert parameters_of(folder) == {"temperature": 500}
    assert cp2k.Input.read(folder / "energy.inp")["GLOBAL/RUN_TYPE"] == "GEO_OPT"


def test_what_a_run_will_hold_can_be_asked_before_it_is_written(
        deck, finished, script):
    run, = series.plan(deck, start_from=finished, script=script)
    assert run.contents() == ["energy.inp", "start.xyz", "run.sh"]


def test_a_run_folder_holds_the_files_the_deck_includes(tmp_path):
    """A deck split across .inc files is written whole, wherever it goes."""
    runs = series.plan(cp2k.Input.read(DATA / "cp2k" / "energy.inp"),
                       vary="$PW_CUTOFF = 400, 600")
    runs[0].write(tmp_path)
    written = sorted(p.name for p in (tmp_path / "01.pw_cutoff400").iterdir())
    assert "energy.inp" in written and "dft-common-params.inc" in written


def test_one_thing_varied_is_said_without_being_multiplied_out():
    assert series.describe(series.parse_axes("A/B = 1, 2, 3")) == "3 runs"
    assert series.describe([]) == "1 run"
