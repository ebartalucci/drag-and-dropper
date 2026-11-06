"""
Tests for the optional window.

They drive the widgets themselves, as a user would: start a project, point at
a folder, read what is in it, choose an analysis, run it, save it. Nothing
here opens a window on screen: Qt is asked for its offscreen platform, so the
suite is safe to run over ssh or in CI, and the whole module is skipped where
Qt is not installed at all -- the GUI being optional means the suite has to
pass without it.

Nothing here touches the real registry either: every window is given a
Projects of its own in a temporary folder.
"""
import os
from pathlib import Path

import pytest

pytest.importorskip("PyQt5", reason="the window needs PyQt5")
matplotlib = pytest.importorskip("matplotlib", reason="the window needs matplotlib")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication  # noqa: E402

from d2d.gui.main_window import MainWindow  # noqa: E402
from d2d.gui.session import Session  # noqa: E402
from d2d.projects import Projects  # noqa: E402

DATA = Path(__file__).parent / "data"

RUNS = {
    "cp2k": ("ener", DATA / "cp2k" / "FAPbI3_4x4x4-pbe-npt-1.ener"),
    "lammps": ("log", DATA / "lammps" / "log.lammps"),
    "gromacs": ("xvg", DATA / "gromacs" / "energy_md55.xvg"),
}


@pytest.fixture(scope="session")
def qt_app():
    """One QApplication for the whole module; Qt allows no more than one."""
    yield QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def no_browser(monkeypatch):
    """
    Nothing here opens a browser either.

    A window that cannot draw a page in place opens it in a browser instead,
    which is right in a window and wrong in a test suite; what a test can look
    at is the list of what would have been opened.
    """
    opened = []
    monkeypatch.setattr("webbrowser.open", lambda url: opened.append(url))
    return opened


@pytest.fixture
def window(qt_app, tmp_path):
    session = Session(DATA, projects=Projects(tmp_path / "projects.json"))
    window = MainWindow(session)
    yield window
    window.close()


@pytest.fixture
def folder_of(tmp_path):
    """
    A folder of links to one of the reference runs.

    A project writes what it knows about itself into its own folder, and the
    reference data is 3.8 GB of read-only truth that no test should write
    into - so a project is pointed at links to it instead.
    """
    def make(name):
        folder = tmp_path / name
        folder.mkdir()
        for path in (DATA / name).iterdir():
            if path.is_file():
                (folder / path.name).symlink_to(path)
        return folder
    return make


# --- getting about the window ----------------------------------------------


def tabs(window):
    return window.centralWidget()


def deck(window):
    return tabs(window).widget(0)


def analysis(window):
    return tabs(window).widget(1)


def left(window):
    return analysis(window).projects


def panel_of(window, label, which=0):
    """The panel, set to one analysis by the name on its menu."""
    panel = analysis(window).panels[which]
    labels = [panel.kind.itemText(i) for i in range(panel.kind.count())]
    panel.kind.setCurrentIndex(labels.index(label))
    return panel


def offered(combo):
    return [combo.itemText(i) for i in range(combo.count())]


def load_run(window, software):
    """Fill the role of a reference run and press Load, as a user would."""
    role, path = RUNS[software]
    return load_files(window, software, "thermodynamics", {role: path})


def load_files(window, software, structure, roles):
    """Load a run by naming its files, which is what the dialog asks for."""
    for path in roles.values():
        if not Path(path).exists():
            pytest.skip(f"reference data for {software} is not available")

    dialog = left(window).by_hand()
    dialog.software.setCurrentText(software)
    dialog.structure.setCurrentText(structure)
    for role, path in roles.items():
        dialog._role_rows[role].setText(str(path))
    dialog.load()
    return dialog


def choose(panel, name, which=0):
    """Choose a run in one of a panel's menus by the name it is shown under."""
    combo = panel.source.combos[which]
    combo.setCurrentIndex(offered(combo).index(name))


def choose_run(panel, said):
    """Choose a run in the list on the left by what its line says."""
    for row in range(panel.runs.count()):
        if said in panel.runs.item(row).text():
            panel.runs.setCurrentRow(row)
            return panel.runs.item(row)
    raise AssertionError(f"no run saying {said!r} is listed")


# --- the window itself -----------------------------------------------------


def test_the_window_has_three_tabs(window):
    assert [tabs(window).tabText(i) for i in range(tabs(window).count())] == [
        "Lab deck", "Analysis", "Inputs"
    ]


def test_the_tabs_are_built_once_and_keep_their_state(window):
    load_run(window, "cp2k")
    panel = panel_of(window, "Thermodynamic quantities")
    panel.run()

    widgets = [tabs(window).widget(i) for i in range(tabs(window).count())]
    for index in range(tabs(window).count()):
        tabs(window).setCurrentIndex(index)
    tabs(window).setCurrentIndex(0)

    assert [tabs(window).widget(i) for i in range(tabs(window).count())] == widgets
    assert panel.figure.axes
    assert left(window).by_hand()._role_rows["ener"].text()


def test_the_gui_is_optional(monkeypatch):
    """No Qt, a sentence saying so, not an ImportError from deep inside."""
    import importlib.util

    from d2d import gui

    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec",
        lambda name, *a, **k: None if name == "PyQt5" else real(name, *a, **k),
    )

    with pytest.raises(SystemExit, match="pip install"):
        gui.launch()


# --- naming the files of a run yourself ------------------------------------


def test_the_roles_shown_are_the_ones_the_parser_asks_for(window):
    """The window does not know what a cp2k run is; it asks `file_roles`."""
    dialog = left(window).by_hand()

    dialog.software.setCurrentText("cp2k")
    assert list(dialog._role_rows) == ["ener"]

    dialog.software.setCurrentText("lammps")
    assert list(dialog._role_rows) == ["log", "thermo"]
    assert "optional" in dialog._role_rows["thermo"].label.text()


@pytest.mark.parametrize("software", sorted(RUNS))
def test_a_run_can_be_loaded_by_naming_its_files(window, software):
    load_run(window, software)

    assert len(window.session.datasets) == 1
    dataset = next(iter(window.session.datasets.values()))
    assert dataset.software == software
    assert len(dataset.data) > 0
    assert dataset.data.metadata["units"] == "canonical"


def test_a_run_that_is_not_a_series_is_loaded_and_described(window):
    """A structure has no unit and no frame axis; the window says so anyway."""
    load_files(window, "pdb", "structure",
               {"pdb": DATA / "cp2k" / "FAPbI3_4x4x4.pdb"})

    dataset = next(iter(window.session.datasets.values()))
    assert dataset.size() == "768 atoms"

    shown = dataset.describe()
    assert "768 atoms" in shown
    assert "positions" in shown and "residue_name" in shown


def test_a_trajectory_is_described_by_its_frames(window):
    load_files(window, "mol2", "trajectory",
               {"mol2": DATA / "mol2" / "benzene_water.mol2"})

    dataset = next(iter(window.session.datasets.values()))
    assert dataset.size().startswith("2 frames")
    assert "positions" in dataset.describe()


def test_a_bad_path_is_reported_and_loads_nothing(window, monkeypatch):
    from d2d.gui import load_dialog as module

    shown = []
    monkeypatch.setattr(
        module.QMessageBox, "critical",
        lambda *args, **kwargs: shown.append(args[2]),
    )

    dialog = left(window).by_hand()
    dialog.software.setCurrentText("cp2k")
    dialog._role_rows["ener"].setText("/nowhere/run-1.ener")
    dialog.load()

    assert window.session.datasets == {}
    assert shown and "not there" in shown[0]


@pytest.fixture
def two_pdbs(tmp_path):
    """
    A folder holding the same structure twice, one written after the other.

    What a cp2k run leaves behind: several files a role could take, of which
    the newest - the one the folder is read as holding - is not the one meant.
    """
    import shutil
    import time

    source = DATA / "cp2k" / "FAPbI3_4x4x4.pdb"
    if not source.exists():
        pytest.skip("reference data for cp2k is not available")

    folder = tmp_path / "run"
    folder.mkdir()
    for name in ("wanted.pdb", "written-last.pdb"):
        shutil.copy(source, folder / name)
    old = time.time() - 3600
    os.utime(folder / "wanted.pdb", (old, old))
    return folder


@pytest.fixture
def no_dialog(monkeypatch):
    """The dialog is filled in and read from, never shown."""
    from d2d.gui import load_dialog as module

    monkeypatch.setattr(module.LoadRunDialog, "exec_", lambda self: None)


def test_the_field_offers_the_other_files_that_could_go_in_it(window, two_pdbs):
    """The guess is one of several files; the field says which."""
    window.session.project_dir = two_pdbs
    dialog = left(window).by_hand()
    dialog.software.setCurrentText("pdb")
    dialog.structure.setCurrentText("structure")

    menu = dialog._role_rows["pdb"].choices.menu()
    menu.aboutToShow.emit()          # filled when opened, not before

    assert [action.text() for action in menu.actions()] == [
        "written-last.pdb", "wanted.pdb"
    ]
    menu.actions()[1].trigger()
    assert dialog._role_rows["pdb"].text() == str(two_pdbs / "wanted.pdb")


def test_a_run_read_the_wrong_way_round_is_read_again_under_its_own_name(
        window, two_pdbs, no_dialog):
    """The wrong '.pdb' is one field to change, and the run stays the run."""
    window.session.project_dir = two_pdbs
    panel = left(window)

    guessed = next(one for one in window.session.found
                   if one.software == "pdb" and one.structure == "structure")
    assert guessed.files["pdb"].name == "written-last.pdb", "the newest of them"
    dataset = window.session.load_found(guessed)

    choose_run(panel, dataset.name)
    panel.change_files()

    dialog = panel.by_hand()
    assert dialog.software.currentText() == "pdb"
    assert dialog.structure.currentText() == "structure"
    assert dialog._role_rows["pdb"].text() == str(guessed.files["pdb"])
    assert dialog.name.text() == dataset.name

    dialog._role_rows["pdb"].setText(str(two_pdbs / "wanted.pdb"))
    dialog.load()

    assert list(window.session.datasets) == [dataset.name], "one run, not two"
    assert window.session.datasets[dataset.name].files["pdb"].name == "wanted.pdb"


def test_a_run_read_again_stays_chosen_in_the_panel_that_was_on_it(
        window, two_pdbs, no_dialog):
    window.session.project_dir = two_pdbs
    panel = left(window)
    dataset = window.session.load_found(
        next(one for one in window.session.found if one.software == "pdb")
    )

    view = panel_of(window, "Structure in 3D (charges, framework)")
    choose(view, dataset.name)

    choose_run(panel, dataset.name)
    panel.change_files()
    dialog = panel.by_hand()
    dialog._role_rows["pdb"].setText(str(two_pdbs / "wanted.pdb"))
    dialog.load()

    assert view.source.combos[0].currentText() == dataset.name
    assert view.current_dataset().files["pdb"].name == "wanted.pdb"


def test_a_run_not_read_yet_is_read_from_the_files_you_name(
        window, two_pdbs, no_dialog):
    """Correcting the guess before reading it, rather than reading it twice."""
    window.session.project_dir = two_pdbs
    panel = left(window)
    choose_run(panel, "pdb structure")

    panel.change_files()
    dialog = panel.by_hand()
    assert dialog.name.text() == "", "a run of its own, named after its file"
    dialog._role_rows["pdb"].setText(str(two_pdbs / "wanted.pdb"))
    dialog.load()

    dataset = next(iter(window.session.datasets.values()))
    assert dataset.name == "wanted"
    assert dataset.files["pdb"].name == "wanted.pdb"


def test_nothing_chosen_is_said_rather_than_a_dialog_of_nothing(
        window, monkeypatch):
    from d2d.gui import analysis_tab as module

    shown = []
    monkeypatch.setattr(
        module.QMessageBox, "information",
        lambda *args, **kwargs: shown.append(args[1]),
    )
    left(window).change_files()

    assert shown == ["Nothing chosen"]
    assert window.session.datasets == {}


def test_a_run_loaded_after_one_was_changed_is_a_run_of_its_own(
        window, two_pdbs, no_dialog):
    """The dialog is kept and reused; what it was last doing does not stick."""
    window.session.project_dir = two_pdbs
    panel = left(window)
    dataset = window.session.load_found(
        next(one for one in window.session.found if one.software == "pdb")
    )

    choose_run(panel, dataset.name)
    panel.change_files()
    panel.by_hand().load()              # read again, under its own name
    assert list(window.session.datasets) == [dataset.name]

    panel.load_by_hand()
    dialog = panel.by_hand()
    assert dialog.ok.text() == "Load run"
    dialog._role_rows["pdb"].setText(str(two_pdbs / "wanted.pdb"))
    dialog.load()

    assert len(window.session.datasets) == 2


def test_what_was_typed_survives_a_change_of_code(window):
    dialog = left(window).by_hand()
    dialog.software.setCurrentText("cp2k")
    dialog._role_rows["ener"].setText("/tmp/run-1.ener")

    dialog.software.setCurrentText("gromacs")
    dialog.software.setCurrentText("cp2k")

    assert dialog._role_rows["ener"].text() == "/tmp/run-1.ener"


# --- the folder, and what it is found to hold ------------------------------


def test_the_folder_is_looked_at_and_what_it_holds_is_offered(window):
    """Nothing is typed: the folder is looked at, and the panels offer it."""
    window.session.project_dir = DATA / "cp2k"

    found = [candidate.describe() for candidate in window.session.found]
    assert any(one.startswith("cp2k thermodynamics") for one in found)

    panel = panel_of(window, "Thermodynamic quantities")
    assert any("cp2k thermodynamics" in name
               for name in offered(panel.source.combos[0]))


def test_another_folder_means_another_code_and_no_edits(window):
    """The window knows no code by name; it asks the detector every time."""
    window.session.project_dir = DATA / "gromacs"
    assert window.session.found[0].software == "gromacs"

    window.session.project_dir = DATA / "lammps"
    assert window.session.found[0].software == "lammps"


def test_reading_a_run_the_folder_holds_takes_it_off_the_list(window):
    """It is one run, whether it has been read or not; not two entries."""
    window.session.project_dir = DATA / "cp2k"
    panel = panel_of(window, "Thermodynamic quantities")
    before = offered(panel.source.combos[0])
    assert all(name.startswith("⟨read⟩") for name in before)

    panel.run()

    after = offered(panel.source.combos[0])
    assert len(after) == len(before)
    assert not after[0].startswith("⟨read⟩"), "it has been read now"
    assert panel.source.combos[0].currentText() == after[0], "and stayed chosen"


def test_a_run_is_read_once_however_many_panels_ask_for_it(window):
    window.session.project_dir = DATA / "cp2k"
    analysis(window).set_count(2)

    first = panel_of(window, "Thermodynamic quantities", 0)
    second = panel_of(window, "Check equilibration", 1)
    first.run()
    second.run()

    thermo = [d for d in window.session.datasets.values()
              if d.structure == "thermodynamics"]
    assert len(thermo) == 1


def test_a_folder_with_nothing_to_run_on_is_said_rather_than_run(window,
                                                                monkeypatch):
    from d2d.gui import analysis_tab as module

    shown = []
    monkeypatch.setattr(
        module.QMessageBox, "critical",
        lambda *args, **kwargs: shown.append(args[2]),
    )
    window.session.project_dir = DATA / "mol2"
    panel_of(window, "Check equilibration").run()

    assert shown and "choose a thermodynamics" in shown[0]


# --- the panels ------------------------------------------------------------


def test_a_loaded_run_can_be_plotted_and_saved(window, tmp_path):
    load_run(window, "cp2k")
    panel = panel_of(window, "Thermodynamic quantities")

    assert panel.source.combos[0].count() == 1
    options = panel.plotting.currentWidget()
    options.quantities.setCurrentRow(
        [options.quantities.item(i).text()
         for i in range(options.quantities.count())].index("temperature")
    )
    panel.run()

    axis = panel.figure.axes[0]
    assert axis.get_ylabel() == "Temperature (K)"

    for extension in (".png", ".pdf", ".svg"):
        output = tmp_path / f"plot{extension}"
        panel.figure.savefig(output, dpi=panel.dpi.value())
        assert output.stat().st_size > 0


def test_a_plot_without_a_quantity_is_refused(window, monkeypatch):
    from d2d.gui import analysis_tab as module

    shown = []
    monkeypatch.setattr(
        module.QMessageBox, "critical",
        lambda *args, **kwargs: shown.append(args[2]),
    )

    load_run(window, "cp2k")
    panel = panel_of(window, "Thermodynamic quantities")
    panel.plotting.currentWidget().quantities.clearSelection()
    panel.run()

    assert shown and "at least one quantity" in shown[0]
    assert not panel.figure.axes


def test_up_to_four_panels_share_the_window(window):
    panels = analysis(window)
    assert panels.count == 1

    for _ in range(4):
        panels.add.click()
    assert panels.count == 4
    assert not panels.add.isEnabled()
    assert all(panel.isVisibleTo(panels) for panel in panels.panels)

    panels.panels[3].take_off.click()
    assert panels.count == 3
    assert not panels.panels[3].isVisibleTo(panels)


def test_a_panel_is_taken_off_the_grid_by_the_one_it_is_on(window):
    """The X takes that analysis off, not whichever happens to be last."""
    panels = analysis(window)
    panels.set_count(4)

    panels.panels[1].take_off.click()

    assert panels.shown == [0, 2, 3]
    assert not panels.panels[1].isVisibleTo(panels)
    assert all(panels.panels[index].isVisibleTo(panels) for index in (0, 2, 3))
    # the ones left close the gap: two on the first row, one on the second
    assert [row.count() for row in panels.rows] == [2, 1]
    assert panels.rows[0].indexOf(panels.panels[2]) == 1

    # the panel taken off is the one that comes back
    panels.add.click()
    assert panels.shown == [0, 2, 3, 1]


def test_the_panels_of_the_grid_can_be_resized(window):
    """Every panel sits on a splitter, so the bar between two can be dragged."""
    from PyQt5.QtWidgets import QSplitter

    panels = analysis(window)
    panels.set_count(4)

    on_the_grid = [
        panels.rows[index // 2].indexOf(panel)
        for index, panel in enumerate(panels.panels)
    ]
    assert all(where >= 0 for where in on_the_grid), "a panel is not on a row"
    assert isinstance(panels.grid, QSplitter)
    assert all(row.count() == 2 for row in panels.rows)

    # a third panel has the second row to itself; a second row of nothing is
    # not there to be dragged at all
    panels.set_count(3)
    assert [row.count() for row in panels.rows] == [2, 1]
    panels.set_count(2)
    assert not panels.rows[1].isVisibleTo(panels)


def test_the_whole_plot_fits_the_panel_whatever_its_size(window):
    """
    A plotter laying itself out once leaves the labels to fall off the edge.

    `tight_layout` inside a plotter fits the figure as it stands and hands it
    back with no layout engine; the panel asks for one again, which is what
    lays the figure out again every time the panel is resized.
    """
    from matplotlib.layout_engine import LayoutEngine, PlaceHolderLayoutEngine

    load_run(window, "cp2k")
    panel = panel_of(window, "Thermodynamic quantities")
    panel.run()

    engine = panel.figure.get_layout_engine()
    assert isinstance(engine, LayoutEngine)
    assert not isinstance(engine, PlaceHolderLayoutEngine), "laid out once only"

    # what it is laid out into follows the panel, not the size it was drawn at
    panel.figure.set_size_inches(3, 2)
    panel.canvas.draw()
    narrow = panel.figure.axes[0].get_position().x0
    panel.figure.set_size_inches(9, 6)
    panel.canvas.draw()
    assert panel.figure.axes[0].get_position().x0 < narrow


def test_a_panel_taken_off_the_grid_and_put_back_is_the_same_panel(window):
    load_run(window, "cp2k")
    panels = analysis(window)
    panels.set_count(2)
    panel = panel_of(window, "Thermodynamic quantities", 1)
    panel.run()
    drawn = panel.figure.axes[0].lines[0].get_ydata()

    panels.set_count(1)
    panels.set_count(2)

    assert panel.figure.axes, "the figure was thrown away"
    assert (panel.figure.axes[0].lines[0].get_ydata() == drawn).all()


def test_the_last_panel_can_be_taken_off_the_grid_too(window):
    load_run(window, "cp2k")
    panels = analysis(window)
    panel = panel_of(window, "Thermodynamic quantities")
    panel.run()
    assert panel.figure.axes

    panels.panels[0].take_off.click()

    assert panels.count == 0
    assert not any(one.isVisibleTo(panels) for one in panels.panels)
    assert panels.empty.isVisibleTo(panels)
    # an empty grid holds nothing: no figure, no page, no result
    assert not panel.figure.axes, "the plot was kept"
    assert panel.page.html is None
    assert panel.outcome is None

    panels.add.click()
    assert panels.count == 1
    assert panels.panels[0].isVisibleTo(panels)
    assert not panels.empty.isVisibleTo(panels)


def test_removing_a_run_takes_it_out_of_the_panels(window):
    load_run(window, "cp2k")
    panel = panel_of(window, "Thermodynamic quantities")
    assert panel.source.combos[0].count() == 1

    window.session.remove(next(iter(window.session.datasets)))

    assert panel.source.combos[0].count() == 0
    assert panel.current_dataset() is None


def test_the_panels_only_offer_runs_they_can_work_on(window):
    load_run(window, "cp2k")
    panel = panel_of(window, "Thermodynamic quantities")

    window.session.datasets["something else"] = type(
        next(iter(window.session.datasets.values()))
    )(
        name="something else", software="cp2k", structure="electronic",
        files={}, data=None,
    )
    panel.refresh_sources()

    assert "something else" not in offered(panel.source.combos[0])


def test_the_controls_come_in_two_rows(window):
    """Processing above plotting, and plotting directly above the picture."""
    panel = panel_of(window, "Check equilibration")
    column = panel.layout()

    rows = [column.itemAt(i).widget() for i in range(column.count())]
    assert rows.index(panel.processing) < rows.index(panel.plotting)
    assert rows.index(panel.plotting) < rows.index(panel.split)


def test_the_options_fold_away_when_the_window_is_split_in_four(window):
    panel = panel_of(window, "Check equilibration")
    assert panel.processing.isVisibleTo(panel)

    analysis(window).set_count(4)
    assert not panel.processing.isVisibleTo(panel)
    assert not panel.plotting.isVisibleTo(panel)

    panel.fold.setChecked(True)
    assert panel.processing.isVisibleTo(panel)


# --- the analyses themselves -----------------------------------------------


def test_the_analyses_offered_include_every_workflow(window):
    from d2d.workflows import WORKFLOWS

    panel = analysis(window).panels[0]
    labels = offered(panel.kind)

    for flow in WORKFLOWS.values():
        assert flow.label in labels


def test_the_equilibration_check_runs_and_says_what_it_found(window):
    window.session.project_dir = DATA / "cp2k"
    panel = panel_of(window, "Check equilibration")
    panel.run()

    assert "temperature" in panel.summary.toPlainText()
    assert "verdict" in panel.summary.toPlainText()
    assert len(panel.figure.axes) == 4
    assert panel.summary.isVisibleTo(panel)


def test_what_an_analysis_read_joins_the_runs_the_others_can_use(window):
    window.session.project_dir = DATA / "cp2k"
    panel_of(window, "Check equilibration").run()

    assert window.session.datasets
    dataset = next(iter(window.session.datasets.values()))
    assert dataset.structure == "thermodynamics"
    assert dataset.data.has("temperature")


def test_the_range_the_average_is_taken_over_can_be_changed(window):
    """The processing row of the equilibration check: from where, to where."""
    window.session.project_dir = DATA / "cp2k"
    panel = panel_of(window, "Check equilibration")
    panel.run()

    options = panel.processing.currentWidget()
    options.range.first.setText("0.5")
    options.range.last.setText("0.9")
    panel.run()

    values = options.values()
    assert (values["cut"], values["end"]) == (0.5, 0.9)
    assert "averaged to frame" in panel.summary.toPlainText()


def test_a_range_that_is_not_a_number_is_said_rather_than_guessed(window,
                                                                  monkeypatch):
    from d2d.gui import analysis_tab as module

    shown = []
    monkeypatch.setattr(
        module.QMessageBox, "critical",
        lambda *args, **kwargs: shown.append(args[2]),
    )
    window.session.project_dir = DATA / "cp2k"
    panel = panel_of(window, "Check equilibration")
    panel.processing.currentWidget().range.first.setText("halfway")
    panel.run()

    assert shown and "'auto', a fraction" in shown[0]


def test_a_workflow_needing_two_runs_gets_a_menu_each(window):
    """The snapshots want a trajectory and a thermodynamics; both are found."""
    window.session.project_dir = DATA / "cp2k"
    panel = panel_of(window, "Snapshots at the average value")

    assert len(panel.source.combos) == 2
    assert "trajectory" in offered(panel.source.combos[0])[0]
    assert "thermodynamics" in offered(panel.source.combos[1])[1]
    assert offered(panel.source.combos[1])[0] == "(none)", "it is optional"


def test_the_snapshots_are_run_and_written_out(window, tmp_path, monkeypatch):
    from d2d.gui import analysis_tab as module

    window.session.project_dir = DATA / "cp2k"
    panel = panel_of(window, "Snapshots at the average value")
    panel.processing.currentWidget().count.setValue(3)
    panel.run()

    assert "average volume" in panel.summary.toPlainText()
    assert len(panel.figure.axes) == 2
    assert panel.save_frames.isVisible()

    monkeypatch.setattr(
        module.QFileDialog, "getSaveFileName",
        lambda *args, **kwargs: (str(tmp_path / "avgvol"), "xyz (*.xyz)"),
    )
    panel._save_frames()

    written = sorted(path.name for path in tmp_path.iterdir()
                     if path.name.startswith("avgvol"))
    assert len(written) == 3
    assert all(name.startswith("avgvol_frame") for name in written)


def test_the_snapshots_are_taken_at_the_average_of_the_chosen_quantity(window):
    """The volume unless another is asked for, and drawn along the chosen axis."""
    window.session.project_dir = DATA / "cp2k"
    panel = panel_of(window, "Snapshots at the average value")
    controls = panel.processing.currentWidget()
    controls.count.setValue(2)
    panel.source.combos[1].setCurrentIndex(1)      # the thermodynamics beside it
    panel.run()

    assert controls.quantity.currentText() == "volume", "the volume by default"
    assert "potential" in offered(controls.quantity), "the run's own series too"
    assert offered(controls.x_axis) == ["frame", "step", "time"]

    controls.quantity.setCurrentText("potential")
    controls.x_axis.setCurrentText("time")
    panel.run()

    assert "average potential" in panel.summary.toPlainText()
    assert panel.figure.axes[0].get_xlabel() == "time (fs)"
    assert panel.figure.axes[0].get_ylabel() == "potential (eV)"


def test_an_analysis_that_makes_no_structures_offers_no_way_to_write_them(window):
    window.session.project_dir = DATA / "cp2k"
    panel = panel_of(window, "Check equilibration")
    panel.run()

    assert not panel.save_frames.isVisible()


def test_switching_analysis_switches_what_is_drawn_on(window):
    """The figure and the page both stay; only which one is shown changes."""
    load_run(window, "cp2k")
    load_files(window, "mol2", "structure",
               {"mol2": DATA / "mol2" / "benzene_water.mol2"})

    panel = panel_of(window, "Thermodynamic quantities")
    panel.run()
    assert panel.view.currentWidget() is panel.canvas

    panel = panel_of(window, "Structure in 3D (charges, framework)")
    panel.run()
    assert panel.view.currentWidget() is panel.page
    assert panel.figure.axes, "the figure of the other analysis was thrown away"


# --- structures in 3D ------------------------------------------------------


def structure_panel(window):
    return panel_of(window, "Structure in 3D (charges, framework)")


def test_a_structure_is_plotted_in_3d_by_its_charges(window):
    """Load a mol2, press Run: the charges it carries paint the atoms."""
    load_files(window, "mol2", "structure",
               {"mol2": DATA / "mol2" / "benzene_water.mol2"})
    panel = structure_panel(window)
    choose(panel, "benzene_water")

    assert panel.plotting.currentWidget().color_by.currentText() == "charge"
    panel.run()

    assert "charge (e)" in panel.page.html
    assert panel.page.path.exists()


def test_a_window_that_cannot_draw_a_page_opens_it_instead(window, no_browser):
    """
    The plot is drawn whatever Qt WebEngine can do here.

    A machine whose Qt WebEngine crashes on a page - and there are such
    machines - gets the page in a browser and a note saying so, never a dead
    panel and never a window brought down.
    """
    from d2d.gui import web

    load_files(window, "mol2", "structure",
               {"mol2": DATA / "mol2" / "benzene_water.mol2"})
    panel = structure_panel(window)
    choose(panel, "benzene_water")
    panel.run()

    if web.usable():
        pytest.skip("this machine draws pages in the window")

    assert len(no_browser) == 1
    assert no_browser[0].endswith(".html")
    assert panel.page.note.text(), "the panel says nothing about why"


def test_a_bader_analysis_is_plotted_from_the_files_it_was_run_on(window):
    load_files(window, "bader", "structure",
               {"acf": DATA / "bader" / "ACF.dat",
                "topology": DATA / "bader" / "DMPES.pdb"})
    panel = structure_panel(window)
    choose(panel, "ACF")

    assert panel.plotting.currentWidget().color_by.currentText() == "bader_charge"
    panel.run()
    assert "electrons in the Bader volume" in panel.page.html


def test_the_protons_turn_a_bader_run_into_charges_in_the_panel(window):
    """
    A Bader analysis counts electrons; the panel asks what to take them off.

    The field is there only for a quantity that is a count: against a charge
    there is nothing to put back.
    """
    load_files(window, "bader", "structure",
               {"acf": DATA / "bader" / "ACF.dat",
                "topology": DATA / "bader" / "DMPES.pdb"})
    panel = structure_panel(window)
    choose(panel, "ACF")
    options = panel.plotting.currentWidget()

    assert options.protons.isVisibleTo(options), "no way to give the protons"
    panel.run()
    assert "electrons in the Bader volume" in panel.page.html

    options.protons.setText("C=4 H=1 S=6")
    panel.run()
    assert "charge (e)" in panel.page.html
    assert "electrons in the Bader volume" not in panel.page.html


def test_the_protons_are_not_asked_for_where_they_mean_nothing(window):
    load_files(window, "mol2", "structure",
               {"mol2": DATA / "mol2" / "benzene_water.mol2"})
    panel = structure_panel(window)
    choose(panel, "benzene_water")
    options = panel.plotting.currentWidget()

    assert options.color_by.currentText() == "charge"
    assert not options.protons.isVisibleTo(options)


def test_a_structure_without_charges_is_still_drawn(window):
    """Nothing is expected of a structure here either: elements will do."""
    load_files(window, "pdb", "structure",
               {"pdb": DATA / "cp2k" / "FAPbI3_4x4x4.pdb"})
    panel = structure_panel(window)
    choose(panel, "FAPbI3_4x4x4")

    assert panel.plotting.currentWidget().color_by.currentText() \
        == "element (no scale)"
    panel.run()
    assert "coloured by element" in panel.page.html


def test_the_3d_panel_only_offers_structures(window):
    load_run(window, "cp2k")
    load_files(window, "mol2", "structure",
               {"mol2": DATA / "mol2" / "benzene_water.mol2"})

    panel = structure_panel(window)
    assert offered(panel.source.combos[0]) == ["benzene_water"]


def test_which_frame_to_draw_is_a_processing_option(window):
    load_files(window, "mol2", "trajectory",
               {"mol2": DATA / "mol2" / "benzene_water.mol2"})
    panel = structure_panel(window)
    choose(panel, "benzene_water")

    frame = panel.processing.currentWidget().frame
    assert frame.isEnabled() and frame.maximum() == 1

    frame.setValue(1)
    panel.run()
    assert panel.page.html


def test_the_page_is_saved_as_the_page_it_is(window, tmp_path, monkeypatch):
    from d2d.gui import analysis_tab as module

    load_files(window, "mol2", "structure",
               {"mol2": DATA / "mol2" / "benzene_water.mol2"})
    panel = structure_panel(window)
    choose(panel, "benzene_water")
    panel.run()

    output = tmp_path / "charges.html"
    monkeypatch.setattr(
        module.QFileDialog, "getSaveFileName",
        lambda *args, **kwargs: (str(output), "Web page (*.html)"),
    )
    panel.save()

    assert output.read_text() == panel.page.html


# --- saving a run and reading it back --------------------------------------


def test_a_run_can_be_saved_and_loaded_back(window, tmp_path, monkeypatch):
    """
    What was parsed once need not be parsed again.

    The left panel writes the run as it stands, and the folder then offers it
    as the 'd2d' software - no special case anywhere.
    """
    from d2d.gui import analysis_tab as module

    load_run(window, "cp2k")
    name = next(iter(window.session.datasets))
    panel = left(window)
    panel.runs.setCurrentRow(0)

    output = tmp_path / ".d2d" / "run.d2d.npz"
    monkeypatch.setattr(
        module.QFileDialog, "getSaveFileName",
        lambda *args, **kwargs: (str(output), ""),
    )
    panel.save_run()
    assert output.exists()

    load_files(window, "d2d", "thermodynamics", {"file": output})

    parsed = window.session.datasets[name].data
    again = window.session.datasets["run.d2d"].data
    assert again.available() == parsed.available()
    assert (again.get("temperature") == parsed.get("temperature")).all()


def test_saving_without_a_run_says_so(window, monkeypatch):
    from d2d.gui import analysis_tab as module

    shown = []
    monkeypatch.setattr(
        module.QMessageBox, "information",
        lambda *args, **kwargs: shown.append(args[2]),
    )
    left(window).save_run()

    assert shown and "Read a run first" in shown[0]


# --- orbitals --------------------------------------------------------------

ORBITALS = Path(
    "/share/lcbcsrv9/lcbcdata/vasey/01.daint/06.viologen/09.coupling/"
    "12.ecoupling_project/00.data/01.random_pairs/"
    "01.cen01_vio142_vio_142_302/01.no_counterions/01.A"
)


def load_orbitals(window):
    """Load the reference CP2K calculation, skipping where it is not mounted."""
    files = {"wfn": ORBITALS / "monomer_A-sp-RESTART.wfn",
             "ao": ORBITALS / "monomer_A-sp-ao_matrices-1_0_1.Log",
             "topology": ORBITALS / "monomer_A.pdb"}
    for path in files.values():
        if not path.exists():
            pytest.skip("the reference CP2K calculation is not mounted here")

    return load_files(window, "cp2k", "atomic_orbitals", files)


def test_the_orbital_roles_are_the_ones_the_parser_asks_for(window):
    dialog = left(window).by_hand()
    dialog.software.setCurrentText("cp2k")
    dialog.structure.setCurrentText("atomic_orbitals")

    assert list(dialog._role_rows) == ["wfn", "ao", "topology"]


def test_an_orbital_is_plotted_in_3d_starting_on_the_homo(window):
    load_orbitals(window)
    panel = panel_of(window, "Orbitals in 3D")
    picker = panel.processing.currentWidget()

    assert picker.mo.value() == 37          # the HOMO of this calculation
    assert "HOMO" in picker.where.text()
    assert not picker.spin.isEnabled(), "a closed-shell run has one channel"

    panel.run()
    assert "MO 37 (HOMO)" in panel.page.html
    assert "weight in MO 37 (HOMO)" in panel.page.html


def test_stepping_the_spin_box_moves_to_another_orbital(window):
    load_orbitals(window)
    panel = panel_of(window, "Orbitals in 3D")
    picker = panel.processing.currentWidget()

    picker.mo.setValue(38)
    assert "LUMO" in picker.where.text()

    panel.run()
    assert "MO 38 (LUMO)" in panel.page.html


def test_the_level_diagram_is_drawn_in_the_figure_panel(window):
    """The other orbital plot is an ordinary figure, in the same panel grid."""
    load_orbitals(window)
    panel = panel_of(window, "Orbital levels")

    assert panel.analysis.canvas == "figure"
    assert panel.processing.currentWidget().values()["mo"] == 37

    panel.run()
    axis = panel.figure.axes[0]
    assert axis.get_ylabel() == "orbital energy (eV)"
    assert "gap" in axis.get_xlabel()
    assert panel.view.currentWidget() is panel.canvas


def test_the_orbital_panels_only_offer_calculations_with_orbitals(window):
    load_run(window, "cp2k")
    load_orbitals(window)

    panel = panel_of(window, "Orbitals in 3D")
    assert offered(panel.source.combos[0]) == ["monomer_A-sp-RESTART"]


# --- the lab deck ----------------------------------------------------------


def test_a_project_started_on_the_deck_is_written_out(window, monkeypatch):
    from d2d.gui import lab_deck_tab as module

    # '+ Project' opens the new project straight away; a test fills it in
    # instead of a person
    monkeypatch.setattr(module.ProjectDialog, "exec_", lambda self: None)
    tab = deck(window)
    tab.new_project()

    project = window.session.projects.projects[0]
    project.name = "CO2 reduction"
    project.status = "Running"
    window.session.save_project(project)

    again = Projects(window.session.projects.registry)
    assert [p.name for p in again] == ["CO2 reduction"]


def test_the_deck_shows_a_card_per_project(window, tmp_path):
    from d2d.gui.lab_deck_tab import ProjectCard

    for name in ("first", "second"):
        window.session.projects.add(name, tmp_path / name)
    window.session.projects_changed.emit()

    cards = deck(window).findChildren(ProjectCard)
    assert {card.project.name for card in cards} == {"first", "second"}


def test_the_deck_filters_by_status_and_by_search(window):
    from d2d.gui.lab_deck_tab import ProjectCard

    running = window.session.projects.add("running one")
    running.status = "Running"
    window.session.projects.add("planned one")
    tab = deck(window)
    tab.refresh()

    tab._on_filter("Running")
    assert [c.project.name for c in tab.findChildren(ProjectCard)] \
        == ["running one"]

    tab._on_filter("All")
    tab._on_search("planned")
    assert [c.project.name for c in tab.findChildren(ProjectCard)] \
        == ["planned one"]


def test_the_readout_counts_what_is_running_and_what_to_check(window):
    from PyQt5.QtWidgets import QLabel

    project = window.session.projects.add("a")
    project.status = "Running"
    project.jobs = [{"status": "running"}, {"status": "failed"}]
    project.todos = [{"text": "check the k-points", "done": False}]
    tab = deck(window)
    tab.refresh()

    said = [label.text() for label in tab.findChildren(QLabel)]

    assert "PROJECTS RUNNING" in said and "JOBS LIVE" in said
    assert "of 1" in said, "one project, and it is running"
    assert "1 failed" in said
    assert said[said.index("THINGS TO CHECK") + 1] == "1"


def test_a_project_deleted_on_the_deck_goes(window, monkeypatch):
    from d2d.gui import lab_deck_tab as module

    project = window.session.projects.add("gone")
    monkeypatch.setattr(module.QMessageBox, "question",
                        lambda *a, **k: module.QMessageBox.Yes)
    monkeypatch.setattr(module.ProjectDialog, "exec_",
                        lambda self: self._delete())

    deck(window).open_project(project.id)

    assert len(window.session.projects) == 0
    assert len(Projects(window.session.projects.registry)) == 0


def test_a_project_deleted_on_the_deck_leaves_its_folder_alone(
        window, folder_of, monkeypatch):
    """The deck is the only way out of the list now, so it is the one tested."""
    from d2d.gui import lab_deck_tab as module

    folder = folder_of("cp2k")
    project = window.session.projects.add("cp2k run", folder)
    window.session.use(project)
    monkeypatch.setattr(module.QMessageBox, "question",
                        lambda *a, **k: module.QMessageBox.Yes)
    monkeypatch.setattr(module.ProjectDialog, "exec_",
                        lambda self: self._delete())

    deck(window).open_project(project.id)

    assert len(window.session.projects) == 0
    assert folder.is_dir()


def test_a_card_opens_wherever_it_is_clicked(window, tmp_path):
    """Not only in the gaps between its lines: the whole card is the button."""
    from PyQt5.QtCore import QEvent, QPoint, Qt
    from PyQt5.QtGui import QMouseEvent
    from PyQt5.QtWidgets import QLabel

    from d2d.gui.lab_deck_tab import ProjectCard

    project = window.session.projects.add("npt", tmp_path / "npt")
    project.next_action = "re-run the stalled surfaces"
    tab = deck(window)
    tab.refresh()

    card = tab.findChildren(ProjectCard)[0]
    opened = []
    card.opened.connect(opened.append)

    for label in card.findChildren(QLabel):
        assert label.testAttribute(Qt.WA_TransparentForMouseEvents), \
            f"{label.text()} swallows the click"
        where = label.mapTo(card, QPoint(2, 2))
        card.mouseReleaseEvent(QMouseEvent(
            QEvent.MouseButtonRelease, where, Qt.LeftButton, Qt.LeftButton,
            Qt.NoModifier,
        ))

    assert opened and set(opened) == {project.id}


def test_a_card_double_clicked_opens_one_window(window, monkeypatch, tmp_path):
    from d2d.gui import lab_deck_tab as module

    project = window.session.projects.add("npt", tmp_path / "npt")
    tab = deck(window)

    # the second click arrives while the first window is up; it is what an
    # already-open project would be opened a second time by
    opened = []

    def once(self):
        opened.append(self.project.id)
        tab.open_project(project.id)

    monkeypatch.setattr(module.ProjectDialog, "exec_", once)
    tab.open_project(project.id)

    assert opened == [project.id], "one window, not one per click"


def test_the_folders_of_a_project_are_edited_on_its_window(window, monkeypatch,
                                                           tmp_path):
    from d2d.gui import lab_deck_tab as module

    project = window.session.projects.add("npt", tmp_path / "runs")
    dialog = module.ProjectDialog(window.session, project, deck(window))

    monkeypatch.setattr(module.QFileDialog, "getExistingDirectory",
                        lambda *a, **k: str(tmp_path / "scratch"))
    dialog._add_folder()
    assert project.paths == [tmp_path / "runs", tmp_path / "scratch"]

    dialog._make_main(1)
    assert project.path == tmp_path / "scratch"

    dialog._drop_folder(1)
    assert project.paths == [tmp_path / "scratch"]

    window.session.save_project(project)
    again = Projects(window.session.projects.registry).projects[0]
    assert again.paths == [tmp_path / "scratch"]
    dialog.deleteLater()


def test_the_window_asks_where_a_project_is_and_not_where_its_data_is(window):
    """One folder list; 'data location' said the same thing worse."""
    from PyQt5.QtWidgets import QLabel

    from d2d.gui import lab_deck_tab as module

    project = window.session.projects.add("npt")
    dialog = module.ProjectDialog(window.session, project, deck(window))

    said = [label.text() for label in dialog.findChildren(QLabel)]

    assert "<b>Project folders</b>" in said
    assert not any("Data location" in text for text in said)
    dialog.deleteLater()


def test_a_deck_is_exported_and_read_back(window, tmp_path, monkeypatch):
    from d2d.gui import lab_deck_tab as module

    project = window.session.projects.add("npt", tmp_path / "npt")
    project.log("box still relaxing")
    window.session.save_project(project)

    written = tmp_path / "deck.json"
    monkeypatch.setattr(module.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(written), ""))
    deck(window).export()
    assert written.exists()

    window.session.projects.remove(project)
    monkeypatch.setattr(module.QFileDialog, "getOpenFileName",
                        lambda *a, **k: (str(written), ""))
    monkeypatch.setattr(module.QMessageBox, "question",
                        lambda *a, **k: module.QMessageBox.Yes)
    deck(window).import_projects()

    assert [p.name for p in window.session.projects] == ["npt"]
    assert window.session.projects.projects[0].notes[0]["text"] \
        == "box still relaxing"


# --- the projects on the left ----------------------------------------------


def test_choosing_a_project_reads_its_folder(window, folder_of):
    folder = folder_of("cp2k")
    project = window.session.projects.add("cp2k run", folder)
    window.session.projects_changed.emit()
    panel = left(window)

    panel.projects.setCurrentIndex(
        offered(panel.projects).index("cp2k run")
    )

    assert window.session.project is project
    assert window.session.project_dir == folder.resolve()
    assert any(c.software == "cp2k" for c in window.session.found)


def test_leaving_a_project_goes_back_to_the_folder_opened_on(window,
                                                             folder_of):
    """
    '(none)' is the folder the window was opened on, whenever it is chosen.

    It used to be so only before a project had been chosen: afterwards the
    tree stayed rooted in the project just left, so the tab said no project
    while still reading that project's runs.
    """
    folder = folder_of("cp2k")
    window.session.projects.add("cp2k run", folder)
    window.session.projects_changed.emit()
    panel = left(window)
    panel.projects.setCurrentIndex(offered(panel.projects).index("cp2k run"))

    panel.projects.setCurrentIndex(offered(panel.projects).index("(none)"))

    assert window.session.project is None
    assert window.session.project_dir == DATA
    assert panel.model.rootPath() == str(DATA), "the tree goes back too"
    assert DATA.name in panel.where.text()


def test_a_subfolder_of_a_project_can_be_worked_in(window, folder_of,
                                                   tmp_path):
    folder_of("gromacs")
    project = window.session.projects.add("everything", tmp_path)
    window.session.use(project)

    window.session.use(project, tmp_path / "gromacs")

    assert window.session.project is project, "still the same project"
    assert window.session.project_dir == (tmp_path / "gromacs").resolve()
    assert window.session.found[0].software == "gromacs"
    assert "gromacs" in left(window).where.text()


def test_with_no_project_the_tree_shows_the_folder_in_use(window):
    """
    No project chosen is not nothing to look at: the folder in use is.

    The Inputs tab has always shown it, and an empty tree beside a list of
    that folder's runs only makes it look as though there is nothing there.
    """
    panel = left(window)

    assert window.session.project is None
    assert panel.tree.isEnabled()
    assert panel.model.rootPath() == str(DATA)
    assert DATA.name in panel.where.text()


def test_with_no_project_a_subfolder_is_worked_in_without_losing_the_rest(
        window, folder_of, tmp_path):
    """The tree stays where it was rooted, and there is a way back up."""
    window.session.project_dir = tmp_path
    inside = folder_of("cp2k")
    panel = left(window)

    panel._on_subfolder_chosen(panel.model.index(str(inside)))

    assert window.session.project_dir == inside.resolve()
    assert panel.model.rootPath() == str(tmp_path), "the tree stays put"
    assert "cp2k" in panel.where.text()

    panel._use_project_folder()

    assert window.session.project_dir == tmp_path.resolve()


def test_the_other_folders_of_a_project_are_offered_and_worked_in(
        window, folder_of, tmp_path):
    """A project spread over a scratch tree and an archive is both of them."""
    first = folder_of("cp2k")
    second = tmp_path / "scratch"
    second.mkdir()

    project = window.session.projects.add("cp2k run", first)
    project.add_path(second)
    window.session.use(project)
    panel = left(window)

    assert panel.folders.isVisibleTo(panel), "two folders, so there is a choice"
    assert [panel.folders.itemData(i)
            for i in range(panel.folders.count())] == [str(first), str(second)]

    panel.folders.setCurrentIndex(1)

    assert window.session.project is project, "still the same project"
    assert window.session.project_dir == second.resolve()
    assert panel.where.text().endswith("the project folder"), \
        "the second folder is a folder of the project too, not a stray one"
    assert inputs(window).folders.isVisibleTo(inputs(window)), \
        "and the Inputs tab offers them as well"


def test_a_project_with_one_folder_offers_no_choice(window, folder_of):
    window.session.use(window.session.projects.add("cp2k run",
                                                   folder_of("cp2k")))

    assert not left(window).folders.isVisibleTo(left(window))


def test_the_runs_of_a_folder_are_listed_read_or_not(window, folder_of):
    project = window.session.projects.add("cp2k run", folder_of("cp2k"))
    window.session.use(project)
    panel = left(window)

    listed = [panel.runs.item(i).text() for i in range(panel.runs.count())]
    assert listed and all(name.startswith("⟨read⟩") for name in listed)

    panel.runs.setCurrentRow(0)
    panel._read_item(panel.runs.item(0))

    listed = [panel.runs.item(i).text() for i in range(panel.runs.count())]
    assert not listed[0].startswith("⟨read⟩")
    assert len(window.session.datasets) == 1


def test_forgetting_a_run_leaves_the_files_alone(window, folder_of):
    folder = folder_of("cp2k")
    window.session.use(window.session.projects.add("cp2k run", folder))
    panel = left(window)
    panel._read_item(panel.runs.item(0))

    panel.runs.setCurrentRow(0)
    panel.forget_run()

    assert window.session.datasets == {}
    assert (folder / "FAPbI3_4x4x4-pbe-npt-1.ener").exists()


def test_what_a_project_is_is_not_said_from_the_analysis_tab(window):
    """
    One place says what the projects are and which folders they are in, and
    that is the Lab deck.

    This tab chooses among the projects there are and works in the folders
    they already have; nothing here starts one, drops one or gives one a
    folder.
    """
    from PyQt5.QtWidgets import QToolButton

    panel = left(window)

    assert panel.findChildren(QToolButton) == []
    for said_elsewhere in ("add_project", "remove_project", "set_folder"):
        assert not hasattr(panel, said_elsewhere), said_elsewhere


# --- inputs ----------------------------------------------------------------


def inputs(window):
    return tabs(window).widget(2)


def open_deck(window, path=DATA / "cp2k" / "energy.inp"):
    panel = inputs(window)
    panel.load(Path(path))
    return panel


def answering(monkeypatch, answer):
    """
    Answer the question asked before a main template is replaced.

    It is a modal box, so a test that does not answer it is a test that
    hangs. What it was asked is kept, because what the question says is half
    of why it is asked at all.
    """
    from d2d.gui import inputs_tab as module

    asked = []
    monkeypatch.setattr(module.QMessageBox, "question",
                        lambda *a, **k: (asked.append(a[2]), answer)[1])
    return asked


def said_yes(monkeypatch):
    from d2d.gui import inputs_tab as module

    return answering(monkeypatch, module.QMessageBox.Yes)


def said_no(monkeypatch):
    from d2d.gui import inputs_tab as module

    return answering(monkeypatch, module.QMessageBox.Cancel)


def clicked(panel, path):
    panel._on_tree_clicked(panel.model.index(str(path)))


def folders(panel):
    """The run folders the preview offers, as they are read off the tree."""
    return [panel.made.topLevelItem(i).text(0).rstrip("/")
            for i in range(panel.made.topLevelItemCount())]


def holds(panel, row=0):
    """What one previewed folder says it would hold."""
    folder = panel.made.topLevelItem(row)
    return [folder.child(i).text(0) for i in range(folder.childCount())]


def listed(widget):
    return [widget.item(i).text() for i in range(widget.count())]


def test_a_deck_opened_says_what_it_holds(window):
    panel = open_deck(window)

    assert "energy.inp" in panel.label.text()
    assert panel.text.toPlainText().startswith("@SET RESTART")
    assert any("dft-common-params.inc" in name for name in listed(panel.files))
    assert any(name.startswith("PW_CUTOFF")
               for name in listed(panel.variables))


# --- which file is the main template ---------------------------------------


def test_the_first_input_clicked_becomes_the_main_template_unasked(
        window, monkeypatch):
    """Nothing is open, so nothing is being thrown away, so nothing is asked."""
    asked = said_no(monkeypatch)
    panel = inputs(window)

    clicked(panel, DATA / "cp2k" / "energy.inp")

    assert asked == []
    assert "energy.inp" in panel.label.text()


def test_another_input_clicked_is_asked_about_before_it_replaces_the_template(
        window, monkeypatch):
    """
    The click that chooses a template is the click that reads a file.

    Somebody looking through the project's inputs should not lose the one
    every run is being made out of by reading one of them, so the second one
    is a question - and the question says which file is being given up.
    """
    panel = open_deck(window)
    asked = said_no(monkeypatch)

    clicked(panel, DATA / "cp2k" / "energy_run.inp")

    assert len(asked) == 1
    assert "energy.inp" in asked[0], "which one is open is said"
    assert "energy_run.inp" in asked[0], "and which one would replace it"
    assert "energy.inp" in panel.label.text()
    assert panel.source == DATA / "cp2k" / "energy.inp"


def test_the_template_is_replaced_once_the_question_is_answered(
        window, monkeypatch):
    panel = open_deck(window)
    said_yes(monkeypatch)

    clicked(panel, DATA / "cp2k" / "energy_run.inp")

    assert panel.source == DATA / "cp2k" / "energy_run.inp"
    assert "energy_run.inp" in panel.label.text()


def test_a_preview_is_what_the_question_is_protecting(window, monkeypatch):
    """The runs made off the template go with it, so they are what is said."""
    panel = open_deck(window)
    panel.varies.setChecked(True)
    panel.vary.setPlainText("$PW_CUTOFF = 400, 600")
    panel.preview()
    asked = said_no(monkeypatch)

    clicked(panel, DATA / "cp2k" / "energy_run.inp")

    assert "previewed" in asked[0]
    assert folders(panel), "and the preview is still there"


def test_the_template_clicked_again_is_not_a_question_when_nothing_is_made(
        window, monkeypatch):
    """
    The same file again is the same file: it is read again and nothing said.

    With a preview to lose it is asked about like any other replacement,
    because reading it again throws that preview away just the same.
    """
    panel = open_deck(window)
    asked = said_no(monkeypatch)

    clicked(panel, DATA / "cp2k" / "energy.inp")

    assert asked == []
    assert panel.source == DATA / "cp2k" / "energy.inp"

    panel.varies.setChecked(True)
    panel.vary.setPlainText("$PW_CUTOFF = 400, 600")
    panel.preview()
    clicked(panel, DATA / "cp2k" / "energy.inp")

    assert len(asked) == 1
    assert "already the main template" in asked[0]


def test_a_new_template_over_an_open_one_is_asked_about(window, monkeypatch):
    panel = open_deck(window)
    asked = said_no(monkeypatch)

    panel.start_new()

    assert len(asked) == 1
    assert panel.source == DATA / "cp2k" / "energy.inp"


def test_changing_the_code_is_asked_about_because_it_closes_the_template(
        window, monkeypatch):
    """Said no to, the menu goes back to the code that is still open."""
    panel = open_deck(window)
    asked = said_no(monkeypatch)

    panel.codes.setCurrentIndex(offered(panel.codes).index("LAMMPS"))

    assert len(asked) == 1
    assert panel.code.key == "cp2k"
    assert panel.codes.currentText() == "CP2K"
    assert panel.source == DATA / "cp2k" / "energy.inp"


def test_the_open_template_is_marked_in_the_tree_it_was_clicked_in(window):
    """
    'Which file is the main template' is answered where the file is.

    The name at the top of the tab says it too, but the tree is where the
    choosing happens, so it is where the choice is shown.
    """
    from PyQt5.QtCore import Qt

    panel = open_deck(window)
    index = panel.model.index(str(DATA / "cp2k" / "energy.inp"))

    assert panel.model.data(index).startswith("energy.inp")
    assert "main template" in panel.model.data(index)
    assert panel.model.data(index, Qt.FontRole).bold()

    other = panel.model.index(str(DATA / "cp2k" / "energy_run.inp"))

    assert "main template" not in panel.model.data(other)


def test_a_series_is_counted_before_it_is_made(window):
    panel = open_deck(window)
    panel.varies.setChecked(True)
    panel.vary.setPlainText("MOTION/MD/TEMPERATURE = 300, 400\n$PW_CUTOFF = 400, 600")

    assert panel.counted.text() == "2 × 2 = 4 runs"


def test_a_series_is_previewed_and_then_written_a_folder_deep_each(
        window, tmp_path, monkeypatch):
    from d2d.gui import inputs_tab as module

    panel = open_deck(window)
    panel.varies.setChecked(True)
    panel.vary.setPlainText("MOTION/MD/TEMPERATURE = 300, 400\n$PW_CUTOFF = 400, 600")
    panel.script.setText(str(DATA / "cp2k" / "energy.bash"))
    panel.preview()

    assert folders(panel) == [
        "01.temperature300/01.pw_cutoff400",
        "01.temperature300/02.pw_cutoff600",
        "02.temperature400/01.pw_cutoff400",
        "02.temperature400/02.pw_cutoff600",
    ]

    monkeypatch.setattr(module.QFileDialog, "getExistingDirectory",
                        lambda *a, **k: str(tmp_path))
    monkeypatch.setattr(module.QMessageBox, "information", lambda *a, **k: None)
    panel.write_runs()

    folder = tmp_path / "02.temperature400" / "02.pw_cutoff600"
    assert (folder / "energy.inp").is_file()
    assert (folder / "energy.bash").is_file()
    assert "600" in (folder / "energy.inp").read_text()


def test_nothing_is_written_until_it_is_asked_for(window, tmp_path, monkeypatch):
    from d2d.gui import inputs_tab as module

    panel = open_deck(window)
    panel.varies.setChecked(True)
    panel.vary.setPlainText("MOTION/MD/TEMPERATURE = 300, 400")
    panel.preview()

    monkeypatch.setattr(module.QFileDialog, "getExistingDirectory",
                        lambda *a, **k: "")
    panel.write_runs()

    assert not [path for path in tmp_path.iterdir() if path.is_dir()]


def test_a_run_carries_on_from_the_last_frame_of_a_finished_one(
        window, tmp_path, monkeypatch):
    from d2d.gui import inputs_tab as module

    finished = tmp_path / "npt"
    finished.mkdir()
    (finished / "npt-pos-1.xyz").write_text(
        '2\nLattice="9.0 0.0 0.0 0.0 9.0 0.0 0.0 0.0 9.0" i = 0\n'
        "O 0.0 0.0 0.0\nH 1.0 0.0 0.0\n"
        '2\nLattice="9.0 0.0 0.0 0.0 9.0 0.0 0.0 0.0 9.0" i = 10\n'
        "O 0.5 0.0 0.0\nH 1.5 0.0 0.0\n"
    )

    panel = open_deck(window)
    panel.recipe.setCurrentIndex(offered(panel.recipe).index("Change the run type"))
    panel.option_widgets["run_type"].setText("GEO_OPT")
    panel.starts.setChecked(True)
    panel.from_run.setText(str(finished))
    panel.preview()

    monkeypatch.setattr(module.QFileDialog, "getExistingDirectory",
                        lambda *a, **k: str(tmp_path / "next"))
    monkeypatch.setattr(module.QMessageBox, "information", lambda *a, **k: None)
    panel.write_runs()

    folder = tmp_path / "next" / "geo_opt"
    assert "0.5" in (folder / "start.xyz").read_text()
    assert "GEO_OPT" in (folder / "energy.inp").read_text()


def test_the_file_a_run_starts_from_can_be_named_rather_than_looked_for(
        window, tmp_path):
    """
    A folder holding several trajectories is not a guess to be made.

    The frame is taken out of the file that was named, and lands in the run
    folder as the geometry the new deck reads.
    """
    finished = tmp_path / "npt"
    finished.mkdir()
    (finished / "second-pos-1.xyz").write_text(
        "2\ni = 0\nO 0.0 0.0 0.0\nH 1.0 0.0 0.0\n"
        "2\ni = 10\nO 0.7 0.0 0.0\nH 1.7 0.0 0.0\n"
    )
    (finished / "npt-pos-1.xyz").write_text(
        "2\ni = 0\nO 0.0 0.0 0.0\nH 1.0 0.0 0.0\n")

    panel = open_deck(window)
    panel.starts.setChecked(True)
    panel.from_run.setText(str(finished))
    panel.from_file.setText(str(finished / "second-pos-1.xyz"))
    panel.preview()

    started, = [a for a in panel.runs[0].attachments if a.name == "start.xyz"]
    assert "0.7" in started.text


def test_a_mistake_in_the_series_is_said_rather_than_raised(window, monkeypatch):
    from d2d.gui import inputs_tab as module

    said = []
    monkeypatch.setattr(module.QMessageBox, "warning",
                        lambda _self, _title, message, *a: said.append(message))

    panel = open_deck(window)
    panel.starts.setChecked(True)
    panel.from_run.setText(str(DATA / "does-not-exist"))
    panel.preview()

    assert said and not panel.write.isEnabled()


def test_several_things_can_be_varied_together_instead_of_nested(window):
    panel = open_deck(window)
    panel.varies.setChecked(True)
    panel.vary.setPlainText(
        "MOTION/MD/TEMPERATURE = 300, 400\n$PW_CUTOFF = 400, 600")
    panel.together.setChecked(True)

    assert panel.counted.text() == "2 + 2 together = 2 runs"

    panel.preview()

    assert folders(panel) == ["01.temperature300-pw_cutoff400",
                             "02.temperature400-pw_cutoff600"]


def test_lines_of_different_lengths_varied_together_are_said_not_guessed(
        window, monkeypatch):
    from d2d.gui import inputs_tab as module

    said = []
    monkeypatch.setattr(module.QMessageBox, "warning",
                        lambda _self, _title, message, *a: said.append(message))

    panel = open_deck(window)
    panel.varies.setChecked(True)
    panel.vary.setPlainText(
        "MOTION/MD/TEMPERATURE = 300, 400, 500\n$PW_CUTOFF = 400, 600")
    panel.together.setChecked(True)
    panel.preview()

    assert said and "same number of values" in said[0]
    assert not panel.write.isEnabled()


def test_a_file_added_by_hand_goes_into_every_run_folder(window, tmp_path,
                                                         monkeypatch):
    from d2d.gui import inputs_tab as module

    topology = tmp_path / "system.psf"
    topology.write_text("PSF\n")

    panel = open_deck(window)
    panel.add_file(topology)
    panel.varies.setChecked(True)
    panel.vary.setPlainText("MOTION/MD/TEMPERATURE = 300, 400")
    panel.preview()

    assert "system.psf" in holds(panel)
    assert "system.psf" in holds(panel, 1)

    monkeypatch.setattr(module.QFileDialog, "getExistingDirectory",
                        lambda *a, **k: str(tmp_path / "next"))
    monkeypatch.setattr(module.QMessageBox, "information", lambda *a, **k: None)
    panel.write_runs()

    assert (tmp_path / "next" / "02.temperature400" / "system.psf").is_file()


def test_a_file_of_the_deck_cannot_be_written_over_by_one_added(
        window, tmp_path, monkeypatch):
    from d2d.gui import inputs_tab as module

    said = []
    monkeypatch.setattr(module.QMessageBox, "warning",
                        lambda _self, _title, message, *a: said.append(message))

    clashing = tmp_path / "subsys.inc"
    clashing.write_text("&SUBSYS\n&END SUBSYS\n")

    panel = open_deck(window)
    panel.add_file(clashing)

    assert said and panel.extras == []


def test_a_file_added_before_a_deck_that_holds_its_name_is_taken_back_off(
        window, tmp_path, monkeypatch):
    """
    The deck can arrive after the file does, and the clash is the same one.

    Left in, the copy added here would be written on top of the deck's own
    include - the same name, a different file - and the run folder would look
    right while running something else.
    """
    from d2d.gui import inputs_tab as module

    said = []
    monkeypatch.setattr(module.QMessageBox, "warning",
                        lambda _self, _title, message, *a: said.append(message))

    clashing = tmp_path / "subsys.inc"
    clashing.write_text("&SUBSYS\n  # somebody else's\n&END SUBSYS\n")

    panel = inputs(window)
    panel.add_file(clashing)          # nothing open yet, so nothing to clash with
    assert panel.extras == [clashing]

    panel.load(DATA / "cp2k" / "energy.inp")

    assert said and "subsys.inc" in said[0]
    assert panel.extras == []
    assert not any(name.startswith("subsys.inc   (copied in)")
                   for name in listed(panel.files))

    panel.preview()
    panel.runs[0].write(tmp_path / "next")

    assert "somebody else's" not in (
        tmp_path / "next" / "subsys.inc").read_text()


def test_the_launcher_is_listed_with_the_rest_of_the_run_folder(window):
    panel = open_deck(window)
    panel.script.setText(str(DATA / "cp2k" / "energy.bash"))

    assert any("energy.bash" in name for name in listed(panel.files))

    panel.files.setCurrentRow(panel.files.count() - 1)

    assert panel.viewing.text().endswith("energy.bash")
    assert "#SBATCH" in panel.text.toPlainText()


def test_a_file_of_a_run_can_be_read_before_any_of_it_is_written(window):
    panel = open_deck(window)
    panel.script.setText(str(DATA / "cp2k" / "energy.bash"))
    panel.varies.setChecked(True)
    panel.vary.setPlainText("MOTION/MD/TEMPERATURE = 300, 400")
    panel.preview()

    assert holds(panel)[0] == "energy.inp"
    assert "energy.bash" in holds(panel)

    folder = panel.made.topLevelItem(0)
    panel.made.setCurrentItem(folder.child(holds(panel).index("energy.bash")))

    assert panel.viewing.text() == "01.temperature300/energy.bash"
    assert "#SBATCH" in panel.text.toPlainText()

    # the temperature this series varies lives in an included file, and the
    # only way to see it changed is to be able to open that file
    panel.made.setCurrentItem(folder.child(holds(panel).index("motion-md-npt.inc")))

    assert "TEMPERATURE 300" in panel.text.toPlainText()

    panel.made.setCurrentItem(folder)

    assert panel.viewing.text() == "01.temperature300/energy.inp"


def fix(panel, key):
    """The button of one of the open code's fixes, by what it is for."""
    return next(button for one, button in panel.fix_buttons if one.key == key)


def test_the_lines_a_copy_should_not_keep_are_commented_out_when_asked(window):
    """
    The two a CP2K run folder made here does not want.

    The launcher seds its template into the deck it runs, and the folder
    already holds the finished deck; the deck carries a run on off a
    '.restart' that is nowhere near these folders. Both are wrong in the copy
    and right where they were written, so both are buttons.
    """
    panel = open_deck(window)
    panel.script.setText(str(DATA / "cp2k" / "energy.bash"))
    fix(panel, "fill_template").setChecked(True)
    fix(panel, "ext_restart").setChecked(True)
    panel.preview()

    run = panel.runs[0]
    assert "#&EXT_RESTART" in panel._contents_of(run, "energy.inp")
    assert "\n#fill_template\n" in panel._contents_of(run, "energy.bash")
    # what was turned off is still there to be read, and turned back on
    assert "RESTART_FILE_NAME" in panel._contents_of(run, "energy.inp")


def test_the_wavefunction_restart_is_not_what_that_button_takes_out(window):
    panel = open_deck(window)
    fix(panel, "ext_restart").setChecked(True)
    panel.preview()

    deck = panel._contents_of(panel.runs[0], "energy.inp")
    assert "@SET WFN_FILE" in deck
    assert not deck.startswith("#")


def test_a_button_pressed_after_a_preview_shows_itself_in_it(window):
    panel = open_deck(window)
    panel.preview()

    assert "#&EXT_RESTART" not in panel._contents_of(panel.runs[0], "energy.inp")

    fix(panel, "ext_restart").setChecked(True)

    assert "#&EXT_RESTART" in panel._contents_of(panel.runs[0], "energy.inp")

    fix(panel, "ext_restart").setChecked(False)

    assert "#&EXT_RESTART" not in panel._contents_of(panel.runs[0], "energy.inp")


def test_the_buttons_are_the_open_codes_and_a_code_with_none_shows_none(window):
    panel = open_deck(window)

    assert [one.key for one, _button in panel.fix_buttons] == \
        ["fill_template", "ext_restart"]
    assert not panel.fixes.isHidden()
    # '&' is Qt's mnemonic marker, and a section named with one has to survive
    # being put on a button: '&EXT_RESTART', not '_EXT_RESTART' with the E
    # underlined
    assert fix(panel, "ext_restart").text() == "Comment out &&EXT_RESTART"

    open_script(window)                        # LAMMPS, which has none

    assert panel.fix_buttons == []
    assert panel.fixes.isHidden()


def test_nothing_is_commented_out_of_the_deck_that_was_opened(window):
    """As everywhere else here: the file on the disk is left alone."""
    original = (DATA / "cp2k" / "energy.inp").read_text()
    panel = open_deck(window)
    fix(panel, "ext_restart").setChecked(True)
    panel.preview()

    assert (DATA / "cp2k" / "energy.inp").read_text() == original
    assert "#&EXT_RESTART" not in panel.deck.text()


def test_a_file_clicked_in_the_project_goes_into_the_field_that_asked_for_it(
        window):
    panel = open_deck(window)
    script = DATA / "cp2k" / "energy.bash"

    panel._aim(True, panel._pickers[0],
               lambda path: panel.script.setText(str(path)), False)
    panel._picked(script)

    assert panel.script.text() == str(script)
    assert panel._take is None            # armed for one file, and only one


def test_a_file_can_be_picked_by_double_click_as_readily_as_by_click(window):
    """
    Qt sends the click of a double click first, then the double click.

    Both halves land on a field that was armed, so taking a file has to be
    worth doing twice - and the second half must not be read as something
    else, which for a deck would mean opening it out from under the field
    that asked for it.
    """
    panel = open_deck(window)
    structures = [DATA / "cp2k" / "energy.inp", DATA / "cp2k" / "energy_run.inp"]

    panel._aim(True, panel._pickers[0], panel._add_structure, True)
    for path in structures:
        panel._on_tree_clicked(panel.model.index(str(path)))
        panel._on_tree_double_clicked(panel.model.index(str(path)))

    line, = panel.vary.toPlainText().splitlines()
    assert line.count(str(structures[0])) == 1
    assert line.count(str(structures[1])) == 1
    assert panel._take is not None        # several were asked for, so it stays


def test_a_folder_clicked_in_the_project_is_the_run_to_start_from(window,
                                                                  tmp_path):
    """
    A field that wants a folder takes one, clicked or double-clicked.

    The run a continuation starts from is a folder, and looking one up in a
    dialog when it is already in the tree is the tab failing to be a window.
    """
    finished = tmp_path / "npt"
    finished.mkdir()
    (finished / "npt-pos-1.xyz").write_text(
        "2\ni = 0\nO 0.0 0.0 0.0\nH 1.0 0.0 0.0\n")

    panel = open_deck(window)
    panel.run_picker.setChecked(True)
    panel._on_tree_clicked(panel.model.index(str(finished)))
    panel._on_tree_double_clicked(panel.model.index(str(finished)))

    assert panel.from_run.text() == str(finished)
    assert panel._take is None
    assert "npt-pos-1.xyz" in panel.found.text(), "and what it holds is said"


def test_a_file_clicked_for_it_is_taken_as_the_folder_it_sits_in(window,
                                                                 tmp_path):
    """Reaching for a run by the trajectory that names it is the same reach."""
    finished = tmp_path / "npt"
    finished.mkdir()
    (finished / "npt-pos-1.xyz").write_text(
        "2\ni = 0\nO 0.0 0.0 0.0\nH 1.0 0.0 0.0\n")

    panel = open_deck(window)
    panel.run_picker.setChecked(True)
    panel._on_tree_clicked(panel.model.index(str(finished / "npt-pos-1.xyz")))

    assert panel.from_run.text() == str(finished)


def test_a_motion_block_is_kept_under_a_name_and_offered_again(
        window, tmp_path, monkeypatch):
    """
    A block saved once is there the next time the window is opened.

    Which is the whole point of saving it: what goes in a &GEO_OPT is set up
    once and used for years, and a tab that made somebody find the file again
    every time would not be worth the folder it writes.
    """
    from d2d.gui import inputs_tab as module

    from d2d.inputs import motion

    monkeypatch.setattr(motion, "HOME", tmp_path / "home")
    monkeypatch.setattr(module, "_ask", lambda *a, **k: ("npt 350 K", True))

    panel = open_deck(window)
    panel.recipe.setCurrentIndex(offered(panel.recipe).index("Change the run type"))
    panel.option_widgets["motion"].setEditText(
        str(DATA / "cp2k" / "motion-md-npt.inc"))
    panel.save_motion()

    kept = tmp_path / "home" / "motion" / "npt-350-K.inc"

    assert kept.is_file()
    assert offered(panel.option_widgets["motion"]) == ["", "npt-350-K"]
    assert panel._options()["motion"] == str(kept)

    # and the same list is what the next window is built with
    panel.recipe.setCurrentIndex(offered(panel.recipe).index("Same template"))
    panel.recipe.setCurrentIndex(offered(panel.recipe).index("Change the run type"))

    assert offered(panel.option_widgets["motion"]) == ["", "npt-350-K"]


def test_the_motion_of_the_open_deck_is_what_is_saved_when_nothing_is_named(
        window, tmp_path, monkeypatch):
    """The run set up by hand, kept as the template it already is."""
    from d2d.gui import inputs_tab as module

    from d2d.inputs import motion

    monkeypatch.setattr(motion, "HOME", tmp_path / "home")
    monkeypatch.setattr(module, "_ask", lambda *a, **k: ("as it was", True))

    panel = open_deck(window)
    panel.recipe.setCurrentIndex(offered(panel.recipe).index("Change the run type"))
    panel.save_motion()

    kept = tmp_path / "home" / "motion" / "as-it-was.inc"

    assert kept.read_text().startswith("&MOTION")
    assert "&MD" in kept.read_text()


def test_a_saved_block_can_be_taken_away_and_a_file_of_your_own_cannot(
        window, tmp_path, monkeypatch):
    from d2d.gui import inputs_tab as module

    from d2d.inputs import motion

    monkeypatch.setattr(motion, "HOME", tmp_path / "home")
    monkeypatch.setattr(module, "_ask", lambda *a, **k: ("npt", True))
    monkeypatch.setattr(module.QMessageBox, "question",
                        lambda *a, **k: module.QMessageBox.Yes)
    said = []
    monkeypatch.setattr(module.QMessageBox, "information",
                        lambda _self, _title, message, *a: said.append(message))

    panel = open_deck(window)
    panel.recipe.setCurrentIndex(offered(panel.recipe).index("Change the run type"))
    box = panel.option_widgets["motion"]

    box.setEditText(str(DATA / "cp2k" / "motion-md-npt.inc"))
    panel.remove_motion()

    assert said and "not one of the saved blocks" in said[0]
    assert (DATA / "cp2k" / "motion-md-npt.inc").is_file()

    box.setEditText(str(DATA / "cp2k" / "motion-md-npt.inc"))
    panel.save_motion()
    panel.remove_motion()

    assert not (tmp_path / "home" / "motion" / "npt.inc").exists()
    assert offered(box) == [""]


def test_the_motion_blocks_offered_are_the_ones_the_project_keeps(window,
                                                                  tmp_path,
                                                                  monkeypatch):
    """
    Nothing scientific is shipped, so the menu is whatever you have written.

    A blank entry comes first, and means the section is made empty and CP2K's
    own defaults apply - which is said in the run's notes rather than left to
    be discovered in the output.
    """
    import shutil

    from d2d.gui import inputs_tab as module

    from d2d.inputs import motion

    monkeypatch.setattr(motion, "HOME", tmp_path / "home")
    project = tmp_path / "project"
    (project / "motion").mkdir(parents=True)
    for name in ("energy.inp", "dft-common-params.inc", "motion-md-npt.inc",
                 "subsys.inc", "xc-pbe.inc"):
        shutil.copy(DATA / "cp2k" / name, project)
    (project / "motion" / "motion-geoopt.inc").write_text(
        "&MOTION\n  &GEO_OPT\n    OPTIMIZER BFGS\n  &END GEO_OPT\n&END MOTION\n")

    window.session.use(window.session.projects.add("p", project))
    panel = open_deck(window, project / "energy.inp")
    panel.recipe.setCurrentIndex(offered(panel.recipe).index("Change the run type"))
    panel.option_widgets["run_type"].setText("GEO_OPT")

    box = panel.option_widgets["motion"]
    named = "motion-geoopt" + module.HERE
    assert offered(box) == ["", named]

    panel.preview()
    assert any("CP2K's own defaults" in note for note in panel.runs[0].notes)

    box.setCurrentIndex(box.findText(named))
    assert panel._options()["motion"] == str(project / "motion" / "motion-geoopt.inc")

    panel.preview()
    run = panel.runs[0]

    # the deck keeps its motion in an .inc, so the run folder includes the new
    # one rather than holding a 'motion-md-npt.inc' full of geometry optimisation
    assert "motion-geoopt.inc" in holds(panel)
    assert "motion-md-npt.inc" not in holds(panel)
    assert run.deck["MOTION/GEO_OPT/OPTIMIZER"] == "BFGS"
    assert not run.notes


def test_changing_recipe_does_not_leave_a_dead_picker_behind(window):
    """The recipe form is rebuilt, and its '←' goes with it."""
    panel = open_deck(window)
    panel.recipe.setCurrentIndex(offered(panel.recipe).index("Change the run type"))
    motion_picker = panel._form_pickers[0]
    motion_picker.setChecked(True)

    assert panel._take is not None

    panel.recipe.setCurrentIndex(offered(panel.recipe).index("Same template"))

    assert panel._take is None
    assert motion_picker not in panel._pickers
    # and the tree still works, rather than reaching for a widget that is gone
    panel._on_tree_clicked(panel.model.index(str(DATA / "cp2k" / "energy.inp")))
    assert "energy.inp" in panel.label.text()


def test_the_tree_stays_on_the_project_whatever_folder_is_being_worked_in(
        window, folder_of):
    """
    The Analysis tab narrowing to a run folder must not strand this one.

    The tree is rooted at the project throughout, and 'Whole project' puts the
    working folder back where it started.
    """
    folder = folder_of("cp2k")
    project = window.session.projects.add("cp2k run", folder.parent)
    window.session.use(project)

    panel = inputs(window)
    window.session.use(project, folder)

    assert panel.model.rootPath() == str(folder.parent)
    assert folder.name in panel.where.text()

    panel._use_project_folder()

    assert window.session.project_dir == folder.parent
    assert "the project folder" in panel.where.text()


# --- and the same tab for another code --------------------------------------

LAMMPS_DECK = DATA / "lammps" / "lammps.in"


def open_script(window):
    if not LAMMPS_DECK.is_file():
        pytest.skip("the reference LAMMPS run is not available")
    return open_deck(window, LAMMPS_DECK)


def test_a_lammps_script_clicked_open_takes_the_tab_with_it(window):
    """
    Which code it is, is answered by what was clicked.

    A tab that had to be set to LAMMPS before a 'lammps.in' would open is a
    tab where the answer to 'why is this greyed out' is asked before it has
    been.
    """
    panel = open_script(window)

    assert panel.code.key == "lammps"
    assert panel.codes.currentText() == "LAMMPS"
    assert "lammps.in" in panel.label.text()
    assert "in.setup" in "".join(listed(panel.files))


def test_a_script_says_what_it_holds_and_what_it_is_waiting_on(window):
    """
    A LAMMPS script is templated by the '-var's its run script passes.

    So the variables panel is where somebody sees that four of them are still
    open, which is the same job the @SET panel does for a CP2K deck.
    """
    panel = open_script(window)
    said = listed(panel.variables)

    assert panel.variables_label.text() == "variables"
    assert "out_freq = 2000" in said
    assert any(line.startswith("myfile = ?") for line in said)
    assert "never set in the script" in "".join(said)


def test_the_launch_script_on_the_form_fills_those_variables_in(window):
    """
    The launcher is the other half of a templated script, and is right there.

    Four variables shown as '?' when the file that answers them is on the form
    is somebody going to look for an answer this window has already read.
    """
    panel = open_script(window)
    panel.script.setText(str(DATA / "lammps" / "lc5_run_lmp.sh"))
    said = listed(panel.variables)

    assert "myfile = system_alpha.data   (from lc5_run_lmp.sh)" in said
    assert any(line.startswith("temp = 100") for line in said)
    assert "never set in the script" not in "".join(said)

    panel.script.clear()          # and back to waiting when it is taken away

    assert any(line.startswith("myfile = ?") for line in listed(panel.variables))


def test_the_form_asks_what_the_code_it_is_on_can_answer(window):
    """
    A LAMMPS run is carried on from a whole system, so there is no frame.

    Asking which frame and then ignoring the answer would be worse than not
    asking, so the rows that do not apply are not there.
    """
    panel = open_script(window)

    assert panel.frames.isHidden()
    assert panel.written_as_label.isHidden()
    assert panel.start_label.text() == "Carry on from"
    assert panel.coord_key.placeholderText() == "read_data"

    open_deck(window)                          # back to a CP2K deck

    assert not panel.frames.isHidden()
    assert panel.start_label.text() == "Frames out of"


def test_each_code_offers_its_own_recipes(window):
    panel = open_script(window)

    assert offered(panel.recipe) == ["Same script", "Use another block"]

    open_deck(window)

    assert offered(panel.recipe) == ["Same template", "Change the run type"]


def test_a_series_over_a_script_makes_the_folders_and_writes_them(
        window, tmp_path, monkeypatch):
    """
    The whole pipeline, on the other code: vary, preview, write.

    Everything between the deck and the folder - the series box, the files
    that go in every run, the launcher - is the same work whichever code
    runs, which is the reason there is one tab and not two.
    """
    from d2d.gui import inputs_tab as module

    monkeypatch.setattr(module.QFileDialog, "getExistingDirectory",
                        lambda *a, **k: str(tmp_path))
    monkeypatch.setattr(module.QMessageBox, "information",
                        lambda *a, **k: None)

    panel = open_script(window)
    panel.script.setText(str(DATA / "lammps" / "lc5_run_lmp.sh"))
    panel.varies.setChecked(True)
    panel.vary.setPlainText("$temp = 300, 400")
    panel.preview()

    assert folders(panel) == ["01.temp300", "02.temp400"]
    assert "in.setup" in holds(panel)
    assert "lc5_run_lmp.sh" in holds(panel)

    panel.write_runs()
    made = tmp_path / "02.temp400"

    assert (made / "lammps.in").is_file()
    assert "variable temp index 400" in (made / "lammps.in").read_text()
    # the included files come across untouched, so the run folder stands alone
    assert (made / "in.setup").read_text() == \
        (DATA / "lammps" / "in.setup").read_text()


def test_a_run_started_from_a_finished_one_takes_the_system_it_wrote(
        window, tmp_path):
    """A LAMMPS data file, whole - see `inputs.lammps_continuation`."""
    panel = open_script(window)
    finished = tmp_path / "01.equilibrate"
    finished.mkdir()
    (finished / "equil_struct.data").write_text("what it wrote\n")

    panel.starts.setChecked(True)
    panel.from_run.setText(str(finished))

    assert "equil_struct.data" in panel.found.text()

    panel.preview()
    run = panel.runs[0]

    assert "equil_struct.data" in holds(panel)
    assert run.deck["read_data"] == "equil_struct.data"


def test_changing_the_code_by_hand_leaves_the_runs_alone(window, monkeypatch):
    """
    The main template goes, because it belongs to the code that reads it.

    What is not the template stays: the launch script and the series box are
    about the runs rather than about the code, and losing them to a click on
    a menu would be a poor surprise.
    """
    panel = open_deck(window)
    panel.vary.setPlainText("$X = 1, 2")
    panel.script.setText("energy.bash")
    said_yes(monkeypatch)

    panel.codes.setCurrentIndex(offered(panel.codes).index("LAMMPS"))

    assert panel.code.key == "lammps"
    assert panel.deck is None
    assert panel.vary.toPlainText() == "$X = 1, 2"
    assert panel.script.text() == "energy.bash"


def test_a_new_deck_is_made_in_whichever_code_the_menu_is_on(window):
    panel = inputs(window)
    panel.codes.setCurrentIndex(offered(panel.codes).index("LAMMPS"))
    panel.new_deck()

    assert panel.deck["units"] == "real"
    assert "read_data" in panel.text.toPlainText()


GROMACS_DECK = DATA / "gromacs" / "md.mdp"


def open_mdp(window):
    if not GROMACS_DECK.is_file():
        pytest.skip("the reference GROMACS run is not available")
    return open_deck(window, GROMACS_DECK)


def test_an_mdp_clicked_open_takes_the_tab_with_it(window):
    panel = open_mdp(window)

    assert panel.code.key == "gromacs"
    assert panel.codes.currentText() == "GROMACS"
    assert offered(panel.recipe) == ["Same parameters", "Change the integrator"]
    assert panel.summary.text().startswith("md.mdp: md,")


def test_an_mdp_names_no_system_so_the_form_does_not_ask_where(window):
    """
    grompp is told what to run on, in the launch script.

    A 'Read by' box on a form for a file that names nothing would be a box
    whose answer went nowhere, so it is not there.
    """
    panel = open_mdp(window)

    assert panel.coord_key.isHidden()
    assert panel.read_by_label.isHidden()
    assert panel.frames.isHidden()
    assert panel.start_label.text() == "Carry on from"

    open_deck(window)                          # back to a CP2K deck

    assert not panel.coord_key.isHidden()
    assert not panel.frames.isHidden()


def test_a_topology_added_brings_the_itps_it_includes(window, tmp_path):
    """
    A run folder holding the '.top' and not those is one grompp stops on.

    And it stops on it after the queue has been waited for, which is why the
    tab does this rather than leaving it to be remembered.
    """
    panel = open_mdp(window)
    (tmp_path / "topol.top").write_text(
        '#include "amber99sb.ff/forcefield.itp"\n#include "posre.itp"\n')
    (tmp_path / "posre.itp").write_text("[ position_restraints ]\n")

    panel.add_file(tmp_path / "topol.top")
    held = "".join(listed(panel.files))

    assert "topol.top" in held
    assert "posre.itp" in held
    # GROMACS' own force field lives in its share directory, wherever the run
    # happens; copying it into the folder would quietly fork it
    assert "forcefield.itp" not in held


def test_a_gromacs_run_is_carried_on_from_the_structure_and_its_checkpoint(
        window, tmp_path):
    panel = open_mdp(window)
    finished = tmp_path / "02.npt"
    finished.mkdir()
    (finished / "npt.gro").write_text("what it ended on\n")
    (finished / "npt.cpt").write_bytes(b"\x00")

    panel.starts.setChecked(True)
    panel.from_run.setText(str(finished))

    assert "npt.gro + npt.cpt" in panel.found.text()

    panel.preview()

    assert "npt.gro" in holds(panel)
    assert "npt.cpt" in holds(panel)
    # nothing is written into the .mdp, so the launcher is named as what picks
    # them up - which is the whole of what can be said
    assert any("grompp -c npt.gro" in note for note in panel.runs[0].notes)


def test_a_series_over_an_mdp_makes_the_folders_and_writes_them(
        window, tmp_path, monkeypatch):
    from d2d.gui import inputs_tab as module

    monkeypatch.setattr(module.QFileDialog, "getExistingDirectory",
                        lambda *a, **k: str(tmp_path))
    monkeypatch.setattr(module.QMessageBox, "information",
                        lambda *a, **k: None)

    panel = open_mdp(window)
    panel.varies.setChecked(True)
    panel.vary.setPlainText("ref_t = 300, 310")
    panel.preview()

    assert folders(panel) == ["01.ref_t300", "02.ref_t310"]

    panel.write_runs()
    made = tmp_path / "02.ref_t310"

    assert (made / "md.mdp").is_file()
    assert "ref_t" in (made / "md.mdp").read_text()
    assert panel.runs[1].deck["ref_t"] == "310"


def test_every_code_the_library_has_is_on_the_menu(window):
    """
    One tab, and the menu is the list of codes rather than a list here.

    Which is the test that a fourth code needs no change to the window: it
    turns up on the menu because `inputs.codes` has it.
    """
    from d2d.inputs import codes as registry

    panel = inputs(window)

    assert offered(panel.codes) == [code.label
                                    for code in registry.CODES.values()]


# --- changing a file of a preview before it is written ----------------------


def previewed(window, script=True):
    """Two runs previewed out of the reference deck, with their launcher."""
    panel = open_deck(window)
    if script:
        panel.script.setText(str(DATA / "cp2k" / "energy.bash"))
    panel.varies.setChecked(True)
    panel.vary.setPlainText("MOTION/MD/TEMPERATURE = 300, 400")
    panel.preview()
    return panel


def type_into(panel, text):
    """
    Put text in the reading panel the way a hand does.

    Not `setPlainText`, which Qt takes for loading a file rather than typing
    into one and leaves the document unmodified - and whether the document is
    modified is exactly what says a change is worth keeping.
    """
    panel.text.selectAll()
    panel.text.insertPlainText(text)


def open_made(panel, name, row=0):
    """Click one file of one previewed run, as a user would."""
    folder = panel.made.topLevelItem(row)
    for index in range(folder.childCount()):
        if folder.child(index).text(0).startswith(name):
            panel.made.setCurrentItem(folder.child(index))
            return folder.child(index)
    raise AssertionError(f"{name} is not in {holds(panel, row)}")


def write_into(panel, tmp_path, monkeypatch):
    from d2d.gui import inputs_tab as module

    monkeypatch.setattr(module.QFileDialog, "getExistingDirectory",
                        lambda *a, **k: str(tmp_path))
    monkeypatch.setattr(module.QMessageBox, "information", lambda *a, **k: None)
    panel.write_runs()


def test_a_file_on_the_disk_is_read_only_and_one_of_a_preview_is_not(window):
    panel = previewed(window)

    open_made(panel, "energy.bash")

    assert not panel.text.isReadOnly()
    assert panel.keep.isEnabled()

    # the same file, read where it really is: that one is somebody's file
    panel.files.setCurrentRow(panel.files.count() - 1)

    assert panel.text.isReadOnly()
    assert not panel.keep.isEnabled()


def test_a_launcher_changed_in_the_preview_leaves_the_original_alone(
        window, tmp_path, monkeypatch):
    script = DATA / "cp2k" / "energy.bash"
    before = script.read_text()

    panel = previewed(window)
    open_made(panel, "energy.bash")
    type_into(panel, panel.text.toPlainText().replace(
        "--partition=nodes", "--partition=debug"))
    panel.apply_edit()

    write_into(panel, tmp_path, monkeypatch)

    assert "--partition=debug" in \
        (tmp_path / "01.temperature300" / "energy.bash").read_text()
    # the run that was not changed, and the file it was all copied from
    assert "--partition=nodes" in \
        (tmp_path / "02.temperature400" / "energy.bash").read_text()
    assert script.read_text() == before


def test_a_change_to_every_run_keeps_each_its_own_job_name(
        window, tmp_path, monkeypatch):
    panel = previewed(window)
    open_made(panel, "energy.bash")
    type_into(panel, panel.text.toPlainText().replace(
        "--time=72:30:00", "--time=01:00:00"))
    panel.apply_edit_everywhere()

    write_into(panel, tmp_path, monkeypatch)

    for folder, job in (("01.temperature300", "temperature300"),
                        ("02.temperature400", "temperature400")):
        text = (tmp_path / folder / "energy.bash").read_text()
        assert "--time=01:00:00" in text
        assert f"--job-name={job}" in text


def test_a_launcher_changed_is_still_executable(window, tmp_path, monkeypatch):
    panel = previewed(window)
    open_made(panel, "energy.bash")
    type_into(panel, panel.text.toPlainText() + "\n# and one more line\n")
    panel.apply_edit_everywhere()

    write_into(panel, tmp_path, monkeypatch)

    assert os.access(tmp_path / "01.temperature300" / "energy.bash", os.X_OK)


def test_the_deck_itself_can_be_changed_in_the_preview(
        window, tmp_path, monkeypatch):
    panel = previewed(window, script=False)
    open_made(panel, "energy.inp")
    type_into(panel, panel.text.toPlainText().replace(
        "PRINT_LEVEL MEDIUM", "PRINT_LEVEL LOW"))
    panel.apply_edit_everywhere()

    write_into(panel, tmp_path, monkeypatch)

    assert "PRINT_LEVEL LOW" in \
        (tmp_path / "02.temperature400" / "energy.inp").read_text()
    assert "PRINT_LEVEL MEDIUM" in (DATA / "cp2k" / "energy.inp").read_text()


def test_a_deck_is_written_as_it_was_typed(window, tmp_path, monkeypatch):
    """
    A deck goes back through the reader on its way into the run, so what is
    written has to be what was typed - comments, blank lines and a section
    left half open in the middle of a change included.
    """
    typed = "&GLOBAL\n  PROJECT x  ! a note\n\n@SET A 1\n&END GLOBAL\n&MOTION\n"

    panel = previewed(window, script=False)
    open_made(panel, "energy.inp")
    type_into(panel, typed)
    panel.apply_edit()

    write_into(panel, tmp_path, monkeypatch)

    assert (tmp_path / "01.temperature300" / "energy.inp").read_text() == typed


def test_what_was_changed_survives_the_runs_being_worked_out_again(window):
    panel = previewed(window)
    open_made(panel, "energy.bash")
    type_into(panel, panel.text.toPlainText().replace(
        "--partition=nodes", "--partition=debug"))
    panel.apply_edit_everywhere()

    panel.preview()          # the whole plan made again from the form

    item = open_made(panel, "energy.bash", row=1)

    assert "--partition=debug" in panel.text.toPlainText()
    assert item.text(0).endswith("(edited)")


def test_leaving_a_file_that_was_typed_into_keeps_what_was_typed(window):
    panel = previewed(window)
    open_made(panel, "energy.bash")
    type_into(panel, panel.text.toPlainText().replace(
        "--partition=nodes", "--partition=debug"))

    open_made(panel, "energy.inp")          # clicked away without applying
    open_made(panel, "energy.bash")

    assert "--partition=debug" in panel.text.toPlainText()


def test_a_change_is_reverted_to_what_the_recipe_made(window):
    panel = previewed(window)
    open_made(panel, "energy.bash")
    type_into(panel, panel.text.toPlainText().replace(
        "--partition=nodes", "--partition=debug"))
    panel.apply_edit_everywhere()

    open_made(panel, "energy.bash")
    panel.revert_edit()

    assert panel.edits == {}
    assert "--partition=nodes" in panel.text.toPlainText()
    assert "(edited)" not in " ".join(holds(panel))


def test_reverting_one_run_leaves_the_change_made_to_the_others(window):
    panel = previewed(window)
    open_made(panel, "energy.bash")
    type_into(panel, panel.text.toPlainText().replace(
        "--time=72:30:00", "--time=01:00:00"))
    panel.apply_edit_everywhere()

    open_made(panel, "energy.bash", row=1)
    type_into(panel, panel.text.toPlainText().replace(
        "--nodes=1", "--nodes=2"))
    panel.apply_edit()
    panel.revert_edit()

    open_made(panel, "energy.bash", row=1)

    assert "--nodes=1" in panel.text.toPlainText()
    assert "--time=01:00:00" in panel.text.toPlainText()


def test_another_deck_opened_forgets_what_was_typed_into_the_last_one(window):
    panel = previewed(window)
    open_made(panel, "energy.bash")
    type_into(panel, "#!/bin/bash\necho nothing\n")
    panel.apply_edit_everywhere()

    open_deck(window)

    assert panel.edits == {}


def test_typing_and_writing_without_pressing_apply_writes_what_was_typed(
        window, tmp_path, monkeypatch):
    panel = previewed(window)
    open_made(panel, "energy.bash")
    type_into(panel, panel.text.toPlainText().replace(
        "--partition=nodes", "--partition=debug"))

    write_into(panel, tmp_path, monkeypatch)      # no 'Apply' in between

    assert "--partition=debug" in \
        (tmp_path / "01.temperature300" / "energy.bash").read_text()


# --- sending them to a cluster ---------------------------------------------


def written_runs(window, tmp_path, monkeypatch):
    """A deck previewed, written into tmp_path, and the tab that did it."""
    from d2d.gui import inputs_tab as module

    panel = open_deck(window)
    panel.varies.setChecked(True)
    panel.vary.setPlainText("MOTION/MD/TEMPERATURE = 300, 400")
    panel.script.setText(str(DATA / "cp2k" / "energy.bash"))
    panel.preview()

    monkeypatch.setattr(module.QFileDialog, "getExistingDirectory",
                        lambda *a, **k: str(tmp_path))
    monkeypatch.setattr(module.QMessageBox, "information", lambda *a, **k: None)
    panel.write_runs()
    return panel


def asked_to_send(panel, monkeypatch, folder=None):
    """
    Press 'Send to cluster…' with the send window replaced by what it was told.

    A folder answers the file dialog when one is given, which is how a batch
    written by an earlier session is pointed at.
    """
    from d2d.gui import inputs_tab as module

    told = {}

    class Dialog:
        def __init__(self, session, project, where, runs, script="",
                     parent=None):
            told.update(folder=Path(where), runs=list(runs), script=script)

        def exec_(self):
            return None

        def deleteLater(self):
            return None

    if folder is not None:
        monkeypatch.setattr(module.QFileDialog, "getExistingDirectory",
                            lambda *a, **k: str(folder))
    monkeypatch.setattr(module, "SendDialog", Dialog)
    panel.send_runs()
    return told


def test_a_folder_can_be_sent_before_anything_has_been_written(window):
    panel = open_deck(window)

    assert panel.send.isEnabled()


def test_what_was_written_is_what_is_offered_to_be_sent(
        window, tmp_path, monkeypatch):
    panel = written_runs(window, tmp_path, monkeypatch)
    window.session.use(window.session.projects.add("cp2k run", tmp_path))

    assert panel.written_into == tmp_path
    assert panel.written_runs == ["01.temperature300", "02.temperature400"]
    told = asked_to_send(panel, monkeypatch)
    assert told["folder"] == tmp_path
    assert told["runs"] == ["01.temperature300", "02.temperature400"]
    assert told["script"] == "energy.bash"


def test_runs_written_by_an_earlier_session_are_sent_by_pointing_at_them(
        window, tmp_path, monkeypatch):
    """Nothing written here: the folders on the disk are what is offered."""
    for name in ["02.temperature400", "01.temperature300", ".old"]:
        (tmp_path / name).mkdir()
    (tmp_path / "notes.txt").write_text("not a run")
    panel = open_deck(window)
    window.session.use(window.session.projects.add("cp2k run", tmp_path))

    told = asked_to_send(panel, monkeypatch, folder=tmp_path)

    assert told["folder"] == tmp_path
    assert told["runs"] == ["01.temperature300", "02.temperature400"]
    # what that batch was launched with is not guessed at from here
    assert told["script"] == ""


def test_a_run_folder_of_its_own_is_sent_as_itself(
        window, tmp_path, monkeypatch):
    run = tmp_path / "03.temperature500"
    run.mkdir()
    (run / "energy.inp").write_text("&GLOBAL\n&END\n")
    panel = open_deck(window)
    window.session.use(window.session.projects.add("cp2k run", tmp_path))

    told = asked_to_send(panel, monkeypatch, folder=run)

    assert told["folder"] == run
    assert told["runs"] == []


def test_a_send_asked_for_without_a_project_says_so(
        window, tmp_path, monkeypatch):
    from d2d.gui import inputs_tab as module

    panel = written_runs(window, tmp_path, monkeypatch)
    window.session.use(None)
    said = []
    monkeypatch.setattr(module.QMessageBox, "information",
                        lambda _parent, title, text, *a: said.append(title))

    panel.send_runs()

    assert said == ["Send to cluster"]


def sending(window, tmp_path, monkeypatch, sent=("energy.inp", "energy.bash"),
            yes=("Send", "Submit")):
    """
    A send window over a cluster that answers without existing.

    rsync and ssh are replaced the way `test_sync` replaces them: what is
    worth testing here is what the window does with the answer. `yes` is the
    questions it agrees to, by the title they are asked under - 'Sync it back'
    is left out, so the offer at the end is declined unless a test wants it.
    """
    from d2d.gui import send_dialog as module
    from d2d.sync.transfer import Item, Result

    panel = written_runs(window, tmp_path, monkeypatch)
    project = window.session.projects.add("cp2k run", tmp_path)
    window.session.use(project)
    window.session.projects.add_cluster("Daint", "daint")

    planned = []

    def plan(folder, cluster, remote_path, only=(), **kwargs):
        planned.append(list(only))
        return module.push.Upload(
            cluster=cluster, source=Path(folder),
            remote_path=f"/scratch/{remote_path}",
            destination=f"daint:/scratch/{remote_path}/",
            items=[Item(path=f"{name}/{file}", size=100, change=">f+++++++++")
                   for name in only for file in sent],
            folders=list(only),
        )

    def send(upload, chosen=None, on_line=None, should_stop=None):
        crossed = list(chosen if chosen is not None
                       else [item.path for item in upload.items])
        return Result(transferred=crossed, total=100 * len(crossed))

    asked = []

    def question(_parent, title, text, *args, **kwargs):
        asked.append(f"{title}: {text}")
        return module.QMessageBox.Yes if title in yes else module.QMessageBox.No

    monkeypatch.setattr(module.push, "plan", plan)
    monkeypatch.setattr(module.push, "send", send)
    monkeypatch.setattr(module.QMessageBox, "question", question)

    dialog = module.SendDialog(window.session, project, tmp_path,
                               panel.written_runs, script="energy.bash")
    dialog.remote_path.setText("co2rr/new")
    dialog.planned = planned
    dialog.asked = asked
    return dialog


def queue_answers(monkeypatch):
    """Replace the queue with one that hands out job ids, and say what it was asked."""
    from d2d.gui import send_dialog as module
    from d2d.sync.submit import Submission

    asked = []

    def submitting(cluster, remote_path, folders, script, command,
                   on_done=None, should_stop=None, **kwargs):
        asked.append((remote_path, list(folders), script, command.command))
        for index, folder in enumerate(folders):
            on_done(Submission(folder=folder, job_id=str(4823191 + index),
                               output="Submitted batch job"))

    monkeypatch.setattr(module.submit, "run", submitting)
    return asked


def until_done(dialog):
    """
    Let a run of the send window play out, step after step.

    'Send' is a check, then a send, then - when it is asked for - a submit,
    each started by the one before it landing in the window's own thread. So
    the wait is a loop: whatever is running now, and then whatever that starts.
    """
    for _ in range(20):
        if dialog.worker is not None:
            dialog.worker.wait()
        QApplication.instance().processEvents()
        if not dialog._working:
            break
    return dialog


def test_a_send_checks_first_and_says_what_went_up_run_by_run(
        window, tmp_path, monkeypatch):
    dialog = sending(window, tmp_path, monkeypatch)

    dialog.run_send()
    until_done(dialog)

    # what the check answered, under the run it belongs to
    assert dialog.tree.topLevelItemCount() == 2
    first = dialog.tree.topLevelItem(0)
    assert first.text(0) == "01.temperature300"
    assert [first.child(i).text(0) for i in range(first.childCount())] == [
        "energy.inp", "energy.bash"]
    assert dialog.sent == ["01.temperature300", "02.temperature400"]
    # and what it was told is kept, so the next batch is one button
    assert dialog.project.send["remote_path"] == "co2rr/new"
    assert dialog.project.send["script"] == "energy.bash"


def test_a_run_unticked_is_not_even_asked_about(window, tmp_path, monkeypatch):
    from PyQt5.QtCore import Qt

    dialog = sending(window, tmp_path, monkeypatch)
    dialog.tree.topLevelItem(1).setCheckState(0, Qt.Unchecked)

    assert dialog._wanted_folders() == ["01.temperature300"]

    dialog.run_send()
    until_done(dialog)

    assert dialog.planned == [["01.temperature300"]]
    assert dialog.sent == ["01.temperature300"]


def test_nothing_crosses_when_the_question_is_answered_no(
        window, tmp_path, monkeypatch):
    dialog = sending(window, tmp_path, monkeypatch, yes=())

    dialog.run_send()

    assert dialog.planned == []
    assert dialog.worker is None
    assert dialog.asked and dialog.asked[0].startswith("Send:")


def test_the_queueing_is_offered_before_anything_has_been_sent(
        window, tmp_path, monkeypatch):
    dialog = sending(window, tmp_path, monkeypatch)

    assert dialog.queueing.isEnabled()
    assert not dialog.queueing.isChecked()
    assert dialog.send.text() == "Send 2 run(s)"

    dialog.queueing.setChecked(True)

    assert dialog.send.text() == "Send and submit 2 run(s)"


def test_send_and_submit_are_one_press(window, tmp_path, monkeypatch):
    dialog = sending(window, tmp_path, monkeypatch)
    asked = queue_answers(monkeypatch)
    dialog.queueing.setChecked(True)

    dialog.run_send()
    until_done(dialog)

    assert asked == [("/scratch/co2rr/new",
                      ["01.temperature300", "02.temperature400"],
                      "energy.bash", "sbatch")]
    # the one question covered both halves of it
    assert len([one for one in dialog.asked if one.startswith("Send:")]) == 1
    assert "sbatch energy.bash" in dialog.asked[0]
    assert [job["jobid"] for job in dialog.project.jobs] == ["4823191", "4823192"]
    assert all(job["status"] == "queued" for job in dialog.project.jobs)
    assert "job 4823191" in listed(dialog.submitted)[0]


def test_a_send_that_cannot_be_queued_says_so_before_it_sends(
        window, tmp_path, monkeypatch):
    from d2d.gui import send_dialog as module

    dialog = sending(window, tmp_path, monkeypatch)
    said = []
    monkeypatch.setattr(module.QMessageBox, "information",
                        lambda _p, title, text, *a, **k: said.append(text))
    dialog.queueing.setChecked(True)
    dialog.script.setText("")

    dialog.run_send()

    assert dialog.planned == []
    assert said and "launch script" in said[0]


def test_runs_already_out_there_can_be_queued_without_being_sent_again(
        window, tmp_path, monkeypatch):
    dialog = sending(window, tmp_path, monkeypatch)
    asked = queue_answers(monkeypatch)
    dialog.queueing.setChecked(True)

    dialog.run_submit()
    until_done(dialog)

    assert dialog.planned == []          # nothing was sent
    assert asked == [("co2rr/new",
                      ["01.temperature300", "02.temperature400"],
                      "energy.bash", "sbatch")]
    assert [job["jobid"] for job in dialog.project.jobs] == ["4823191", "4823192"]


def test_a_submit_command_added_is_offered_the_next_time(window, tmp_path):
    from d2d.gui.send_dialog import CommandsDialog

    projects = window.session.projects
    dialog = CommandsDialog(projects)
    dialog._add()
    projects.commands[-1].name = "Ours"
    projects.commands[-1].command = "submit-job"
    projects.save()

    from d2d.projects import Projects
    again = Projects(projects.registry)

    assert "submit-job" in [command.command for command in again.commands]


# --- walking the cluster's folders ------------------------------------------

# what a machine would answer, folder by folder: (the folders in it, the files)
OUT_THERE = {
    "/scratch": (["me"], []),
    "/scratch/me": (["co2rr", ".trash"], []),
    "/scratch/me/co2rr": (["prod", "nvt"], ["notes.txt"]),
    "/scratch/me/co2rr/prod": ([], ["OUTCAR", "vasprun.xml"]),
    "/scratch/me/co2rr/nvt": ([], []),
    "/scratch/me/.trash": ([], []),
}


def settled(dialog):
    """Let the browser finish reading whatever it has been asked to read."""
    for _ in range(20):
        if dialog.worker is not None:
            dialog.worker.wait()
        QApplication.instance().processEvents()
        if dialog.worker is None and not dialog.queue:
            break
    return dialog


def row(item, name):
    """One row under another, by what it says."""
    for index in range(item.childCount()):
        if item.child(index).text(0) == name:
            return item.child(index)
    raise AssertionError(f"nothing called {name} under {item.text(0)}")


def rows(item):
    return [item.child(index).text(0) for index in range(item.childCount())]


def browsing(window, monkeypatch, start=""):
    """
    The folder browser over a cluster that answers out of `OUT_THERE`.

    ssh is replaced the way `test_sync` replaces it: what is worth testing
    here is what the window does with an answer, and how few answers it asks
    for. The folders are a copy, so a test may make one.
    """
    from d2d.gui import browse_dialog as module
    from d2d.sync import Cluster, Listing, SyncError

    out_there = {path: (list(folders), list(files))
                 for path, (folders, files) in OUT_THERE.items()}
    asked = []

    def listing(cluster, path="", expand=False, timeout=0):
        asked.append(path)
        where = (path or "").rstrip("/") or "/"
        if where not in out_there:
            raise SyncError(f"there is no {where} on daint.")
        folders, files = out_there[where]
        return Listing(path=where, folders=sorted(folders, key=str.lower),
                       files=sorted(files, key=str.lower))

    monkeypatch.setattr(module.browse, "listing", listing)

    dialog = module.BrowseDialog(
        Cluster(name="Daint", host="daint", root="/scratch/me"), start)
    dialog.asked = asked
    dialog.out_there = out_there
    return settled(dialog)


def test_the_browser_opens_where_the_box_already_points(window, monkeypatch):
    dialog = browsing(window, monkeypatch, start="co2rr")

    root = dialog.tree.topLevelItem(0)
    assert root.text(0) == "/scratch/me/co2rr"
    assert rows(root) == ["nvt", "prod", "1 file(s)"]
    assert dialog.asked == ["/scratch/me/co2rr"]


def test_a_folder_is_read_when_it_is_opened_and_not_before(window, monkeypatch):
    """A hundred thousand files under scratch cost one listing, not a walk."""
    dialog = browsing(window, monkeypatch)

    # the root as the cluster's own root and nothing under it yet
    assert dialog.asked == ["/scratch/me/"]

    co2rr = row(dialog.tree.topLevelItem(0), "co2rr")
    co2rr.setExpanded(True)
    settled(dialog)

    assert dialog.asked == ["/scratch/me/", "/scratch/me/co2rr"]
    assert rows(co2rr) == ["nvt", "prod", "1 file(s)"]

    co2rr.setExpanded(False)
    co2rr.setExpanded(True)
    settled(dialog)

    assert dialog.asked == ["/scratch/me/", "/scratch/me/co2rr"]   # not again


def test_a_folder_walked_to_comes_back_as_it_would_be_typed(window, monkeypatch):
    """Under the cluster's root, so a root corrected later corrects this too."""
    dialog = browsing(window, monkeypatch)
    co2rr = row(dialog.tree.topLevelItem(0), "co2rr")
    co2rr.setExpanded(True)
    settled(dialog)

    dialog.tree.setCurrentItem(row(co2rr, "prod"))
    dialog._choose()

    assert dialog.chosen == "co2rr/prod"


def test_a_folder_above_the_root_comes_back_whole(window, monkeypatch):
    dialog = browsing(window, monkeypatch)

    dialog._up()
    settled(dialog)

    root = dialog.tree.topLevelItem(0)
    assert root.text(0) == "/scratch"
    dialog.tree.setCurrentItem(row(root, "me"))
    dialog._choose()
    assert dialog.chosen == "/scratch/me"


def test_only_a_folder_can_be_chosen(window, monkeypatch):
    """What is in one is said as a count: none of it is a path to sync from."""
    dialog = browsing(window, monkeypatch, start="co2rr")
    root = dialog.tree.topLevelItem(0)

    dialog.tree.setCurrentItem(row(root, "1 file(s)"))

    assert not dialog.choose.isEnabled()
    assert row(root, "1 file(s)").toolTip(0) == "notes.txt"


def test_dotted_folders_are_out_of_the_way_until_they_are_asked_for(
        window, monkeypatch):
    dialog = browsing(window, monkeypatch)
    root = dialog.tree.topLevelItem(0)

    assert row(root, ".trash").isHidden()

    dialog.hidden.setChecked(True)

    assert not row(root, ".trash").isHidden()


def test_a_folder_that_cannot_be_read_says_so_where_it_was_opened(
        window, monkeypatch):
    dialog = browsing(window, monkeypatch)
    dialog.out_there["/scratch/me"][0].append("locked")
    dialog._go("/scratch/me", expand=False, typed="")
    settled(dialog)

    locked = row(dialog.tree.topLevelItem(0), "locked")
    locked.setExpanded(True)
    settled(dialog)

    assert "no /scratch/me/locked" in rows(locked)[0]
    # and it is read again the next time it is opened
    dialog.out_there["/scratch/me/locked"] = ([], [])
    locked.setExpanded(False)
    locked.setExpanded(True)
    settled(dialog)
    assert rows(locked) == ["empty"]


def test_a_folder_that_is_not_there_yet_can_be_made_from_in_here(
        window, monkeypatch):
    """Where runs go is as often as not a folder nobody has made yet."""
    from d2d.gui import browse_dialog as module

    dialog = browsing(window, monkeypatch, start="co2rr")
    made = []

    def make(cluster, path, name, timeout=30.0):
        made.append((path, name))
        where = f"{path}/{name}"
        dialog.out_there[path][0].append(name)
        dialog.out_there[where] = ([], [])
        return where

    monkeypatch.setattr(module.browse, "make", make)
    monkeypatch.setattr(module.QInputDialog, "getText",
                        lambda *a, **k: ("2026", True))

    dialog._new()
    settled(dialog)

    assert made == [("/scratch/me/co2rr", "2026")]
    root = dialog.tree.topLevelItem(0)
    assert "2026" in rows(root)
    # and it is the one selected, so 'Choose' is the next press
    dialog._choose()
    assert dialog.chosen == "co2rr/2026"


def test_a_send_takes_the_folder_that_was_browsed_to(
        window, tmp_path, monkeypatch):
    from d2d.gui import send_dialog as module

    dialog = sending(window, tmp_path, monkeypatch)
    started = []

    def choose_folder(cluster, start="", parent=None):
        started.append((cluster.host, start))
        return "co2rr/2026"

    monkeypatch.setattr(module, "choose_folder", choose_folder)
    dialog._browse_there()

    # it opens where the box already points, and answers into it
    assert started == [("daint", "co2rr/new")]
    assert dialog.remote_path.text() == "co2rr/2026"


def test_the_cluster_browser_starts_from_the_same_places_a_file_dialog_does(
        window, monkeypatch):
    """Down the left, as the local browse has them: the root, home, the top."""
    dialog = browsing(window, monkeypatch, start="co2rr")

    assert [dialog.places.item(index).text()
            for index in range(dialog.places.count())] \
        == ["Daint", "login folder", "the machine", "co2rr"]

    dialog.places.itemClicked.emit(dialog.places.item(0))    # the cluster's root
    settled(dialog)

    assert dialog.tree.topLevelItem(0).text(0) == "/scratch/me"
    # and what is walked to from there is still written under the root
    dialog.tree.setCurrentItem(row(dialog.tree.topLevelItem(0), "co2rr"))
    dialog._choose()
    assert dialog.chosen == "co2rr"


def test_what_choose_hands_back_stands_in_a_box_and_can_be_typed_over(
        window, monkeypatch):
    """The file dialog's file name box, over a machine that is not this one."""
    dialog = browsing(window, monkeypatch, start="co2rr")
    co2rr = dialog.tree.topLevelItem(0)

    dialog.tree.setCurrentItem(row(co2rr, "prod"))
    assert dialog.gives.text() == "co2rr/prod"
    assert dialog.choose.isEnabled()

    dialog.gives.clear()
    assert not dialog.choose.isEnabled(), "an empty box chooses nothing"

    dialog.gives.setText("co2rr/nvt")
    dialog._choose()

    assert dialog.chosen == "co2rr/nvt"


def test_a_sync_folder_takes_the_folder_that_was_browsed_to(
        window, tmp_path, monkeypatch):
    from d2d.gui import browse_dialog as module
    from d2d.gui.sync_dialog import RemoteDialog
    from d2d.sync import Remote

    projects = window.session.projects
    projects.add_cluster("Daint", "daint")
    project = projects.add("co2rr", tmp_path)
    dialog = RemoteDialog(projects, project,
                          Remote(cluster=projects.clusters[0].id))

    monkeypatch.setattr(module, "choose_folder",
                        lambda cluster, start="", parent=None: "co2rr/prod")
    dialog._browse_there()

    assert dialog.remote_path.text() == "co2rr/prod"


def test_the_local_browse_opens_where_the_box_already_points(
        window, tmp_path, monkeypatch):
    """And at the project when the box is empty, as it always did."""
    from d2d.gui import sync_dialog as module
    from d2d.sync import Remote

    projects = window.session.projects
    projects.add_cluster("Daint", "daint")
    project = projects.add("co2rr", tmp_path)
    (tmp_path / "prod").mkdir()
    dialog = module.RemoteDialog(
        projects, project, Remote(cluster=projects.clusters[0].id))

    opened = []
    monkeypatch.setattr(module.QFileDialog, "getExistingDirectory",
                        lambda *args: opened.append(args[2]) or "")

    dialog._browse()                                # nothing typed yet
    dialog.local_path.setText("prod")               # read against the project
    dialog._browse()
    dialog.local_path.setText("prod/not-made-yet")  # the nearest folder there
    dialog._browse()
    dialog.local_path.setText(str(tmp_path))        # an absolute one, as it is
    dialog._browse()

    assert opened == [str(tmp_path), str(tmp_path / "prod"),
                      str(tmp_path / "prod"), str(tmp_path)]
    dialog.deleteLater()


def test_a_cluster_folder_is_copied_with_its_rules_and_then_changed(
        window, tmp_path, monkeypatch):
    """The folder beside one already set up: copied, then what differs typed."""
    from d2d.gui import sync_dialog as module
    from d2d.sync import Remote, Rules

    projects = window.session.projects
    projects.add_cluster("Daint", "daint")
    project = projects.add("co2rr", tmp_path)
    project.remotes.append(Remote(
        cluster=projects.clusters[0].id, remote_path="co2rr/prod",
        local_path="prod", rules=Rules(exclude=["*.trr"], max_size="500M")))
    dialog = module.SyncDialog(window.session, project)

    def change(self):
        assert self.copied, "the window should say it is a copy"
        assert self.exclude.text() == "*.trr", "the rules come with it"
        self.remote_path.setText("co2rr/nvt")
        self.local_path.setText("nvt")
        self._save()
        return 1

    monkeypatch.setattr(module.RemoteDialog, "exec_", change)
    dialog._copy_folder(project.remotes[0])

    first, copy = project.remotes                   # and it sits beside its source
    assert (copy.remote_path, copy.local_path) == ("co2rr/nvt", "nvt")
    assert copy.rules.exclude == ["*.trr"] and copy.rules.max_size == "500M"
    assert copy.cluster == first.cluster and copy.id != first.id
    assert first.remote_path == "co2rr/prod", "the one copied is left alone"

    again = Projects(projects.registry).projects[0]
    assert [remote.remote_path for remote in again.remotes] \
        == ["co2rr/prod", "co2rr/nvt"]
    dialog.deleteLater()


def test_a_copy_that_is_cancelled_adds_nothing(window, tmp_path, monkeypatch):
    from d2d.gui import sync_dialog as module
    from d2d.sync import Remote

    projects = window.session.projects
    projects.add_cluster("Daint", "daint")
    project = projects.add("co2rr", tmp_path)
    project.remotes.append(Remote(cluster=projects.clusters[0].id,
                                  remote_path="co2rr/prod"))
    dialog = module.SyncDialog(window.session, project)

    monkeypatch.setattr(module.RemoteDialog, "exec_", lambda self: 0)
    dialog._copy_folder(project.remotes[0])

    assert len(project.remotes) == 1
    dialog.deleteLater()


def test_enter_in_the_address_goes_there_rather_than_closing_the_window(
        window, monkeypatch):
    """The one key that would otherwise hand back whatever was selected."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest

    dialog = browsing(window, monkeypatch, start="co2rr")
    dialog.where.setText("/scratch/me/co2rr/prod")

    QTest.keyClick(dialog.where, Qt.Key_Return)
    settled(dialog)

    assert dialog.chosen is None
    assert not dialog.isHidden() or dialog.result() == 0
    assert dialog.tree.topLevelItem(0).text(0) == "/scratch/me/co2rr/prod"


# --- the framework view, which needs no reference data ----------------------


def test_the_3d_panel_draws_the_framework_of_an_npt_run(qt_app):
    """Every new control reaches the page: polyhedra, hidden atoms, the box."""
    import json
    import re
    from types import SimpleNamespace

    import numpy as np

    from d2d.core.structure import Structure
    from d2d.core.trajectory import Trajectory
    from d2d.gui.analyses import Molecule3DPlotting, draw_molecule

    def frame(a):
        species, positions = [], []
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    o = np.array([i, j, k]) * a
                    species += ["Pb", "Cs", "I", "I", "I"]
                    positions += [o, o + a / 2, o + [a / 2, 0, 0],
                                  o + [0, a / 2, 0], o + [0, 0, a / 2]]
        return Structure(species=species, positions=np.array(positions) % (2 * a),
                         cell=np.eye(3) * 2 * a, pbc=True)

    run = SimpleNamespace(data=Trajectory([frame(6.3 + 0.1 * t) for t in range(5)]),
                          name="npt")
    panel = Molecule3DPlotting()
    panel.refresh(run)
    assert "Pb" in panel.centers.placeholderText()
    assert "I" in panel.vertices.placeholderText()

    panel.polyhedra.setChecked(True)
    panel.hide.setText("Cs")
    panel.opacity.setValue(0.3)
    panel.interval.setValue(60)

    outcome = draw_molecule(None, {"trajectory": run},
                            dict(panel.values(), frame=0))
    data = json.loads(re.search(r"const DATA = (\{.*\});", outcome.html).group(1))

    assert len(data["polyhedra"]) == len(data["frame_lines"]) == 5
    assert data["polyhedra_style"]["opacity"] == 0.3
    assert data["interval"] == 60
    assert data["groups"][-1]["style"] == {}            # the Cs are hidden
    assert "8 polyhedra" in outcome.summary and "6-fold" in outcome.summary


def _flat_pdb_run():
    """A .pdb run as an MD code writes it: the B-factor column all 0.00."""
    from types import SimpleNamespace

    import numpy as np

    from d2d.core.structure import Structure
    from d2d.core.trajectory import Trajectory

    frames = []
    for t in range(3):
        frames.append(Structure(
            species=["Pb", "I", "I"],
            positions=[[0, 0, 0], [3.1 + 0.01 * t, 0, 0], [0, 3.1, 0]],
            arrays={"temperature_factor": np.zeros(3),
                    "charge": np.array([0.8, -0.4, -0.4])},
        ))
    return SimpleNamespace(data=Trajectory(frames), name="npt.pdb")


def test_a_b_factor_left_at_zero_is_said_rather_than_drawn_blank(qt_app):
    from PyQt5.QtCore import Qt

    from d2d.gui.analyses import Molecule3DPlotting, draw_molecule

    run = _flat_pdb_run()
    panel = Molecule3DPlotting()
    panel.refresh(run)
    row = panel.color_by.findText("temperature_factor")
    assert "every atom" in panel.color_by.itemData(row, Qt.ToolTipRole)
    assert panel.color_by.itemData(panel.color_by.findText("charge"),
                                   Qt.ToolTipRole) is None

    panel.color_by.setCurrentText("temperature_factor")
    outcome = draw_molecule(None, {"trajectory": run},
                            dict(panel.values(), frame=0))
    assert "0 on every atom in every frame" in outcome.summary
    assert "nothing to colour" in outcome.html          # the legend says it too


def test_the_controls_take_the_height_of_the_analysis_shown(window):
    from d2d.gui.analysis_tab import AnalysisPanel

    panel = window.findChildren(AnalysisPanel)[0]
    kinds = [panel.kind.itemData(i) for i in range(panel.kind.count())]

    panel.kind.setCurrentIndex(kinds.index("molecule3d"))
    tall = panel.plotting.sizeHint().height()
    panel.kind.setCurrentIndex(kinds.index("equilibration"))
    short = panel.plotting.sizeHint().height()
    # the 3D view's tabs no longer make every other analysis as tall
    assert short < tall


def test_every_panel_can_be_run_at_once(window, monkeypatch):
    from d2d.gui.analysis_tab import AnalysisTab

    tab = window.findChild(AnalysisTab)
    tab.add_panel()
    ran = []
    for index in tab.shown:
        monkeypatch.setattr(tab.panels[index], "run",
                            lambda index=index: ran.append(index))
    tab.run_all.click()
    assert ran == tab.shown == [0, 1]


def test_the_window_says_which_project_it_is_on(window):
    assert window.windowTitle().startswith("drag-and-dropper")


def test_a_figure_is_saved_with_the_code_that_makes_it_again(window, tmp_path,
                                                             monkeypatch):
    """Run, tick the option, save: the folder beside it redraws the figure."""
    import math
    import subprocess
    import sys

    import numpy as np
    from matplotlib.image import imread
    from PyQt5.QtWidgets import QFileDialog

    rng = np.random.default_rng(1)
    ener = tmp_path / "npt-1.ener"
    rows = ["# Step Time[fs] Kin.[a.u.] Temp[K] Pot.[a.u.] Cons Qty[a.u.] UsedTime[s]"]
    for i in range(200):
        t = 300 + 30 * math.exp(-i / 30) + rng.normal(0, 4)
        rows.append(f"{i} {i * 0.5} {0.01 + 1e-4 * t} {t} "
                    f"{-100 + 1e-3 * rng.normal()} -99.5 0.1")
    ener.write_text("\n".join(rows) + "\n")
    window.session.load("npt-1", "cp2k", "thermodynamics", {"ener": ener})

    panel = panel_of(window, "Check equilibration")
    choose(panel, "npt-1")
    panel.run()
    assert panel.recipe is not None and panel.recipe[0] == "equilibration"

    figure = tmp_path / "out" / "fig2.png"
    figure.parent.mkdir()
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(figure), "")))
    panel.dpi.setValue(100)
    panel.with_code.setChecked(True)
    panel.save()

    script = tmp_path / "out" / "fig2_reproduce" / "reproduce.py"
    assert figure.is_file() and script.is_file()
    done = subprocess.run([sys.executable, "-I", str(script)],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    again = imread(script.parent / "fig2_reproduced.png")
    original = imread(figure)
    assert again.shape == original.shape
    # the window's canvas and a script's figure lay out the same; allow for
    # a stray antialiased pixel all the same
    assert np.mean(np.abs(again - original) > 0.05) < 0.002


def test_a_long_run_can_be_read_one_frame_in_n(window, tmp_path):
    a = 6.0
    path = tmp_path / "long.xyz"
    path.write_text("".join(
        f"2\nLattice=\"{a} 0 0 0 {a} 0 0 0 {a}\" time={t}\nPb 0 0 0\nI {a / 2} 0 0\n"
        for t in range(50)))
    dialog = left(window).by_hand()
    dialog.prefill("xyz", "trajectory", {"xyz": path})
    assert dialog.frames.isVisibleTo(dialog)
    dialog.every.setValue(10)
    dialog.last_frame.setText("40")
    dialog.load()

    run = dialog.loaded
    assert len(run.data) == 4                       # 0, 10, 20, 30
    assert run.name == "long (every 10)"
    assert run.options["step"] == 10 and run.options["stop"] == 40
    assert "frames     : stop 40, step 10" in run.describe()


def test_frames_that_are_not_numbers_are_said(window, tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QMessageBox

    said = []
    monkeypatch.setattr(QMessageBox, "critical",
                        staticmethod(lambda *a: said.append(a[2])))
    path = tmp_path / "one.xyz"
    path.write_text("1\n\nPb 0 0 0\n")
    dialog = left(window).by_hand()
    dialog.prefill("xyz", "trajectory", {"xyz": path})
    dialog.first_frame.setText("ten")
    dialog.load()
    assert dialog.loaded is None and "whole number" in said[0]


def _tilted_run(frames=4):
    """An a0a0c- CsPbI3 run, 6 degrees about c, a little noise per frame."""
    from types import SimpleNamespace

    import numpy as np

    from d2d.core.structure import Structure
    from d2d.core.trajectory import Trajectory

    a, t, rng = 6.3, np.tan(np.radians(6.0)), np.random.default_rng(0)
    species, positions = [], []
    for i in range(2):
        for j in range(2):
            for k in range(2):
                c, s = np.array([i, j, k]) * a, (-1) ** (i + j + k)
                species += ["Pb", "I", "I", "I", "Cs"]
                positions += [c, c + [a / 2, s * a / 2 * t, 0],
                              c + [-s * a / 2 * t, a / 2, 0], c + [0, 0, a / 2],
                              c + a / 2]
    positions = np.array(positions) % (2 * a)
    run = Trajectory([Structure(
        species=species, cell=np.eye(3) * 2 * a, pbc=True, info={"time": 5.0 * f},
        positions=positions + rng.normal(0, 0.02, positions.shape))
        for f in range(frames)])
    return SimpleNamespace(data=run, name="tilted", structure="trajectory")


def test_the_framework_analysis_reports_the_tilt(qt_app):
    from d2d.gui.analyses import (
        FrameworkPlotting,
        FrameworkProcessing,
        draw_framework,
    )
    from matplotlib.figure import Figure

    run = _tilted_run()
    processing, plotting = FrameworkProcessing(), FrameworkPlotting()
    processing.refresh(run)
    assert "Pb" in processing.centers.placeholderText()
    for kind in ("series", "distribution", "equilibration"):
        plotting.kind.setCurrentText(kind)
        figure = Figure()
        outcome = draw_framework(figure, {"trajectory": run},
                                 dict(processing.values(), **plotting.values()))
        assert figure.axes, kind
    assert "3D" in outcome.summary and "tilt" in outcome.summary
    assert "verdict" in outcome.summary


def test_the_3d_view_paints_the_octahedra_and_follows_a_descriptor(qt_app):
    import json
    import re

    from d2d.gui.analyses import Molecule3DPlotting, draw_molecule

    run = _tilted_run()
    panel = Molecule3DPlotting()
    panel.refresh(run)
    panel.polyhedra.setChecked(True)
    panel.poly_paint.setCurrentIndex(panel.poly_paint.findData("tilt_angle"))
    panel.side_plot.setCurrentText("framework descriptor")
    assert not panel.side_descriptor.isHidden()          # on its tab
    panel.side_descriptor.setCurrentIndex(panel.side_descriptor.findData("tilt_c"))
    outcome = draw_molecule(None, {"trajectory": run}, dict(panel.values(), frame=0))
    data = json.loads(re.search(r"const DATA = (\{.*\});", outcome.html).group(1))
    assert all("c" in mesh for mesh in data["polyhedra"][0])
    assert data["side_plot"].startswith("data:image/png")
    assert "polyhedra: tilt" in outcome.html


def test_the_volume_side_plot_draws(qt_app):
    from d2d.gui.analyses import Molecule3DPlotting, draw_molecule

    run = _tilted_run()
    panel = Molecule3DPlotting()
    panel.refresh(run)
    panel.side_plot.setCurrentText("average volume")
    outcome = draw_molecule(None, {"trajectory": run}, dict(panel.values(), frame=0))
    assert "data:image/png" in outcome.html


def test_the_dynamics_analyses_draw_from_their_panels(qt_app):
    from types import SimpleNamespace

    import numpy as np
    from matplotlib.figure import Figure

    from d2d.core.structure import Structure
    from d2d.core.trajectory import Trajectory
    from d2d.gui.analyses import (
        DynamicsProcessing,
        MsdPlotting,
        OrientationPlotting,
        RdfPlotting,
        RdfProcessing,
        draw_msd,
        draw_orientation,
        draw_rdf,
    )

    rng = np.random.default_rng(0)
    frames, x = [], rng.random((4, 3)) * 12
    for t in range(60):
        x = x + rng.normal(0, 0.05, x.shape)
        carbon = x[3]                         # the C, with its N beside it
        positions = np.vstack([x, carbon + [1.47, 0.1 * np.sin(t / 5), 0]]) % 12
        frames.append(Structure(species=["I", "I", "Pb", "C", "N"],
                                positions=positions, cell=np.eye(3) * 12, pbc=True,
                                info={"time": float(t)}))
    run = SimpleNamespace(data=Trajectory(frames), name="md", structure="trajectory")

    for draw, processing, plotting, words in (
        (draw_msd, DynamicsProcessing(), MsdPlotting(), "D(all)"),
        (draw_rdf, RdfProcessing(), RdfPlotting(), "g_PbI"),
        (draw_orientation, DynamicsProcessing(), OrientationPlotting(), "tau1"),
    ):
        figure = Figure()
        outcome = draw(figure, {"trajectory": run},
                       dict(processing.values(), **plotting.values()))
        assert figure.axes and words in outcome.summary


def test_a_series_is_read_from_its_folders_and_drawn_against_them(window, tmp_path,
                                                                  monkeypatch):
    """The Inputs tab's tree of runs, read in one go, values against T."""
    import subprocess
    import sys

    import numpy as np
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QFileDialog

    rng = np.random.default_rng(0)
    root = tmp_path / "ladder"
    for i, temperature in enumerate((250, 300, 350, 400, 450), 1):
        folder = root / f"{i:02d}.temperature{temperature}"
        folder.mkdir(parents=True)
        rows = ["# Step Time[fs] Kin.[a.u.] Temp[K] Pot.[a.u.] Cons Qty[a.u.] UsedTime[s]"]
        for step in range(120):
            t = temperature + rng.normal(0, 3)
            rows.append(f"{step} {step * 0.5} 0.01 {t} {-100 + 1e-4 * temperature} -99 0.1")
        (folder / "npt-1.ener").write_text("\n".join(rows) + "\n")

    window.session.project_dir = root
    panel = panel_of(window, "Series of runs (trend, convergence)")
    panel.source._read_below(0, panel.analysis.structures[0])
    listed = panel.source.lists[0]
    assert listed.count() == 5
    assert all(listed.item(r).checkState() == Qt.Checked for r in range(5))

    processing = panel.processing.currentWidget()
    panel.refresh_options()
    assert "temperature=300" in processing.table.toPlainText()
    processing.quantity.setCurrentText("temperature")
    panel.run()
    assert panel.outcome is not None, "the series did not run"
    assert "temperature against temperature, 5 runs" in panel.summary.toPlainText()

    figure = tmp_path / "out" / "ladder.png"
    figure.parent.mkdir()
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(figure), "")))
    panel.with_code.setChecked(True)
    panel.save()
    script = figure.parent / "ladder_reproduce" / "reproduce.py"
    done = subprocess.run([sys.executable, "-I", str(script)],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert "5 runs" in done.stdout


def test_a_figure_saved_for_a_journal_is_its_column_wide(window, tmp_path,
                                                         monkeypatch):
    import subprocess
    import sys

    import numpy as np
    from matplotlib.image import imread
    from PyQt5.QtWidgets import QFileDialog

    rows = ["# Step Time[fs] Kin.[a.u.] Temp[K] Pot.[a.u.] Cons Qty[a.u.] UsedTime[s]"]
    rows += [f"{i} {i * 0.5} 0.01 {300 + np.sin(i / 5)} -100 -99 0.1" for i in range(80)]
    ener = tmp_path / "md-1.ener"
    ener.write_text("\n".join(rows) + "\n")
    window.session.load("md-1", "cp2k", "thermodynamics", {"ener": ener})
    panel = panel_of(window, "Check equilibration")
    choose(panel, "md-1")
    panel.run()

    figure = tmp_path / "out" / "acs.png"
    figure.parent.mkdir()
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(figure), "")))
    panel.preset.setCurrentText("ACS single column")
    panel.aspect.setValue(1.0)
    panel.dpi.setValue(200)
    panel.with_code.setChecked(True)
    panel.save()
    height, width = imread(figure).shape[:2]
    assert (width, height) == (650, 650)          # 3.25 in at 200 dpi, exactly

    script = figure.parent / "acs_reproduce" / "reproduce.py"
    assert "preset='ACS single column'" in script.read_text()
    done = subprocess.run([sys.executable, "-I", str(script)],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    again = imread(script.parent / "acs_reproduced.png")
    assert again.shape == imread(figure).shape
