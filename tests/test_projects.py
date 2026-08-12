"""
Tests for the project registry.

What a project is worth testing for is that it is still there tomorrow: the
list survives, the metadata travels with the folder, and a folder worked on
somewhere else is the one that wins. Nothing here needs Qt - the registry is
the library's, and the window only reads it.
"""
import json

import pytest

from d2d.projects import META, Project, Projects


@pytest.fixture
def projects(tmp_path):
    return Projects(tmp_path / "projects.json")


def test_a_project_is_written_and_read_back(projects, tmp_path):
    project = projects.add("CO2 reduction", tmp_path / "runs")
    project.next_action = "re-run the stalled surfaces"
    project.status = "Running"
    projects.save_one(project)

    again = Projects(projects.registry)

    assert len(again) == 1
    assert again.projects[0].name == "CO2 reduction"
    assert again.projects[0].next_action == "re-run the stalled surfaces"
    assert again.projects[0].path == tmp_path / "runs"


def test_the_metadata_lands_in_the_project_folder_too(projects, tmp_path):
    """So that a folder copied somewhere else arrives with its log."""
    folder = tmp_path / "runs"
    folder.mkdir()

    project = projects.add("npt", folder)
    project.log("box still relaxing")
    projects.save_one(project)

    written = json.loads((folder / ".d2d" / META).read_text())

    assert written["name"] == "npt"
    assert written["notes"][0]["text"] == "box still relaxing"
    assert "path" not in written, "the folder knows where it is"


def test_the_folder_copy_wins_when_it_is_newer(projects, tmp_path):
    """A project worked on elsewhere: the folder is where that work landed."""
    folder = tmp_path / "runs"
    folder.mkdir()
    project = projects.add("npt", folder)

    record = json.loads((folder / ".d2d" / META).read_text())
    record["next"] = "written by the other machine"
    record["updated"] = project.updated + 10_000
    (folder / ".d2d" / META).write_text(json.dumps(record))

    again = Projects(projects.registry)

    assert again.projects[0].next_action == "written by the other machine"
    assert again.projects[0].path == folder, "and it is still that folder"


def test_the_central_copy_wins_when_the_folder_is_behind(projects, tmp_path):
    folder = tmp_path / "runs"
    folder.mkdir()
    project = projects.add("npt", folder)

    record = json.loads((folder / ".d2d" / META).read_text())
    record["next"] = "stale"
    record["updated"] = project.updated - 10_000
    (folder / ".d2d" / META).write_text(json.dumps(record))

    assert Projects(projects.registry).projects[0].next_action == ""


def test_a_project_without_a_folder_is_kept_centrally(projects):
    """One imported from the page, or one whose data sits on a cluster."""
    project = projects.add("on the cluster")
    project.data = "HPC:/scratch/$USER/thing"
    projects.save_one(project)

    again = Projects(projects.registry)

    assert again.projects[0].path is None
    assert again.projects[0].data == "HPC:/scratch/$USER/thing"


def test_removing_a_project_leaves_its_folder_alone(projects, tmp_path):
    folder = tmp_path / "runs"
    folder.mkdir()
    (folder / "run-1.ener").write_text("something")
    project = projects.add("npt", folder)

    projects.remove(project)

    assert len(Projects(projects.registry)) == 0
    assert (folder / "run-1.ener").exists()
    assert (folder / ".d2d" / META).exists(), "what it said about itself stays"


def test_a_folder_is_matched_to_the_project_it_belongs_to(projects, tmp_path):
    outer = projects.add("outer", tmp_path)
    inner = projects.add("inner", tmp_path / "runs" / "npt")

    assert projects.by_path(tmp_path / "other") is outer
    assert projects.by_path(tmp_path / "runs" / "npt" / "01") is inner
    assert projects.by_path("/nowhere/at/all") is None


def test_the_deck_is_exported_and_read_back(projects, tmp_path):
    """The file is the Lab Deck page's own, key for key."""
    project = projects.add("npt", tmp_path)
    project.jobs.append({"id": "a", "desc": "relax", "machine": "HPC",
                         "jobid": "1842771", "status": "running"})
    project.todos.append({"id": "b", "text": "check k-points", "done": False})
    projects.save_one(project)

    written = tmp_path / "deck.json"
    written.write_text(json.dumps(projects.export()))

    empty = Projects(tmp_path / "other.json")
    count = empty.import_from(written)

    assert count == 1
    assert empty.projects[0].jobs[0]["jobid"] == "1842771"
    assert empty.projects[0].todos[0]["text"] == "check k-points"


def test_a_file_that_is_not_a_deck_is_refused(projects, tmp_path):
    written = tmp_path / "something.json"
    written.write_text(json.dumps({"hello": 1}))

    with pytest.raises(ValueError, match="no 'projects'"):
        projects.import_from(written)


def test_a_page_export_with_no_paths_is_read(projects, tmp_path):
    """What the page writes has no folders in it; that is not an error."""
    written = tmp_path / "labdeck.json"
    written.write_text(json.dumps({
        "machines": ["Laptop", "HPC"],
        "projects": [{"id": "x1", "name": "MOF linkers", "status": "Running",
                      "next": "triage the failures", "jobs": [], "todos": []}],
    }))

    projects.import_from(written)

    assert projects.machines == ["Laptop", "HPC"]
    assert projects.projects[0].path is None
    assert projects.projects[0].next_action == "triage the failures"


def test_what_a_file_held_and_this_version_does_not_know_is_kept(projects,
                                                                 tmp_path):
    written = tmp_path / "labdeck.json"
    written.write_text(json.dumps({
        "projects": [{"id": "x1", "name": "a", "collaborators": ["someone"]}],
    }))

    projects.import_from(written)

    assert projects.projects[0].extra["collaborators"] == ["someone"]
    assert projects.export()["projects"][0]["collaborators"] == ["someone"]


def test_the_counts_a_card_shows(projects):
    project = projects.add("a")
    project.jobs = [{"status": "running"}, {"status": "failed"},
                    {"status": "queued"}]
    project.batches = [{"total": 500, "done": 300, "running": 60, "failed": 40}]
    project.todos = [{"text": "x", "done": False}, {"text": "y", "done": True}]

    counts = project.job_counts()

    assert counts["running"] == 61          # jobs and campaigns together
    assert counts["failed"] == 41
    assert counts["batch_pending"] == 100
    assert project.open_todos() == 1


def test_a_deadline_is_read_as_days_from_today():
    from datetime import date, timedelta

    soon = (date.today() + timedelta(days=3)).isoformat()
    gone = (date.today() - timedelta(days=2)).isoformat()

    assert Project(deadline=soon).days_until() == 3
    assert Project(deadline=gone).days_until() == -2
    assert Project().days_until() is None
    assert Project(deadline="not a date").days_until() is None


def test_a_search_looks_at_everything_a_project_says(projects, tmp_path):
    project = projects.add("MOF linkers", tmp_path)
    project.software = "Quantum ESPRESSO 7.3"
    project.todos = [{"text": "decide the band-gap cutoff", "done": False}]

    assert project.matches("espresso")
    assert project.matches("band-gap")
    assert project.matches("")
    assert not project.matches("gromacs")


def test_an_unwritable_folder_does_not_lose_the_edit(projects, tmp_path):
    """The central list is written first, and is the one that must land."""
    project = projects.add("gone", tmp_path / "not" / "mounted" / "anywhere")
    project.next_action = "carry on"
    projects.save_one(project)

    assert Projects(projects.registry).projects[0].next_action == "carry on"
