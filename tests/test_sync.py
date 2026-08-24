"""
Tests for the two directions of a sync, and for queueing what went up.

Nothing here talks to a cluster: what is worth testing is the command that
would be run and what is made of the answer, so rsync and ssh are replaced by
something that records what it was asked and says what a machine would. The
transfers themselves are rsync's business and are tested by rsync.
"""
import subprocess

import pytest

from d2d.projects import Projects
from d2d.sync import Cluster, Remote, Rules, SyncError, browse, push, submit


@pytest.fixture
def cluster():
    return Cluster(name="Daint", host="daint", root="/scratch/me")


@pytest.fixture
def runs(tmp_path):
    """Two run folders as the Inputs tab would have written them."""
    for name in ("01.t300", "02.t400"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "energy.inp").write_text("&GLOBAL\n&END\n")
        (folder / "energy.bash").write_text("#!/bin/bash\n#SBATCH -J x\n")
    return tmp_path


def answer(stdout="", returncode=0, stderr=""):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


@pytest.fixture
def spy(monkeypatch):
    """
    Stand in for every command that would leave this machine.

    Records the argv or the ssh line, and hands back what a cluster would.
    """
    said = {"asked": [], "shell": [], "answers": {}}

    def ask(command, timeout=0):
        said["asked"].append(command)
        return answer(said["answers"].get("ask", ""))

    def shell(cluster, command, timeout=0):
        said["shell"].append(command)
        return answer(*said["answers"].get("shell", ("",)))

    for module in ("d2d.sync.push", "d2d.sync.transfer"):
        monkeypatch.setattr(f"{module}.ask", ask, raising=False)
    monkeypatch.setattr("d2d.sync.transfer.shell", shell)
    monkeypatch.setattr("d2d.sync.submit.shell", shell)
    monkeypatch.setattr("d2d.sync.push.require", lambda: None)
    monkeypatch.setattr("d2d.sync.push.make_folder",
                        lambda cluster, path, timeout=0: shell(
                            cluster, f"mkdir -p -- {path}"))
    return said


# --- sending a folder up ----------------------------------------------------

def test_only_the_runs_asked_for_are_offered():
    """A folder of forty runs sends the two that were ticked."""
    rules = push.rules_for(["01.t300", "02.t400/03.cutoff600"])

    assert rules.include == ["01.t300/**", "02.t400/03.cutoff600/**"]
    assert rules.exclude == []


def test_other_rules_are_kept_beside_them():
    rules = push.rules_for(["01.t300"], Rules(exclude=["*.wfn"]))

    assert rules.exclude == ["*.wfn"]
    assert "01.t300/**" in rules.include


def test_a_plan_sends_the_contents_of_the_folder(spy, cluster, runs):
    spy["answers"]["ask"] = (
        ">f+++++++++|120|01.t300/energy.inp\n"
        ">f+++++++++|40|01.t300/energy.bash\n"
    )

    upload = push.plan(runs, cluster, "co2rr/new", only=["01.t300"])

    command = spy["asked"][-1]
    assert command[0] == "rsync" and "--dry-run" in command
    # the contents, not the folder: the runs land side by side out there
    assert command[-2] == str(runs).rstrip("/") + "/"
    assert command[-1] == "daint:/scratch/me/co2rr/new/"
    assert [item.path for item in upload.items] == [
        "01.t300/energy.inp", "01.t300/energy.bash"]
    assert upload.landing("01.t300") == "/scratch/me/co2rr/new/01.t300"


def test_the_destination_is_made_before_it_is_asked_about(spy, cluster, runs):
    push.plan(runs, cluster, "co2rr/new", only=["01.t300"])

    assert spy["shell"] == ["mkdir -p -- /scratch/me/co2rr/new"]


def test_a_run_that_is_not_there_is_said_at_once(spy, cluster, runs):
    with pytest.raises(SyncError, match="03.t500"):
        push.plan(runs, cluster, "co2rr/new", only=["03.t500"])


def test_a_folder_with_no_name_out_there_is_refused(spy, cluster, runs):
    with pytest.raises(SyncError, match="which folder"):
        push.plan(runs, Cluster(name="D", host="d"), "", only=["01.t300"])


def test_nothing_outside_the_plan_is_sent(spy, cluster, runs, monkeypatch):
    spy["answers"]["ask"] = ">f+++++++++|120|01.t300/energy.inp\n"
    upload = push.plan(runs, cluster, "co2rr/new", only=["01.t300"])

    monkeypatch.setattr("d2d.sync.push.require", lambda: None)
    with pytest.raises(SyncError, match="not in the plan"):
        push.send(upload, ["~/.ssh/id_rsa"])


def test_sending_nothing_is_not_an_error(spy, cluster, runs):
    upload = push.plan(runs, cluster, "co2rr/new", only=["01.t300"])

    assert push.send(upload, []).transferred == []


def test_the_send_feeds_rsync_exactly_what_was_ticked(spy, cluster, runs,
                                                      monkeypatch):
    spy["answers"]["ask"] = (
        ">f+++++++++|120|01.t300/energy.inp\n"
        ">f+++++++++|40|01.t300/energy.bash\n"
    )
    upload = push.plan(runs, cluster, "co2rr/new", only=["01.t300"])

    moved = {}

    def move(command, wanted, sizes, on_line=None, should_stop=None):
        moved["command"], moved["wanted"] = command, wanted
        from d2d.sync.transfer import Result
        return Result(transferred=list(wanted), total=120)

    monkeypatch.setattr("d2d.sync.push.move", move)
    result = push.send(upload, ["01.t300/energy.inp"])

    assert moved["wanted"] == ["01.t300/energy.inp"]
    assert "--files-from" in moved["command"]
    assert "--delete" not in moved["command"]     # a send never removes
    assert result.transferred == ["01.t300/energy.inp"]


# --- queueing what went up --------------------------------------------------

@pytest.mark.parametrize("said, expected", [
    ("Submitted batch job 4823191", "4823191"),          # SLURM
    ("Job <90210> is submitted to queue <normal>.", "90210"),   # LSF
    ("91234.daint-login", "91234.daint-login"),          # PBS
    ("your job 771 (\"energy\") has been submitted", "771"),    # SGE
    ("something nobody has seen", ""),
])
def test_the_job_id_is_read_out_of_whatever_the_queue_said(said, expected):
    assert submit.job_id(said) == expected


def test_each_run_is_submitted_in_its_own_folder(spy, cluster):
    spy["answers"]["shell"] = ("Submitted batch job 4823191",)

    done = submit.run(cluster, "/scratch/me/co2rr/new",
                      ["01.t300", "02.t400"], "energy.bash",
                      submit.Command(name="SLURM", command="sbatch"))

    assert spy["shell"] == [
        "cd /scratch/me/co2rr/new/01.t300 && sbatch energy.bash",
        "cd /scratch/me/co2rr/new/02.t400 && sbatch energy.bash",
    ]
    assert [one.job_id for one in done] == ["4823191", "4823191"]
    assert all(one.ok for one in done)


def test_a_refused_job_says_why_rather_than_going_quiet(spy, cluster):
    spy["answers"]["shell"] = ("", 1, "sbatch: error: invalid partition")

    done = submit.run(cluster, "runs", ["01.t300"], "energy.bash", "sbatch")

    assert not done[0].ok
    assert "invalid partition" in done[0].describe()


def test_submitting_with_no_command_is_refused(cluster):
    with pytest.raises(SyncError, match="no submit command"):
        submit.run(cluster, "runs", ["01.t300"], "energy.bash", "")


def test_submitting_without_naming_the_script_is_refused(cluster):
    with pytest.raises(SyncError, match="launch script"):
        submit.run(cluster, "runs", ["01.t300"], "", "sbatch")


def test_a_command_carries_its_flags(spy, cluster):
    submit.run(cluster, "runs", ["01.t300"], "energy.bash",
               submit.Command(name="ours", command="sbatch --account=xyz"))

    assert spy["shell"] == [
        "cd runs/01.t300 && sbatch --account=xyz energy.bash"]


# --- walking the folders out there ------------------------------------------

def listed(monkeypatch, stdout="", returncode=0, stderr=""):
    """Stand in for the one ssh call a listing is, and record what it asked."""
    said = []

    def shell(cluster, command, timeout=0):
        said.append(command)
        return answer(stdout, returncode, stderr)

    monkeypatch.setattr("d2d.sync.browse.shell", shell)
    return said


def told(*lines):
    """What a cluster says: its greeting, the mark, where it is, what is in it."""
    return "\n".join(["Welcome to Daint", browse.MARK, *lines]) + "\n"


def test_a_listing_says_which_of_them_are_folders(monkeypatch, cluster):
    listed(monkeypatch, told("/scratch/me/co2rr", "prod/", "nvt/", "notes.txt"))

    found = browse.listing(cluster, "co2rr", expand=True)

    assert found.path == "/scratch/me/co2rr"
    assert found.folders == ["nvt", "prod"]
    assert found.files == ["notes.txt"]
    assert found.child("prod") == "/scratch/me/co2rr/prod"


def test_what_the_login_shell_says_first_is_not_read_as_a_folder(
        monkeypatch, cluster):
    """A machine that greets whoever connects greets this too."""
    listed(monkeypatch, told("/scratch/me", "co2rr/"))

    found = browse.listing(cluster, "")

    assert found.path == "/scratch/me"
    assert found.folders == ["co2rr"]


def test_a_root_written_with_a_variable_is_left_for_the_far_side(
        monkeypatch, cluster):
    """'/scratch/$USER' is only a folder once the cluster has read it."""
    asked = listed(monkeypatch, told("/scratch/me"))

    browse.listing(cluster, "/scratch/$USER", expand=True)

    assert 'cd -- "/scratch/$USER"' in asked[0]


def test_a_name_read_out_of_a_listing_means_itself(monkeypatch, cluster):
    """A folder really called '$USER' is not somebody's login name."""
    asked = listed(monkeypatch, told("/scratch/me/$USER"))

    browse.listing(cluster, "/scratch/me/$USER")

    assert "cd -- '/scratch/me/$USER'" in asked[0]


def test_a_folder_that_is_not_there_says_where_it_was_looked_for(
        monkeypatch, cluster):
    listed(monkeypatch, "", returncode=1,
           stderr="bash: cd: /scratch/me/gone: No such file or directory")

    with pytest.raises(SyncError) as raised:
        browse.listing(cluster, "gone", expand=True)

    assert "no /scratch/me/gone on daint" in str(raised.value)


def test_an_answer_with_nothing_readable_in_it_says_so(monkeypatch, cluster):
    listed(monkeypatch, "Welcome to Daint\n")

    with pytest.raises(SyncError) as raised:
        browse.listing(cluster, "co2rr", expand=True)

    assert "login shell" in str(raised.value)


def test_a_new_folder_is_made_under_the_one_walked_to(monkeypatch, cluster):
    made = []
    monkeypatch.setattr("d2d.sync.browse.make_folder",
                        lambda cluster, path, timeout=0: made.append(path))

    where = browse.make(cluster, "/scratch/me/co2rr", "new/01.t300")

    assert where == "/scratch/me/co2rr/new/01.t300"
    assert made == [where]


def test_a_new_folder_cannot_climb_out_of_the_one_it_is_made_in(cluster):
    with pytest.raises(SyncError):
        browse.make(cluster, "/scratch/me/co2rr", "../elsewhere")


# --- a folder copied from another -------------------------------------------

def test_a_folder_copied_carries_the_rules_and_not_what_it_has_synced():
    remote = Remote(cluster="abc123", remote_path="co2rr/prod",
                    local_path="prod",
                    rules=Rules(exclude=["*.trr"], max_size="500M"))
    remote.last_sync = 1_700_000_000_000.0
    remote.last_result = "41 files, 2.3 GB"

    copy = remote.copy()

    assert (copy.cluster, copy.remote_path, copy.local_path) \
        == ("abc123", "co2rr/prod", "prod")
    assert copy.rules.exclude == ["*.trr"] and copy.rules.max_size == "500M"
    assert copy.id != remote.id
    assert (copy.last_sync, copy.last_result) == (0.0, "")


def test_the_rules_of_a_copy_are_its_own():
    """Loosened on the copy, the folder it came from still syncs as it did."""
    remote = Remote(rules=Rules(exclude=["*.trr"], include=["*.log"]))
    copy = remote.copy()

    copy.rules.exclude.append("*.edr")
    copy.rules.include.clear()

    assert remote.rules.exclude == ["*.trr"]
    assert remote.rules.include == ["*.log"]


# --- the list of commands ---------------------------------------------------

def test_the_submit_commands_survive_the_window_closing(tmp_path):
    projects = Projects(tmp_path / "projects.json")
    projects.add_command("Ours", "submit-job")

    again = Projects(tmp_path / "projects.json")

    assert [c.command for c in again.commands][-1] == "submit-job"
    assert "sbatch" in [c.command for c in again.commands]   # the shipped ones


def test_a_list_emptied_on_purpose_stays_empty(tmp_path):
    projects = Projects(tmp_path / "projects.json")
    for command in list(projects.commands):
        projects.remove_command(command)

    assert Projects(tmp_path / "projects.json").commands == []


def test_a_project_remembers_where_it_last_sent_runs(tmp_path):
    projects = Projects(tmp_path / "projects.json")
    project = projects.add("co2rr", tmp_path / "runs")
    project.send = {"cluster": "abc123", "remote_path": "co2rr/new",
                    "script": "energy.bash", "command": "def456"}
    projects.save_one(project)

    again = Projects(tmp_path / "projects.json")

    assert again.projects[0].send["remote_path"] == "co2rr/new"
    assert again.projects[0].send["script"] == "energy.bash"
