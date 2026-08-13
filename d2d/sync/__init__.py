"""
Cluster sync: keeping a project's data where it can be analysed, and its runs
where they can be run.

The data of a project is usually not where the analysis is, and the runs are
made where the analysis is rather than where they run. So this says where a
folder is, on which machine and under which rules, and moves it either way::

    cluster = Cluster(name="Daint", host="daint", root="/scratch/me")
    remote  = Remote(cluster=cluster.id, remote_path="co2rr/prod",
                     local_path="prod",
                     rules=Rules(exclude=["*nvt*.out"], max_size="500M"))

    plan = rsync.plan(remote, cluster, project.path)   # down: what is out there
    print(plan.describe())                             # '41 files, 2.3 GB — 2 over…'
    rsync.run(plan)                                    # or a chosen few

    up = push.plan("runs", cluster, "co2rr/new", only=["01.t300"])   # up
    push.send(up)
    submit.run(cluster, "co2rr/new", ["01.t300"], "energy.bash", command)

Five modules, one for each thing::

    config     what a cluster and a folder are, and the rules on one
    rsync      bringing a folder down; never writes to the cluster
    push       sending a folder up; never deletes anything on it
    submit     handing a run that was sent to the queue
    browse     what is in a folder out there, so a path is walked to
    transfer   what the four of them share: the flags, ssh, reading rsync

Kept with the project (see `d2d.projects`), so the rules written once are
there the next time the window opens and the same sync is one button.

Nothing here needs Qt.
"""
from .browse import Listing
from .config import Cluster, Remote, Rules, as_bytes, human
from .push import Upload
from .rsync import Item, Plan, Result, SyncError, available, plan, run
from .submit import Command, Submission
from . import browse, push, rsync, submit

__all__ = [
    "Cluster", "Remote", "Rules", "as_bytes", "human",
    "Item", "Plan", "Result", "SyncError", "available", "plan", "run",
    "Upload", "Command", "Submission", "Listing",
    "browse", "push", "rsync", "submit",
]
