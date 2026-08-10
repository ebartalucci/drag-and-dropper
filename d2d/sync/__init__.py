"""
Cluster sync: keeping a project's data where it can be analysed.

The data of a project is usually not where the analysis is. This says where
it is, on which machine and under which rules, and brings it down::

    cluster = Cluster(name="Daint", host="daint", root="/scratch/me")
    remote  = Remote(cluster=cluster.id, remote_path="co2rr/prod",
                     local_path="prod",
                     rules=Rules(exclude=["*nvt*.out"], max_size="500M"))

    plan = rsync.plan(remote, cluster, project.path)
    print(plan.describe())                     # '41 files, 2.3 GB — 2 over…'
    rsync.run(plan)                            # or a chosen few of plan.items

Kept with the project (see `d2d.projects`), so the rules written once are
there the next time the window opens and the same sync is one button.

Nothing here needs Qt, and nothing here writes to a cluster.
"""
from .config import Cluster, Remote, Rules, as_bytes, human
from .rsync import Item, Plan, Result, SyncError, available, plan, run

__all__ = [
    "Cluster", "Remote", "Rules", "as_bytes", "human",
    "Item", "Plan", "Result", "SyncError", "available", "plan", "run",
]
