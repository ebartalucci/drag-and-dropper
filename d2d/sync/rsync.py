"""
Bringing a cluster folder down, with rsync over ssh.

Two steps, always in this order::

    plan   = rsync.plan(remote, cluster, project_path)   # asks, changes nothing
    result = rsync.run(plan, chosen=[item.path for item in plan.items])

`plan` is a dry run: it asks the cluster what it would send and comes back
with the list, so what is about to happen can be looked at and cut down
before it happens. `run` then transfers exactly the paths it is given and
nothing else - the list that was approved is the list that is fetched.

Only downwards. Nothing here writes to the cluster - `push` is the module
that does, and it is a separate one on purpose - and `--delete` is never
passed either way, so a sync can add and update, and that is all it can do.

Why rsync
---------
Every rule this library offers is one rsync already has - patterns, sizes,
transferring only what changed, resuming a part-transferred file - and it is
on every machine that runs jobs. Reimplementing that over sftp would be a
great deal of code doing something less well.

The size limit is ours rather than rsync's `--max-size`, on purpose: rsync
would leave an oversized file out of the listing altogether, and a file that
grew past the limit since the last sync would then go missing without a word.
The dry run is made without a limit, and the limit is applied to the answer,
so what is too big is known by name and size and can be fetched deliberately.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .config import Cluster, Remote, human
from .transfer import (
    FLAGS,
    FORMAT,
    SSH,
    Item,
    Result,
    SyncError,
    ask,
    available,
    explain,
    filters,
    host_of,
    items_of,
    move,
    require,
)

__all__ = ["Item", "Plan", "Result", "SyncError", "available", "plan", "run"]


@dataclass
class Plan:
    """What a sync would do, before it does it."""

    remote: Remote
    cluster: Cluster
    source: str                          # 'host:/path/', what rsync is given
    destination: Path
    items: list[Item] = field(default_factory=list)    # what would come down
    skipped: list[Item] = field(default_factory=list)  # what is over the limit
    command: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return sum(item.size for item in self.items)

    @property
    def skipped_total(self) -> int:
        return sum(item.size for item in self.skipped)

    def describe(self) -> str:
        """The one line worth putting in a status bar."""
        said = (f"{len(self.items)} files, {human(self.total)}" if self.items
                else "already up to date")
        if self.skipped:
            said += (f" — {len(self.skipped)} over the "
                     f"{self.remote.rules.max_size} limit")
        return said


def plan(remote: Remote, cluster: Cluster, project_path=None,
         timeout: float = 120.0) -> Plan:
    """
    Ask the cluster what it would send, without sending anything.

    Parameters
    ----------
    remote
        The folder and the rules on it.
    cluster
        The machine it is on; `remote.cluster` is its id.
    project_path
        The project's folder, which a relative `local_path` is read against.
    timeout
        Seconds to wait for the cluster to answer. A dry run is a listing,
        not a transfer, so this is short on purpose: a machine that is down
        should say so rather than hold the window.

    Returns
    -------
    Plan, its `items` the files that would come down and its `skipped` the
    ones held back by the size limit, each with its size.
    """
    require()
    host = host_of(cluster)

    source = cluster.destination(remote.remote_path).rstrip("/") + "/"
    destination = remote.local(project_path)
    limit = remote.rules.max_bytes()

    command = (
        ["rsync", "--dry-run", *FLAGS, "--out-format", FORMAT, "-e", SSH]
        + filters(remote.rules)
        + [source, str(destination)]
    )

    completed = ask(command, timeout=timeout)
    if completed.returncode:
        raise SyncError(explain(completed, host, source))

    items, skipped = [], []
    for item in items_of(completed.stdout):
        (skipped if limit is not None and item.size > limit else items).append(item)

    return Plan(remote=remote, cluster=cluster, source=source,
                destination=destination, items=items, skipped=skipped,
                command=command)


def run(plan: Plan, chosen: list[str] | None = None,
        on_line=None, should_stop=None) -> Result:
    """
    Fetch the files of a plan.

    Parameters
    ----------
    plan
        What `plan` came back with.
    chosen
        The paths to fetch. None means every file of `plan.items`, which is
        everything the rules allow. A path out of `plan.skipped` may be
        named here and is then fetched despite the size limit, which is what
        'fetch anyway' does; nothing outside the plan is accepted, so the
        list that was looked at is the list that can arrive.
    on_line
        Called with each file as it lands, for a progress readout.
    should_stop
        Called between files; a true answer stops the transfer. What has
        already come down stays - rsync writes whole files - so a stopped
        sync is a partial sync, not a broken one.

    Returns
    -------
    Result, listing what actually arrived.
    """
    require()

    sizes = {item.path: item.size for item in (*plan.items, *plan.skipped)}
    wanted = ([item.path for item in plan.items] if chosen is None
              else list(chosen))

    unknown = [path for path in wanted if path not in sizes]
    if unknown:
        raise SyncError(
            "these were not in the plan, so they are not fetched: "
            + ", ".join(unknown[:3]) + ("…" if len(unknown) > 3 else "")
        )
    if not wanted:
        return Result()

    command = [
        "rsync", *FLAGS, "--partial", "--files-from", "-",
        "--out-format", FORMAT, "-e", SSH,
        plan.source, str(plan.destination),
    ]

    plan.destination.mkdir(parents=True, exist_ok=True)
    result = move(command, wanted, sizes, on_line=on_line,
                  should_stop=should_stop)

    if result.returncode and not result.cancelled:
        raise SyncError(_failed(result, plan.cluster, plan.source))
    return result


def _failed(result: Result, cluster: Cluster, source: str) -> str:
    """A finished transfer that failed, explained the way a dry run is."""
    return explain(
        subprocess.CompletedProcess([], result.returncode, "", result.output),
        cluster.host or cluster.name, source,
    )
