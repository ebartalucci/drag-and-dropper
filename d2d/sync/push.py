"""
Sending a folder up to a cluster, with rsync over ssh.

The other direction of `rsync`, written the same way and in the same two
steps::

    upload = push.plan("runs", cluster, "co2rr/new", only=["01.t300", "02.t400"])
    result = push.send(upload, chosen=[item.path for item in upload.items])

`plan` is a dry run: it asks what would go up and comes back with the list,
so a folder of forty runs can be looked at - and cut down - before anything
crosses. `send` then transfers exactly the paths it is given.

What this writes on the cluster
-------------------------------
The files it was told to send, and the folders they need. `--delete` is not
passed here either, so sending a folder up adds and updates and can do
nothing else: a run already out there that is not in the list is left alone,
and a run that is in the list is written over, which is what re-sending a
corrected deck means.

The one thing done before anything is agreed to is `mkdir -p` on the
destination: rsync cannot say what it would send into a folder that is not
there, and an empty folder is not a change worth asking about. `create=False`
turns even that off.

`only` is the usual way this is called from the window: the run folders that
were just written, by name, so the rest of whatever they were written into
stays where it is.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .config import Cluster, Rules, human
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
    local_folder,
    make_folder,
    move,
    require,
)

__all__ = ["Upload", "SyncError", "available", "plan", "send", "rules_for"]


@dataclass
class Upload:
    """What a send would do, before it does it."""

    cluster: Cluster
    source: Path                         # the local folder, what is sent
    remote_path: str                     # where it lands, under the root
    destination: str                     # 'host:/path/', what rsync is given
    items: list[Item] = field(default_factory=list)   # what would go up
    folders: list[str] = field(default_factory=list)  # the runs asked for
    command: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return sum(item.size for item in self.items)

    def describe(self) -> str:
        """The one line worth putting in a status bar."""
        if not self.items:
            return "nothing to send — everything is already there"
        return f"{len(self.items)} files, {human(self.total)}"

    def of(self, folder: str) -> list[Item]:
        """The files of one run folder, for a tree that shows a run each."""
        head = folder.strip("/") + "/"
        return [item for item in self.items if item.path.startswith(head)]

    def landing(self, folder: str) -> str:
        """Where one run folder ends up, as one would type it."""
        return f"{self.remote_path.rstrip('/')}/{folder.strip('/')}"


def rules_for(only=(), rules: Rules | None = None) -> Rules:
    """
    The rules that send these folders and nothing else beside them.

    A run folder is named as it was written - '01.t300', or
    '01.t300/02.cutoff600' for a series varied twice - and becomes an include
    of everything under it. Whatever other rules were asked for are kept, so
    a project that never sends its wavefunctions still does not.
    """
    rules = Rules() if rules is None else rules
    names = [str(name).strip("/") for name in only if str(name).strip("/")]
    if not names:
        return rules
    return Rules(
        exclude=list(rules.exclude),
        include=list(rules.include) + [f"{name}/**" for name in names],
        max_size=rules.max_size,
    )


def plan(local, cluster: Cluster, remote_path: str, only=(),
         rules: Rules | None = None, create: bool = True,
         timeout: float = 120.0) -> Upload:
    """
    Ask what would go up, without sending anything.

    Parameters
    ----------
    local
        The folder the runs were written into. Its *contents* are sent, so
        the runs land beside each other under `remote_path` rather than
        under another folder named after this one.
    cluster
        The machine to send to.
    remote_path
        Where they land, under the cluster's root unless it is absolute.
    only
        The run folders to send, by name; everything under each of them
        goes. Empty means the whole of `local`.
    rules
        Anything else to leave out - the same `Rules` a sync down takes.
    create
        Make the destination folder first, which is what lets a set of runs
        be sent to a folder that does not exist yet.

    Returns
    -------
    Upload, its `items` the files that would go up, each with its size.
    """
    require()
    host = host_of(cluster)
    source = local_folder(local)

    wanted = [str(name).strip("/") for name in only if str(name).strip("/")]
    missing = [name for name in wanted if not (source / name).exists()]
    if missing:
        raise SyncError(
            "these are not in " + str(source) + ", so there is nothing to "
            "send from them: " + ", ".join(missing[:3])
            + ("…" if len(missing) > 3 else "")
        )

    remote_path = cluster.path_to(remote_path)
    if not remote_path.strip():
        raise SyncError(
            f"say which folder on {cluster.name or host} the runs go into. "
            f"It is made if it is not there yet."
        )
    if create:
        make_folder(cluster, remote_path, timeout=min(timeout, 60.0))

    destination = f"{host}:{remote_path.rstrip('/')}/"
    command = (
        ["rsync", "--dry-run", *FLAGS, "--out-format", FORMAT, "-e", SSH]
        + filters(rules_for(wanted, rules))
        + [str(source).rstrip("/") + "/", destination]
    )

    completed = ask(command, timeout=timeout)
    if completed.returncode:
        raise SyncError(explain(completed, host, remote_path))

    return Upload(cluster=cluster, source=source, remote_path=remote_path,
                  destination=destination, items=items_of(completed.stdout),
                  folders=wanted, command=command)


def send(upload: Upload, chosen: list[str] | None = None,
         on_line=None, should_stop=None) -> Result:
    """
    Send the files of an upload.

    Parameters
    ----------
    upload
        What `plan` came back with.
    chosen
        The paths to send, relative to `upload.source`. None means every
        file of `upload.items`. Nothing outside the plan is accepted, so the
        list that was looked at is the list that crosses.
    on_line
        Called with each file as it goes, for a progress readout.
    should_stop
        Called between files; a true answer stops the transfer. What has
        already gone up stays, whole - so a stopped send is a partial send,
        and sending again carries on from it.

    Returns
    -------
    Result, listing what actually went.
    """
    require()

    sizes = {item.path: item.size for item in upload.items}
    wanted = ([item.path for item in upload.items] if chosen is None
              else list(chosen))

    unknown = [path for path in wanted if path not in sizes]
    if unknown:
        raise SyncError(
            "these were not in the plan, so they are not sent: "
            + ", ".join(unknown[:3]) + ("…" if len(unknown) > 3 else "")
        )
    if not wanted:
        return Result()

    command = [
        "rsync", *FLAGS, "--partial", "--files-from", "-",
        "--out-format", FORMAT, "-e", SSH,
        str(upload.source).rstrip("/") + "/", upload.destination,
    ]

    result = move(command, wanted, sizes, on_line=on_line,
                  should_stop=should_stop)

    if result.returncode and not result.cancelled:
        raise SyncError(explain(
            subprocess.CompletedProcess([], result.returncode, "", result.output),
            upload.cluster.host or upload.cluster.name, upload.remote_path,
        ))
    return result
