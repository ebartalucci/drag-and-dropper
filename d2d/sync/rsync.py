"""
Bringing a cluster folder down, with rsync over ssh.

Two steps, always in this order::

    plan   = rsync.plan(remote, cluster, project_path)   # asks, changes nothing
    result = rsync.run(plan, chosen=[item.path for item in plan.items])

`plan` is a dry run: it asks the cluster what it would send and comes back
with the list, so what is about to happen can be looked at and cut down
before it happens. `run` then transfers exactly the paths it is given and
nothing else - the list that was approved is the list that is fetched.

Only ever downwards. Nothing here writes to the cluster, and `--delete` is
never passed, so no local file is removed either: a sync can add and update,
and that is all it can do.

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

import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .config import Cluster, Remote, human

# what the dry run asks for: the itemised change, the size, the path
_FORMAT = "%i|%l|%n"

# -r walk the folder, -l keep symlinks, -p -t keep permissions and times,
# -D keep devices and fifos. Deliberately not -o/-g: setting owner and group
# needs root, and asking for it only produces warnings.
_FLAGS = ["-rlptD"]

# ssh must not stop to ask anything: a password prompt behind a window that
# is not showing it is a hang, and the point of this feature is that keys
# are already set up.
_SSH = "ssh -o BatchMode=yes -o ConnectTimeout=15"


class SyncError(RuntimeError):
    """A sync that could not be made, with something readable to show."""


@dataclass
class Item:
    """One file the cluster offered."""

    path: str            # relative to the folder being synced
    size: int
    change: str = ""     # rsync's itemised flags, '>f+++++++++'

    @property
    def is_new(self) -> bool:
        """Whether this file is not here at all yet, as against changed."""
        return "+++++++" in self.change

    def describe(self) -> str:
        return f"{self.path}  {human(self.size)}"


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


@dataclass
class Result:
    """What a sync did."""

    transferred: list[str] = field(default_factory=list)
    total: int = 0
    output: str = ""
    returncode: int = 0
    cancelled: bool = False

    def describe(self) -> str:
        if self.cancelled:
            return f"stopped after {len(self.transferred)} files"
        return f"{len(self.transferred)} files, {human(self.total)}"


def available() -> bool:
    """Whether there is an rsync here to run."""
    return shutil.which("rsync") is not None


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
    _require_rsync()
    if not cluster.host.strip():
        raise SyncError(
            f"{cluster.name or 'this cluster'} has no ssh host set; give it "
            f"the name you would type after 'ssh'"
        )

    source = cluster.destination(remote.remote_path).rstrip("/") + "/"
    destination = remote.local(project_path)
    limit = remote.rules.max_bytes()

    command = (
        ["rsync", "--dry-run", *_FLAGS, "--out-format", _FORMAT, "-e", _SSH]
        + _filters(remote.rules)
        + [source, str(destination)]
    )

    completed = _run(command, timeout=timeout)
    if completed.returncode:
        raise SyncError(_explain(completed, cluster, source))

    items, skipped = [], []
    for item in _parse(completed.stdout):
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
    _require_rsync()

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
        "rsync", *_FLAGS, "--partial", "--files-from", "-",
        "--out-format", _FORMAT, "-e", _SSH,
        plan.source, str(plan.destination),
    ]

    plan.destination.mkdir(parents=True, exist_ok=True)
    result = Result()

    process = subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True,
    )
    process.stdin.write("\n".join(wanted) + "\n")
    process.stdin.close()

    for line in process.stdout:
        item = _line(line)
        if item is None:
            continue
        result.transferred.append(item.path)
        result.total += sizes.get(item.path, item.size)
        if on_line is not None:
            on_line(item)
        if should_stop is not None and should_stop():
            process.terminate()
            result.cancelled = True
            break

    errors = process.stderr.read()
    process.wait()
    result.output = errors
    result.returncode = process.returncode

    if process.returncode and not result.cancelled:
        raise SyncError(_explain(
            subprocess.CompletedProcess(command, process.returncode, "", errors),
            plan.cluster, plan.source,
        ))
    return result


def _filters(rules) -> list[str]:
    """
    The rules as rsync arguments.

    Excludes come first because rsync takes the first pattern that matches,
    which is what makes an exclusion win over an inclusion. A non-empty
    include list then means 'only these': every folder is kept so that rsync
    can walk into it, the wanted patterns are kept, and the rest is dropped.
    """
    arguments = []
    for pattern in rules.exclude:
        if pattern.strip():
            arguments += ["--exclude", pattern.strip()]

    include = [pattern.strip() for pattern in rules.include if pattern.strip()]
    if include:
        arguments += ["--include", "*/"]
        for pattern in include:
            arguments += ["--include", pattern]
        arguments += ["--exclude", "*"]
    return arguments


def _parse(output: str) -> list[Item]:
    """The files out of a dry run's itemised listing."""
    items = []
    for line in output.splitlines():
        item = _line(line)
        if item is not None:
            items.append(item)
    return items


def _line(line: str) -> Item | None:
    """
    One '%i|%l|%n' line as an Item, None for anything else.

    Only regular files: rsync also itemises the folders it would make, and a
    folder is not something one chooses to fetch or not.
    """
    parts = line.strip().split("|", 2)
    if len(parts) != 3:
        return None

    change, size, path = parts
    if len(change) < 2 or change[1] != "f":
        return None
    try:
        return Item(path=path, size=int(size), change=change)
    except ValueError:
        return None


def _run(command: list[str], timeout: float) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(command, capture_output=True, text=True,
                              timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise SyncError(
            f"{command[0]} did not answer within {timeout:.0f}s. The machine "
            f"may be down, or ssh may be waiting on something - try the same "
            f"connection in a terminal."
        ) from exc


def _require_rsync() -> None:
    if not available():
        raise SyncError(
            "rsync is not installed here. It is what does the transfer, and "
            "it is on essentially every cluster already: install it locally "
            "(apt install rsync, brew install rsync) and this works."
        )


def _explain(completed: subprocess.CompletedProcess, cluster: Cluster,
             source: str) -> str:
    """
    An rsync failure said in terms of what to go and fix.

    rsync's own message is kept at the end - it is often the exact thing -
    but on its own it explains the wrong layer.
    """
    errors = (completed.stderr or "").strip()
    lowered = errors.lower()
    host = cluster.host or cluster.name

    if "host key verification" in lowered:
        reason = (f"ssh has never been told what {host} looks like, and will "
                  f"not ask from in here. Connect once in a terminal - "
                  f"ssh {host} - accept the fingerprint, and try again.")
    elif "command not found" in lowered or "is your shell clean" in lowered:
        reason = (f"{host} has no rsync on the far side, or its login shell "
                  f"prints something on connection that rsync cannot read "
                  f"past. Check with: ssh {host} 'rsync --version'")
    elif "permission denied" in lowered or "publickey" in lowered:
        reason = (f"ssh would not let us into {host} without asking for "
                  f"something. Check that 'ssh {host}' works on its own, "
                  f"with a key and no prompt.")
    elif "could not resolve" in lowered or "name or service" in lowered:
        reason = (f"{host} is not a machine ssh knows. Use the name you type "
                  f"after 'ssh', an alias from ~/.ssh/config or user@machine.")
    elif "no such file or directory" in lowered:
        reason = f"there is no {source.split(':', 1)[-1]} on {host}."
    elif "connection timed out" in lowered or "operation timed out" in lowered:
        reason = (f"{host} did not answer. If it needs a VPN or a jump host, "
                  f"that belongs in ~/.ssh/config.")
    else:
        reason = f"rsync stopped with code {completed.returncode} on {host}."

    return f"{reason}\n\n{errors}" if errors else reason
