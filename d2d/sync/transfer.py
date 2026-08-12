"""
How rsync is spoken here: the flags, the ssh options, and reading what it says.

Both directions are the same conversation with the same program - `rsync`
brings a cluster folder down, `push` sends a run folder up - so what they
share is here: which flags are passed, what a dry run's listing means, how a
transfer is watched while it runs, and what a failure is in terms of what to
go and fix.

Nothing here picks a direction. A direction is a source and a destination,
and those belong to whoever asked for the transfer.

`ssh` is also here, for the one thing rsync cannot do: running a command on
the far side - making the folder a run is about to be sent to, and handing
that run to the queue (see `submit`).
"""
from __future__ import annotations

import shlex
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .config import human

# what a dry run is asked for: the itemised change, the size, the path
FORMAT = "%i|%l|%n"

# -r walk the folder, -l keep symlinks, -p -t keep permissions and times,
# -D keep devices and fifos. Deliberately not -o/-g: setting owner and group
# needs root, and asking for it only produces warnings. -p is what keeps a
# launch script executable when it is sent up.
FLAGS = ["-rlptD"]

# ssh must not stop to ask anything: a password prompt behind a window that
# is not showing it is a hang, and the point of this feature is that keys
# are already set up.
SSH = "ssh -o BatchMode=yes -o ConnectTimeout=15"
SSH_ARGV = shlex.split(SSH)


class SyncError(RuntimeError):
    """A transfer that could not be made, with something readable to show."""


@dataclass
class Item:
    """One file a dry run offered, in whichever direction it would go."""

    path: str            # relative to the folder being transferred
    size: int
    change: str = ""     # rsync's itemised flags, '>f+++++++++'

    @property
    def is_new(self) -> bool:
        """Whether this file is not at the far end at all yet, as against changed."""
        return "+++++++" in self.change

    def describe(self) -> str:
        return f"{self.path}  {human(self.size)}"


@dataclass
class Result:
    """What a transfer did."""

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


def require() -> None:
    if not available():
        raise SyncError(
            "rsync is not installed here. It is what does the transfer, and "
            "it is on essentially every cluster already: install it locally "
            "(apt install rsync, brew install rsync) and this works."
        )


def host_of(cluster) -> str:
    """The ssh destination of a cluster, refusing one that has none."""
    host = (cluster.host or "").strip()
    if not host:
        raise SyncError(
            f"{cluster.name or 'this cluster'} has no ssh host set; give it "
            f"the name you would type after 'ssh'"
        )
    return host


def filters(rules) -> list[str]:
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


def items_of(output: str) -> list[Item]:
    """The files out of a dry run's itemised listing."""
    items = []
    for line in output.splitlines():
        item = one(line)
        if item is not None:
            items.append(item)
    return items


def one(line: str) -> Item | None:
    """
    One '%i|%l|%n' line as an Item, None for anything else.

    Only regular files: rsync also itemises the folders it would make, and a
    folder is not something one chooses to transfer or not.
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


def ask(command: list[str], timeout: float) -> subprocess.CompletedProcess:
    """Run something that answers rather than transfers, and wait for it."""
    try:
        return subprocess.run(command, capture_output=True, text=True,
                              timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise SyncError(
            f"{command[0]} did not answer within {timeout:.0f}s. The machine "
            f"may be down, or ssh may be waiting on something - try the same "
            f"connection in a terminal."
        ) from exc


def move(command: list[str], wanted: list[str], sizes: dict,
         on_line=None, should_stop=None) -> Result:
    """
    Run a '--files-from -' rsync, feeding it the paths and watching it go.

    The same loop whichever way the files are moving: the list that was
    approved goes in on stdin, each file is reported as it lands, and a true
    answer from `should_stop` ends it between files - what has already moved
    stays, because rsync writes whole files.
    """
    result = Result()
    process = subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True,
    )
    process.stdin.write("\n".join(wanted) + "\n")
    process.stdin.close()

    for line in process.stdout:
        item = one(line)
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
    return result


def shell(cluster, command: str, timeout: float = 30.0
          ) -> subprocess.CompletedProcess:
    """
    Run one command on the cluster, over ssh.

    What rsync is not for: making a folder before a run is sent to it, and
    handing a run to the queue. The command is a line of shell as the far
    side's login shell reads it - the caller quotes what needs quoting.
    """
    return ask([*SSH_ARGV, host_of(cluster), command], timeout=timeout)


def make_folder(cluster, remote_path: str, timeout: float = 30.0) -> None:
    """
    Make a folder on the cluster, and every folder above it.

    Already there is success, which is what `mkdir -p` means and what makes
    this safe to do before every send.
    """
    path = (remote_path or "").strip()
    if not path:
        return
    done = shell(cluster, f"mkdir -p -- {shlex.quote(path)}", timeout=timeout)
    if done.returncode:
        raise SyncError(explain(done, host_of(cluster), path))


def explain(completed: subprocess.CompletedProcess, host: str,
            where: str) -> str:
    """
    A failure said in terms of what to go and fix.

    rsync's own message is kept at the end - it is often the exact thing -
    but on its own it explains the wrong layer.
    """
    errors = (completed.stderr or "").strip()
    lowered = errors.lower()
    where = where.split(":", 1)[-1]

    if "host key verification" in lowered:
        reason = (f"ssh has never been told what {host} looks like, and will "
                  f"not ask from in here. Connect once in a terminal - "
                  f"ssh {host} - accept the fingerprint, and try again.")
    elif "command not found" in lowered or "is your shell clean" in lowered:
        reason = (f"{host} has no rsync on the far side, or its login shell "
                  f"prints something on connection that rsync cannot read "
                  f"past. Check with: ssh {host} 'rsync --version'")
    elif "permission denied" in lowered or "publickey" in lowered:
        reason = (f"ssh would not let us into {host}, or would not let us "
                  f"write {where}. Check that 'ssh {host}' works on its own, "
                  f"with a key and no prompt.")
    elif "could not resolve" in lowered or "name or service" in lowered:
        reason = (f"{host} is not a machine ssh knows. Use the name you type "
                  f"after 'ssh', an alias from ~/.ssh/config or user@machine.")
    elif "no such file or directory" in lowered:
        reason = f"there is no {where} on {host}."
    elif "quota" in lowered or "no space left" in lowered:
        reason = f"{host} has no room left under {where}."
    elif "read-only file system" in lowered:
        reason = f"{where} on {host} cannot be written to."
    elif "connection timed out" in lowered or "operation timed out" in lowered:
        reason = (f"{host} did not answer. If it needs a VPN or a jump host, "
                  f"that belongs in ~/.ssh/config.")
    else:
        reason = f"it stopped with code {completed.returncode} on {host}."

    return f"{reason}\n\n{errors}" if errors else reason


def local_folder(path) -> Path:
    """A local folder that is there, said plainly when it is not."""
    folder = Path(path).expanduser()
    if not folder.is_dir():
        raise SyncError(f"{folder} is not a folder here, so there is "
                        f"nothing to send.")
    return folder
