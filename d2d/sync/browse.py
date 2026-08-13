"""
Walking a cluster's folders, over ssh.

A path on a machine that is not this one is the one thing about a sync that
cannot be checked while it is being typed: '/scratch/me/co2rr/prod' is either
where the data is or a silent mistake that shows up later as an empty
transfer. So this asks the cluster what is in a folder, and the window turns
the answer into a tree that is walked::

    found = browse.listing(cluster, "co2rr", expand=True)
    found.path                       # '/scratch/me/co2rr', as it resolved
    found.folders                    # ['nvt', 'prod', 'test']
    found.files                      # ['notes.txt']

One ssh call per folder, and nothing is read ahead: a folder is asked about
when it is opened, so opening the browser on a machine with a hundred
thousand files under scratch costs one listing, not a walk of the whole tree.

The answer is `ls`, not `find`: `ls -ALp` is on every machine that runs jobs,
marks folders with a trailing '/', and follows a symlink to a folder, which
is what half of a cluster's paths are. It is asked for behind an echoed mark
because a login shell that greets its user prints that greeting here too, and
everything before the mark is thrown away.

Nothing here writes, apart from `make` - the 'new folder' of a window that is
about to send runs into one that does not exist yet.
"""
from __future__ import annotations

import shlex
from dataclasses import dataclass, field

from .config import Cluster
from .transfer import SyncError, explain, host_of, make_folder, shell

__all__ = ["Listing", "listing", "make", "quote", "read"]

# echoed before the answer, so whatever the login shell says on its way in is
# in front of it and can be dropped
MARK = "@@d2d-browse@@"


@dataclass
class Listing:
    """What is in one folder of a cluster."""

    path: str                                   # where it is, as it resolved
    folders: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)

    def child(self, name: str) -> str:
        """The path of something in it, ready to be asked about in turn."""
        return f"{self.path.rstrip('/')}/{name}"

    def describe(self) -> str:
        if not self.folders and not self.files:
            return "empty"
        said = []
        if self.folders:
            said.append(f"{len(self.folders)} folder(s)")
        if self.files:
            said.append(f"{len(self.files)} file(s)")
        return ", ".join(said)


def quote(path: str, expand: bool = False) -> str:
    """
    A path as the far side's shell should read it.

    `expand` is for a path somebody typed: a cluster root is often written
    '/scratch/$USER' or '~/work', and that is the one thing this side cannot
    resolve, so the variable and the leading tilde are left for the shell
    while the rest is quoted and holds together over its spaces. Without it
    the path is quoted whole and means exactly itself - which is what a name
    read out of a listing must do, since a file may be called '$1'.

    An empty path is the login folder.
    """
    path = (path or "").strip()
    if not path:
        return '"$HOME"'
    if not expand:
        return shlex.quote(path)

    tilde, rest = (("~", path[1:]) if path == "~" or path.startswith("~/")
                   else ("", path))
    kept = rest.replace("\\", "\\\\").replace('"', '\\"').replace("`", "\\`")
    return f'{tilde}"{kept}"' if kept else tilde


def read(output: str) -> Listing:
    """
    One folder out of what the cluster said, the greeting in front dropped.

    The mark comes first, then the folder as the cluster resolved it, then a
    line per thing in it with the folders marked by a trailing '/'.
    """
    lines = (output or "").splitlines()
    marks = [index for index, line in enumerate(lines) if line.strip() == MARK]
    if not marks or marks[-1] + 1 >= len(lines):
        raise SyncError(
            "the cluster answered with nothing that can be read as a folder. "
            "Its login shell may be printing something on connection; check "
            "with: ssh <host> 'pwd'"
        )

    found = Listing(path=lines[marks[-1] + 1].strip())
    for name in lines[marks[-1] + 2:]:
        if not name or name in (".", ".."):
            continue
        if name.endswith("/"):
            found.folders.append(name[:-1])
        else:
            found.files.append(name)

    found.folders.sort(key=str.lower)
    found.files.sort(key=str.lower)
    return found


def listing(cluster: Cluster, path: str = "", expand: bool = False,
            timeout: float = 30.0) -> Listing:
    """
    What is in one folder of a cluster.

    Parameters
    ----------
    cluster
        The machine to ask.
    path
        The folder, absolute or under the cluster's root as everything else
        here is written. Empty is the login folder.
    expand
        Whether '$USER' and a leading '~' in `path` are the shell's to
        resolve; see `quote`. True for a path somebody typed, False for one
        built out of a listing that has already come back.
    timeout
        Seconds to wait. A listing is one `ls`, so this is short on purpose:
        a machine that is down should say so rather than hold the window.

    Returns
    -------
    Listing, its `path` the folder as the cluster resolved it - which is the
    path to ask about next, with nothing left to expand.
    """
    host = host_of(cluster)
    # cd first: it is what says the folder is not there, or not readable, and
    # it says so before anything is listed. ls is let off its own failures -
    # one dangling symlink in a folder must not lose the rest of it.
    answer = shell(
        cluster,
        f"cd -- {quote(path, expand)} && echo {MARK} && pwd && "
        f"{{ ls -ALp 2>/dev/null || true; }}",
        timeout=timeout,
    )
    if answer.returncode:
        # said as the root and the folder together, since a folder that is not
        # there is usually a root and a folder that do not belong to each other
        raise SyncError(explain(
            answer, host,
            (cluster.path_to(path) if expand else path) or "the login folder"))
    return read(answer.stdout)


def make(cluster: Cluster, path: str, name: str, timeout: float = 30.0) -> str:
    """
    Make a folder under one that has been walked to, and say where it is.

    `path` is a folder a listing came back with, so it is already resolved;
    `name` is what to call the new one, and may be a few deep ('co2rr/new'),
    which is what makes a run's folder in one go.
    """
    name = (name or "").strip().strip("/")
    if not name:
        raise SyncError("give the new folder a name.")
    if ".." in name.split("/"):
        raise SyncError(
            "a new folder is made under this one, so '..' is not a name for "
            "it. Walk up to where it should be and make it there."
        )

    where = f"{path.rstrip('/')}/{name}" if path else name
    make_folder(cluster, where, timeout=timeout)
    return where
