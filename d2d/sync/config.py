"""
What to bring down from where: clusters, folders, and the rules on each.

Three plain records, all of them JSON, none of them knowing how a transfer is
made (see `rsync` for that)::

    cluster = Cluster(name="Daint", host="daint", root="/scratch/me")
    remote  = Remote(cluster=cluster.id, remote_path="co2rr/prod",
                     local_path="prod",
                     rules=Rules(exclude=["*nvt*.out"], max_size="500M"))

`host` is an ssh destination and nothing more: an alias out of
``~/.ssh/config``, or ``user@machine``. Everything about how to reach it -
the key, the port, the jump host, the login name - stays in the ssh config
where it already is, so no credential is ever kept here.

A project holds a list of `Remote`, one per folder, which is what lets two
folders of the same project come down under different rules.
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path

# '500M', '2G', '900k': a number and an optional unit, as rsync writes sizes
_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kmgtKMGT]?)(?:[bB]?)\s*$")
_SCALE = {"": 1, "k": 1024, "m": 1024 ** 2, "g": 1024 ** 3, "t": 1024 ** 4}


def uid() -> str:
    return uuid.uuid4().hex[:7]


def as_bytes(size: str) -> int | None:
    """
    A typed size limit in bytes; None when nothing was typed.

    Raises ValueError on something that is not a size, so that a mistyped
    limit is said at once rather than quietly meaning 'no limit'.
    """
    if not size or not str(size).strip():
        return None
    match = _SIZE_RE.match(str(size))
    if not match:
        raise ValueError(
            f"{size!r} is not a size limit; write it as '500M', '2G' or '900k'"
        )
    return int(float(match.group(1)) * _SCALE[match.group(2).lower()])


def human(size: float) -> str:
    """A number of bytes as one reads it."""
    for unit in ("B", "kB", "MB", "GB", "TB"):
        if abs(size) < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


@dataclass
class Cluster:
    """A machine to pull from, named once and referred to by every project."""

    name: str = ""          # what it is called here, 'Piz Daint'
    host: str = ""          # what ssh is given: an alias, or user@machine
    root: str = ""          # optional folder every path of it is under
    note: str = ""
    id: str = field(default_factory=uid)

    def path_to(self, remote_path: str) -> str:
        """A folder of this cluster, under `root` unless it is absolute."""
        remote_path = (remote_path or "").strip()
        if not self.root or remote_path.startswith(("/", "~")):
            return remote_path
        return f"{self.root.rstrip('/')}/{remote_path.lstrip('/')}"

    def destination(self, remote_path: str) -> str:
        """The 'host:path' rsync is given."""
        return f"{self.host}:{self.path_to(remote_path)}"

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "host": self.host,
                "root": self.root, "note": self.note}

    @classmethod
    def from_dict(cls, record: dict) -> "Cluster":
        return cls(
            name=record.get("name", "") or "",
            host=record.get("host", "") or "",
            root=record.get("root", "") or "",
            note=record.get("note", "") or "",
            id=record.get("id") or uid(),
        )


@dataclass
class Rules:
    """
    Which files of a folder are wanted.

    `exclude` and `include` are shell wildcards matched against the path
    below the folder, so '*nvt*.out' drops the equilibration logs wherever
    they sit and 'prod/*' keeps one subfolder. An empty `include` means
    everything not excluded, which is the usual case; excludes are applied
    first, so an excluded file stays out however it is included.

    `max_size` is a limit per file, '500M'. Nothing over it is transferred,
    and everything over it is listed by name, which is the point: a file
    growing past the limit between two syncs must not go quietly missing.
    """

    exclude: list[str] = field(default_factory=list)
    include: list[str] = field(default_factory=list)
    max_size: str = ""

    def max_bytes(self) -> int | None:
        return as_bytes(self.max_size)

    def describe(self) -> str:
        """One line saying what these rules do, for a list of them."""
        parts = []
        if self.include:
            parts.append("only " + ", ".join(self.include))
        if self.exclude:
            parts.append("not " + ", ".join(self.exclude))
        if self.max_size:
            parts.append(f"under {self.max_size}")
        return "; ".join(parts) or "everything"

    def to_dict(self) -> dict:
        return {"exclude": list(self.exclude), "include": list(self.include),
                "max_size": self.max_size}

    @classmethod
    def from_dict(cls, record: dict | None) -> "Rules":
        record = record or {}
        return cls(
            exclude=[str(p) for p in record.get("exclude") or []],
            include=[str(p) for p in record.get("include") or []],
            max_size=str(record.get("max_size") or ""),
        )


@dataclass
class Remote:
    """
    One folder on one cluster, and where it lands.

    `local_path` is read against the project's folder unless it is absolute,
    so a project moved to another machine syncs to the right place without
    being edited.
    """

    cluster: str = ""            # Cluster.id
    remote_path: str = ""
    local_path: str = ""
    rules: Rules = field(default_factory=Rules)
    enabled: bool = True
    id: str = field(default_factory=uid)

    last_sync: float = 0.0       # ms, as the rest of the deck keeps times
    last_result: str = ""        # what the last sync came to, for the card

    def local(self, project_path=None) -> Path:
        """Where this folder lands, resolved against the project."""
        local = Path(self.local_path or ".").expanduser()
        if local.is_absolute() or project_path is None:
            return local
        return Path(project_path).expanduser() / local

    def label(self) -> str:
        return f"{self.remote_path or '~'} → {self.local_path or '.'}"

    def copy(self) -> "Remote":
        """
        The same folder under the same rules, as a second entry to change.

        For the folder that is nearly one already set up: copied, then the
        one thing that differs is changed, rather than the rules being typed
        out again. The rules are copied rather than shared, so changing them
        on one leaves the other as it was, and what the first has already
        synced is not copied - this one has synced nothing.
        """
        return Remote(
            cluster=self.cluster,
            remote_path=self.remote_path,
            local_path=self.local_path,
            rules=Rules(
                exclude=list(self.rules.exclude),
                include=list(self.rules.include),
                max_size=self.rules.max_size,
            ),
            enabled=self.enabled,
        )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "cluster": self.cluster,
            "remote_path": self.remote_path,
            "local_path": self.local_path,
            "rules": self.rules.to_dict(),
            "enabled": self.enabled,
            "last_sync": self.last_sync,
            "last_result": self.last_result,
        }

    @classmethod
    def from_dict(cls, record: dict) -> "Remote":
        return cls(
            cluster=record.get("cluster", "") or "",
            remote_path=record.get("remote_path", "") or "",
            local_path=record.get("local_path", "") or "",
            rules=Rules.from_dict(record.get("rules")),
            enabled=bool(record.get("enabled", True)),
            id=record.get("id") or uid(),
            last_sync=float(record.get("last_sync") or 0.0),
            last_result=record.get("last_result", "") or "",
        )
