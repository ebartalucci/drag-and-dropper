"""
GROMACS run parameters: read an '.mdp', change one thing, write it back.

    deck = Input.read("md.mdp")
    for temperature in (300, 310, 320):
        run = deck.copy()
        run["ref_t"] = temperature
        run.write(f"runs/{temperature}K/md.mdp")

The third of `inputs.cp2k` and `inputs.lammps`, answering the same questions so
that everything over the three of them - the series, the launcher, the run
folders, the tab - is written once.

The simplest of the three
-------------------------
An '.mdp' is 'name = value' a line at a time, with ';' comments. It does not
nest, it includes no other file, and its lines may be written in any order
because grompp reads the lot before it does anything. So a path is a
parameter name and there is nothing else to say::

    deck["integrator"]        # 'md'
    deck["nsteps"] = 5000000
    deck["ref-t"]             # the same parameter as 'ref_t'

'-' and '_' are the same character in a parameter name, and case does not
matter, because that is how grompp reads them: 'nstxout-compressed',
'cutoff-scheme' and 'tau_t' are one convention written three ways in most
files, and a path that had to guess which would be a path nobody could use.

What is not in here
-------------------
The system and the topology. An '.mdp' says how to run, not what to run: the
'.gro' and the '.top' are named on the grompp command line, which lives in
somebody's launch script. That is a fact about GROMACS rather than a gap here,
and it is why `PATHS['coord_file']` is empty and why a continuation copies the
structure into the run folder and says that the launcher names it.

Two kinds of variable
---------------------
An '.mdp' has one of its own and inherits another::

    define = -DPOSRES -DFC=1000     what the topology's preprocessor is told
    ref_t  = ${TEMP}                a placeholder somebody's script fills in

The first is GROMACS'. `variables()` reads it, and `set_variable('FC', 500)`
writes it back, which is how a position-restraint scan is varied.

The second is not GROMACS' at all - grompp would read '${TEMP}' as a
temperature and refuse it - but a templated '.mdp' is common enough that
leaving it unreadable would be worse. `free_variables()` lists what a file
like that is waiting on, and setting one fills it in where it stands.

Which of the two `set_variable` does is decided by the deck rather than by a
flag: a name the file uses as a placeholder is filled in, and any other name
is a `define`. There is no case where both would be meant.

Nothing is lost
---------------
Every line keeps the text it came in as - the comments that say what a
parameter is for, the alignment, the order - and is written back unchanged
unless it was edited. Reading an '.mdp' and writing it out gives the same
bytes.
"""
from __future__ import annotations

import re
from pathlib import Path

from .errors import AmbiguousPath, InputError

# 'name = value', which is the whole of the format
_LINE = re.compile(r"^(\s*)([^=;]+?)(\s*=\s*)(.*)$")
# '-DNAME' or '-DNAME=value', which is what `define` is made of
_DEFINE = re.compile(r"^-D([A-Za-z_]\w*)(?:=(.*))?$")
# '${NAME}' and '$NAME': not GROMACS', but what a templated file is waiting on
_BRACED = re.compile(r"\$\{([A-Za-z_]\w*)\}")
_BARE = re.compile(r"\$([A-Za-z_]\w*)")
# a path step, 'ref_t' or 'ref_t[300]'
_STEP = re.compile(r"^([^\[\]]+?)\s*(?:\[(.*)\])?$")

# What this file knows about GROMACS beyond 'name = value': the one parameter
# that is itself a list of names, and how it is written.
DEFINE = "define"

# what an '.mdp' that has never been written yet says, for `new`
EMPTY = """\
; what the run is
integrator      = md
nsteps          = 50000
dt              = 0.002

; output
nstenergy       = 1000
nstlog          = 1000

; how the neighbours and the electrostatics are done
cutoff-scheme   = Verlet
coulombtype     = PME
rcoulomb        = 1.2
rvdw            = 1.2
pbc             = xyz
"""


# --- the lines an .mdp is made of -----------------------------------------

class Node:
    """
    One line of an '.mdp'.

    `raw` is the line exactly as it was read and is what gets written back,
    which is what keeps a file that was only read from coming out
    reformatted. A node that has been edited renders itself instead, keeping
    the leading space and the alignment it had so that the diff is the one
    line that changed.
    """

    kind = "line"

    def __init__(self, raw: str = "", origin: str = "", lineno: int = 0):
        self.raw = raw
        self.origin = origin
        self.lineno = lineno
        self.edited = False

    def lines(self) -> list[str]:
        return [self.raw]

    def where(self) -> str:
        return f"{self.origin}:{self.lineno}" if self.origin \
            else f"line {self.lineno}"


class Blank(Node):
    kind = "blank"


class Comment(Node):
    kind = "comment"


class Parameter(Node):
    """
    A 'name = value' line, which is every line grompp acts on.

    The value is one string; GROMACS decides what it means. The name is kept
    as it was written and matched however it was written, because '-' and '_'
    are the same character to grompp and the two spellings turn up in the same
    file as often as not.
    """

    kind = "parameter"

    def __init__(self, name: str, value: str, indent: str = "",
                 gap: str = " = ", trailing: str = "", **rest):
        super().__init__(**rest)
        self.name = name
        self.value = value
        self.indent = indent
        self.gap = gap
        self.trailing = trailing     # the ';' comment that says what it is for

    def set(self, value) -> None:
        value = "" if value is None else str(value)
        if value != self.value:
            self.value = value
            self.edited = True

    def lines(self) -> list[str]:
        if not self.edited:
            return [self.raw]
        return [f"{self.indent}{self.name}{self.gap or ' = '}{self.value}"
                + self.trailing]


# --- one file -------------------------------------------------------------

class File:
    """One '.mdp': its lines, and where it came from."""

    def __init__(self, name: str, nodes: list, path: Path | None = None,
                 newline: str = "\n", trailing_newline: bool = True):
        self.name = name
        self.nodes = nodes
        self.path = path
        self.newline = newline
        self.trailing_newline = trailing_newline

    def lines(self) -> list[str]:
        out: list[str] = []
        for node in self.nodes:
            out.extend(node.lines())
        return out

    def text(self) -> str:
        body = self.newline.join(self.lines())
        return body + self.newline if self.trailing_newline and body else body

    def copy(self) -> "File":
        return File(self.name, [_copy_node(node) for node in self.nodes],
                    self.path, self.newline, self.trailing_newline)


class Occurrence:
    """One place a path was found: the node, and enough to say where."""

    def __init__(self, node: Node, path: tuple, file: File):
        self.node = node
        self.path = path
        self.file = file

    @property
    def value(self) -> str:
        return getattr(self.node, "value", "")

    def __repr__(self) -> str:
        return f"<{'/'.join(self.path)} at {self.node.where()}>"


# --- the deck -------------------------------------------------------------

class Input:
    """
    A GROMACS '.mdp': the parameters a run is given.

    One file, always: an '.mdp' includes nothing, so `files` holds the one it
    was read from and `write` writes that one file. The `files` mapping is
    there anyway because everything above this - the run folder, the preview,
    the tab - asks a deck what files it is made of and does not care that this
    one's answer is always the same.
    """

    def __init__(self, main: str, files: dict, warnings: list | None = None,
                 folder: Path | None = None):
        self.main = main
        self.files = files
        self.warnings = list(warnings or [])
        self.folder = folder
        self._supplied: dict = {}

    # ------------------------------------------------------------- reading

    @classmethod
    def read(cls, path, follow_includes: bool = True) -> "Input":
        """
        Read an '.mdp'. `follow_includes` is taken and unused: there are none.
        """
        path = Path(path).expanduser()
        return cls.from_text(path.read_text(errors="replace"),
                             name=path.name, folder=path.parent)

    @classmethod
    def new(cls, project: str = "project", name: str = "md.mdp") -> "Input":
        """
        An '.mdp' to build on: enough of one that grompp would read it.

        Not a protocol. What the coupling is, how long the run is and what the
        constraints are is somebody's science, and a skeleton with a
        thermostat already in it would be this library choosing it; `add` and
        the form put in what the run actually needs.
        """
        return cls.from_text(EMPTY, name=name)

    @classmethod
    def from_text(cls, text: str, name: str = "md.mdp", folder=None,
                  follow_includes: bool = True, files: dict | None = None
                  ) -> "Input":
        """Read an '.mdp' out of text; `files` is taken and unused."""
        folder = Path(folder) if folder is not None else None
        deck = cls(main=name, files={}, warnings=[], folder=folder)
        deck.files[name] = _parse_file(text, name)
        return deck

    def copy(self) -> "Input":
        return Input(self.main, {n: f.copy() for n, f in self.files.items()},
                     list(self.warnings), self.folder)

    # ------------------------------------------------------------- includes

    def includes(self) -> dict:
        """
        Nothing. An '.mdp' includes no other file.

        Its own `include` parameter is a list of '-I' directories handed to
        the topology's preprocessor, which is a search path rather than a
        file, and the '#include's are in the '.top'.
        """
        return {}

    def refollow(self) -> None:
        """Nothing to follow; here so that a deck is a deck whoever holds it."""

    def replace_include(self, name: str, source) -> str:
        raise KeyError(
            "an .mdp includes no files - the '#include's are in the .top, and "
            "the .top itself is named by grompp in the launch script"
        )

    # ------------------------------------------------------------- walking

    def walk(self):
        """
        Every line of the file, in order.

        Yields (node, path, file, chain) - the same four the other readers
        yield, so that anything walking a deck walks any of them. An '.mdp'
        does not nest, so `path` is the parameter's name on its own.
        """
        file = self.files[self.main]
        for node in file.nodes:
            if isinstance(node, Parameter):
                yield node, (node.name,), file, (node,)
            else:
                yield node, (), file, ()

    def find(self, path) -> list[Occurrence]:
        """Every place a path is in the file."""
        wanted = _steps(path)
        return [Occurrence(node, node_path, file)
                for node, node_path, file, _chain in self.walk()
                if _matches(node, wanted)]

    def parameters(self) -> dict:
        """
        Every parameter and its value, the way grompp would have them.

        Keyed by the normalised name - lower case, '_' for '-' - because that
        is the name two files spelling it differently both mean.
        """
        return {_key(o.node.name): o.value
                for o in self.find_all()}

    def find_all(self) -> list[Occurrence]:
        return [Occurrence(node, path, file)
                for node, path, file, chain in self.walk() if chain]

    # -------------------------------------------------------------- reading

    def get(self, path, default=None):
        found = self.find(path)
        if not found:
            return default
        _one(found, path)
        return found[0].value

    def has(self, path) -> bool:
        return bool(self.find(path))

    def __contains__(self, path) -> bool:
        return self.has(path)

    def __getitem__(self, path):
        found = self.find(path)
        if not found:
            raise KeyError(f"{path} is not in this .mdp")
        _one(found, path)
        return found[0].value

    def __setitem__(self, path, value) -> None:
        self.set(path, value)

    # ------------------------------------------------------------- changing

    def set(self, path, value) -> Occurrence:
        """
        Change the one parameter at a path.

        Raises `AmbiguousPath` when the file sets it twice - which grompp
        itself complains about, and which is worth being told before the job
        is queued rather than after - and `KeyError` when it sets it at all;
        `add` puts a new one in.
        """
        found = self.find(path)
        if not found:
            raise KeyError(
                f"{path} is not in this .mdp; add(path, value) puts it there"
            )
        _one(found, path)
        found[0].node.set(value)
        return found[0]

    def set_all(self, path, value) -> int:
        found = self.find(path)
        for occurrence in found:
            occurrence.node.set(value)
        return len(found)

    def add(self, path, value="") -> Occurrence:
        """
        Put a parameter in, at the end.

        At the end because grompp reads the whole file before it does
        anything, so an '.mdp' has no order to get wrong - which is the one
        way this format is easier than the other two.
        """
        steps = _steps(path)
        if not steps:
            raise InputError("add needs a parameter to add")

        name = steps[0][0]
        file = self.files[self.main]
        node = Parameter(name=name, value="" if value is None else str(value),
                         gap=" = ", origin=file.name, lineno=0)
        node.edited = True
        file.nodes.append(node)
        return Occurrence(node, (name,), file)

    def point_at(self, path, filename) -> str:
        """
        Kept so that a deck is a deck; an '.mdp' names no files.

        Whatever is at `path` has its value replaced, which for the one
        parameter that could name a file - somebody's own placeholder - is the
        right thing. `PATHS['coord_file']` being empty is what stops anything
        calling this by accident.
        """
        return self.set(path, filename).value

    def remove(self, path) -> int:
        targets = {id(o.node) for o in self.find(path)}
        if not targets:
            return 0

        file = self.files[self.main]
        kept = [node for node in file.nodes if id(node) not in targets]
        taken = len(file.nodes) - len(kept)
        file.nodes = kept
        return taken

    def merge(self, other: "Input") -> list[str]:
        """
        Take every parameter of another '.mdp', and say which moved.

        How one '.mdp' is made to run like another: the coupling settings of a
        production run put into an equilibration, an energy minimisation's
        convergence taken from the one that worked. A parameter this file
        already has is changed in place, keeping the comment that says what it
        is for; one it has not is added at the end.

        The whole of the other file, because picking out 'the coupling
        settings' would need a table of which parameters those are, and such a
        table would be this library deciding how somebody's run is set up.
        Keep the block small and it takes across what is in it.
        """
        moved = []
        for name, value in other.parameters().items():
            if name in self:
                if self[name] != value:
                    self[name] = value
                    moved.append(name)
            else:
                self.add(name, value)
                moved.append(name)
        return moved

    # ------------------------------------------------------------ variables

    def variables(self) -> dict:
        """
        What `define` tells the topology's preprocessor.

        'define = -DPOSRES -DFC=1000' -> {'POSRES': '', 'FC': '1000'}. A flag
        with no value comes back as '', because that is what a bare -DPOSRES
        is: a switch that is on.
        """
        return _defines(self.get(DEFINE, ""))

    def set_variable(self, name: str, value) -> None:
        """
        Fill in a placeholder, or set a `define` - whichever this one is.

        A name the file uses as '${NAME}' is a placeholder somebody's script
        was going to fill in, so it is filled in where it stands. Any other
        name is a preprocessor switch and goes in `define`, which is added
        when the file has none.

        Decided by the file rather than by a flag because there is no case
        where both would be meant: grompp would refuse a '${TEMP}' left in a
        value, and a -D flag is never written as one.
        """
        if name in self.free_variables():
            self.substitute({f"${{{name}}}": value, f"${name}": value})
            return

        flags = _defines(self.get(DEFINE, ""))
        flags[name] = "" if value is None else str(value)
        written = _render(self.get(DEFINE, ""), name, flags[name])
        if DEFINE in self:
            self[DEFINE] = written
        else:
            self.add(DEFINE, written)

    def free_variables(self) -> list[str]:
        """
        The placeholders the file is waiting on, in the order they turn up.

        Not GROMACS': grompp would refuse a '${TEMP}' where it wants a
        temperature. They are what somebody's script fills in before the run,
        and a templated '.mdp' is common enough that naming them is more use
        than refusing to read the file.
        """
        known = set(self.variables())
        used: list[str] = []
        for node, _path, _file, _chain in self.walk():
            for name in _referenced(_current(node)):
                if name not in known and name not in used:
                    used.append(name)
        return used

    def substitute(self, mapping: dict) -> int:
        """
        Replace tokens anywhere in the file, and say how many lines moved.

        What filling a placeholder in is, and what a file templated any other
        way - a 'TEMPERATURE_HERE' somebody seds - needs. This knows nothing
        about the script doing the filling; it is told the tokens.
        """
        changed = 0
        for node, _path, _file, _chain in self.walk():
            raw = node.raw
            new = raw
            for token, value in mapping.items():
                new = new.replace(str(token), str(value))
            if new == raw:
                continue
            changed += 1
            if isinstance(node, Parameter):
                body, _comment = _strip_comment(new)
                match = _LINE.match(body)
                node.set(match.group(4).strip() if match else "")
            else:
                node.raw = new
        return changed

    # -------------------------------------------------------------- writing

    def text(self) -> str:
        return self.files[self.main].text()

    def write(self, path, bundle: bool = True) -> list[Path]:
        """Write the file out. `bundle` is taken: there is only ever one."""
        path = Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.files[self.main].text())
        return [path]

    # ------------------------------------------------------------ resolving

    def resolve(self, **bindings) -> "Input":
        """
        The file with its placeholders filled in, for looking at.

        There is nothing to flatten - no includes, no conditionals - so this
        is the placeholders and nothing else. A name that is never given is
        left as it is written, because pretending to know it would be worse
        than showing that it is still open.
        """
        made = self.copy()
        for name, value in bindings.items():
            made.substitute({f"${{{name}}}": value, f"${name}": value})
        return made

    def describe(self) -> str:
        """The run in a few words, for a list of them."""
        said = [f"{self.main}: {self.get('integrator', '?')}, "
                f"{self.get('nsteps', '?')} × {self.get('dt', '?')} ps"]

        # a coupling group per column, so 'ref_t = 300     300' is two groups
        # written with the alignment that makes them readable in the file and
        # unreadable in one line of summary
        flat = lambda path: " ".join(str(self.get(path, "")).split())  # noqa: E731
        coupled = [f"{flat('tcoupl')} {flat('ref_t')} K"
                   if "tcoupl" in self else "",
                   f"{flat('pcoupl')} {flat('ref_p')} bar"
                   if "pcoupl" in self else ""]
        coupled = [one for one in coupled if one and "no" not in one.lower()[:3]]
        if coupled:
            said.append(", ".join(coupled))

        flags = self.variables()
        if flags:
            said.append("define " + " ".join(
                name if not value else f"{name}={value}"
                for name, value in flags.items()))
        free = self.free_variables()
        if free:
            said.append("waiting on " + ", ".join(free))
        return " · ".join(said)


# --- reading a file into lines --------------------------------------------

def _parse_file(text: str, name: str, path: Path | None = None) -> File:
    """One '.mdp' as a list of nodes: a parameter, a comment, or a blank."""
    newline = "\r\n" if "\r\n" in text else "\n"
    trailing = text.endswith(("\n", "\r"))

    nodes: list[Node] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        body, comment = _strip_comment(raw)
        common = {"raw": raw, "origin": name, "lineno": number}

        if not body.strip():
            nodes.append(Comment(**common) if comment.strip()
                         else Blank(**common))
            continue

        match = _LINE.match(body)
        if not match:
            # not 'name = value'; grompp would refuse it and so would any
            # reader that normalised it away, so it is kept as the line it is
            nodes.append(Node(**common))
            continue

        nodes.append(Parameter(
            name=match.group(2).strip(), value=match.group(4).strip(),
            indent=match.group(1), gap=match.group(3),
            trailing=_spacing(body) + comment if comment else "",
            **common,
        ))

    return File(name, nodes, path, newline, trailing)


def _strip_comment(line: str) -> tuple:
    """A line split into its body and its ';' comment."""
    index = line.find(";")
    return (line[:index], line[index:]) if index >= 0 else (line, "")


def _spacing(body: str) -> str:
    """The white space a trailing comment sat behind, or two spaces."""
    return body[len(body.rstrip()):] or "  "


def _copy_node(node: Node) -> Node:
    clone = node.__class__.__new__(node.__class__)
    clone.__dict__.update(node.__dict__)
    return clone


def _current(node: Node) -> str:
    """
    What a line says now, which is not `raw` once it has been edited.

    Anything asking what the file refers to has to ask this rather than the
    text it was read as: a placeholder filled in a moment ago is gone, and a
    reader still looking at `raw` would go on reporting the file as waiting
    for something it now has.
    """
    return "\n".join(node.lines()) if node.edited else node.raw


# --- paths ----------------------------------------------------------------

def _key(name) -> str:
    """
    A parameter name as grompp reads it: lower case, '_' for '-'.

    'nstxout-compressed', 'nstxout_compressed' and 'NSTXOUT-Compressed' are
    one parameter, and a file usually spells it two of those ways.
    """
    return str(name).strip().lower().replace("-", "_")


def _steps(path) -> list:
    """'ref_t' -> [('ref_t', '')]; 'ref_t[300]' -> [('ref_t', '300')]."""
    if isinstance(path, (list, tuple)):
        parts = [str(p) for p in path]
    else:
        parts = [str(path).strip()]

    steps = []
    for part in parts:
        match = _STEP.match(part.strip())
        if match and match.group(1).strip():
            steps.append((match.group(1).strip(),
                          (match.group(2) or "").strip()))
    return steps


def _matches(node: Node, wanted: list) -> bool:
    """
    Whether a line is the parameter a path names.

    The name, however either of them spells it - and, when the path says one,
    the value it currently has, which is how one of two lines setting the same
    parameter is picked out.
    """
    if not wanted or not isinstance(node, Parameter):
        return False
    name, param = wanted[0]
    if _key(node.name) != _key(name):
        return False
    return not param or node.value.strip() == param


def _one(found: list, path) -> None:
    """Refuse a path the file sets more than once, saying where."""
    if len(found) <= 1:
        return
    where = "\n  ".join(f"{o.node.where()}: {o.node.name} = {o.value}"
                        for o in found)
    raise AmbiguousPath(
        f"{path} is in this .mdp {len(found)} times:\n  {where}\n"
        f"grompp takes the last of them. '{path}[...]' picks one out by the "
        f"value it has; set_all() writes to every one, and find() lists them."
    )


# --- `define`, and the placeholders that are not it ------------------------

def _defines(value: str) -> dict:
    """'-DPOSRES -DFC=1000' -> {'POSRES': '', 'FC': '1000'}."""
    flags = {}
    for token in str(value or "").split():
        match = _DEFINE.match(token)
        if match:
            flags[match.group(1)] = match.group(2) or ""
    return flags


def _render(value: str, name: str, setting: str) -> str:
    """
    `define` with one flag set, and everything else where it was.

    Token by token rather than rebuilt from `_defines`, so that anything in
    there this file does not recognise - and there is no rule saying only -D
    may be - comes out where it went in.
    """
    written = f"-D{name}" + (f"={setting}" if setting else "")
    tokens = str(value or "").split()
    for index, token in enumerate(tokens):
        match = _DEFINE.match(token)
        if match and match.group(1) == name:
            tokens[index] = written
            return " ".join(tokens)
    return " ".join(tokens + [written])


def _referenced(text: str) -> list[str]:
    """Every placeholder a line asks for."""
    if not text or "$" not in text:
        return []
    return [m.group(1) for m in _BRACED.finditer(text)] + \
           [m.group(1) for m in _BARE.finditer(text)]
