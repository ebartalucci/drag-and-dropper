"""
LAMMPS input scripts: read one, change one thing, write it back.

    deck = Input.read("lammps.in")
    for temperature in (300, 400, 500):
        run = deck.copy()
        run.set_variable("temp", temperature)
        run.write(f"runs/{temperature}K/lammps.in")

The other half of `inputs.cp2k`, and deliberately the same shape: read, find,
get, set, add, remove, the variables, write. A workflow that varies a
temperature does not care which code it is varying it in, so the two readers
answer the same questions and the tab over them is one tab.

A script is a list, not a tree
------------------------------
That is the whole difference. A CP2K deck nests, so a path into one is
'FORCE_EVAL/DFT/SCF/EPS_SCF'. A LAMMPS script is commands in the order they
are run, so a path is a command name - and, because the interesting commands
come in threes, the name and enough of its arguments to say which::

    deck["units"]                    # 'real'
    deck["variable[temp]"]           # 'temp equal 300'
    deck["fix[2]"]                   # '2 mobile npt temp ${temp} ...'
    deck["pair_coeff[1 1]"] = "0.039 3.755"

The part in brackets matches the start of the arguments, whatever the command
happens to call it - a fix ID, a variable name, a pair of atom types - so
nothing here needs a table of which commands are named and how. A name on its
own that matches three commands raises `AmbiguousPath` and says where each of
them is, rather than picking one; `find` lists them and `set_all` writes to
every one.

What this is not
----------------
It is not a validator and it knows no commands. A command is a first word and
a string of arguments, and what either of them means is LAMMPS' business.
That is what lets a script read at all when it is:

    a newer LAMMPS      - a release adding `labelmap`, or a fix style nothing
                          here has heard of, changes nothing here
    half a script       - '-var myfile system.data' filled in by the run
                          script, which is not a runnable input on its own
    somebody else's way - `include` splits, `&` continuations, `jump`, `if
                          then`, three `pair_coeff` lines with the comment
                          saying which atoms they are: all kept as written

Nothing is lost
---------------
Every line keeps the text it came in as - comments, blank lines, alignment,
the order things were written in - and is written back unchanged unless it was
edited. Reading a script and writing it out gives the same bytes; changing a
timestep changes one line and leaves the diff at that.

`include` is followed
---------------------
So a command living in 'in.setup' is found and edited where it lives - but it
stays an include, and writing gives back the script and its included files
rather than one flattened file. `resolve()` is there when the flat thing is
wanted: it expands the variables and inlines the includes, giving what LAMMPS
would see as one file.

What is left as written
-----------------------
`if/then/else`, `jump`, `label` and `next` are commands like any other, and
are neither followed nor taken. A script that loops over a variable is read,
edited and written back correctly; it is simply not unrolled. `$(...)` - an
expression LAMMPS works out for itself, `$(100.0*dt)` - is likewise left
alone, because its value is not known until the run.
"""
from __future__ import annotations

import re
from pathlib import Path

from .errors import AmbiguousPath, InputError

# '${name}', and '$x' - which in LAMMPS is one character and one only
_BRACED = re.compile(r"\$\{([A-Za-z_]\w*)\}")
_BARE = re.compile(r"\$([A-Za-z_])(?![\w])")
# '$(...)': an expression LAMMPS works out at the moment it reads the line
_IMMEDIATE = re.compile(r"\$\(([^()]*(?:\([^()]*\)[^()]*)*)\)")
# 'v_name' inside one of those, which is how an expression names a variable
_REFERENCE = re.compile(r"\bv_([A-Za-z_]\w*)\b")
# a line: leading space, first word, the gap, the rest
_LINE = re.compile(r"^(\s*)(\S+)(\s*)(.*)$")
# a path step, 'fix' or 'fix[2]'
_STEP = re.compile(r"^([^\[\]]+?)\s*(?:\[(.*)\])?$")

MAX_INCLUDE_DEPTH = 20

# The one thing this file knows about LAMMPS, in one table: which commands
# make the run happen. It is not a way of using LAMMPS but LAMMPS' own
# structure - everything before one of these sets the run up, and everything
# after it belongs to the next run - and it is used for one thing only, which
# is where `add` puts a command it has to make. A command appended after the
# `run` would be read after the dynamics had already happened.
ACTIONS = ("run", "minimize", "rerun", "neb", "neb/spin", "prd", "tad",
           "temper", "temper/npt", "temper/grem", "hyper", "fitpod", "dynamical_matrix")

# what a script that has never been written yet says, for `new`
EMPTY = """\
# units and how the atoms are described
units          real
atom_style     full
boundary       p p p

# the system
read_data      ${myfile}

# how it runs
run            0
"""


# --- the lines a script is made of ----------------------------------------

class Node:
    """
    One line of a script.

    `raw` is the line exactly as it was read and is what gets written back,
    which is what keeps a script that was only read from coming out
    reformatted. A node that has been edited renders itself instead, keeping
    the leading space and the gap it had so that the diff is the one line that
    changed.

    A command written over several physical lines with '&' is one node whose
    `raw` holds all of them; editing it collapses them into the single line it
    now says, which is the honest thing to write back - the continuations
    belonged to the text that was replaced.
    """

    kind = "line"

    def __init__(self, raw: str = "", origin: str = "", lineno: int = 0):
        self.raw = raw
        self.origin = origin        # which file it came out of
        self.lineno = lineno        # 1-based, for saying where something is
        self.edited = False

    def lines(self) -> list[str]:
        return self.raw.split("\n")

    def where(self) -> str:
        """Where this line is, as it would be said in a message."""
        return f"{self.origin}:{self.lineno}" if self.origin \
            else f"line {self.lineno}"


class Blank(Node):
    kind = "blank"


class Comment(Node):
    kind = "comment"


class Command(Node):
    """
    A 'name arguments' line, which is every line LAMMPS acts on.

    The arguments are one string; LAMMPS decides what they mean. `words` is
    them split, which is what a path in brackets is matched against and what
    reading one argument out of a command is done with.
    """

    kind = "command"

    def __init__(self, name: str, args: str, indent: str = "", gap: str = " ",
                 trailing: str = "", **rest):
        super().__init__(**rest)
        self.name = name
        self.args = args
        self.indent = indent
        self.gap = gap
        self.trailing = trailing     # an end-of-line comment, kept as it was

    @property
    def value(self) -> str:
        return self.args

    @property
    def words(self) -> list[str]:
        return self.args.split()

    def set(self, value) -> None:
        value = "" if value is None else str(value)
        if value != self.args:
            self.args = value
            self.edited = True

    def lines(self) -> list[str]:
        if not self.edited:
            return self.raw.split("\n")
        gap = self.gap or " "
        body = f"{self.indent}{self.name}{gap}{self.args}" if self.args else \
            f"{self.indent}{self.name}"
        return [body + self.trailing]


# --- one file of a script -------------------------------------------------

class File:
    """One 'lammps.in' or 'in.setup': its lines, and where it came from."""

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
        return getattr(self.node, "args", "")

    def __repr__(self) -> str:
        return f"<{'/'.join(self.path)} at {self.node.where()}>"


# --- the script -----------------------------------------------------------

class Input:
    """
    A LAMMPS input script: one main file, and the files it includes.

    Paths address a command from its name, case ignored, and a command that
    is in the script several times is picked out by the start of its
    arguments::

        deck["timestep"]                  # '${dt}'
        deck["variable[out_freq]"]        # 'out_freq equal 2000'
        deck["fix[2]"] = "mobile npt temp 400 400 $(100.0*dt) iso 1.0 1.0 ..."

    A path that matches more than one command - three `fix` lines, a
    `timestep` before and after a `run` - raises `AmbiguousPath` rather than
    picking one. `find` lists them, `set_all` writes to every one.
    """

    def __init__(self, main: str, files: dict, warnings: list | None = None,
                 folder: Path | None = None):
        self.main = main
        self.files = files              # name as included -> File
        self.warnings = list(warnings or [])
        self.folder = folder            # where it was read from
        # the include texts a caller handed over, kept so that the includes
        # can be followed again when what names one changes
        self._supplied: dict = {}

    # ------------------------------------------------------------- reading

    @classmethod
    def read(cls, path, follow_includes: bool = True) -> "Input":
        """
        Read a script, following its includes when they can be found.

        An include that is not there is left as it is and noted in
        `warnings`: half a script is still worth reading, and saying which
        file is missing is more use than refusing.
        """
        path = Path(path).expanduser()
        text = path.read_text(errors="replace")
        return cls.from_text(text, name=path.name, folder=path.parent,
                             follow_includes=follow_includes)

    @classmethod
    def new(cls, project: str = "project", name: str = "lammps.in") -> "Input":
        """
        An empty script to build on: the four commands LAMMPS always wants.

        Deliberately bare. A skeleton with a pair style, a cutoff and a
        thermostat in it would be this library choosing the force field for a
        run, which is not its place - `add` puts in what the run needs::

            deck = Input.new()
            deck.add("pair_style", "lj/cut/coul/long 8.0 8.0")

        `project` is taken and unused, so that a window offering several codes
        asks each of them for a new deck the same way.
        """
        return cls.from_text(EMPTY, name=name, follow_includes=False)

    @classmethod
    def from_text(cls, text: str, name: str = "lammps.in", folder=None,
                  follow_includes: bool = True, files: dict | None = None
                  ) -> "Input":
        """
        Read a script out of text.

        `files` is {name: text} for the includes, for a caller holding them
        already - a GUI with dropped files, or a test.
        """
        folder = Path(folder) if folder is not None else None
        supplied = {_key(n): t for n, t in (files or {}).items()}
        warnings: list[str] = []

        deck = cls(main=name, files={}, warnings=warnings, folder=folder)
        deck.files[name] = _parse_file(text, name)
        deck._supplied = supplied

        if follow_includes:
            deck._follow(name, supplied, depth=0)
        return deck

    def _follow(self, name: str, supplied: dict, depth: int) -> None:
        """Read what this file includes, and what those include in turn."""
        if depth > MAX_INCLUDE_DEPTH:
            self.warnings.append(f"include nested more than "
                                 f"{MAX_INCLUDE_DEPTH} deep, stopped")
            return

        variables = self.variables()
        for node in _named(self.files[name], "include"):
            target = _unquote(expand(node.args.strip(), variables))
            if not target or target in self.files:
                continue

            text = supplied.get(_key(target))
            path = None
            if text is None and self.folder is not None:
                path = self.folder / target
                text = path.read_text(errors="replace") if path.is_file() else None
                if text is None:
                    path = None

            if text is None:
                self.warnings.append(
                    f"{node.where()}: cannot find the included file {target!r}"
                )
                continue

            self.files[target] = _parse_file(text, target, path)
            self._follow(target, supplied, depth + 1)

    def copy(self) -> "Input":
        clone = Input(self.main, {n: f.copy() for n, f in self.files.items()},
                      list(self.warnings), self.folder)
        clone._supplied = dict(self._supplied)
        return clone

    # ------------------------------------------------------------- includes

    def includes(self) -> dict:
        """
        What the script includes, by the name it asks for it under.

        {'in.setup': the include command that names it}, with variables
        expanded - 'include ${ff}' comes back under the file it currently
        names, because that is the file the script is asking for.
        """
        variables = self.variables()
        found = {}
        for file in self.files.values():
            for node in _named(file, "include"):
                target = _unquote(expand(node.args.strip(), variables))
                if target:
                    found.setdefault(target, node)
        return found

    def refollow(self) -> None:
        """
        Read the includes again, after something that names one changed.

        An include is followed once, when the script is read, and what it
        names can be a variable: 'include ${ff}'. Change that variable and the
        script would otherwise go on holding the file it first read - and
        would write the old file into the run folder under a name the script
        no longer asks for, which is a run folder whose include is missing.
        """
        self.files = {self.main: self.files[self.main]}
        self._follow(self.main, self._supplied, depth=0)
        # a script refollowed several times would otherwise collect the same
        # 'cannot find' line once per attempt
        self.warnings = list(dict.fromkeys(self.warnings))

    def replace_include(self, name: str, source) -> str:
        """
        Point an `include` at another file, and read that one instead.

        The script's own way of swapping a piece out, and the way a LAMMPS
        script is usually written in the first place: one that keeps its force
        field in 'in.FAPbI3' runs another force field by including another
        file, and the run folder gets that file, under that name, beside the
        script.

        An include written as 'include ${ff}' has its variable set rather than
        its line rewritten, because the variable is how that script says which
        file it wants - and a script varied over four force fields is then
        varied the way any other variable is.

        Returns the name the script now includes.
        """
        node = self.includes().get(name) or self.includes().get(_key(name))
        if node is None:
            raise KeyError(f"{name} is not included by this script; it includes "
                           f"{', '.join(self.includes()) or 'nothing'}")

        source = Path(str(source)).expanduser()
        try:
            text = source.read_text(errors="replace")
        except OSError as exc:
            raise InputError(f"{source}: {exc}") from None

        # kept by name so that the file is found wherever it came from: a
        # block picked out of somebody else's folder is still written into the
        # run folder beside the script that asks for it
        self._supplied[_key(source.name)] = text

        wanted = _referenced(node.args)
        if len(wanted) == 1 and _unquote(node.args.strip()) in (
                f"${{{wanted[0]}}}", f"${wanted[0]}"):
            self.set_variable(wanted[0], source.name)
        else:
            node.set(source.name)
            self.refollow()
        return source.name

    # ------------------------------------------------------------- walking

    def walk(self):
        """
        Every node of the script, in the order LAMMPS would read them.

        An include is walked into at the point it sits, so a command living in
        an included file is found where it runs rather than where it is
        written.

        Yields (node, path, file, chain) - the same four `cp2k.Input.walk`
        yields, so that anything walking a deck walks either. A script does
        not nest, so `path` is the command's name on its own and `chain` is
        the node itself.
        """
        variables = self.variables()
        yield from self._walk(self.files[self.main], set(), variables)

    def _walk(self, file: File, seen: set, variables: dict):
        if file.name in seen:      # a file that includes itself, directly or not
            return
        seen = seen | {file.name}

        for node in file.nodes:
            if isinstance(node, Command):
                yield node, (node.name,), file, (node,)
                if node.name.lower() == "include":
                    target = _unquote(expand(node.args.strip(), variables))
                    included = self.files.get(target)
                    if included is not None:
                        yield from self._walk(included, seen, variables)
            else:
                yield node, (), file, ()

    def find(self, path) -> list[Occurrence]:
        """Every place a path is in the script, includes walked into."""
        wanted = _steps(path)
        found = []
        for node, node_path, file, _chain in self.walk():
            if _matches(node, wanted):
                found.append(Occurrence(node, node_path, file))
        return found

    def commands(self, name: str) -> list[Occurrence]:
        """Every command of one name, in the order they are run."""
        return self.find(name)

    # -------------------------------------------------------------- reading

    def get(self, path, default=None):
        """
        What is at a path, or `default` when nothing is.

        The raw arguments as the script has them, so a value that is still
        '${dt}' comes back as '${dt}'. `resolve().get(...)` gives the expanded
        one.
        """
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
            raise KeyError(f"{path} is not in this script")
        _one(found, path)
        return found[0].value

    def __setitem__(self, path, value) -> None:
        self.set(path, value)

    # ------------------------------------------------------------- changing

    def set(self, path, value) -> Occurrence:
        """
        Change the arguments of the one command at a path.

        Raises `AmbiguousPath` when the script has more than one, naming each
        with its file and line - which is what a bare 'fix' usually is - and
        `KeyError` when it has none; `add` puts a new one in.
        """
        found = self.find(path)
        if not found:
            raise KeyError(
                f"{path} is not in this script; add(path, value) puts it there"
            )
        _one(found, path)
        found[0].node.set(value)
        return found[0]

    def set_all(self, path, value) -> int:
        """Change every command at a path, and say how many there were."""
        found = self.find(path)
        for occurrence in found:
            occurrence.node.set(value)
        return len(found)

    def point_at(self, path, filename) -> str:
        """
        Point a command at a file, keeping whatever else it says.

        `read_data` is not only a file name: 'read_data system.data
        extra/bond/types 2' is one command with the file in front of the part
        that says how to read it, and replacing the whole of its arguments
        would quietly drop that part. Only the first argument changes.

        A command whose file is written as a variable - 'read_data ${myfile}',
        which is how a script filled in by its run script says it - is
        pointed at the file itself rather than having the variable set. A
        '-var myfile ...' on the LAMMPS command line beats a `variable index`
        in the script, so setting the variable here would be a change the run
        script silently undoes.

        Returns what the command now says.
        """
        found = self.find(path)
        if not found:
            raise KeyError(f"{path} is not in this script")
        _one(found, path)

        node = found[0].node
        node.set(" ".join([str(filename)] + node.words[1:]))
        return node.args

    def add(self, path, value="") -> Occurrence:
        """
        Put a command into the script, where it will still be read in time.

        Before the first `run`, `minimize` or anything else in `ACTIONS`,
        because a command after the run happens after the run: a `read_data`
        appended to the end of a script is a `read_data` that never happens.
        A script with no action command at all gets it at the end, which for
        such a script is the same place.

        The name in brackets is dropped - 'fix[2]' adds a `fix`, and what it
        is called is the first of the arguments, because that is where LAMMPS
        keeps it.
        """
        steps = _steps(path)
        if not steps:
            raise InputError("add needs a command to add")

        name, param = steps[0]
        args = "" if value is None else str(value)
        if param and not args.split()[:1] == param.split()[:1]:
            args = f"{param} {args}".strip()

        file = self.files[self.main]
        node = Command(name=name, args=args, indent="", gap=" ",
                       origin=file.name, lineno=0)
        node.edited = True
        file.nodes.insert(_before_the_run(file), node)
        return Occurrence(node, (name,), file)

    def remove(self, path) -> int:
        """Take out every command at a path, and say how many came out."""
        targets = {id(o.node) for o in self.find(path)}
        if not targets:
            return 0

        taken = 0
        for file in self.files.values():
            kept = [node for node in file.nodes if id(node) not in targets]
            taken += len(file.nodes) - len(kept)
            file.nodes = kept
        return taken

    # ------------------------------------------------------------ variables

    def variables(self) -> dict:
        """
        The `variable` commands, in the order the script sets them.

        {'temp': '300', 'out_freq': '2000'}: the name, and what it is set to
        with the style taken off, because the style is how it is set and not
        what it is set to. A formula - `variable v equal 2*lx` - comes back as
        the formula, which is what that variable is.

        Later wins, and a value referring to another variable is expanded with
        what is known by then. LAMMPS itself is fussier than that (an `index`
        variable that already exists is not re-set, and `-var` on the command
        line beats the script), but a script re-setting a variable is passing
        the value on rather than choosing a new one, and the last word is the
        one worth showing.
        """
        values: dict[str, str] = {}
        self._collect(self.files[self.main], values, set())
        return values

    def _collect(self, file: File, values: dict, seen: set) -> None:
        """
        The variables of a file and of what it includes, in order.

        Its own walk rather than `walk`'s: an include can be named by a
        variable, so the variables have to be known before the script can be
        walked at all.
        """
        if file.name in seen:
            return
        seen = seen | {file.name}

        for node in file.nodes:
            if not isinstance(node, Command):
                continue
            if node.name.lower() == "variable":
                name, value = _assignment(node)
                if name:
                    key = next((k for k in values if k == name), name)
                    values[key] = expand(value, values)
            elif node.name.lower() == "include":
                target = _unquote(expand(node.args.strip(), values))
                included = self.files.get(target)
                if included is not None:
                    self._collect(included, values, seen)

    def set_variable(self, name: str, value) -> None:
        """
        Change what a `variable` command sets, or add one when there is none.

        The *first* definition is the one changed, and its style is kept: a
        script that re-sets a variable further down is passing the value on
        rather than choosing a new one.

        A script with no such variable gets one, as `variable NAME index
        VALUE`, at the top and above the first command that is not itself a
        variable - which is both where a variable has to be defined to be of
        any use, and the style the run script's '-var NAME VALUE' overrides,
        so a script filled in here still takes what the launcher says.

        A variable that names an `include` has the includes read again after
        it, so that a script pointed at another piece is holding that piece
        rather than the one it was read with.
        """
        names_include = self._names_an_include(name)
        free = self.free_variables()

        for node, _path, _file, _chain in self.walk():
            if not (isinstance(node, Command)
                    and node.name.lower() == "variable"):
                continue
            words = node.words
            if not words or words[0] != name:
                continue
            style = words[1] if len(words) > 1 else "index"
            node.set(f"{name} {style} {value}".rstrip())
            break
        else:
            file = self.files[self.main]
            node = Command(name="variable", args=f"{name} index {value}",
                           origin=self.main)
            node.edited = True
            file.nodes.insert(_after_leading_variables(file), node)
            if name in free:
                # The one way this can quietly not work. A script using a
                # variable it never sets is a script whose run script passes
                # it in, LAMMPS lets '-var' beat an `index` variable, and a
                # temperature ladder written here would then run five times
                # at whatever temperature the launcher says.
                self.warnings.append(
                    f"{name} was not set in the script and is now 'variable "
                    f"{name} index {value}'; a '-var {name} ...' on the LAMMPS "
                    f"command line beats that, so take it out of the run "
                    f"script or the run will use the launcher's value"
                )

        if names_include:
            self.refollow()

    def _names_an_include(self, name: str) -> bool:
        """Whether an `include` asks for this variable."""
        for file in self.files.values():
            for node in _named(file, "include"):
                if name in _referenced(node.args):
                    return True
        return False

    def free_variables(self) -> list[str]:
        """
        The variables a script uses and never sets.

        These are what something outside the script fills in - almost always
        the run script's '-var myfile system.data -var temp 300', which is how
        a LAMMPS script is templated in practice - and they are found by what
        the script says rather than by guessing at a naming convention.

        '${name}', '$x' and the 'v_name' inside a '$(...)' expression all
        count as using one. A bare 'v_name' elsewhere does not, because
        outside an expression it is as likely to be somebody's file name.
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
        Replace bare tokens anywhere in the script, and say how many lines moved.

        For the placeholders that are not variables at all - a 'DATAFILE' some
        launcher fills in with sed. This knows nothing about that launcher; it
        is told the tokens and replaces them as text.

        Prefer `set_variable` where the placeholder is a `variable` command's
        value: that says what the value *is* rather than what it stood in for.
        """
        changed = 0
        for node, _path, _file, _chain in self.walk():
            raw = getattr(node, "raw", "")
            new = raw
            for token, value in mapping.items():
                new = new.replace(token, str(value))
            if new == raw:
                continue
            changed += 1
            if isinstance(node, Command):
                body, _comment = _strip_comment(new)
                match = _LINE.match(_join(body))
                node.set(match.group(4).strip() if match else "")
            else:
                node.raw = new
        return changed

    # -------------------------------------------------------------- writing

    def text(self) -> str:
        """The main file, as it stands."""
        return self.files[self.main].text()

    def write(self, path, bundle: bool = True) -> list[Path]:
        """
        Write the script out, and say which files were written.

        By default the whole bundle: the main file under `path`, and every
        included file beside it under the name it is included by. A run folder
        then looks like the one the script came from, the launcher that was
        written for it still works, and a diff against the original shows the
        change and nothing else.

        `bundle=False` writes only the main file, for a script that has been
        `resolve`d or whose includes are meant to be found where they are.
        """
        path = Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.files[self.main].text())
        written = [path]

        if not bundle:
            return written
        for name, file in self.files.items():
            if name == self.main:
                continue
            if Path(name).is_absolute() or ".." in Path(name).parts:
                # An include reached for by absolute path is somebody else's
                # file in somebody else's folder; copying it into the run
                # would quietly fork it.
                self.warnings.append(
                    f"{name} is included by an absolute path and was not "
                    f"written into the run folder"
                )
                continue
            target = path.parent / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(file.text())
            written.append(target)
        return written

    # ------------------------------------------------------------ resolving

    def resolve(self, **bindings) -> "Input":
        """
        The script LAMMPS would see: one file, no includes.

        Variables are expanded and includes inlined. `bindings` set variables
        before that happens, which is how a script waiting on its run script
        is resolved without editing it::

            deck.resolve(myfile="system.data", temp=300, dt=0.5)

        A variable that is never set is left as it is written - '${steps}'
        stays '${steps}' - because pretending to know it would be worse than
        showing that it is still open. So is a '$(...)' expression, whose
        value LAMMPS does not work out until the run.

        `if`, `jump` and `label` are copied across as they stand: this
        flattens a script, it does not run one.
        """
        variables = {str(k): str(v) for k, v in bindings.items()}
        flat = File(self.main, [])
        self._flatten(self.files[self.main], flat, variables, set())
        return Input(self.main, {self.main: flat}, list(self.warnings),
                     self.folder)

    def _flatten(self, file: File, into: File, variables: dict,
                 seen: set) -> None:
        seen = seen | {file.name}
        for node in file.nodes:
            if isinstance(node, Command) and node.name.lower() == "include":
                target = _unquote(expand(node.args.strip(), variables))
                included = self.files.get(target)
                if included is not None and target not in seen:
                    self._flatten(included, into, variables, seen)
                    continue
            if isinstance(node, Command):
                if node.name.lower() == "variable":
                    name, value = _assignment(node)
                    if name and name not in variables:
                        variables[name] = expand(value, variables)
                made = Command(
                    name=node.name, args=expand(node.args, variables),
                    indent=node.indent, gap=node.gap, trailing=node.trailing,
                    raw=expand(node.raw, variables), origin=node.origin,
                    lineno=node.lineno,
                )
                # a command that was changed renders itself rather than the
                # text it came in as, and that has to survive being flattened
                # - otherwise resolving a script that was edited gives back
                # the script before the edit, or a blank line for one added
                made.edited = node.edited
                into.nodes.append(made)
            else:
                into.nodes.append(Node(raw=node.raw, origin=node.origin,
                                       lineno=node.lineno))

    def describe(self) -> str:
        """The script in a few lines, for a list of them."""
        said = [f"{self.main}: {self.get('units', '?')} units, "
                f"{self.get('atom_style', '?')} atoms, "
                f"{len(self.find('run')) + len(self.find('minimize'))} run(s)"]
        others = [n for n in self.files if n != self.main]
        if others:
            said.append("includes " + ", ".join(sorted(others)))
        free = self.free_variables()
        if free:
            said.append("waiting on " + ", ".join(free))
        return " · ".join(said)


# --- reading a file into lines --------------------------------------------

def _parse_file(text: str, name: str, path: Path | None = None) -> File:
    """
    One file as a list of nodes.

    A command written over several physical lines with a trailing '&' is one
    node: LAMMPS reads it as one command, and a path that matched only its
    first line would be matching half of one.
    """
    newline = "\r\n" if "\r\n" in text else "\n"
    trailing = text.endswith(("\n", "\r"))
    lines = text.splitlines()

    nodes: list[Node] = []
    number = 0
    while number < len(lines):
        first = number + 1
        raw = [lines[number]]
        body, comment = _strip_comment(lines[number])

        # '&' has to be the last character on the line, so a line with a
        # comment on it never continues - which is why the comment is taken
        # off first and the join is of what is left
        while body.rstrip().endswith("&") and number + 1 < len(lines):
            number += 1
            raw.append(lines[number])
            more, comment = _strip_comment(lines[number])
            body = body.rstrip()[:-1].rstrip() + " " + more.strip()

        common = {"raw": "\n".join(raw), "origin": name, "lineno": first}
        stripped = body.strip()
        if not stripped:
            nodes.append(Comment(**common) if comment.strip() else Blank(**common))
        else:
            match = _LINE.match(body)
            nodes.append(Command(
                name=match.group(2), args=match.group(4).strip(),
                indent=match.group(1), gap=match.group(3),
                # the gap the comment sat behind is kept with it, so that a
                # line of pair_coeff whose comment says which atoms they are
                # is still readable once one of its numbers has changed
                trailing=_spacing(body) + comment if comment else "",
                **common,
            ))
        number += 1

    return File(name, nodes, path, newline, trailing)


def _strip_comment(line: str) -> tuple:
    """
    A line split into its body and its trailing comment.

    Quotes are respected, because a `fix print` says what to print in them and
    a '#' inside one is part of the message; so is a backslash, which is how
    LAMMPS writes a '#' that is not a comment.
    """
    quote = None
    index = 0
    while index < len(line):
        char = line[index]
        if char == "\\":
            index += 2
            continue
        if quote:
            if char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char == "#":
            return line[:index], line[index:]
        index += 1
    return line, ""


def _spacing(body: str) -> str:
    """The white space a trailing comment sat behind, or one space."""
    return body[len(body.rstrip()):] or "  "


def _join(body: str) -> str:
    """A command's text as one line, whatever it was written over."""
    return " ".join(part.rstrip().rstrip("&").strip()
                    for part in body.split("\n")) if "\n" in body else body


def _copy_node(node: Node) -> Node:
    clone = node.__class__.__new__(node.__class__)
    clone.__dict__.update(node.__dict__)
    return clone


def _current(node: Node) -> str:
    """
    What a line says now, which is not `raw` once it has been edited.

    Anything asking what the script refers to has to ask this rather than the
    text it was read as, or a command pointed at another file goes on being
    reported as asking for the one it used to.
    """
    return "\n".join(node.lines()) if node.edited else node.raw


def _named(file: File, name: str) -> list:
    """Every command of one name in one file."""
    return [node for node in file.nodes
            if isinstance(node, Command) and node.name.lower() == name.lower()]


def _assignment(node: Command) -> tuple:
    """
    A `variable` command as the name it sets and the value it sets it to.

    'temp equal 300' -> ('temp', '300'); the style in the middle is how it is
    set, not what it is set to. A `variable x delete` sets nothing and comes
    back with no name, so that deleting one is not read as setting it to ''.
    """
    words = node.words
    if not words:
        return "", ""
    if len(words) > 1 and words[1].lower() == "delete":
        return "", ""
    return words[0], " ".join(words[2:])


def _before_the_run(file: File) -> int:
    """Where a command `add` has to make goes: before the run happens."""
    for position, node in enumerate(file.nodes):
        if isinstance(node, Command) and node.name.lower() in ACTIONS:
            return position
    return len(file.nodes)


def _after_leading_variables(file: File) -> int:
    """
    Where a new `variable` goes: under the header, above everything else.

    After the comment a script opens with and after the variables already at
    the top, and before the first command that does anything - which is both
    where a variable has to be to be of any use and where somebody reading the
    script would look for one.
    """
    index = 0
    for position, node in enumerate(file.nodes):
        if isinstance(node, (Blank, Comment)):
            if index == position:       # still in the lines the script opens with
                index = position + 1
            continue
        if isinstance(node, Command) and node.name.lower() == "variable":
            index = position + 1
            continue
        break
    return index


# --- paths ----------------------------------------------------------------

def _steps(path) -> list:
    """'fix[2]' -> [('fix', '2')]; 'units' -> [('units', '')]."""
    if isinstance(path, (list, tuple)):
        parts = [str(p) for p in path]
    else:
        parts = [str(path).strip()]

    steps = []
    for part in parts:
        match = _STEP.match(part.strip())
        if not match:
            continue
        steps.append((match.group(1).strip(), (match.group(2) or "").strip()))
    return [step for step in steps if step[0]]


def _matches(node: Node, wanted: list) -> bool:
    """
    Whether a command is the one a path names.

    The name, and - when the path says one - the start of the arguments: what
    a command is called is its first argument in LAMMPS, whether that is a fix
    ID, a variable name or a pair of atom types, so matching the start of them
    picks out the right one without a table of which commands are named.
    """
    if not wanted or not isinstance(node, Command):
        return False
    name, param = wanted[0]
    if node.name.lower() != name.lower():
        return False
    if not param:
        return True

    asked = param.split()
    words = node.words[:len(asked)]
    return len(words) == len(asked) and all(
        a.lower() == b.lower() for a, b in zip(words, asked))


def _one(found: list, path) -> None:
    """Refuse a path that is in the script more than once, saying where."""
    if len(found) <= 1:
        return
    where = "\n  ".join(f"{o.node.where()}: {o.node.name} {o.value}".rstrip()
                        for o in found)
    raise AmbiguousPath(
        f"{path} is in this script {len(found)} times:\n  {where}\n"
        f"'{path}[...]' picks one out by the start of its arguments; "
        f"set_all() writes to every one, and find() lists them."
    )


# --- variables ------------------------------------------------------------

def expand(text: str, variables: dict) -> str:
    """
    '${name}' and '$x' replaced by what is known, the rest left alone.

    '$(...)' is left alone whatever is known, because LAMMPS works it out
    itself at the moment it reads the line and its value is not a thing this
    library has.
    """
    if not text or "$" not in text:
        return text

    def one(match):
        return variables.get(match.group(1), match.group(0))

    return _BARE.sub(one, _BRACED.sub(one, text))


def _referenced(text: str) -> list[str]:
    """Every variable a line asks for; see `Input.free_variables`."""
    if not text or "$" not in text:
        return []
    found = [m.group(1) for m in _BRACED.finditer(text)] + \
            [m.group(1) for m in _BARE.finditer(text)]
    for expression in _IMMEDIATE.finditer(text):
        found += [m.group(1) for m in _REFERENCE.finditer(expression.group(1))]
    return found


def _unquote(text: str) -> str:
    text = text.strip()
    if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    return text


def _key(name) -> str:
    """An include is matched by its file name, whatever path it is given by."""
    return Path(str(name)).name.lower()
