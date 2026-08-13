"""
CP2K input decks: read one, change one thing, write it back.

    deck = Input.read("energy.inp")
    for temperature in (300, 400, 500):
        run = deck.copy()
        run["MOTION/MD/TEMPERATURE"] = temperature
        run.set_variable("PROJECT_NAME", f"dimer-{temperature}K")
        run.write(f"runs/{temperature}K/energy.inp")

What this is not
----------------
It is not a validator and it knows no keywords. There is no schema here: a
section is a name and some children, a keyword is a name and a string, and
what either of them means is CP2K's business. That is deliberate, and it is
what makes the three hard cases work:

    a new CP2K version  - a release that renames, adds or drops keywords
                          changes nothing here, because nothing here has an
                          opinion about what a keyword is called
    a template          - 'RUN_TYPE EXTERNAL_RUN_TYPE', waiting for a sed in
                          somebody's launcher, is not valid CP2K and any
                          validating reader rejects it; an opaque string
                          reads it without noticing
    somebody else's way - @SET, @IF, @include, .inc splits, bare &END, three
                          BASIS_SET_FILE_NAME lines in a row: all of it is
                          kept as written rather than normalised into the
                          shape this library would have chosen

Nothing is lost
---------------
Every line keeps the text it came in as - comments, blank lines, alignment,
the preprocessor, the order things were written in - and is written back
unchanged unless it was edited. Reading a deck and writing it out gives the
same bytes; changing a temperature changes one line and leaves the diff at
that. A workflow can therefore hand a modified deck back to the person whose
deck it was.

The preprocessor is part of the deck
------------------------------------
`@SET`, `@IF/@ELSE/@ENDIF` and `@include` are nodes, not something resolved
away at read time. An include is followed - so a keyword living in an .inc is
found and edited where it lives - but it stays an include, and writing gives
back the .inp and its .inc files rather than one flattened file.

`resolve()` is there when the flat thing is what is wanted: it expands the
variables, takes the @IF branches and inlines the includes, giving the deck
CP2K itself would see. Reading a value is done on the resolved deck; editing
is done on the unresolved one.
"""
from __future__ import annotations

import re
from pathlib import Path

from .errors import AmbiguousPath, InputError

# '${NAME}' and bare '$NAME', which is what CP2K expands
_BRACED = re.compile(r"\$\{([A-Za-z_]\w*)\}")
_BARE = re.compile(r"\$([A-Za-z_]\w*)")
# a line: leading space, first word, the gap, the rest
_LINE = re.compile(r"^(\s*)(\S+)(\s*)(.*)$")
# '@DIRECTIVE rest'
_DIRECTIVE = re.compile(r"^@(\w+)\s*(.*)$", re.DOTALL)
# a path step, 'KIND' or 'KIND[C]'
_STEP = re.compile(r"^([^\[\]]+?)\s*(?:\[(.*)\])?$")

MAX_INCLUDE_DEPTH = 20


# `InputError` and `AmbiguousPath` are still imported from here, and are
# `d2d.inputs.errors`': one deck that could not be read is the same thing to
# whoever is holding it whether CP2K or LAMMPS wrote it.
__all__ = ["AmbiguousPath", "Input", "InputError", "expand"]


# --- the lines a deck is made of ------------------------------------------

class Node:
    """
    One line of a deck.

    `raw` is the line exactly as it was read and is what gets written back,
    which is what keeps a deck that was only read from coming out reformatted.
    A node that has been edited renders itself instead, keeping the leading
    space and the gap it had so that the diff is the one line that changed.
    """

    kind = "line"

    def __init__(self, raw: str = "", origin: str = "", lineno: int = 0,
                 conditions: tuple = ()):
        self.raw = raw
        self.origin = origin        # which file it came out of
        self.lineno = lineno        # 1-based, for saying where something is
        self.conditions = conditions   # the @IF guards it sits under
        self.edited = False

    def lines(self) -> list[str]:
        return [self.raw]

    def where(self) -> str:
        """Where this line is, as it would be said in a message."""
        said = f"{self.origin}:{self.lineno}" if self.origin else f"line {self.lineno}"
        if self.conditions:
            said += " under " + " and ".join(self.conditions)
        return said


class Blank(Node):
    kind = "blank"


class Comment(Node):
    kind = "comment"


class Commented(Node):
    """
    A piece of a deck that has been commented out, kept as it was written.

    What `Input.comment_out` leaves behind: the lines are still there, with a
    '#' in front of each, so that whoever opens the run folder can see what
    was turned off and turn it back on by hand. It is one node rather than one
    per line because it stands where the section stood, and nothing that walks
    the deck should find a keyword inside a comment.
    """

    kind = "comment"

    def __init__(self, lines, **rest):
        lines = list(lines)
        super().__init__(raw=lines[0] if lines else "", **rest)
        self.commented = lines

    def lines(self) -> list[str]:
        return list(self.commented)


class Keyword(Node):
    """A 'NAME value' line. The value is a string; CP2K decides what it means."""

    kind = "keyword"

    def __init__(self, name: str, value: str, indent: str = "  ", gap: str = " ",
                 trailing: str = "", **rest):
        super().__init__(**rest)
        self.name = name
        self.value = value
        self.indent = indent
        self.gap = gap
        self.trailing = trailing     # an end-of-line comment, kept as it was

    def set(self, value) -> None:
        value = "" if value is None else str(value)
        if value != self.value:
            self.value = value
            self.edited = True

    def lines(self) -> list[str]:
        if not self.edited:
            return [self.raw]
        gap = self.gap or " "
        body = f"{self.indent}{self.name}{gap}{self.value}" if self.value else \
            f"{self.indent}{self.name}"
        return [body + self.trailing]


class Directive(Node):
    """`@SET`, `@IF`, `@ELSE`, `@ENDIF`, `@include`, or one we do not know."""

    kind = "directive"

    def __init__(self, name: str, rest: str, indent: str = "", gap: str = " ",
                 **kw):
        super().__init__(**kw)
        self.name = name.upper()
        self.written = name          # '@include' and '@INCLUDE' are both used
        self.rest = rest
        self.indent = indent
        self.gap = gap

    # An @SET is 'NAME value'; the rest of the directives have no such shape.
    @property
    def variable(self) -> str:
        if self.name != "SET":
            return ""
        match = _LINE.match(self.rest)
        return match.group(2) if match else ""

    @property
    def variable_value(self) -> str:
        match = _LINE.match(self.rest)
        return match.group(4).strip() if match else ""

    def set_value(self, value) -> None:
        """Change what an @SET assigns, leaving its alignment alone."""
        match = _LINE.match(self.rest)
        if not match:
            return
        _, name, gap, _old = match.groups()
        self.rest = f"{name}{gap}{value}"
        self.edited = True

    def lines(self) -> list[str]:
        if not self.edited:
            return [self.raw]
        return [f"{self.indent}@{self.written}{self.gap}{self.rest}".rstrip()]


class Section(Node):
    """
    `&NAME param ... &END NAME`, and the things inside it.

    The root of a file is one of these with no name, which is what lets an
    .inc holding several top-level sections be spliced in wherever it is
    included.
    """

    kind = "section"

    def __init__(self, name: str = "", param: str = "", indent: str = "",
                 gap: str = " ", trailing: str = "", **rest):
        super().__init__(**rest)
        self.name = name
        self.param = param
        self.indent = indent
        self.gap = gap
        self.trailing = trailing
        self.children: list[Node] = []
        self.end_raw: str | None = None   # the '&END' line as it was written

    @property
    def is_root(self) -> bool:
        return not self.name

    def set_param(self, param) -> None:
        param = "" if param is None else str(param)
        if param != self.param:
            self.param = param
            self.edited = True

    def lines(self) -> list[str]:
        out = []
        if not self.is_root:
            if self.edited:
                head = f"{self.indent}&{self.name}"
                if self.param:
                    head += f"{self.gap or ' '}{self.param}"
                out.append(head + self.trailing)
            else:
                out.append(self.raw)
        for child in self.children:
            out.extend(child.lines())
        if not self.is_root and self.end_raw is not None:
            out.append(self.end_raw)
        return out


# --- one file of a deck ---------------------------------------------------

class File:
    """One .inp or .inc: its tree, and where it came from."""

    def __init__(self, name: str, root: Section, path: Path | None = None,
                 newline: str = "\n", trailing_newline: bool = True):
        self.name = name
        self.root = root
        self.path = path
        self.newline = newline
        self.trailing_newline = trailing_newline

    def text(self) -> str:
        body = self.newline.join(self.root.lines())
        return body + self.newline if self.trailing_newline and body else body

    def copy(self) -> "File":
        clone = File(self.name, _copy_section(self.root), self.path,
                     self.newline, self.trailing_newline)
        return clone


class Occurrence:
    """One place a path was found: the node, and enough to say where."""

    def __init__(self, node: Node, path: tuple, file: File):
        self.node = node
        self.path = path
        self.file = file

    @property
    def value(self) -> str:
        return getattr(self.node, "value", getattr(self.node, "param", ""))

    def __repr__(self) -> str:
        return f"<{'/'.join(self.path)} at {self.node.where()}>"


# --- the deck -------------------------------------------------------------

class Input:
    """
    A CP2K deck: one main file, and the files it includes.

    Paths address a keyword or a section from the top, case does not matter,
    and a repeated section can be picked out by its parameter::

        deck["GLOBAL/RUN_TYPE"]                       # 'ENERGY'
        deck["FORCE_EVAL/SUBSYS/KIND[C]/BASIS_SET"]   # the carbon kind
        deck["FORCE_EVAL/DFT/SCF/EPS_SCF"] = "1.0E-7"

    A path that is in the deck twice - the two halves of an @IF/@ELSE, or two
    included files - raises `AmbiguousPath` rather than picking one. `find`
    lists them, `set_all` writes to every one.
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
        Read a deck, following its includes when they can be found.

        An include that is not there is left as it is and noted in
        `warnings`: half a deck is still worth reading, and saying which file
        is missing is more use than refusing.
        """
        path = Path(path).expanduser()
        text = path.read_text(errors="replace")
        return cls.from_text(text, name=path.name, folder=path.parent,
                             follow_includes=follow_includes)

    @classmethod
    def new(cls, project: str = "project", run_type: str = "ENERGY",
            name: str = "input.inp") -> "Input":
        """
        An empty deck to build on: the two sections CP2K always wants.

        Deliberately bare. A skeleton with a basis set, a functional and a
        cutoff in it would be this library choosing the method for a run,
        which is not its place - `add` puts in what the run actually needs::

            deck = Input.new("water", "GEO_OPT")
            deck.add("FORCE_EVAL/DFT/MGRID/CUTOFF", 400)
        """
        text = (
            "&GLOBAL\n"
            f"  PROJECT {project}\n"
            f"  RUN_TYPE {run_type}\n"
            "  PRINT_LEVEL MEDIUM\n"
            "&END GLOBAL\n"
            "\n"
            "&FORCE_EVAL\n"
            "  METHOD QS\n"
            "&END FORCE_EVAL\n"
        )
        return cls.from_text(text, name=name, follow_includes=False)

    @classmethod
    def from_text(cls, text: str, name: str = "input.inp", folder=None,
                  follow_includes: bool = True, files: dict | None = None
                  ) -> "Input":
        """
        Read a deck out of text.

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
            self.warnings.append(f"@include nested more than "
                                 f"{MAX_INCLUDE_DEPTH} deep, stopped")
            return

        variables = self.variables()
        for node in _directives(self.files[name].root, "INCLUDE"):
            target = _unquote(expand(node.rest.strip(), variables))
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
        What the deck includes, by the name it asks for it under.

        {'motion-md-npt.inc': the @include that names it}, with variables
        expanded - '@include ${MOTION_FILE}' comes back under the file it
        currently names, because that is the file the deck is asking for.
        """
        variables = self.variables()
        found = {}
        for file in self.files.values():
            for node in _directives(file.root, "INCLUDE"):
                target = _unquote(expand(node.rest.strip(), variables))
                if target:
                    found.setdefault(target, node)
        return found

    def refollow(self) -> None:
        """
        Read the includes again, after something that names one changed.

        An @include is followed once, when the deck is read, and what it
        names can be a variable: '@include ${MOTION_FILE}'. Change that
        variable and the deck would otherwise go on holding the file it first
        read - reporting a &MOTION it no longer has, and writing the old file
        into the run folder under a name the deck no longer asks for, which
        is a run folder whose include is missing.
        """
        self.files = {self.main: self.files[self.main]}
        self._follow(self.main, self._supplied, depth=0)
        # a deck refollowed several times would otherwise collect the same
        # 'cannot find' line once per attempt
        self.warnings = list(dict.fromkeys(self.warnings))

    def replace_include(self, name: str, source) -> str:
        """
        Point an @include at another file, and read that one instead.

        The deck's own way of swapping a piece out, for a deck that keeps its
        pieces in .inc files: one that has its &MOTION in 'motion-md-npt.inc'
        becomes a geometry optimisation by including 'motion-geoopt.inc', and
        the run folder gets that file, under that name, beside the deck.

        An include written as '@include ${MOTION_FILE}' has its variable set
        rather than its line rewritten, because the variable is how that deck
        says which file it wants - and a deck varied over four motion files
        is then varied the way any other variable is.

        Returns the name the deck now includes.
        """
        node = self.includes().get(name) or self.includes().get(_key(name))
        if node is None:
            raise KeyError(f"{name} is not included by this deck; it includes "
                           f"{', '.join(self.includes()) or 'nothing'}")

        source = Path(str(source)).expanduser()
        try:
            text = source.read_text(errors="replace")
        except OSError as exc:
            raise InputError(f"{source}: {exc}") from None

        # kept by name so that the file is found wherever it came from: a
        # motion block picked out of somebody else's folder is still written
        # into the run folder beside the deck that asks for it
        self._supplied[_key(source.name)] = text

        wanted = _referenced(node.rest)
        if len(wanted) == 1 and _unquote(node.rest.strip()) == f"${{{wanted[0]}}}":
            self.set_variable(wanted[0], source.name)
        else:
            node.rest = source.name
            node.edited = True
            self.refollow()
        return source.name

    # ------------------------------------------------------------- walking

    def walk(self):
        """
        Every node of the deck, in the order CP2K would read them.

        An @include is walked into at the point it sits, so a keyword in an
        .inc has the path it has in the finished deck rather than the path it
        has in its own file.

        Yields (node, path, file, chain), `chain` being the nodes the path
        names - the enclosing sections, and the node itself when it is one of
        the things a path can end on. That is what lets '&KIND[C]' pick out
        one of several same-named sections partway along a path.
        """
        # worked out once here rather than per include: the names of the files
        # to walk into are themselves usually variables ('@include ${XC_FILE}')
        variables = self.variables()
        yield from self._walk(self.files[self.main], (), (), set(), variables)

    def _walk(self, file: File, prefix: tuple, chain: tuple, seen: set,
              variables: dict):
        if file.name in seen:      # a file that includes itself, directly or not
            return
        seen = seen | {file.name}
        yield from self._walk_section(file.root, prefix, chain, file, seen,
                                      variables)

    def _walk_section(self, section: Section, prefix: tuple, chain: tuple,
                      file: File, seen: set, variables: dict):
        for child in section.children:
            if isinstance(child, Section):
                path = prefix + (child.name,)
                nodes = chain + (child,)
                yield child, path, file, nodes
                yield from self._walk_section(child, path, nodes, file, seen,
                                              variables)
            elif isinstance(child, Keyword):
                yield child, prefix + (child.name,), file, chain + (child,)
            elif isinstance(child, Directive) and child.name == "INCLUDE":
                yield child, prefix, file, chain
                target = _unquote(expand(child.rest.strip(), variables))
                included = self.files.get(target)
                if included is not None:
                    yield from self._walk(included, prefix, chain, seen,
                                          variables)
            else:
                yield child, prefix, file, chain

    def find(self, path) -> list[Occurrence]:
        """Every place a path is in the deck, includes walked into."""
        wanted = _steps(path)
        found = []
        for node, node_path, file, chain in self.walk():
            if _matches(node, node_path, chain, wanted):
                found.append(Occurrence(node, node_path, file))
        return found

    def sections(self, path) -> list[Occurrence]:
        """Only the sections at a path, not the keywords."""
        return [o for o in self.find(path) if isinstance(o.node, Section)]

    # -------------------------------------------------------------- reading

    def get(self, path, default=None):
        """
        What is at a path, or `default` when nothing is.

        The raw text as the deck has it, so a value that is still '${CUTOFF}'
        comes back as '${CUTOFF}'. `resolve().get(...)` gives the expanded one.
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
            raise KeyError(f"{path} is not in this deck")
        _one(found, path)
        return found[0].value

    def __setitem__(self, path, value) -> None:
        self.set(path, value)

    # ------------------------------------------------------------- changing

    def set(self, path, value) -> Occurrence:
        """
        Change the one thing at a path.

        Raises `AmbiguousPath` when there is more than one, naming each with
        its file and the @IF it sits under, and `KeyError` when there is
        none - `add` puts a new one in.
        """
        found = self.find(path)
        if not found:
            raise KeyError(
                f"{path} is not in this deck; add(path, value) puts it there"
            )
        _one(found, path)
        _assign(found[0].node, value)
        return found[0]

    def set_all(self, path, value) -> int:
        """Change every occurrence of a path, and say how many there were."""
        found = self.find(path)
        for occurrence in found:
            _assign(occurrence.node, value)
        return len(found)

    def add(self, path, value="") -> Occurrence:
        """
        Put a keyword or a section into the deck, making the way to it.

        The sections along the path that are not there are made; the last
        step is a keyword when a value is given and a section when it is not.
        A section that is already there is not made twice.
        """
        steps = _steps(path)
        if not steps:
            raise InputError("add needs a path")

        *branch, leaf = steps
        parent, file = self._reach(branch)

        name, _param = leaf
        node = Keyword(name=name, value="" if value is None else str(value),
                       indent=_inside(parent), gap=" ",
                       origin=file.name, lineno=0)
        node.edited = True
        parent.children.append(node)
        return Occurrence(node, tuple(step[0].upper() for step in steps), file)

    def add_section(self, path, param: str = "") -> Occurrence:
        """Make a section (and the ones above it), or find the one there."""
        steps = _steps(path)
        parent, file = self._reach(steps)
        if param:
            parent.set_param(param)
        return Occurrence(parent, tuple(step[0].upper() for step in steps), file)

    def graft(self, path, other: "Input", from_path=None) -> Occurrence:
        """
        Put a section of another deck into this one, in place of its own.

        How a deck is given a piece it does not have, out of one that does -
        the &MOTION of a run that was optimised properly, the &XC of a
        functional somebody settled on::

            deck.graft("MOTION", Input.read("motion-geoopt.inc"))

        The section comes across whole and written as it was written, and
        replaces whatever this deck had at `path`, in the file that had it -
        so a deck keeping its motion in an .inc keeps it there. A deck with
        nothing at `path` has it made, the way `add_section` would.

        `other` is any deck or fragment: an .inp, or the .inc a piece is kept
        in on its own. `from_path` says where to take it from when the two
        decks keep it in different places.

        Nothing here knows what a &MOTION is. This is the one operation 'use
        the settings from over there' needs, and what is worth taking is the
        caller's to say.
        """
        steps = _steps(path)
        if not steps:
            raise InputError("graft needs a path")

        wanted = from_path or path
        found = [o for o in other.find(wanted) if isinstance(o.node, Section)]
        if not found:
            raise InputError(f"there is no {wanted} in {other.main} to take")
        _one(found, wanted)

        taken = _copy_section(found[0].node)
        name, param = steps[-1]
        if taken.name.upper() != name.upper():
            taken.name = name
            taken.edited = True
            taken.end_raw = f"{taken.indent}&END {name}"
        if param:
            taken.set_param(param)

        here = [o for o in self.find(path) if isinstance(o.node, Section)]
        if here:
            _one(here, path)
            for file in self.files.values():
                parent, at = _parent_of(file.root, here[0].node)
                if parent is not None:
                    taken.origin = file.name
                    parent.children[at] = taken
                    return Occurrence(taken, _upper(steps), file)

        parent, file = self._reach(steps[:-1])
        taken.origin = file.name
        parent.children.append(taken)
        return Occurrence(taken, _upper(steps), file)

    def remove(self, path) -> int:
        """
        Take out everything at a path, and say how much came out.

        Removing a section takes what is inside it too, which is what taking
        &MOTION out of a deck to make a single point should do.
        """
        # Found first, then dropped by identity: `find` knows where a node
        # sits in the finished deck, which a walk of one .inc on its own does
        # not - &DFT is at the root of dft-common-params.inc and at
        # FORCE_EVAL/DFT once it has been included.
        targets = {id(o.node) for o in self.find(path)}
        if not targets:
            return 0
        return sum(_drop(file.root, targets) for file in self.files.values())

    def comment_out(self, path, marker: str = "#") -> int:
        """
        Comment out everything at a path, and say how much went.

        `remove` with the lines left in the file. Which is what somebody
        editing a deck by hand does to a section that is in the way - an
        &EXT_RESTART naming a file the new run has no business restarting from
        - because the next person to open the folder can see what was turned
        off, and turn it back on.

        A section goes with everything inside it, and a path that is already
        commented out is not there to be found, so pressing it twice does
        nothing the second time.
        """
        targets = {id(o.node) for o in self.find(path)}
        if not targets:
            return 0
        return sum(_comment(file.root, targets, marker)
                   for file in self.files.values())

    def _reach(self, steps) -> tuple:
        """
        The section at a path, making any of it that is not there.

        Each step is looked for in the deck as it now stands, so a section
        made one step ago is found on the next - and a step that is already
        there twice is refused rather than picked between.
        """
        file = self.files[self.main]
        node = file.root

        for depth, (name, param) in enumerate(steps):
            query = "/".join(f"{n}[{p}]" if p else n
                             for n, p in steps[:depth + 1])
            found = [o for o in self.find(query) if isinstance(o.node, Section)]
            if found:
                _one(found, query)
                node, file = found[0].node, found[0].file
                continue

            # indented against the section it goes in rather than against its
            # depth in the deck: an .inc holding &DFT starts at column 0 even
            # though &DFT sits two deep once it has been included
            made = Section(name=name, param=param or "", indent=_inside(node),
                           gap=" ", origin=file.name, lineno=0)
            made.edited = True
            made.end_raw = f"{made.indent}&END {name}"
            node.children.append(made)
            node = made
        return node, file

    # ------------------------------------------------------------ variables

    def variables(self) -> dict:
        """
        The `@SET` variables, in the order the deck sets them.

        Later wins, as it does in CP2K, and a value referring to another
        variable is expanded with what is known by then.
        """
        values: dict[str, str] = {}
        self._collect(self.files[self.main], values, set())
        return values

    def _collect(self, file: File, values: dict, seen: set) -> None:
        """
        The @SET values of a file and of what it includes, in order.

        Its own walk rather than `walk`'s: an include is named by a variable
        as often as not, so the variables have to be known before the deck
        can be walked at all.
        """
        if file.name in seen:
            return
        seen = seen | {file.name}
        self._collect_section(file.root, values, seen)

    def _collect_section(self, section: Section, values: dict, seen: set) -> None:
        for child in section.children:
            if isinstance(child, Section):
                self._collect_section(child, values, seen)
            elif isinstance(child, Directive):
                if child.name == "SET" and child.variable:
                    name = child.variable
                    key = next((k for k in values if k.upper() == name.upper()),
                               name)
                    values[key] = expand(child.variable_value, values)
                elif child.name == "INCLUDE":
                    target = _unquote(expand(child.rest.strip(), values))
                    included = self.files.get(target)
                    if included is not None:
                        self._collect(included, values, seen)

    def set_variable(self, name: str, value) -> None:
        """
        Change what a `@SET` assigns, or add one when the deck has none.

        The *first* definition is the one changed. A deck that re-sets a
        variable further down is passing the value on rather than choosing a
        new one - '@SET WFN_FILE ${WFN_FILE}' inside a &FORCE_EVAL is the
        usual way of scoping it - so changing the first is what makes the
        later ones follow.

        A variable that names an @include has the includes read again after
        it, so that a deck pointed at another piece is holding that piece
        rather than the one it was read with.
        """
        names_include = self._names_an_include(name)

        for node, _path, _file, _chain in self.walk():
            if (isinstance(node, Directive) and node.name == "SET"
                    and node.variable.upper() == name.upper()):
                node.set_value(value)
                break
        else:
            root = self.files[self.main].root
            node = Directive(name="SET", rest=f"{name} {value}",
                             origin=self.main)
            node.edited = True
            root.children.insert(_after_leading_sets(root), node)

        if names_include:
            self.refollow()

    def _names_an_include(self, name: str) -> bool:
        """Whether an @include asks for this variable."""
        wanted = name.upper()
        for file in self.files.values():
            for node in _directives(file.root, "INCLUDE"):
                if any(asked.upper() == wanted
                       for asked in _referenced(node.rest)):
                    return True
        return False

    def free_variables(self) -> list[str]:
        """
        The variables a deck uses and never sets.

        These are what something outside the deck is expected to fill in -
        a launcher, a queue script, a workflow - and they are found by what
        the deck says rather than by guessing at a naming convention, so a
        deck templated any which way reports the same list.
        """
        known = {name.upper() for name in self.variables()}
        used: list[str] = []
        for node, _path, _file, _chain in self.walk():
            for name in _referenced(_current(node)):
                if name.upper() not in known and name not in used:
                    used.append(name)
        return used

    def substitute(self, mapping: dict) -> int:
        """
        Replace bare tokens anywhere in the deck, and say how many lines moved.

        For the placeholders that are not variables at all - the
        'EXTERNAL_RUN_TYPE' a sed in somebody's launcher fills in. This knows
        nothing about that launcher; it is told the tokens and replaces them
        as text, so it works the same whether the deck is filled in by sed,
        envsubst, jinja or a hand edit.

        Prefer `set_variable` where the placeholder is the value of an @SET:
        that says what the value *is* rather than what it was standing in for.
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
            body = _strip_comment(new)[0]
            if isinstance(node, Keyword):
                match = _LINE.match(body)
                node.set(match.group(4).strip() if match else "")
            elif isinstance(node, Directive):
                match = _DIRECTIVE.match(body.strip())
                if match:
                    node.rest = match.group(2).strip()
                    node.edited = True
                else:
                    node.raw = new
            elif isinstance(node, Section):
                node.set_param(_section_head(body)[1])
            else:
                node.raw = new
        return changed

    # -------------------------------------------------------------- writing

    def text(self) -> str:
        """The main file, as it stands."""
        return self.files[self.main].text()

    def write(self, path, bundle: bool = True) -> list[Path]:
        """
        Write the deck out, and say which files were written.

        By default the whole bundle: the main file under `path`, and every
        included file beside it under the name it is included by. A run
        folder then looks like the one the deck came from, the launcher that
        was written for it still works, and a diff against the original shows
        the change and nothing else.

        `bundle=False` writes only the main file, for a deck that has been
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
        The deck CP2K would see: one file, no directives.

        Variables are expanded, @IF branches taken and includes inlined.
        `bindings` set variables before that happens, which is how a deck
        waiting on a launcher is resolved without editing it::

            deck.resolve(RESTART="FALSE", SAVE_PDOS="TRUE")

        A variable that is never set is left as it is written - '${CELLFILE}'
        stays '${CELLFILE}' - because pretending to know it would be worse
        than showing that it is still open.
        """
        variables = {k.upper(): str(v) for k, v in bindings.items()}
        root = Section(origin=self.main)
        flat = File(self.main, root)
        self._flatten(self.files[self.main], root, variables, set(), [])
        return Input(self.main, {self.main: flat}, list(self.warnings),
                     self.folder)

    def _flatten(self, file: File, into: Section, variables: dict, seen: set,
                 conditions: list) -> None:
        seen = seen | {file.name}
        self._flatten_section(file.root, into, file, variables, seen, conditions)

    def _flatten_section(self, section: Section, into: Section, file: File,
                         variables: dict, seen: set, conditions: list) -> None:
        for child in section.children:
            if not all(conditions):
                # inside a branch that is not taken; only the directives that
                # close it still matter
                if isinstance(child, Directive) and child.name in _BRANCHING:
                    _branch(child, conditions, variables)
                continue

            if isinstance(child, Directive):
                if child.name in _BRANCHING:
                    _branch(child, conditions, variables)
                elif child.name == "SET":
                    name = child.variable
                    if name and name.upper() not in variables:
                        variables[name.upper()] = expand(
                            child.variable_value, variables)
                elif child.name == "INCLUDE":
                    target = _unquote(expand(child.rest.strip(), variables))
                    included = self.files.get(target)
                    if included is not None and target not in seen:
                        self._flatten(included, into, variables, seen, conditions)
                continue

            if isinstance(child, Section):
                made = Section(
                    name=child.name, param=expand(child.param, variables),
                    indent=child.indent, gap=child.gap, trailing=child.trailing,
                    raw=expand(child.raw, variables), origin=child.origin,
                    lineno=child.lineno,
                )
                made.end_raw = child.end_raw
                # a node that was changed renders itself rather than the text
                # it came in as, and that has to survive being flattened -
                # otherwise resolving an edited deck gives back the deck
                # before the edit, or a blank line for a keyword that was added
                made.edited = child.edited
                into.children.append(made)
                self._flatten_section(child, made, file, variables, seen,
                                      conditions)
            elif isinstance(child, Keyword):
                kept = Keyword(
                    name=child.name, value=expand(child.value, variables),
                    indent=child.indent, gap=child.gap, trailing=child.trailing,
                    raw=expand(child.raw, variables), origin=child.origin,
                    lineno=child.lineno,
                )
                kept.edited = child.edited
                into.children.append(kept)
            else:
                into.children.append(Node(raw=child.raw, origin=child.origin,
                                          lineno=child.lineno))

    def describe(self) -> str:
        """The deck in a few lines, for a list of them."""
        run_type = self.get("GLOBAL/RUN_TYPE", "?")
        project = self.get("GLOBAL/PROJECT", self.get("GLOBAL/PROJECT_NAME", "?"))
        others = [n for n in self.files if n != self.main]
        said = [f"{self.main}: RUN_TYPE {run_type}, PROJECT {project}"]
        if others:
            said.append("includes " + ", ".join(sorted(others)))
        free = self.free_variables()
        if free:
            said.append("waiting on " + ", ".join(free))
        return " · ".join(said)


# --- reading a file into a tree -------------------------------------------

_BRANCHING = {"IF", "ELSE", "ENDIF"}


def _parse_file(text: str, name: str, path: Path | None = None) -> File:
    """
    One file as a tree of nodes.

    The @IF nesting is tracked across the whole file rather than per section,
    because the preprocessor runs over the text before CP2K sees any
    sections: an @IF is free to open outside a section and close inside one.
    Every node remembers which guards it sat under, which is what lets an
    ambiguous path say *why* it is ambiguous.
    """
    newline = "\r\n" if "\r\n" in text else "\n"
    trailing = text.endswith(("\n", "\r"))
    lines = text.splitlines()

    root = Section(origin=name)
    stack = [root]
    conditions: list[str] = []

    for number, raw in enumerate(lines, start=1):
        body, comment = _strip_comment(raw)
        stripped = body.strip()
        common = {"raw": raw, "origin": name, "lineno": number,
                  "conditions": tuple(conditions)}

        if not stripped:
            stack[-1].children.append(
                Comment(**common) if comment.strip() else Blank(**common))
            continue

        if stripped.startswith("@"):
            match = _DIRECTIVE.match(stripped)
            if not match:
                stack[-1].children.append(Node(**common))
                continue
            indent = raw[:len(raw) - len(raw.lstrip())]
            node = Directive(name=match.group(1), rest=match.group(2).strip(),
                             indent=indent, **common)
            stack[-1].children.append(node)
            if node.name == "IF":
                conditions.append(f"@IF {node.rest}")
            elif node.name == "ELSE" and conditions:
                conditions[-1] = f"@ELSE of {conditions[-1]}"
            elif node.name == "ENDIF" and conditions:
                conditions.pop()
            continue

        if stripped.startswith("&"):
            head = stripped[1:].strip()
            if head.upper().startswith("END"):
                if len(stack) > 1:
                    stack[-1].end_raw = raw
                    stack.pop()
                # an unmatched &END is kept as a line rather than thrown away
                else:
                    root.children.append(Node(**common))
                continue

            name_, param = _section_head(body)
            indent = raw[:len(raw) - len(raw.lstrip())]
            gap = _gap(body, name_)
            node = Section(name=name_, param=param, indent=indent, gap=gap,
                           trailing=comment, **common)
            stack[-1].children.append(node)
            stack.append(node)
            continue

        match = _LINE.match(body)
        node = Keyword(name=match.group(2).upper(), value=match.group(4).strip(),
                       indent=match.group(1), gap=match.group(3),
                       trailing=comment, **common)
        stack[-1].children.append(node)

    return File(name, root, path, newline, trailing)


def _strip_comment(line: str) -> tuple:
    """A line split into its body and its trailing comment, quotes respected."""
    quote = None
    for index, char in enumerate(line):
        if quote:
            if char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char in "#!":
            return line[:index], line[index:]
    return line, ""


def _section_head(line: str) -> tuple:
    """'&MIXING T' -> ('MIXING', 'T')."""
    head = line.strip()[1:].strip()
    match = _LINE.match(head)
    if not match:
        return head.upper(), ""
    return match.group(2).upper(), match.group(4).strip()


def _gap(line: str, name: str) -> str:
    """The spacing a section line has between its name and its parameter."""
    head = line.strip()[1:]
    match = _LINE.match(head)
    return match.group(3) if match else " "


def _copy_section(section: Section) -> Section:
    clone = Section(name=section.name, param=section.param,
                    indent=section.indent, gap=section.gap,
                    trailing=section.trailing, raw=section.raw,
                    origin=section.origin, lineno=section.lineno,
                    conditions=section.conditions)
    clone.edited = section.edited
    clone.end_raw = section.end_raw
    clone.children = [_copy_node(child) for child in section.children]
    return clone


def _parent_of(section: Section, target) -> tuple:
    """The section holding `target`, and where in it; (None, -1) when not in."""
    for index, child in enumerate(section.children):
        if child is target:
            return section, index
        if isinstance(child, Section):
            parent, at = _parent_of(child, target)
            if parent is not None:
                return parent, at
    return None, -1


def _upper(steps) -> tuple:
    """A parsed path as `Occurrence` holds one."""
    return tuple(name for name, _param in steps)


def _copy_node(node: Node) -> Node:
    if isinstance(node, Section):
        return _copy_section(node)
    clone = node.__class__.__new__(node.__class__)
    clone.__dict__.update(node.__dict__)
    return clone


def _current(node: Node) -> str:
    """
    What a line says now, which is not `raw` once it has been edited.

    Anything asking what the deck refers to has to ask this rather than the
    text it was read as, or a keyword whose '${CUTOFF}' was filled in a moment
    ago goes on being reported as waiting for it.

    A section renders its own head line only: `lines()` on one gives the whole
    of what is inside it, which would be the deck several times over.
    """
    if not node.edited:
        return node.raw
    if isinstance(node, Section):
        return f"&{node.name} {node.param}"
    return "\n".join(node.lines())


# --- paths ----------------------------------------------------------------

def _steps(path) -> list:
    """'A/KIND[C]/B' -> [('A', ''), ('KIND', 'C'), ('B', '')]."""
    if isinstance(path, (list, tuple)):
        parts = [str(p) for p in path]
    else:
        parts = [p for p in str(path).split("/") if p.strip()]

    steps = []
    for part in parts:
        match = _STEP.match(part.strip())
        if not match:
            continue
        steps.append((match.group(1).strip().upper(),
                      (match.group(2) or "").strip()))
    return steps


def _matches(node: Node, path: tuple, chain: tuple, wanted: list) -> bool:
    """
    Whether a node sits exactly at a wanted path.

    A parameter in a step - 'KIND[C]' - is checked against the node that step
    names, wherever along the path it is, which is what picks the carbon kind
    out of a dozen of them.
    """
    if not wanted or not isinstance(node, (Section, Keyword)):
        return False
    if len(path) != len(wanted) or len(chain) != len(wanted):
        return False

    for step, found, (name, param) in zip(path, chain, wanted):
        if step.upper() != name:
            return False
        if param and param.upper() != str(
                getattr(found, "param", "")).strip().upper():
            return False
    return True


def _one(found: list, path) -> None:
    """Refuse a path that is in the deck more than once, saying where."""
    if len(found) <= 1:
        return
    where = "\n  ".join(f"{o.node.where()}" for o in found)
    raise AmbiguousPath(
        f"{path} is in this deck {len(found)} times:\n  {where}\n"
        f"set_all() writes to every one; find() lists them."
    )


def _assign(node: Node, value) -> None:
    if isinstance(node, Keyword):
        node.set(value)
    elif isinstance(node, Section):
        node.set_param(value)
    else:
        raise InputError(f"{node.where()} is not something with a value")


def _drop(section: Section, targets: set) -> int:
    """Take these exact nodes out of a tree, saying how many went."""
    taken = 0
    kept = []
    for child in section.children:
        if id(child) in targets:
            taken += 1
            continue
        if isinstance(child, Section):
            taken += _drop(child, targets)
        kept.append(child)
    section.children = kept
    return taken


def _comment(section: Section, targets: set, marker: str) -> int:
    """These exact nodes turned into the comments of themselves."""
    done = 0
    for index, child in enumerate(section.children):
        if id(child) in targets:
            section.children[index] = Commented(
                [marker + line for line in child.lines()],
                origin=child.origin, lineno=child.lineno,
                conditions=child.conditions)
            done += 1
        elif isinstance(child, Section):
            done += _comment(child, targets, marker)
    return done


# --- variables ------------------------------------------------------------

def expand(text: str, variables: dict) -> str:
    """`${NAME}` and `$NAME` replaced by what is known, the rest left alone."""
    if not text or "$" not in text:
        return text

    lookup = {name.upper(): value for name, value in variables.items()}

    def one(match):
        return lookup.get(match.group(1).upper(), match.group(0))

    return _BARE.sub(one, _BRACED.sub(one, text))


def _referenced(text: str) -> list[str]:
    """Every variable a line asks for."""
    if not text or "$" not in text:
        return []
    return [m.group(1) for m in _BRACED.finditer(text)] + \
           [m.group(1) for m in _BARE.finditer(text)]


def _branch(node: Directive, conditions: list, variables: dict) -> None:
    """Open, flip or close a conditional while flattening."""
    if node.name == "IF":
        conditions.append(_truth(expand(node.rest, variables)))
    elif node.name == "ELSE" and conditions:
        conditions[-1] = not conditions[-1]
    elif node.name == "ENDIF" and conditions:
        conditions.pop()


def _truth(expression: str) -> bool:
    """
    An @IF condition, the way CP2K's preprocessor reads one.

    '( ${X} == TRUE )', '${X} /= FALSE', or a bare value that counts as false
    when it is empty, 0 or FALSE. A comparison against a variable that was
    never set compares the text as written, which keeps an unresolved deck
    from silently taking a branch it should not.
    """
    text = expression.strip()
    while text.startswith("(") and text.endswith(")"):
        text = text[1:-1].strip()

    match = re.match(r"^(.*?)\s*(==|/=|!=)\s*(.*)$", text)
    if match:
        equal = match.group(1).strip().upper() == match.group(3).strip().upper()
        return equal if match.group(2) == "==" else not equal
    return text.upper() not in ("", "0", "F", "FALSE", ".FALSE.")


def _directives(section: Section, name: str) -> list:
    """Every directive of one kind in a file, sections walked into."""
    found = []
    for child in section.children:
        if isinstance(child, Section):
            found.extend(_directives(child, name))
        elif isinstance(child, Directive) and child.name == name:
            found.append(child)
    return found


def _after_leading_sets(root: Section) -> int:
    """Where a new @SET goes: after the ones already at the top."""
    index = 0
    for position, child in enumerate(root.children):
        if isinstance(child, Directive) and child.name == "SET":
            index = position + 1
        elif isinstance(child, Section):
            break
    return index


def _inside(section: Section) -> str:
    """The indent a new line goes at inside this section."""
    return ("" if section.is_root else section.indent) + "  "


def _unquote(text: str) -> str:
    text = text.strip()
    if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    return text


def _key(name) -> str:
    """An include is matched by its file name, whatever path it is given by."""
    return Path(str(name)).name.lower()
