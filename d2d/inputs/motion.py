"""
The blocks somebody keeps: named, saved, offered again.

A run type is not only GLOBAL/RUN_TYPE - a GEO_OPT moves by &MOTION/&GEO_OPT
and an MD by &MOTION/&MD - so `derive.set_run_type` takes a file to put in the
section it makes. What is inside that section is a choice about the
calculation, so nothing is shipped here; this is only where the ones somebody
has made are kept, so that a block written once is there the next time the
window is opened::

    motion.save("npt 350K", text=motion.block_of(deck))
    motion.offered(project)          # [PosixPath('~/.d2d/motion/npt-350k.inc')]
    motion.remove(path)

Two folders, project's own first::

    <project>/motion    the blocks that belong to this work
    ~/.d2d/motion       the ones that follow you between projects

A block is an ordinary CP2K '.inc': whatever `take_motion` can read, which is
a file holding a &MOTION - or any deck at all, whose &MOTION is then the part
taken. Nothing here parses one; naming and keeping them is the whole job.

Another code, another shelf
---------------------------
The same want turns up wherever a run is made out of a template: a LAMMPS
script keeps its thermostat and its force field in files it `include`s, and
those are worth keeping under a name too. So the shelf itself is `Blocks` -
told which folder to use and what counts as a file - and the functions in this
module are the CP2K one, `MOTION`, so that anything already calling them goes
on working::

    LAMMPS = Blocks("lammps", (".in", ".inc", ".lmp"), saved=".in")
    LAMMPS.offered(project)
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

# where the blocks that follow you between projects are kept, and what the
# folder inside a project is called
HOME = Path.home() / ".d2d"
FOLDER = "motion"

# what counts as one: an .inc of a &MOTION, or a whole deck to take it from
SUFFIXES = (".inc", ".inp", ".restart")

# what a saved one is written as, whatever it was read from
SAVED = ".inc"

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


class Blocks:
    """
    One shelf of saved blocks: where they live, and what counts as one.

    A code has one of these. Nothing here parses a block or knows what is in
    it - naming and keeping them is the whole job - so the only thing that
    differs between two shelves is the folder and the suffixes.
    """

    def __init__(self, folder: str = FOLDER, suffixes=SUFFIXES,
                 saved: str = SAVED):
        self.folder = folder
        self.suffixes = tuple(suffixes)
        self.saved = saved

    def store(self) -> Path:
        """The folder a block is saved into unless another is asked for."""
        return HOME / self.folder

    def folders(self, project=None) -> list[Path]:
        """Where blocks are looked for, the project's own first."""
        found = []
        if project:
            found.append(Path(project).expanduser() / self.folder)
        found.append(self.store())
        return found

    def offered(self, project=None) -> list[Path]:
        """
        Every block there is to choose from, in the order the folders are read.

        A folder that is not there is not an error: neither of them exists
        until something has been saved, which is the ordinary state of a new
        project.
        """
        found = []
        for folder in self.folders(project):
            try:
                found += sorted(path for path in folder.iterdir()
                                if path.is_file()
                                and path.suffix.lower() in self.suffixes)
            except OSError:
                continue
        return found

    def name_of(self, path) -> str:
        """What a block is called: its file name without the suffix."""
        return Path(path).stem

    def save(self, name: str, *, source=None, text: str | None = None,
             folder=None) -> Path:
        """
        Keep a block under a name, out of a file or out of text.

        Parameters
        ----------
        name
            What to call it. Anything a file name cannot hold is turned into
            '-', so 'npt 350 K' is kept as 'npt-350-K.inc' and offered as
            'npt-350-K'.
        source, text
            The file to copy, or the text to write. One or the other.
        folder
            Where it goes; `store()` - which outlives the window - by default.

        Returns
        -------
        The file it was written to.
        """
        if (source is None) == (text is None):
            raise ValueError("a block is saved out of a file or out of text, "
                             "not out of both and not out of neither")

        into = Path(folder).expanduser() if folder else self.store()
        path = into / self.filename(name)
        into.mkdir(parents=True, exist_ok=True)

        if text is not None:
            path.write_text(text if text.endswith("\n") else text + "\n")
            return path

        origin = Path(str(source)).expanduser()
        if path.exists() and origin.resolve() == path.resolve():
            return path                      # saving a block over itself
        shutil.copyfile(origin, path)
        return path

    def remove(self, path) -> Path:
        """Take a saved block away. It is a file; this is what deletes it."""
        path = Path(str(path)).expanduser()
        path.unlink()
        return path

    def kept(self, path, project=None) -> bool:
        """
        Whether this is one of the saved blocks, rather than a file elsewhere.

        What tells a block that can be removed from a deck somebody pointed
        at: deleting the second would be deleting somebody's run.
        """
        path = Path(str(path)).expanduser()
        return any(path.parent == folder for folder in self.folders(project))

    def filename(self, name: str) -> str:
        """A name as the file it is kept in: 'npt 350 K' -> 'npt-350-K.inc'."""
        stem = _UNSAFE.sub("-", str(name).strip()).strip("-.")
        if not stem:
            raise ValueError("a block needs a name to be kept under")
        if Path(stem).suffix.lower() in self.suffixes:
            return stem
        return stem + self.saved


# The CP2K shelf, and the functions this module has always had, so that
# `motion.offered(project)` still means the &MOTION blocks.
MOTION = Blocks()

store = MOTION.store
folders = MOTION.folders
offered = MOTION.offered
name_of = MOTION.name_of
save = MOTION.save
remove = MOTION.remove
kept = MOTION.kept
filename = MOTION.filename


def block_of(deck) -> str:
    """
    The &MOTION of an open deck, as the text of a block.

    Which is how the deck in front of somebody becomes a template: the run
    type they have already set up by hand, kept under a name and used again.
    Empty when the deck has no &MOTION, and the first when it has several -
    the two halves of an @IF are one section as far as this is concerned.
    """
    from .derive import PATHS

    found = deck.sections(PATHS["motion"])
    if not found:
        return ""
    lines = found[0].node.lines()
    return "\n".join(line.rstrip() for line in lines) + "\n"
