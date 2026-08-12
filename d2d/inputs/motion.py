"""
The &MOTION blocks somebody keeps: named, saved, offered again.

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


def store() -> Path:
    """The folder a block is saved into unless another is asked for."""
    return HOME / FOLDER


def folders(project=None) -> list[Path]:
    """Where blocks are looked for, the project's own first."""
    found = []
    if project:
        found.append(Path(project).expanduser() / FOLDER)
    found.append(store())
    return found


def offered(project=None) -> list[Path]:
    """
    Every block there is to choose from, in the order the folders are read.

    A folder that is not there is not an error: neither of them exists until
    something has been saved, which is the ordinary state of a new project.
    """
    found = []
    for folder in folders(project):
        try:
            found += sorted(path for path in folder.iterdir()
                            if path.is_file() and path.suffix.lower() in SUFFIXES)
        except OSError:
            continue
    return found


def name_of(path) -> str:
    """What a block is called: its file name without the suffix."""
    return Path(path).stem


def save(name: str, *, source=None, text: str | None = None, folder=None) -> Path:
    """
    Keep a block under a name, out of a file or out of text.

    Parameters
    ----------
    name
        What to call it. Anything a file name cannot hold is turned into '-',
        so 'npt 350 K' is kept as 'npt-350-K.inc' and offered as 'npt-350-K'.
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

    into = Path(folder).expanduser() if folder else store()
    path = into / filename(name)
    into.mkdir(parents=True, exist_ok=True)

    if text is not None:
        path.write_text(text if text.endswith("\n") else text + "\n")
        return path

    origin = Path(str(source)).expanduser()
    if path.exists() and origin.resolve() == path.resolve():
        return path                      # saving a block over itself
    shutil.copyfile(origin, path)
    return path


def remove(path) -> Path:
    """Take a saved block away. It is a file; this is what deletes it."""
    path = Path(str(path)).expanduser()
    path.unlink()
    return path


def kept(path, project=None) -> bool:
    """
    Whether this is one of the saved blocks, rather than a file elsewhere.

    What tells a block that can be removed from a deck somebody pointed at:
    deleting the second would be deleting somebody's run.
    """
    path = Path(str(path)).expanduser()
    return any(path.parent == folder for folder in folders(project))


def filename(name: str) -> str:
    """A name as the file it is kept in: 'npt 350 K' -> 'npt-350-K.inc'."""
    stem = _UNSAFE.sub("-", str(name).strip()).strip("-.")
    if not stem:
        raise ValueError("a block needs a name to be kept under")
    if Path(stem).suffix.lower() in SUFFIXES:
        return stem
    return stem + SAVED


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
