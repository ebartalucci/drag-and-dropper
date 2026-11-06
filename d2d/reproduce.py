"""
A figure with the code that makes it: a folder a referee runs to get it again.

Saving a figure from the window can also write, next to it, everything that
went into it::

    figure_reproduce/
        reproduce.py        python reproduce.py  ->  figure_reproduced.png
        README.md           what it is, what made it, how to run it
        requirements.txt    the numpy and matplotlib it was made with
        figure.png          the figure as it was saved, to compare against
        data/<run>/...      a copy of every file the figure was read from
        d2d/                the library, as it was when the figure was made

`reproduce.py` is short and meant to be read: it parses each file with the
same `parse` call the window made, puts down every setting of the panel as a
literal, and calls `d2d.figures.make` - the very function the panel called.
The copy of d2d beside it is the code as it stood, uncommitted changes and
all, so the figure comes out the same whatever d2d has become since; only
numpy and matplotlib have to be installed.

From a script, the same is::

    write_bundle("fig2_reproduce", "equilibration",
                 [Source("thermodynamics", "npt", "cp2k", "thermodynamics",
                         {"ener": "npt-1.ener"})],
                 values, output="fig2.png")
"""
from __future__ import annotations

import datetime
import math
import platform
import pprint
import shutil
import subprocess
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCRIPT = "reproduce.py"
LIBRARY = Path(__file__).resolve().parent          # the d2d package itself


@dataclass
class Source:
    """One run a figure was drawn from, and how it was read."""

    slot: str                   # what the figure calls it, its key in `runs`
    name: str                   # what the window called it
    software: str
    structure: str
    files: dict                 # role -> path, as `parse` takes them
    options: dict = field(default_factory=dict)   # the rest of `parse`'s keywords


def write_bundle(
    folder,
    key: str,
    sources: list[Source],
    values: dict,
    *,
    output: str = "figure.png",
    size=(6.4, 4.8),
    dpi: int = 300,
    label: str = "",
    copy_data: bool = True,
    library: bool = True,
    figure_file=None,
    page: bool | None = None,
    preset: str | None = None,
) -> Path:
    """
    Write the folder that remakes one figure, and give back its script.

    Parameters
    ----------
    folder
        Where to write it; made, and must not hold anything yet.
    key
        The analysis, as `d2d.figures.FIGURES` names it.
    sources
        Every run it was drawn from, one `Source` per slot.
    values
        The settings it was drawn with, exactly as the drawing call took them.
    output
        The file name the figure was saved under; the script writes
        '<stem>_reproduced<suffix>' so the two can be put side by side.
    size, dpi
        Of the figure as it was saved, in inches and dots per inch.
    label
        What the figure is, for the top of the script and the README.
    copy_data
        Copy the files read into data/; False points the script at where they
        are now, for data too large to send (the README then says so).
    library
        Put a copy of d2d (without its window) beside the script.
    figure_file
        The figure as it was saved, copied in to compare against.
    preset
        The journal preset the figure was saved with ('ACS single column'),
        which the script draws with too; `size` is then the preset's size.
    page
        Whether the analysis makes a page (a 3D view) rather than a figure;
        by default, whether `output` is a '.html'. A page saved as a picture
        is still remade as the page.
    """
    from .figures import FIGURES

    if key not in FIGURES:
        raise KeyError(f"no figure called {key!r} to write the code of")
    folder = Path(folder)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"{folder} is not empty")
    folder.mkdir(parents=True, exist_ok=True)

    settings = _literal(values, "the settings")
    readings = []
    for source in sources:
        files = {}
        for role, path in source.files.items():
            path = Path(path)
            if copy_data:      # kept relative to the folder, which moves with it
                files[role] = _copy_in(
                    path, folder / "data" / _safe(source.name)).relative_to(folder)
            else:
                files[role] = path.resolve()
        readings.append((source, files, _literal(source.options,
                                                 f"how {source.name} was read")))

    if library:
        _copy_library(folder / "d2d")
    if figure_file is not None and Path(figure_file).is_file():
        shutil.copy2(figure_file, folder / Path(figure_file).name)

    made = _provenance()
    stem, suffix = Path(output).stem, Path(output).suffix or ".png"
    if page is None:
        page = suffix.lower() in (".html", ".htm")
    result = f"{stem}_reproduced{'.html' if page else suffix}"

    script = folder / SCRIPT
    script.write_text(_script(key, readings, settings, result, size, dpi,
                              page, label, made, copy_data, library, preset),
                      encoding="utf-8")
    (folder / "README.md").write_text(
        _readme(key, readings, result, label, made, copy_data, library, output),
        encoding="utf-8")
    (folder / "requirements.txt").write_text(
        f"numpy=={made['numpy']}\nmatplotlib=={made['matplotlib']}\n",
        encoding="utf-8")
    return script


# --- what goes in the folder -----------------------------------------------


def _copy_in(path: Path, into: Path) -> Path:
    """A copy of one file (or folder) of a run; where it is, inside `into`."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is not there any more to copy")
    into.mkdir(parents=True, exist_ok=True)
    target = into / path.name
    if target.exists():                 # the same file under two roles
        return target
    if path.is_dir():
        shutil.copytree(path, target)
    else:
        shutil.copy2(path, target)
    return target


def _copy_library(target: Path) -> None:
    """d2d as it is now, without the window, which a script does not need."""
    shutil.copytree(
        LIBRARY, target,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "gui", "CLAUDE.md"),
    )


def _provenance() -> dict:
    """What made the figure: the versions, and the commit d2d stood at."""
    import matplotlib

    try:
        from importlib.metadata import version
        d2d = version("d2d")
    except Exception:                       # not installed, only on the path
        d2d = "unknown"

    commit, dirty = None, False
    try:
        root = LIBRARY.parent
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip() or None
        dirty = bool(subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--", "d2d"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass

    return {
        "d2d": d2d, "commit": commit, "dirty": dirty,
        "python": platform.python_version(),
        "numpy": np.__version__, "matplotlib": matplotlib.__version__,
        "date": datetime.date.today().isoformat(),
    }


def _made_with(made: dict) -> str:
    where = ""
    if made["commit"]:
        where = f", commit {made['commit']}" + (
            " with uncommitted changes" if made["dirty"] else "")
    return (f"d2d {made['d2d']}{where}, on {made['date']}, with Python "
            f"{made['python']}, numpy {made['numpy']} and matplotlib "
            f"{made['matplotlib']}")


def _script(key, readings, settings, result, size, dpi, page, label, made,
            copy_data, library, preset=None) -> str:
    what = f" - {label}" if label else ""
    lines = [
        "#!/usr/bin/env python3",
        '"""',
        f"Redraws the figure{what}.",
        "",
        *textwrap.wrap(f"Made with {_made_with(made)}.", 76),
        "",
        f"    python {SCRIPT}        writes {result} next to this file",
        "",
    ]
    if library:
        lines += ["d2d/ is the library exactly as it was when the figure was made, so",
                  "only numpy and matplotlib need installing (requirements.txt)."]
    if not copy_data:
        lines += ["", "The data was not copied in: the paths below are where it was."]
    lines += ['"""', "from pathlib import Path", "import sys", "",
              "import matplotlib", "",
              'matplotlib.use("Agg")                 # no screen needed', "",
              "HERE = Path(__file__).resolve().parent"]
    if library:
        lines += ["sys.path.insert(0, str(HERE))         # the d2d beside this file, first"]
    lines += ["", "from d2d.figures import Run, make  # noqa: E402",
              "from d2d.parsers import parse  # noqa: E402", "",
              "# --- the data, read as it was read for the figure", "runs = {}"]

    for source, files, options in readings:
        lines += [f"runs[{source.slot!r}] = Run(",
                  f"    {source.name!r},",
                  "    parse(",
                  f"        {source.software!r}, {source.structure!r},",
                  "        {"]
        lines += [f"            {role!r}: {_path_code(path, copy_data)},"
                  for role, path in files.items()]
        lines += ["        },"]
        if source.options:
            lines += ["        **" + _indent(options, 8).lstrip() + ","]
        lines += ["    ),", f"    structure={source.structure!r},", ")"]
    lines += ["", "# --- every setting the figure was drawn with",
              f"VALUES = {settings}", "",
              f"figure, outcome = make({key!r}, runs, VALUES,",
              f"                       size=({size[0]:.3f}, {size[1]:.3f})"
              + (f",\n                       preset={preset!r},"
                 f" aspect={size[1] / size[0]:.4f})" if preset else ")")]
    if page:
        lines += [f'(HERE / {result!r}).write_text(outcome.html, encoding="utf-8")']
    else:
        box = "" if preset else ', bbox_inches="tight"'     # a preset is exact
        lines += [f'figure.savefig(HERE / {result!r}, dpi={int(dpi)}{box})']
    lines += [f'print("written:", HERE / {result!r})',
              "if outcome.summary:", "    print(outcome.summary)", ""]
    return "\n".join(lines)


def _readme(key, readings, result, label, made, copy_data, library, output) -> str:
    runs = "\n".join(
        f"- **{source.name}**: {source.software} {source.structure}, from "
        + ", ".join(f"`{_shown(path, copy_data)}` ({role})"
                    for role, path in files.items())
        for source, files, _ in readings
    )
    parts = [
        f"# {label or Path(output).stem}", "",
        f"`{output}` is the figure as it was saved. `{SCRIPT}` draws it again "
        f"from the data, as `{result}`.", "",
        "```", "pip install -r requirements.txt", f"python {SCRIPT}", "```", "",
        f"Made with {_made_with(made)}.", "",
        f"The figure is d2d's `{key}` analysis (`d2d.figures.FIGURES[{key!r}]`), "
        "drawn from:", "", runs, "",
        f"Every setting it was drawn with is written out in `{SCRIPT}` as "
        "`VALUES`, and every file is read by the same `parse` call that read it "
        "for the figure.",
    ]
    if library:
        parts += ["", "`d2d/` is a copy of the library as it stood when the figure "
                  "was made, so the figure does not depend on whichever version of "
                  "d2d is installed (none needs to be)."]
    if not copy_data:
        parts += ["", "**The data is not in this folder**: it was too large to "
                  "copy. The script reads it from the paths above; put the files "
                  "there, or change the paths at the top of the script."]
    return "\n".join(parts) + "\n"


# --- writing values out as Python -------------------------------------------


class _Code:
    """A value whose repr is the code that makes it (float('nan'))."""

    def __init__(self, text):
        self.text = text

    def __repr__(self):
        return self.text


def _plain(value, what):
    """`value` as plain Python a script can carry, or a ValueError."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return _Code("float('nan')")
        if math.isinf(value):
            return _Code("float('inf')" if value > 0 else "-float('inf')")
        return value
    if isinstance(value, np.generic):
        return _plain(value.item(), what)
    if isinstance(value, np.ndarray):
        return [_plain(v, what) for v in value.tolist()]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {_plain(k, what): _plain(v, what) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        items = [_plain(v, what) for v in value]
        return tuple(items) if isinstance(value, tuple) else items
    raise ValueError(
        f"{what} hold a {type(value).__name__} ({value!r}), which cannot be "
        f"written into a script"
    )


def _literal(value, what) -> str:
    """The code of `value`, checked to give `value` back."""
    plain = _plain(value, what)
    if isinstance(plain, dict) and plain:   # one setting a line, as one writes them
        text = "{\n" + "".join(
            f"    {k!r}: "
            + _indent(pprint.pformat(v, width=70, sort_dicts=False), 4).lstrip()
            + ",\n"
            for k, v in plain.items()) + "}"
    else:
        text = pprint.pformat(plain, width=79, sort_dicts=False)
    again = eval(text, {"__builtins__": {"float": float}})   # noqa: S307
    if not _same(again, plain):
        raise ValueError(f"{what} do not survive being written into a script")
    return text


def _same(a, b) -> bool:
    """Whether `a`, read back from the code, is the `b` it was written from."""
    if isinstance(b, _Code):                  # a NaN or an infinity
        return isinstance(a, float) and _plain(a, "") is not a and \
            repr(_plain(a, "")) == repr(b)
    if isinstance(b, dict):
        return isinstance(a, dict) and a.keys() == b.keys() and all(
            _same(a[k], b[k]) for k in b)
    if isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(
            _same(x, y) for x, y in zip(a, b))
    return a == b and type(a) is type(b)


def _path_code(path: Path, inside: bool) -> str:
    """A file of the data as the script names it: beside it, or where it is."""
    if inside:
        return "HERE / " + " / ".join(repr(part) for part in Path(path).parts)
    return f"Path({str(path)!r})"


def _shown(path: Path, inside: bool) -> str:
    return Path(path).as_posix() if inside else str(path)


def _safe(name: str) -> str:
    """A run's name as a folder name."""
    kept = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
    return kept.strip("._") or "run"


def _indent(text: str, by: int) -> str:
    pad = " " * by
    return "\n".join(pad + line if line else line for line in text.splitlines())
