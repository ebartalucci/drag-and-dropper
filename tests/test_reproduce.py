"""
Tests for the code saved with a figure: the folder a referee runs.

The test that matters is the referee's: the folder is moved somewhere else,
its script is run by a Python that is told to look nowhere but in the folder
(`-I`), and the figure that comes out is the figure that went in, pixel for
pixel.
"""
import math
import shutil
import subprocess
import sys

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
import matplotlib.image  # noqa: E402

from d2d.figures import FIGURES, Run, make  # noqa: E402
from d2d.parsers import parse  # noqa: E402
from d2d.reproduce import SCRIPT, Source, _literal, write_bundle  # noqa: E402

VALUES = {"cut": "auto", "end": None, "quantities": ["temperature", "potential"],
          "x": "time", "title": None, "bins": 30}


@pytest.fixture
def ener(tmp_path):
    """A CP2K .ener file of a run settling at 300 K."""
    rng = np.random.default_rng(0)
    path = tmp_path / "run" / "npt-1.ener"
    path.parent.mkdir()
    rows = ["#     Step Nr.          Time[fs]        Kin.[a.u.]          Temp[K]"
            "            Pot.[a.u.]        Cons Qty[a.u.]        UsedTime[s]"]
    for i in range(300):
        t = 300 + 40 * math.exp(-i / 40) + rng.normal(0, 5)
        rows.append(f"{i:12d} {i * 0.5:18.6f} {0.01 + 1e-4 * t:18.9f} {t:18.9f} "
                    f"{-100 + 1e-3 * rng.normal():18.9f} {-99.5:18.9f} {0.1:18.6f}")
    path.write_text("\n".join(rows) + "\n")
    return path


def drawn(path, ener, **options):
    """The figure as the window would have saved it, and the bundle for it."""
    run = Run("npt-1", parse("cp2k", "thermodynamics", {"ener": ener}))
    figure, _ = make("equilibration", {"thermodynamics": run}, VALUES,
                     size=(7.0, 4.0))
    figure.savefig(path, dpi=120, bbox_inches="tight")
    return write_bundle(
        path.parent / f"{path.stem}_reproduce", "equilibration",
        [Source("thermodynamics", "npt-1", "cp2k", "thermodynamics",
                {"ener": ener})],
        VALUES, output=path.name, size=(7.0, 4.0), dpi=120,
        label="equilibration", figure_file=path, **options,
    )


def run_isolated(script):
    """What a referee does: run it with nothing but the folder to go on."""
    return subprocess.run([sys.executable, "-I", str(script)],
                          capture_output=True, text=True, timeout=120,
                          cwd=script.anchor)


def test_the_folder_makes_the_same_figure_anywhere(tmp_path, ener):
    script = drawn(tmp_path / "fig.png", ener)
    folder = script.parent
    assert {p.name for p in folder.iterdir()} >= {
        SCRIPT, "README.md", "requirements.txt", "fig.png", "data", "d2d"}
    assert not (folder / "d2d" / "gui").exists()      # no window, so no Qt

    moved = shutil.move(str(folder), str(tmp_path / "sent_to_the_referee"))
    ener.unlink()                                      # the original is gone too
    done = run_isolated(tmp_path / "sent_to_the_referee" / SCRIPT)
    assert done.returncode == 0, done.stderr

    original = matplotlib.image.imread(tmp_path / "fig.png")
    again = matplotlib.image.imread(f"{moved}/fig_reproduced.png")
    assert original.shape == again.shape
    assert np.array_equal(original, again)


def test_the_script_says_what_made_it_and_how_the_data_was_read(tmp_path, ener):
    text = drawn(tmp_path / "fig.png", ener).read_text()
    assert "parse(\n        'cp2k', 'thermodynamics'," in text
    assert "HERE / 'data' / 'npt-1' / 'npt-1.ener'" in text
    assert "'quantities': ['temperature', 'potential']," in text
    assert "make('equilibration', runs, VALUES" in text
    assert "numpy" in text and "matplotlib" in text


def test_data_too_large_to_copy_is_pointed_at(tmp_path, ener):
    script = drawn(tmp_path / "fig.png", ener, copy_data=False)
    assert not (script.parent / "data").exists()
    assert str(ener.resolve()) in script.read_text()
    assert "not in this folder" in (script.parent / "README.md").read_text()
    assert run_isolated(script).returncode == 0


def test_a_folder_already_holding_something_is_not_written_into(tmp_path, ener):
    (tmp_path / "fig_reproduce").mkdir()
    (tmp_path / "fig_reproduce" / "mine.txt").write_text("keep me")
    with pytest.raises(FileExistsError):
        drawn(tmp_path / "fig.png", ener)
    assert (tmp_path / "fig_reproduce" / "mine.txt").read_text() == "keep me"


@pytest.mark.parametrize("value", [
    {"a": float("nan"), "b": (1, 2.5), "c": [None, True, "x"]},
    {"protons": {"C": 4, "H": 1}, "range": (-2.0, float("inf"))},
    {"n": np.int64(3), "x": np.float32(0.5), "v": np.arange(3)},
])
def test_settings_are_written_as_code_that_gives_them_back(value):
    text = _literal(value, "the settings")
    again = eval(text, {"__builtins__": {"float": float}})
    assert again.keys() == value.keys()


def test_a_setting_that_is_not_plain_data_is_refused():
    with pytest.raises(ValueError, match="cannot be written"):
        _literal({"f": print}, "the settings")


def test_every_analysis_of_the_window_can_be_made_without_qt():
    # in a Python of its own: this session may have loaded Qt for other tests
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, "-c", "import sys, d2d.figures, d2d.reproduce; "
         "sys.exit(any(m.startswith('PyQt5') for m in sys.modules))"],
        cwd=root, capture_output=True, text=True, timeout=60,
    )
    assert done.returncode == 0, done.stderr or "d2d.figures pulled Qt in"
    assert set(FIGURES) == {
        "thermodynamics", "equilibration", "molecule3d", "snapshots",
        "orbital3d", "orbital_levels", "bands", "rashba", "spin_texture",
        "alignment", "dos", "framework", "msd", "rdf", "orientation",
        "series", "vdos",
    }


def test_a_3d_view_is_made_again_as_the_same_page(tmp_path):
    xyz = tmp_path / "pbi.xyz"
    frames = []
    for t in range(3):
        a = 6.3 + 0.05 * t
        frames.append(f"4\nLattice=\"{a} 0 0 0 {a} 0 0 0 {a}\"\n"
                      f"Pb 0 0 0\nI {a / 2} 0 0\nI 0 {a / 2} 0\nI 0 0 {a / 2}\n")
    xyz.write_text("".join(frames))
    run = Run("pbi", parse("xyz", "trajectory", {"xyz": xyz}), "trajectory")
    values = {"color_by": None, "protons": None, "side_plot": None,
              "side_quantity": None, "frame": 0, "animate": True,
              "polyhedra": True, "javascript": "cdn"}
    _, outcome = make("molecule3d", {"trajectory": run}, values)

    script = write_bundle(
        tmp_path / "view_reproduce", "molecule3d",
        [Source("trajectory", "pbi", "xyz", "trajectory", {"xyz": xyz})],
        values, output="view.png", page=True,
    )
    assert run_isolated(script).returncode == 0
    again = (script.parent / "view_reproduced.html").read_text(encoding="utf-8")
    assert again == outcome.html
