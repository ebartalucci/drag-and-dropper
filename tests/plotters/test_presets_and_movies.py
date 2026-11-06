"""
Tests for publication presets and movies: a figure comes out at a journal's
column width with its text scaled, and pictures of frames come out as a movie.
"""
import io

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
PIL = pytest.importorskip("PIL")

from matplotlib.figure import Figure  # noqa: E402
from PIL import Image  # noqa: E402

from d2d.plotters.movie import can_write_mp4, write_movie  # noqa: E402
from d2d.plotters.style import MM, PRESETS, apply_preset, preset_size  # noqa: E402


def drawn():
    figure = Figure(figsize=(6.4, 4.8))
    ax = figure.subplots()
    ax.plot([0, 1], [0, 1])
    ax.set_xlabel("time (fs)")
    return figure, ax


def test_a_preset_is_the_width_of_its_column():
    assert preset_size("Nature single column")[0] == pytest.approx(89 * MM)
    assert preset_size("acs double column", aspect=0.5) == pytest.approx((7.0, 3.5))
    with pytest.raises(KeyError, match="no preset"):
        preset_size("Science")


def test_applying_a_preset_scales_the_text_and_keeps_the_shape():
    figure, ax = drawn()
    label = ax.xaxis.label.get_fontsize()
    apply_preset(figure, "ACS single column")
    assert figure.get_size_inches()[0] == pytest.approx(3.25)
    assert figure.get_size_inches()[1] == pytest.approx(3.25 * 0.75)
    assert ax.xaxis.label.get_fontsize() < label
    assert all(t.get_fontsize() >= 5 for t in figure.findobj(matplotlib.text.Text))


def test_every_preset_is_a_sensible_size():
    for name, (width, text, line) in PRESETS.items():
        assert 3.0 < width < 7.6 and 6 <= text <= 10 and line > 0, name


def pictures(n=5, size=(64, 48)):
    out = []
    for i in range(n):
        image = Image.new("RGB", size, (40 * i % 255, 80, 160))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        out.append(buffer.getvalue())
    return out


def test_pictures_become_a_gif_with_the_side_plot_beside_them(tmp_path):
    side = pictures(1, (30, 48))[0]
    path = write_movie(pictures(), tmp_path / "run.gif", fps=5, side=side,
                       markers=[(0.5, 0.5)] * 5)
    movie = Image.open(path)
    assert movie.n_frames == 5 and movie.size == (64 + 30, 48)


@pytest.mark.skipif(not can_write_mp4(), reason="ffmpeg is not installed")
def test_pictures_become_an_mp4(tmp_path):
    path = write_movie(pictures(), tmp_path / "run.mp4", fps=5)
    assert path.stat().st_size > 0


def test_a_movie_of_nothing_or_of_the_wrong_kind_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no frames"):
        write_movie([], tmp_path / "run.gif")
    with pytest.raises(ValueError, match="gif or .mp4"):
        write_movie(pictures(), tmp_path / "run.avi")
