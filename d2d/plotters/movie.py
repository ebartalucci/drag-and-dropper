"""
A movie out of pictures of a run: the frames of a 3D view, one after the other.

    write_movie(pngs, "run.gif", fps=12)
    write_movie(pngs, "run.mp4", fps=24, side=plot_png, markers=markers)

`pngs` is one picture per frame, as PNG bytes - what the 3D view gives when it
is asked for each frame in turn. `side` puts a plot beside every frame, with
a red ring on the point of the frame shown, as the page draws it: `markers`
is one (x, y) per frame in fractions of the plot (origin top left), which is
what `molecule3d.render_side_plot` hands out.

A '.gif' is written by Pillow, which matplotlib already needs; an '.mp4' by
ffmpeg, when it is on the machine (`can_write_mp4`).
"""
from __future__ import annotations

import io
import shutil
import subprocess
from pathlib import Path

FORMATS = (".gif", ".mp4")


def can_write_mp4() -> bool:
    return shutil.which("ffmpeg") is not None


def write_movie(pngs, path, *, fps: float = 12, side: bytes | None = None,
                markers=None, loop: bool = True) -> Path:
    """Write the pictures as a movie; give back where it went."""
    from PIL import Image, ImageDraw

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in FORMATS:
        raise ValueError(f"a movie is {' or '.join(FORMATS)}, not {suffix or path.name!r}")
    if not pngs:
        raise ValueError("there are no frames to make a movie of")
    if suffix == ".mp4" and not can_write_mp4():
        raise OSError("an .mp4 needs ffmpeg, which is not on this machine; "
                      "save a .gif instead")

    frames = [Image.open(io.BytesIO(png)).convert("RGB") for png in pngs]
    if side is not None:
        plot = Image.open(io.BytesIO(side)).convert("RGB")
        height = frames[0].height
        plot = plot.resize((max(1, round(plot.width * height / plot.height)), height))
        composed = []
        for i, frame in enumerate(frames):
            canvas = Image.new("RGB", (frame.width + plot.width, height), "white")
            canvas.paste(frame.resize((frame.width, height)), (0, 0))
            canvas.paste(plot, (frame.width, 0))
            if markers is not None and len(markers):
                mx, my = markers[min(i, len(markers) - 1)]
                x, y = frame.width + mx * plot.width, my * plot.height
                r = max(4, height // 90)
                ImageDraw.Draw(canvas).ellipse((x - r, y - r, x + r, y + r),
                                               outline=(214, 39, 40), width=2)
            composed.append(canvas)
        frames = composed

    if suffix == ".gif":
        frames[0].save(path, save_all=True, append_images=frames[1:],
                       duration=max(20, round(1000 / fps)), loop=0 if loop else 1,
                       optimize=False)
        return path

    width, height = frames[0].size
    width, height = width - width % 2, height - height % 2     # what h264 wants
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
               "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE,
                               stderr=subprocess.PIPE)
    try:
        for frame in frames:
            process.stdin.write(frame.crop((0, 0, width, height)).tobytes())
        process.stdin.close()
        error = process.stderr.read().decode(errors="replace")
        if process.wait() != 0:
            raise OSError(f"ffmpeg could not write {path.name}: {error.strip()}")
    finally:
        if process.poll() is None:
            process.kill()
    return path
