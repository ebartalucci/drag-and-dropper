"""
Plotter: molecule3d

A 3D view of a structure, in a page a browser opens: the atoms as spheres, the
bonds as sticks, and any per-atom quantity the structure carries painted onto
the atoms as a colour::

    view_molecule(structure)                       # coloured by element
    view_molecule(structure, "charge")             # coloured by a quantity
    view_molecule(structure, "charge", output_file="charges.html")

It works off a core Structure and nothing else, so whatever the parsers can
read can be looked at: a .mol2 with its partial charges, a Bader analysis with
the topology it was run on, a .pdb, a frame of a trajectory. `color_by` names
anything the structure holds per atom (`structure.available()` lists them), or
is an array of one number per atom worked out somewhere else.

The drawing is done by 3Dmol.js in the page; everything that decides how the
picture looks - the colour of each atom, its radius, the legend, the text of
every label - is worked out here, in Python, and handed over as plain data.
Nothing has to be installed for it: `javascript` says where 3Dmol.js comes
from, by default a CDN, or a local copy of '3Dmol-min.js' when there is one,
which makes the page work with no network (see `javascript_source`).

`plot_charges` in charges.py is this plotter with the defaults a charge wants;
anything else per-atom (a Bader volume, a spin population, a coordination
number) is this one called with the name of that quantity.
"""
from __future__ import annotations

import json
import os
import tempfile
import webbrowser
from pathlib import Path

import numpy as np

from ..core.structure import Structure
from ..analysers.polyhedra import DEFAULT_CUTOFF, coordination_polyhedra
from ..analysers.polyhedra import hull_faces as _hull

CDN = "https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.0.4/3Dmol-min.js"

# A local 3Dmol-min.js, inlined instead of the CDN so the page needs no
# network. Dropping one here, or naming it in D2D_3DMOL, is all it takes:
#     curl -o d2d/plotters/assets/3Dmol-min.js CDN
ASSET = Path(__file__).parent / "assets" / "3Dmol-min.js"

STYLES = ("ball and stick", "spacefill", "stick", "wireframe")

# name -> the colours it runs through, as (position, (r, g, b)). Anything else
# is looked up in matplotlib when it is installed, and a trailing '_r' turns a
# map round, as it does there.
COLORMAPS = {
    "bwr": [(0.0, (0, 0, 255)), (0.5, (255, 255, 255)), (1.0, (255, 0, 0))],
    "coolwarm": [(0.0, (59, 76, 192)), (0.5, (221, 221, 221)),
                 (1.0, (180, 4, 38))],
    "seismic": [(0.0, (0, 0, 76)), (0.25, (0, 0, 255)), (0.5, (255, 255, 255)),
                (0.75, (255, 0, 0)), (1.0, (127, 0, 0))],
    "viridis": [(0.0, (68, 1, 84)), (0.25, (59, 82, 139)),
                (0.5, (33, 145, 140)), (0.75, (94, 201, 98)),
                (1.0, (253, 231, 37))],
    "plasma": [(0.0, (13, 8, 135)), (0.25, (126, 3, 168)),
               (0.5, (204, 71, 120)), (0.75, (248, 149, 64)),
               (1.0, (240, 249, 33))],
    "gray": [(0.0, (0, 0, 0)), (1.0, (255, 255, 255))],
    # for a weight, which runs from nothing to everything: the atoms that
    # carry none of it stay quiet, the ones that carry it are loud
    "weight": [(0.0, (210, 210, 210)), (0.5, (255, 140, 0)),
               (1.0, (178, 0, 0))],
}
COLORMAPS["grey"] = COLORMAPS["gray"]

_MISSING = "#bfbfbf"    # atoms whose value is not a number (a NaN)
_RADIUS_BINS = 12       # how many sphere sizes `size_by` is rounded to


def molecule_html(
    structure,
    color_by=None,
    *,
    frame: int = 0,
    colormap: str = "bwr",
    vmin: float | None = None,
    vmax: float | None = None,
    center="auto",
    label: str | None = None,
    title: str | None = None,
    unit: str = "",
    notes=None,
    style: str = "ball and stick",
    atom_radius: float = 0.32,
    stick_radius: float = 0.12,
    size_by=None,
    size_range: tuple[float, float] = (0.12, 0.55),
    bonds: str = "auto",
    show_cell: bool = True,
    background: str = "white",
    height: str = "220px",
    javascript: str = "auto",
    animate: bool = False,
    side_plot: str | None = None,
    side_markers=None,
    max_frames: int = 200,
    frame_interval: int = 120,
    hide=None,
    polyhedra: bool = False,
    polyhedra_centers=None,
    polyhedra_vertices=None,
    polyhedra_cutoff: float = DEFAULT_CUTOFF,
    polyhedra_color: str | None = None,
    polyhedra_opacity: float = 0.5,
    polyhedra_edges: bool = True,
    polyhedra_color_by: str | None = None,
    polyhedra_colormap: str = "viridis",
    cell_color: str = "grey",
) -> str:
    """
    The page showing `structure` in 3D, as one self-contained string of HTML.

    Parameters
    ----------
    structure
        A Structure, or a Trajectory, of which `frame` is drawn.
    color_by
        What paints the atoms: the name of anything the structure holds per
        atom ('charge', 'bader_charge', 'temperature_factor', ...), or an
        array of one number per atom. None leaves 3Dmol.js to colour them by
        element, as a molecular viewer usually does.
    frame
        Which frame to draw, when `structure` is a Trajectory.
    colormap
        'bwr', 'coolwarm', 'seismic', 'viridis', 'plasma', 'gray', any
        matplotlib colormap when matplotlib is installed, and '<name>_r' for
        the reverse of one.
    vmin, vmax
        Ends of the colour scale; the smallest and largest value by default.
    center
        Value the scale is symmetric about, so that the middle colour of a
        diverging map means exactly that value: a number, None for no
        centering, or 'auto' (default), which centres on 0 when the values
        have both signs, as charges do, and does not when they have one.
    label
        What the colour scale is called in the legend; `color_by` by default.
    title
        Heading of the page; the formula and the file it came from by default.
    unit
        Unit of the coloured quantity, written after every value ('e', 'A^3').
    notes
        One more line per atom for the bar under the viewer, worked out by
        whoever is calling: the s/p/d breakdown of an orbital, a residue, a
        neighbour count. One string per atom, '' where there is nothing.
    style
        'ball and stick' (default), 'spacefill', 'stick' or 'wireframe'.
    atom_radius
        Radius of the spheres in Angstrom; a fraction of the van der Waals
        radius of each element in the 'spacefill' style.
    stick_radius
        Radius of the bond sticks in Angstrom.
    size_by
        A per-atom quantity scaling the spheres, in the same forms as
        `color_by`: the atoms are drawn between `size_range` by how large the
        value is. Useful to show a magnitude and a sign at once.
    size_range
        Smallest and largest radius `size_by` gives, in Angstrom.
    bonds
        'auto' (default) has 3Dmol.js work the bonds out from the distances,
        'file' draws the ones the file gave (`structure.bonds`), falling back
        to 'auto' when it gave none, and 'none' draws no bond at all.
    show_cell
        Draw the edges of the cell, when the structure has one.
    background
        Background colour of the viewer, e.g. 'white', 'black', '#f4f4f4'.
    height
        Smallest height of the viewer as CSS, e.g. '220px'. It takes whatever
        the page leaves it, so this only matters in a window too small for
        that to be much, as a panel of the graphical interface can be.
    javascript
        Where 3Dmol.js comes from: 'auto' (a local copy if there is one, else
        the CDN), 'cdn', 'inline' (a local copy, and an error without one), or
        the path of a '3Dmol-min.js' to inline.
    animate
        Play a Trajectory frame by frame rather than draw one frame of it. The
        box and the polyhedra follow the frames, so the cell of an NPT run
        breathes as it did.
    max_frames
        Most frames an animation is given; a longer run is subsampled evenly.
    frame_interval
        Milliseconds between two frames of the animation.
    hide
        Elements not to draw, as symbols ('H') or a list of them: the organic
        cations of a hybrid perovskite, to look at the framework alone.
    polyhedra
        Draw the coordination polyhedra: by default the halides around every
        metal, which is the octahedra of a metal-halide framework. A centre
        with fewer halides (five, four) gets the polyhedron it has.
    polyhedra_centers, polyhedra_vertices
        The elements at the centre and at the corners, as symbols or lists of
        them; None is every common framework metal and every halide.
    polyhedra_cutoff
        Largest centre-corner distance, Angstrom.
    polyhedra_color
        One colour for every polyhedron; None takes the colour of the element
        at its centre.
    polyhedra_opacity
        0 (invisible) to 1 (opaque).
    polyhedra_edges
        Draw the edges of the polyhedra as lines.
    polyhedra_color_by
        Paint each polyhedron by a descriptor of its octahedron, frame by
        frame, on one scale for the run: 'angle_variance', 'tilt_angle',
        'bond_length_distortion', ... (`analysers.octahedra.QUANTITIES`).
        Polyhedra the descriptor is not worked out for are grey.
    polyhedra_colormap
        The colour map of that scale.
    cell_color
        Colour of the edges of the cell.

    Returns
    -------
    The HTML of the page, which `view_molecule` writes out and the window
    shows in place.
    """
    # A trajectory animates; the reference frame (colours, bonds, cell, per-atom
    # info - the things that do not change along the run) is the one asked for.
    # Animation is skipped for a single structure or one frame. A long run is
    # subsampled to `max_frames` so the page stays small and playback smooth -
    # every atom of every frame would otherwise be written into it.
    trajectory = structure if (animate and hasattr(structure, "frames")
                               and len(structure) > 1) else None
    if trajectory is not None:
        # keep the page within a coordinate budget: a big system gets fewer
        # frames than a small one, so a 5000-atom run does not blow up
        n_atoms = trajectory.frames[0].n_atoms or 1
        cap = max(2, min(max_frames, 150_000 // n_atoms))
        keep = _frame_indices(len(trajectory), cap)
        multiframe = "".join(_xyz_block(trajectory.frames[i]) for i in keep)
        n_frames = len(keep)
        if side_markers is not None:
            side_markers = [side_markers[i] for i in keep if i < len(side_markers)]
        shown = [trajectory.frames[i] for i in keep]
    else:
        multiframe, n_frames, shown = None, 1, None

    structure = _frame_of(structure, frame)
    if structure.positions is None:
        raise ValueError(
            "there is nothing to draw: this structure has no positions"
        )

    values, name = _per_atom(structure, color_by, "colour")
    sizes, _ = _per_atom(structure, size_by, "size")

    # a quantity that changes along the run is painted frame by frame, on
    # one scale for the whole of it, so a colour means the same in every frame
    per_frame = _per_frame_values(shown, color_by) if values is not None else None
    pooled = np.concatenate(per_frame) if per_frame else values

    scale = _Scale(pooled, colormap, vmin, vmax, center) if values is not None else None
    colors = scale.colors(values) if scale is not None else None

    text = _values_as_text(values, unit)
    frames = shown or [structure]
    if polyhedra:
        found = {"centers": polyhedra_centers, "vertices": polyhedra_vertices,
                 "cutoff": polyhedra_cutoff}
        faces: dict = {}        # shared by the frames: a run keeps its faces
        solids = [_polyhedra(frame, **found, faces=faces) for frame in frames]
        solid_scale = (_paint_polyhedra(solids, frames, found, polyhedra_color_by,
                                        polyhedra_colormap)
                       if polyhedra_color_by else None)
    else:
        solids, solid_scale = None, None

    payload = {
        "xyz": _xyz_block(structure),
        "name": _stem(structure),
        "background": background,
        "colors": colors,
        "groups": _style_groups(structure, style, atom_radius, stick_radius,
                                sizes, size_range, _hidden(structure, hide)),
        "bonds": _bonds(structure, bonds),
        "lines": _cell_lines(structure) if show_cell else [],
        # the box of every frame played, when the run has one per frame: an
        # NPT run changes it, and the first one alone would lie about the rest
        "frame_lines": ([_cell_lines(frame) for frame in shown]
                        if show_cell and shown and _has_cells(shown) else None),
        "cell_color": cell_color,
        "polyhedra": solids,
        "polyhedra_style": {
            "color": polyhedra_color or None,
            "opacity": min(max(float(polyhedra_opacity), 0.0), 1.0),
            "edges": bool(polyhedra_edges),
        },
        "interval": max(int(frame_interval), 10),
        "info": _atom_descriptions(structure, name, text, notes),
        "text": text,
        "frame_colors": ([scale.colors(v) for v in per_frame]
                         if per_frame else None),
        "frame_text": ([_values_as_text(v, unit) for v in per_frame]
                       if per_frame else None),
        "info_base": (_atom_descriptions(structure, None, None, notes)
                      if per_frame else None),
        "value_name": name,
        "hint": "hover an atom",
        "animated": trajectory is not None,
        "trajectory": multiframe,
        "nframes": n_frames,
        "side_plot": side_plot,
        "side_markers": side_markers,
    }

    return _page(
        title=_escape(title if title is not None else _title(structure)),
        script=_script_tag(javascript),
        css=_CSS.replace("HEIGHT", height),
        legend=_legend(scale, label or name)
               + (_legend(solid_scale, _descriptor_label(polyhedra_color_by))
                  if solid_scale is not None else ""),
        data=json.dumps(payload, separators=(",", ":")),
    )


def view_molecule(
    structure,
    color_by=None,
    *,
    output_file=None,
    show=None,
    **options,
) -> str:
    """
    Show `structure` in 3D in a browser, or write the page out.

    Takes everything `molecule_html` takes, and in addition:

    output_file
        Where to write the page ('.html'). None shows it instead.
    show
        Open a browser on the page. Left as None it opens one only when
        nothing was written, the way `plot_thermo` shows what it does not save.

    Returns
    -------
    The HTML, so that a caller embedding the page does not have to read the
    file back.
    """
    html = molecule_html(structure, color_by, **options)

    if output_file:
        path = Path(output_file)
        path.write_text(html, encoding="utf-8")
        print(f"  Saved -> {path}")
    else:
        path = None

    if show or (show is None and path is None):
        webbrowser.open(Path(path or _temporary(html)).resolve().as_uri())

    return html


def structure_of(data, software: str | None = None, **parse_options):
    """
    What to draw: a Structure or Trajectory already parsed, or files to read.

    The plotters take either, so that a script can hand over the files it was
    given and something that has already parsed them does not read them twice::

        structure_of(structure)
        structure_of({"mol2": "ligand.mol2"}, "mol2")
        structure_of({"acf": "ACF.dat", "topology": "s.pdb"}, "bader",
                     valence={"C": 4})

    A code that builds a single structure gives one; one that only builds
    trajectories gives that, and the frame is picked when it is drawn.
    """
    if isinstance(data, Structure) or hasattr(data, "frames"):
        if software is not None:
            # the second argument is the code that wrote the files, and there
            # are no files here; something meant for another one landed in it
            raise ValueError(
                f"this structure is already parsed, so there is no code to "
                f"name: drop the {software!r}, and give anything else by "
                f"keyword"
            )
        return data
    if software is None:
        raise ValueError(
            "say what wrote these files, e.g. "
            "({'mol2': 'ligand.mol2'}, 'mol2'), or pass an already parsed "
            "Structure"
        )

    from ..parsers import available, parse    # only this needs the parsers

    builds = available().get(software.strip().lower(), [])
    for kind in ("structure", "trajectory"):
        if kind in builds:
            return parse(software, kind, data, **parse_options)

    raise LookupError(
        f"{software} builds no structure to draw; it builds: "
        f"{', '.join(builds) or 'nothing'}"
    )


def javascript_source(javascript: str = "auto") -> tuple[str, str]:
    """
    Where 3Dmol.js is taken from: ('cdn', url) or ('inline', path).

    'auto' prefers a local '3Dmol-min.js' - the one named in the D2D_3DMOL
    environment variable, else the one next to this file in `assets/` - and
    falls back to the CDN, which needs the machine showing the page to be
    online. Inlining one makes the page self-contained instead::

        curl -o d2d/plotters/assets/3Dmol-min.js \\
             https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.0.4/3Dmol-min.js
    """
    asked = (javascript or "auto").strip()
    local = os.environ.get("D2D_3DMOL") or (ASSET if ASSET.is_file() else None)

    if asked.lower() == "cdn":
        return "cdn", CDN
    if asked.lower() == "auto":
        return ("inline", str(local)) if local else ("cdn", CDN)
    if asked.lower() == "inline":
        if local is None:
            raise FileNotFoundError(
                f"no local 3Dmol.js to inline: put one in {ASSET}, name it in "
                f"D2D_3DMOL, or pass javascript='cdn' to take it from {CDN}"
            )
        return "inline", str(local)

    path = Path(asked).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"this 3Dmol.js is not there: {path}")
    return "inline", str(path)


# --- what the page is made of ---------------------------------------------


def _frame_of(structure, frame: int) -> Structure:
    """The Structure to draw, out of a Structure or one frame of a run."""
    if isinstance(structure, Structure):
        return structure
    if hasattr(structure, "frames"):
        if not len(structure):
            raise ValueError("there is nothing to draw: this run has no frames")
        return structure[frame]
    raise TypeError(
        f"a 3D view is drawn from a Structure or a Trajectory, not from a "
        f"{type(structure).__name__}"
    )


def _per_frame_values(frames, spec) -> list | None:
    """
    The quantity `spec` names, one array per frame played, when it changes.

    None when there is no run being played, when `spec` is an array worked
    out for one frame, when a frame does not hold it, or when it is the same
    in every frame - then the colours of the reference frame are all of it.
    """
    if not frames or not isinstance(spec, str):
        return None
    found = []
    for structure in frames:
        values = structure.get(spec)
        if values is None or len(values) != structure.n_atoms:
            return None
        values = np.asarray(values)
        if values.dtype.kind not in "fiub":
            return None
        found.append(values.astype(float).ravel())
    if len({len(v) for v in found}) != 1:
        return None
    if all(np.array_equal(v, found[0], equal_nan=True) for v in found[1:]):
        return None
    return found


def _per_atom(structure: Structure, spec, what: str):
    """
    (values, name) of a per-atom quantity, from its name or from an array.

    None passes through as (None, None), for a view that does not use one.
    """
    if spec is None:
        return None, None

    if isinstance(spec, str):
        values = structure.get(spec)
        if values is None:
            raise KeyError(
                f"this structure holds no {spec!r} to {what} the atoms by; "
                f"it holds: {', '.join(structure.available())}"
            )
        name = spec
    else:
        values, name = spec, what

    values = np.asarray(values)
    if values.dtype.kind not in "fiub":
        raise ValueError(
            f"{name!r} is not a number per atom ({values.dtype}), so it "
            f"cannot {what} them"
        )
    values = values.astype(float).ravel()

    if len(values) != structure.n_atoms:
        raise ValueError(
            f"{name!r} has {len(values)} values but the structure has "
            f"{structure.n_atoms} atoms"
        )
    return values, name


class _Scale:
    """The colour scale: which value is which colour, and where it ends."""

    def __init__(self, values, colormap, vmin, vmax, center):
        self.values = values
        self.colormap = colormap
        self.color_of = _colormap(colormap)

        finite = values[np.isfinite(values)]
        if not len(finite):
            raise ValueError("every value to colour the atoms by is a NaN")
        # one value on every atom: a colour then tells nothing apart, which
        # the legend says rather than leave a plain picture to puzzle over
        self.constant = float(finite[0]) if finite.min() == finite.max() else None

        low = float(finite.min()) if vmin is None else float(vmin)
        high = float(finite.max()) if vmax is None else float(vmax)

        middle = self._center(center, low, high)
        if middle is not None:
            half = max(abs(low - middle), abs(high - middle))
            low, high = middle - half, middle + half
        if high <= low:                       # every atom the same value
            low, high = low - 0.5, high + 0.5

        self.vmin, self.vmax = low, high

    @staticmethod
    def _center(center, low, high):
        """The value the scale is symmetric about, None when it is not."""
        if center is None or center is False:
            return None
        if isinstance(center, str):
            if center.strip().lower() != "auto":
                raise ValueError(
                    f"center is a number, None or 'auto', not {center!r}"
                )
            return 0.0 if low < 0.0 < high else None
        return float(center)

    def at(self, fraction: float) -> str:
        return self.color_of(min(max(fraction, 0.0), 1.0))

    def colors(self, values=None) -> list[str]:
        """
        The colour of every atom, grey where the value is not a number: of
        the values the scale was made from, or of `values` (another frame).
        """
        span = self.vmax - self.vmin
        return [
            _MISSING if not np.isfinite(v) else self.at((v - self.vmin) / span)
            for v in (self.values if values is None else values)
        ]

    def ramp(self, steps: int = 24) -> list[str]:
        return [self.at(i / (steps - 1)) for i in range(steps)]


def _colormap(name: str):
    """A function taking 0..1 to a '#rrggbb', by the name of a colour map."""
    key = (name or "").strip().lower()
    reverse = key.endswith("_r")
    stops = COLORMAPS.get(key[:-2] if reverse else key)

    if stops is None:
        stops = _matplotlib_colormap(key[:-2] if reverse else key, name)
    if reverse:
        stops = [(1.0 - position, color) for position, color in reversed(stops)]

    def color(fraction: float) -> str:
        for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
            if fraction <= p1:
                t = 0.0 if p1 == p0 else (fraction - p0) / (p1 - p0)
                return "#%02x%02x%02x" % tuple(
                    round(a + (b - a) * t) for a, b in zip(c0, c1)
                )
        return "#%02x%02x%02x" % tuple(round(c) for c in stops[-1][1])

    return color


def _matplotlib_colormap(key: str, asked: str) -> list:
    """A matplotlib colour map as stops, when matplotlib is installed."""
    try:
        import matplotlib
        cmap = matplotlib.colormaps[key]
    except ImportError:
        raise ValueError(
            f"no colour map called {asked!r}; this plotter has "
            f"{', '.join(sorted(COLORMAPS))}, and any matplotlib one once "
            f"matplotlib is installed"
        ) from None
    except KeyError:
        raise ValueError(
            f"no colour map called {asked!r}, in this plotter "
            f"({', '.join(sorted(COLORMAPS))}) or in matplotlib"
        ) from None

    steps = 32
    return [
        (i / (steps - 1), tuple(round(255 * c) for c in cmap(i / (steps - 1))[:3]))
        for i in range(steps)
    ]


def _xyz_block(structure: Structure) -> str:
    """The structure as an xyz file, which is what 3Dmol.js is given."""
    symbols = _symbols(structure)
    lines = [str(structure.n_atoms), _title(structure).replace("\n", " ")]
    lines += [f"{symbol} {x:.5f} {y:.5f} {z:.5f}"
              for symbol, (x, y, z) in zip(symbols, structure.positions)]
    return "\n".join(lines) + "\n"


def _multiframe_xyz(trajectory) -> str:
    """Every frame as one multi-frame xyz string, which 3Dmol.js animates."""
    return "".join(_xyz_block(frame) for frame in trajectory.frames)


def _frame_indices(n: int, cap: int) -> list[int]:
    """`cap` frame indices spread evenly over a run of `n`, first and last kept."""
    if n <= cap:
        return list(range(n))
    import numpy as np
    return sorted({int(i) for i in np.linspace(0, n - 1, cap).round()})


def render_side_plot(y, label: str, xlabel: str = "frame"):
    """
    A small line plot of a per-frame quantity, for the panel beside a 3D
    trajectory, plus where each frame's point sits in it.

    Returns (image, markers): `image` is a self-contained PNG data URI, and
    `markers` is one [x, y] per frame in fractions of the image (origin top
    left), so the page can put a dot on the point of the frame being shown.
    """
    import base64
    import io

    import matplotlib.pyplot as plt
    import numpy as np

    from .style import PLOT_STYLE

    y = np.asarray(y, dtype=float)
    x = np.arange(len(y))
    with plt.style.context(PLOT_STYLE):
        # a portrait-leaning shape fills the tall side panel with little white
        fig, ax = plt.subplots(figsize=(3.4, 3.8), dpi=100)
        ax.plot(x, y, lw=1.4)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(label)
        fig.tight_layout(pad=0.6)
        fig.canvas.draw()                        # finalise the layout to read positions off

        w = fig.get_size_inches()[0] * fig.dpi
        h = fig.get_size_inches()[1] * fig.dpi
        markers = []
        for xi, yi in zip(x, y):
            px, py = ax.transData.transform((xi, yi))
            markers.append([px / w, 1 - py / h])  # image origin is the top left

        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=100)  # no tight bbox: keep w x h
        plt.close(fig)

    uri = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    return uri, markers


def _symbols(structure: Structure) -> list[str]:
    """
    A chemical symbol per atom, 'X' where nothing names one.

    The species when the file gave them, else the symbol the atom name stands
    for, which is what a Bader analysis or a LAMMPS file leaves to be worked
    out. 3Dmol.js needs one to size and colour an atom by element.
    """
    if structure.species is not None:
        found = [s if isinstance(s, str) else None for s in structure.species]
    else:
        found = [None] * structure.n_atoms

    guessed = structure.guess_species() if structure.labels else []
    guessed += [None] * (structure.n_atoms - len(guessed))

    return [(name if name and len(name) <= 2 else None) or other or "X"
            for name, other in zip(found, guessed)]


def _style_groups(structure, style, atom_radius, stick_radius, sizes,
                  size_range, hidden=()):
    """
    The atoms grouped by the 3Dmol style they are drawn with.

    One group when every atom looks the same, which is the usual case; with
    `size_by` the radii are rounded to a handful of values, so that a large
    system still costs a handful of calls rather than one per atom. Atoms in
    `hidden` come last, in a group of their own with no style at all, which
    is how 3Dmol.js is told not to draw them.
    """
    groups = _shown_groups(structure, style, atom_radius, stick_radius, sizes,
                           size_range)
    hidden = set(hidden)
    if not hidden:
        return groups
    for group in groups:
        group["atoms"] = [atom for atom in group["atoms"] if atom not in hidden]
    groups = [group for group in groups if group["atoms"]]
    return groups + [{"atoms": sorted(hidden), "style": {}}]


def _hidden(structure: Structure, hide) -> list[int]:
    """The atoms of the elements in `hide`, which are not drawn."""
    if not hide:
        return []
    if isinstance(hide, str):
        hide = hide.replace(",", " ").split()
    names = {str(name).strip().lower() for name in hide}
    return [atom for atom, symbol in enumerate(_symbols(structure))
            if symbol.lower() in names]


def _shown_groups(structure, style, atom_radius, stick_radius, sizes, size_range):
    """The style groups of `_style_groups`, before any atom is hidden."""
    kind = (style or "").strip().lower()
    if kind not in STYLES:
        raise ValueError(
            f"{style!r} is not a style to draw a molecule in; there is "
            f"{', '.join(repr(s) for s in STYLES)}"
        )

    stick = {"radius": stick_radius} if kind != "wireframe" else {"radius": 0.05}
    everyone = list(range(structure.n_atoms))

    if kind in ("stick", "wireframe"):
        return [{"atoms": everyone, "style": {"stick": stick}}]
    if kind == "spacefill":
        return [{"atoms": everyone, "style": {"sphere": {"scale": atom_radius}}}]

    if sizes is None:
        return [{"atoms": everyone,
                 "style": {"stick": stick, "sphere": {"radius": atom_radius}}}]

    groups: dict[float, list[int]] = {}
    for atom, radius in enumerate(_binned_radii(sizes, size_range)):
        groups.setdefault(radius, []).append(atom)
    return [
        {"atoms": atoms, "style": {"stick": stick, "sphere": {"radius": radius}}}
        for radius, atoms in sorted(groups.items())
    ]


def _binned_radii(sizes, size_range) -> list[float]:
    """A radius per atom, by how large its value is, rounded to a few sizes."""
    smallest, largest = size_range
    magnitude = np.abs(np.nan_to_num(sizes, nan=0.0))
    top = magnitude.max()
    fraction = magnitude / top if top > 0 else np.zeros_like(magnitude)

    steps = np.round(fraction * (_RADIUS_BINS - 1))
    return [round(smallest + (largest - smallest) * step / (_RADIUS_BINS - 1), 4)
            for step in steps]


def _bonds(structure: Structure, wanted: str):
    """
    The bonds to draw as [i, j, order], or None to let 3Dmol.js find them.

    A file that states its bonds (a .mol2, a .pdb with CONECT records) is
    believed over any distance criterion; one that does not is left to the
    viewer, which bonds by distance as every molecular viewer does.
    """
    how = (wanted or "auto").strip().lower()
    if how not in ("auto", "file", "none"):
        raise ValueError(f"bonds are 'auto', 'file' or 'none', not {wanted!r}")

    if how == "none":
        return []
    if how == "auto" or structure.bonds is None or not len(structure.bonds):
        return None

    orders = structure.bond_orders or []
    orders += [None] * (len(structure.bonds) - len(orders))
    return [[int(i), int(j), _bond_order(order)]
            for (i, j), order in zip(structure.bonds, orders)]


def _bond_order(order) -> int:
    """A bond order as a number of sticks; anything unusual draws one."""
    text = str(order).strip()
    return int(text) if text.isdigit() and text != "0" else 1


def _cell_lines(structure: Structure) -> list[dict]:
    """The twelve edges of the cell, as the lines 3Dmol.js draws."""
    if structure.cell is None:
        return []

    a, b, c = structure.cell
    corners = {(i, j, k): i * a + j * b + k * c
               for i in (0, 1) for j in (0, 1) for k in (0, 1)}

    lines = []
    for corner, start in corners.items():
        for axis in range(3):
            if corner[axis]:
                continue
            other = list(corner)
            other[axis] = 1
            end = corners[tuple(other)]
            lines.append({
                "start": dict(zip("xyz", (round(float(v), 4) for v in start))),
                "end": dict(zip("xyz", (round(float(v), 4) for v in end))),
            })
    return lines


def _has_cells(frames) -> bool:
    """Whether every frame has a box, and they are not all the same one."""
    cells = [frame.cell for frame in frames]
    if any(cell is None for cell in cells):
        return False
    return not all(np.allclose(cell, cells[0], atol=1e-4) for cell in cells)


def _paint_polyhedra(solids, frames, found, name, colormap):
    """
    Give every polyhedron of every frame the colour of its descriptor `name`.

    One scale for the whole run, rounded to a few colours so that a frame
    is drawn as a handful of meshes rather than one per polyhedron.
    """
    from ..analysers.octahedra import QUANTITIES, framework_descriptors

    if name not in QUANTITIES:
        raise ValueError(f"no descriptor called {name!r} to paint the polyhedra "
                         f"by; there is {', '.join(QUANTITIES)}")
    described = framework_descriptors(type("Run", (), {"frames": frames})(),
                                      **found).frames
    by_atom = []
    for frame in described:
        values = getattr(frame, name)
        if values is None:
            values = np.full(frame.m, np.nan)
        by_atom.append(dict(zip(frame.centers.tolist(), np.asarray(values, float))))
    pooled = np.array([v for frame in by_atom for v in frame.values()], dtype=float)
    if not np.isfinite(pooled).any():
        raise ValueError(f"{name} is not worked out for any of these polyhedra "
                         f"(it needs six corners)")
    scale = _Scale(pooled, colormap, None, None, None)
    span = scale.vmax - scale.vmin
    steps = 24
    for meshes, values in zip(solids, by_atom):
        for mesh in meshes:
            value = values.get(mesh["a"], np.nan)
            mesh["c"] = (_MISSING if not np.isfinite(value) else
                         scale.at(round((value - scale.vmin) / span * (steps - 1))
                                  / (steps - 1)))
    return scale


def _descriptor_label(name) -> str:
    from ..analysers.octahedra import QUANTITIES
    label, unit = QUANTITIES.get(name, (name, ""))
    return f"polyhedra: {label}" + (f" ({unit})" if unit else "")


def _polyhedra(structure: Structure, centers, vertices, cutoff,
               faces: dict | None = None) -> list[dict]:
    """
    The coordination polyhedra of one frame, as the meshes the page draws.

    Each is the element at its centre ('e'), its corners as a flat list of
    coordinates ('v', the centre first), the triangles of its faces as
    indices into those corners ('t', counter-clockwise seen from outside) and
    the edges of its faces ('l', pairs of indices). The centre is a corner
    only where it is not inside, which is the case of a polyhedron that lost
    the halides on one side of it.

    `faces` keeps the faces worked out, by the atoms they join, for the next
    frames of the same run: the same centre with the same atoms around it has
    the same faces from one frame to the next, so a long run works each out
    once rather than once a frame.
    """
    symbols = _symbols(structure)
    found = coordination_polyhedra(structure, centers, vertices, cutoff)
    faces = {} if faces is None else faces

    meshes = []
    for polyhedron in found:
        atoms = [polyhedron.center] + polyhedron.vertices
        key = (polyhedron.center, frozenset(polyhedron.vertices))
        points = np.vstack([structure.positions[polyhedron.center],
                            polyhedron.positions])
        if len(set(atoms)) < len(atoms):
            # one atom at two corners, through two images (a small cell):
            # the corners cannot be told apart by atom, so no faces are kept
            triangles, edges = _hull(points)
            local_triangles = [i for t in triangles for i in t]
            local_edges = [i for e in edges for i in e]
        else:
            if key not in faces:
                triangles, edges = _hull(points)
                faces[key] = ([atoms[i] for t in triangles for i in t],
                              [atoms[i] for e in edges for i in e])
            triangles, edges = faces[key]
            local = {atom: i for i, atom in enumerate(atoms)}
            local_triangles = [local[atom] for atom in triangles]
            local_edges = [local[atom] for atom in edges]
        if not local_triangles:
            continue
        meshes.append({
            "a": polyhedron.center,
            "e": symbols[polyhedron.center],
            "v": np.round(points, 2).ravel().tolist(),
            "t": local_triangles,
            "l": local_edges,
        })
    return meshes


def _values_as_text(values, unit: str) -> list[str] | None:
    """Every value as it is written on a label, '' where there is none."""
    if values is None:
        return None
    suffix = f" {unit}" if unit else ""
    return ["" if not np.isfinite(v) else f"{v:+.3f}{suffix}" for v in values]


def _atom_descriptions(structure: Structure, name, text, notes=None) -> list[str]:
    """One line per atom, for the bar under the viewer to show on a hover."""
    symbols = _symbols(structure)
    labels = structure.labels or structure.species or symbols
    residues = structure.get("residue_name")

    if notes is not None and len(notes) != structure.n_atoms:
        raise ValueError(
            f"there are {len(notes)} notes but {structure.n_atoms} atoms"
        )

    lines = []
    for atom in range(structure.n_atoms):
        parts = [f"#{atom + 1}", f"{labels[atom]} ({symbols[atom]})"]
        if residues is not None and str(residues[atom]).strip():
            parts.append(str(residues[atom]))
        if text is not None:
            parts.append(f"{name} = {text[atom] or 'not a number'}")
        if notes is not None and notes[atom]:
            parts.append(str(notes[atom]))
        lines.append("   ".join(parts))
    return lines


def _legend(scale, label) -> str:
    """The colour scale under the title, or a note that there is none."""
    if scale is None:
        return '<span class="note">coloured by element</span>'

    ramp = ", ".join(scale.ramp())
    if scale.constant is not None:
        return (
            f'<span class="warn">{_escape(label or "the quantity")} is '
            f'{scale.constant:.4g} on every atom: nothing to colour them by '
            f'(the file may not fill it in)</span>'
        )
    return (
        f'<span class="ends">{scale.vmin:+.3g}</span>'
        f'<span class="ramp" style="background:linear-gradient(90deg,{ramp})">'
        f'</span>'
        f'<span class="ends">{scale.vmax:+.3g}</span>'
        f'<span class="what">{_escape(label or "")}</span>'
    )


def _title(structure: Structure) -> str:
    """What is being looked at: its formula and the file it came from."""
    formula = structure.formula
    source = _stem(structure)
    frame = structure.metadata.get("frame")
    if frame:
        source = f"{source} (frame {frame})"
    return " - ".join(part for part in (formula, source) if part) or "structure"


def _stem(structure: Structure) -> str:
    """The name of the file the structure was read from, without its path."""
    source = structure.metadata.get("source", "")
    return Path(source).name if source else ""


def _script_tag(javascript: str) -> str:
    """The <script> pulling 3Dmol.js in, from the CDN or from a local copy."""
    where, source = javascript_source(javascript)
    if where == "cdn":
        return f'<script src="{source}"></script>'
    return f"<script>{Path(source).read_text(encoding='utf-8', errors='replace')}</script>"


def _temporary(html: str) -> str:
    """The page written where a browser can open it, for a view of one look."""
    handle = tempfile.NamedTemporaryFile(
        "w", suffix=".html", prefix="d2d-molecule-", delete=False, encoding="utf-8"
    )
    with handle:
        handle.write(html)
    return handle.name


def _escape(text: str) -> str:
    return (str(text).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))


# --- the page --------------------------------------------------------------

_CSS = """
 html,body{height:100%}
 body{font-family:sans-serif;margin:0;color:#222;display:flex;
      flex-direction:column}
 #bar{padding:8px 12px;display:flex;gap:14px;align-items:center;flex-wrap:wrap;
      border-bottom:1px solid #ddd;flex:0 0 auto}
 #title{font-weight:600}
 #stage{display:flex;flex:1 1 auto;min-height:HEIGHT;overflow:hidden}
 #viewer{flex:1 1 auto;min-height:HEIGHT;position:relative}
 #side{flex:0 0 32%;position:relative;border-left:1px solid #ddd;display:none;
       align-items:flex-start;justify-content:center;background:#fff;padding:6px;
       box-sizing:border-box;overflow:hidden}
 #sideimg{width:100%;height:auto;max-height:100%;object-fit:contain}
 #marker{position:absolute;width:13px;height:13px;margin:-6.5px 0 0 -6.5px;
         border-radius:50%;border:2px solid #d62728;
         background:rgba(214,39,40,.35);pointer-events:none;display:none}
 #controls{display:none;gap:10px;align-items:center;padding:6px 12px;
           border-top:1px solid #ddd;flex:0 0 auto;flex-wrap:wrap}
 #controls .spacer{flex:1 1 auto}
 #slider{flex:1 1 160px;max-width:320px}
 #info{font-family:monospace;font-size:13px;white-space:pre;padding:6px 12px;
       background:#f4f4f4;border-top:1px solid #ddd;flex:0 0 auto}
 .ramp{width:130px;height:12px;border:1px solid #ccc;display:inline-block;
       vertical-align:middle}
 .ends{font-size:12px;color:#444}
 .what{font-size:12px;color:#444;margin-left:6px}
 .note{font-size:12px;color:#777}
 .warn{font-size:12px;color:#a15c00;background:#fff4e0;padding:2px 6px;
       border-radius:3px}
 .cannot{display:flex;align-items:center;justify-content:center;color:#a00;
         text-align:center;padding:24px;font-size:13px;box-sizing:border-box}
 button,label{font-size:12px}
 label{cursor:pointer}
"""

# All of it works off DATA, which Python filled in: the JS decides nothing
# about how the picture looks.
_JS = """
const info = document.getElementById("info");
info.textContent = DATA.hint;

function cannot(why) {          // where the picture would have been, and below
  const box = document.getElementById("viewer");
  box.textContent = why;
  box.className = "cannot";
  info.textContent = why;
  info.style.color = "#a00";
}

let viewer = null;
let sceneShapes = [];       // the box and polyhedra of the frame shown
if (typeof $3Dmol === "undefined") {
  cannot("3Dmol.js could not be loaded. The page takes it from the internet; "
       + "for one that needs none, put a 3Dmol-min.js in d2d/plotters/assets/ "
       + "and draw the plot again.");
} else {
  try {
    viewer = $3Dmol.createViewer("viewer", {backgroundColor: DATA.background});
  } catch (error) {
    cannot("3D drawing needs WebGL: " + error);
  }
  if (viewer === null) cannot("3D drawing needs WebGL, which this window does "
                            + "not have; 'Open in browser' shows the same page.");
}
if (viewer !== null) draw();

function draw() {
if (DATA.animated) {
  viewer.addModelsAsFrames(DATA.trajectory, "xyz");   // one model, many frames
} else {
  viewer.addModel(DATA.xyz, "xyz");
}
const atoms = viewer.selectedAtoms({});
const index = a => (a.index !== undefined ? a.index : a.serial);

if (DATA.bonds !== null) {                 // the ones the file gave, or none
  atoms.forEach(a => { a.bonds = []; a.bondOrder = []; });
  DATA.bonds.forEach(b => {
    atoms[b[0]].bonds.push(b[1]); atoms[b[0]].bondOrder.push(b[2]);
    atoms[b[1]].bonds.push(b[0]); atoms[b[1]].bondOrder.push(b[2]);
  });
}

// the colours of the frame shown: the reference frame's, or every frame's
// own when the quantity changes along the run
window.frameColors = DATA.colors;
window.frameText = DATA.text;
const paint = DATA.colors ? (a => window.frameColors[index(a)]) : null;
DATA.groups.forEach(group => {
  const style = JSON.parse(JSON.stringify(group.style));
  if (paint) Object.keys(style).forEach(part => style[part].colorfunc = paint);
  viewer.setStyle({index: group.atoms}, style);
});

// the box and the polyhedra are drawn per frame: they follow the run
const cellBox = document.getElementById("showcell");
const polyBox = document.getElementById("showpoly");
const hasCell = DATA.lines.length || (DATA.frame_lines && DATA.frame_lines.length);
if (!hasCell) cellBox.parentElement.style.display = "none";
if (!DATA.polyhedra) polyBox.parentElement.style.display = "none";
cellBox.onchange = polyBox.onchange = () => {
  drawScene(window.currentFrame || 0); viewer.render();
};
drawScene(0);

viewer.setHoverDuration(60);
viewer.setHoverable({}, true,
  a => { info.textContent = describe(index(a)) || DATA.hint; },
  () => { info.textContent = DATA.hint; });

const labels = document.getElementById("labels");
if (DATA.text) {
  window.relabel = () => {
    viewer.removeAllLabels();
    if (labels.checked) viewer.selectedAtoms({}).forEach((a, i) => {
      const text = window.frameText[index(a)];
      if (text) viewer.addLabel(text, {
        position: a, fontSize: 10, fontColor: "black",
        backgroundColor: "white", backgroundOpacity: 0.55, borderThickness: 0,
      });
    });
    viewer.render();
  };
  labels.onchange = window.relabel;
} else {
  labels.parentElement.style.display = "none";
}

const frame = () => { viewer.zoomTo({model: 0}); viewer.render(); };
document.getElementById("reset").onclick = frame;
document.getElementById("png").onclick = () => {
  const link = document.createElement("a");
  link.href = viewer.pngURI();
  link.download = (DATA.name || "molecule") + ".png";
  link.click();
};

frame();
if (DATA.animated) animation();
if (DATA.side_plot) sidePlot();
window.addEventListener("resize", () => {
  viewer.resize();
  if (DATA.animated) placeMarker(window.currentFrame || 0);
});
}

// --- trajectory playback ---------------------------------------------------

function animation() {
  const controls = document.getElementById("controls");
  const slider = document.getElementById("slider");
  const counter = document.getElementById("counter");
  const play = document.getElementById("play");
  const n = DATA.nframes;
  let current = 0, timer = null;
  controls.style.display = "flex";
  slider.max = n - 1;
  window.currentFrame = 0;

  function show(i) {
    current = window.currentFrame = i;
    if (DATA.frame_colors) {
      window.frameColors = DATA.frame_colors[i];
      window.frameText = DATA.frame_text[i];
    }
    const done = viewer.setFrame(i);
    if (DATA.frame_colors && window.relabel
        && document.getElementById("labels").checked) window.relabel();
    drawScene(i);
    if (done && done.then) done.then(() => viewer.render()); else viewer.render();
    slider.value = i;
    counter.textContent = "frame " + i + " / " + (n - 1);
    placeMarker(i);
  }
  function stop() { if (timer) { clearInterval(timer); timer = null; }
                    play.innerHTML = "&#9654; play"; }
  function start() {
    play.innerHTML = "&#10073;&#10073; pause";
    timer = setInterval(() => show(current + 1 >= n ? 0 : current + 1),
                        DATA.interval / parseFloat(speed.value));
  }
  const speed = document.getElementById("speed");
  speed.onchange = () => { if (timer) { stop(); start(); } };
  play.onclick = () => (timer ? stop() : start());
  // what the window steps through to make a movie of the run
  window.d2dFrames = n;
  window.d2dShow = i => { stop(); show(i); viewer.render(); return viewer.pngURI(); };
  document.getElementById("prev").onclick = () => { stop(); show(current > 0 ? current - 1 : n - 1); };
  document.getElementById("next").onclick = () => { stop(); show(current + 1 >= n ? 0 : current + 1); };
  slider.oninput = () => { stop(); show(parseInt(slider.value, 10)); };

  document.getElementById("selframe").onclick = () => {
    window.selectedFrame = current;
    note("selected frame " + current);
  };
  document.getElementById("sendto").onclick = () => {
    window.selectedFrame = current;
    note("input generation not available yet - frame " + current + " is held for it");
  };
  show(0);
}

// --- what is drawn per frame: the box and the polyhedra ---------------------

function drawScene(i) {
  sceneShapes.forEach(shape => viewer.removeShape(shape));
  sceneShapes = [];
  if (document.getElementById("showcell").checked) {
    const lines = DATA.frame_lines
      ? DATA.frame_lines[Math.min(i, DATA.frame_lines.length - 1)] : DATA.lines;
    addLines(lines, DATA.cell_color);
  }
  if (DATA.polyhedra && document.getElementById("showpoly").checked) {
    addPolyhedra(DATA.polyhedra[Math.min(i, DATA.polyhedra.length - 1)]);
  }
}

function addLines(lines, color) {   // in one shape, so a frame costs one call
  if (!lines.length) return;
  const shape = viewer.addShape({color: color, wireframe: true});
  if (typeof shape.addLine === "function") {
    lines.forEach(l => shape.addLine({start: l.start, end: l.end}));
    if (shape.finalize) shape.finalize();
    sceneShapes.push(shape);
  } else {
    viewer.removeShape(shape);
    lines.forEach(l => sceneShapes.push(
      viewer.addLine({start: l.start, end: l.end, color: color})));
  }
}

function elementColor(symbol) {     // what 3Dmol.js paints that element with
  const tables = [$3Dmol.elementColors.defaultColors, $3Dmol.elementColors.Jmol];
  for (const table of tables) {
    if (table && table[symbol] !== undefined) return table[symbol];
  }
  return "#8c8cb4";
}

function addPolyhedra(set) {
  const style = DATA.polyhedra_style;
  const meshes = new Map();          // one mesh per colour, not per polyhedron
  set.forEach(p => {
    const color = p.c || style.color || elementColor(p.e);
    if (!meshes.has(color)) meshes.set(color, {v: [], n: [], f: [], l: []});
    const mesh = meshes.get(color);
    const at = [];
    for (let k = 0; k < p.v.length; k += 3) at.push({x: p.v[k], y: p.v[k + 1], z: p.v[k + 2]});
    for (let k = 0; k < p.t.length; k += 3) {
      const a = at[p.t[k]], b = at[p.t[k + 1]], c = at[p.t[k + 2]];
      const u = [b.x - a.x, b.y - a.y, b.z - a.z], w = [c.x - a.x, c.y - a.y, c.z - a.z];
      let nx = u[1] * w[2] - u[2] * w[1], ny = u[2] * w[0] - u[0] * w[2],
          nz = u[0] * w[1] - u[1] * w[0];
      const len = Math.hypot(nx, ny, nz) || 1;
      const normal = {x: nx / len, y: ny / len, z: nz / len};
      const base = mesh.v.length;
      mesh.v.push(a, b, c); mesh.n.push(normal, normal, normal);
      mesh.f.push(base, base + 1, base + 2);
    }
    for (let k = 0; k < p.l.length; k += 2) mesh.l.push({start: at[p.l[k]], end: at[p.l[k + 1]]});
  });
  meshes.forEach((mesh, color) => {
    if (mesh.f.length) sceneShapes.push(viewer.addCustom({
      vertexArr: mesh.v, normalArr: mesh.n, faceArr: mesh.f,
      color: color, opacity: style.opacity,
    }));
    if (style.edges) addLines(mesh.l, color);
  });
}

function describe(i) {   // the hover line, with the value of the frame shown
  if (!DATA.info_base) return DATA.info[i];
  const value = window.frameText[i] || "not a number";
  return DATA.info_base[i] + "   " + DATA.value_name + " = " + value;
}

function note(text) { document.getElementById("framenote").textContent = text; }

// --- the synced side plot --------------------------------------------------

function sidePlot() {
  const side = document.getElementById("side");
  const img = document.getElementById("sideimg");
  side.style.display = "flex";
  img.onload = () => placeMarker(window.currentFrame || 0);
  img.src = DATA.side_plot;
}

function placeMarker(i) {
  if (!DATA.side_markers) return;
  const j = Math.min(i, DATA.side_markers.length - 1);
  const m = DATA.side_markers[j];
  if (!m) return;
  const img = document.getElementById("sideimg");
  const marker = document.getElementById("marker");
  const side = document.getElementById("side").getBoundingClientRect();
  const box = img.getBoundingClientRect();
  marker.style.left = (box.left - side.left + m[0] * box.width) + "px";
  marker.style.top = (box.top - side.top + m[1] * box.height) + "px";
  marker.style.display = "block";
}
"""

_PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>__TITLE__</title>
__SCRIPT__
<style>__CSS__</style>
</head><body>
<div id="bar">
  <span id="title">__TITLE__</span>
  __LEGEND__
  <label><input type="checkbox" id="labels"> values on the atoms</label>
  <label><input type="checkbox" id="showcell" checked> cell</label>
  <label><input type="checkbox" id="showpoly" checked> polyhedra</label>
  <button id="reset">reset view</button>
  <button id="png">png</button>
</div>
<div id="stage">
  <div id="viewer"></div>
  <div id="side"><img id="sideimg" alt="side plot"><div id="marker"></div></div>
</div>
<div id="controls">
  <button id="prev" title="previous frame">&#9664;</button>
  <button id="play">&#9654; play</button>
  <button id="next" title="next frame">&#9654;&#9654;</button>
  <input type="range" id="slider" min="0" value="0">
  <span id="counter"></span>
  <label>speed <select id="speed">
    <option value="0.25">&times;0.25</option><option value="0.5">&times;0.5</option>
    <option value="1" selected>&times;1</option><option value="2">&times;2</option>
    <option value="4">&times;4</option></select></label>
  <span class="spacer"></span>
  <button id="selframe">select current frame</button>
  <button id="sendto">send to&hellip;</button>
  <span id="framenote" class="note"></span>
</div>
<div id="info"></div>
<script>const DATA = __DATA__;</script>
<script>__JS__</script>
</body></html>
"""


def _page(title: str, script: str, css: str, legend: str, data: str) -> str:
    """
    The page, its holes filled in.

    Filled by replacing rather than by formatting: the CSS and the JS are full
    of braces, and every one of them would have to be doubled otherwise.
    """
    page = _PAGE
    for hole, value in (("__CSS__", css), ("__JS__", _JS), ("__SCRIPT__", script),
                        ("__LEGEND__", legend), ("__DATA__", data),
                        ("__TITLE__", title)):
        page = page.replace(hole, value)
    return page
