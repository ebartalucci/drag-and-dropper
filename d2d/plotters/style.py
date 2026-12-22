"""
One shared matplotlib look for every plotter, so a band structure, a DOS and a
thermodynamics run all read as the same family: white background, a light grid
under the data, restrained typography.

`PLOT_STYLE` is an rcParams mapping, meant to be used through a style *context*
rather than `plt.style.use`, so it never mutates the process-wide rcParams -
the right thing in a long-lived GUI that draws over and over::

    import matplotlib.pyplot as plt
    from .style import PLOT_STYLE

    with plt.style.context(PLOT_STYLE):
        fig, ax = plt.subplots()
        ...

Colours of the data itself stay with each plotter (a band's line, a DOS fill);
this is only the frame around them.
"""
from __future__ import annotations


PLOT_STYLE = {
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "axes.axisbelow": True,            # grid sits under the data
    "axes.titlesize": 12,
    "axes.titleweight": "medium",
    "axes.titlepad": 10,
    "axes.labelsize": 11,
    "axes.labelcolor": "#1a1a1a",
    "axes.grid": True,
    "grid.color": "#d9d9d9",
    "grid.linewidth": 0.7,
    "grid.alpha": 0.9,
    "xtick.color": "#4d4d4d",
    "ytick.color": "#4d4d4d",
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
    "legend.frameon": False,
    "legend.fontsize": 9,
    "lines.linewidth": 1.3,
    "lines.solid_capstyle": "round",
    "figure.dpi": 120,
}


# --- publication presets ---------------------------------------------------------
#
# A figure drawn on screen is laid out for the screen; a journal wants it at
# the width of one of its columns with text of a few points. A preset is that:
# the width, the size of the text and of the lines. `apply_preset` resizes a
# figure already drawn and scales its text and lines to it, so it works for
# whatever plotter drew the figure; `d2d.figures.make(..., preset=...)` draws
# at the preset's size to begin with, so the layout is made for it.

MM = 1 / 25.4

PRESETS = {
    # name: (width in inches, base font size in pt, line width in pt)
    "ACS single column": (3.25, 7.0, 1.0),
    "ACS double column": (7.0, 8.0, 1.1),
    "RSC single column": (83 * MM, 7.0, 1.0),
    "RSC double column": (171 * MM, 8.0, 1.1),
    "Nature single column": (89 * MM, 7.0, 0.9),
    "Nature double column": (183 * MM, 7.0, 1.0),
    "APS single column": (86 * MM, 8.0, 1.0),
    "APS double column": (178 * MM, 9.0, 1.1),
    "Elsevier single column": (90 * MM, 7.0, 1.0),
    "Elsevier 1.5 column": (140 * MM, 7.5, 1.0),
    "Elsevier double column": (190 * MM, 8.0, 1.1),
}
_SCREEN_TEXT = PLOT_STYLE["axes.labelsize"]          # what the plotters write at
_SCREEN_LINE = PLOT_STYLE["lines.linewidth"]


def preset_size(name: str, aspect: float = 0.75) -> tuple[float, float]:
    """(width, height) in inches of a preset, height = aspect x width."""
    width = PRESETS[_preset(name)][0]
    return width, width * aspect


def apply_preset(figure, name: str, aspect: float | None = None) -> None:
    """
    Make a drawn figure the size a journal column wants, text and lines with it.

    Every piece of text is scaled by the same factor, so a tick label stays
    smaller than an axis label; no text goes under 5 pt. The height follows
    `aspect` (height / width), or the figure's own shape when it is None.
    """
    from matplotlib.lines import Line2D
    from matplotlib.text import Text

    width, text, line = PRESETS[_preset(name)]
    old_width, old_height = figure.get_size_inches()
    if aspect is None:
        aspect = old_height / old_width
    figure.set_size_inches(width, width * aspect)
    scale = text / _SCREEN_TEXT
    for item in figure.findobj(Text):
        item.set_fontsize(max(5.0, item.get_fontsize() * scale))
    for item in figure.findobj(Line2D):
        item.set_linewidth(item.get_linewidth() * line / _SCREEN_LINE)
        if item.get_markersize():
            item.set_markersize(item.get_markersize() * scale)
    for ax in figure.axes:
        ax.tick_params(width=0.6 * line, length=3.0 * line / _SCREEN_LINE)
        for spine in ax.spines.values():
            spine.set_linewidth(0.7 * line)
    try:
        figure.set_layout_engine("tight")
    except AttributeError:
        figure.set_tight_layout(True)


def _preset(name: str) -> str:
    if name in PRESETS:
        return name
    lowered = {key.lower(): key for key in PRESETS}
    if name.lower() in lowered:
        return lowered[name.lower()]
    raise KeyError(f"no preset called {name!r}; there is {', '.join(PRESETS)}")
