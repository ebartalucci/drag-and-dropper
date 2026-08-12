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
