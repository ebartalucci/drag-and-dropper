"""
Code-agnostic 2D spin-texture plotting: draws what `analysers.spin_texture`
returns - a constant-energy shell in the (kx, ky) plane, coloured by the
out-of-plane spin <Sz> and, optionally, arrowed by the in-plane spin (<Sx>,<Sy>).

    build_spin_texture_figure(slice, ...) -> Figure
      Pure builder. Never saves or shows - pass `figure=` to draw into a canvas
      a GUI already owns, exactly like the band-structure builder.

The colour axis is symmetric about zero (spin up vs. down read as warm vs. cool),
and the axes are set equal so a circular Rashba contour looks circular.
"""
from __future__ import annotations

import numpy as np


def build_spin_texture_figure(sl, arrows=True, cmap="coolwarm", figure=None,
                              title=None, klim=None, point_size=14):
    """
    Draw a spin texture slice.

    Parameters
    ----------
    sl        : a d2d.analysers.spin_texture.SpinTextureSlice
    arrows    : overlay the in-plane spin (<Sx>,<Sy>) as quiver arrows
    cmap      : diverging colormap for <Sz> (symmetric about 0)
    figure    : a matplotlib Figure to clear and draw into (GUI canvas reuse),
                or None for a fresh one
    title     : figure title, or None
    klim      : (kmin, kmax) for both axes, or None to fit the data
    point_size: scatter marker size

    Returns
    -------
    matplotlib.figure.Figure - not saved, not shown.
    """
    import matplotlib.pyplot as plt

    from .style import PLOT_STYLE

    with plt.style.context(PLOT_STYLE):
        if figure is None:
            fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=150)
        else:
            fig = figure
            fig.clear()
            ax = fig.subplots()

        if sl.n_points == 0:
            ax.text(0.5, 0.5, "no k-points on this energy shell\n"
                    "(move the energy, widen the window, or pick another band)",
                    transform=ax.transAxes, ha="center", va="center", fontsize=10)
            ax.set_xlabel(r"$k_x$  ($\AA^{-1}$)")
            ax.set_ylabel(r"$k_y$  ($\AA^{-1}$)")
            if title:
                ax.set_title(title, fontsize=12, fontweight="bold")
            fig.tight_layout()
            return fig

        vmax = float(np.max(np.abs(sl.sz))) or 0.5    # symmetric colour range
        scatter = ax.scatter(sl.kx, sl.ky, c=sl.sz, cmap=cmap, vmin=-vmax,
                             vmax=vmax, s=point_size, zorder=3)

        if arrows:
            ax.quiver(sl.kx, sl.ky, sl.sx, sl.sy, color="0.25", zorder=4,
                      pivot="mid", width=0.004, scale=None, alpha=0.85)

        cbar = fig.colorbar(scatter, ax=ax, pad=0.02)
        cbar.set_label(r"$S_z$ projection", fontsize=11)

        ax.set_xlabel(r"$k_x$  ($\AA^{-1}$)", fontsize=12)
        ax.set_ylabel(r"$k_y$  ($\AA^{-1}$)", fontsize=12)
        ax.set_aspect("equal", adjustable="box")
        if klim is not None:
            ax.set_xlim(klim)
            ax.set_ylim(klim)
        if title:
            ax.set_title(title, fontsize=12, fontweight="bold", pad=8)

        fig.tight_layout()

    return fig
