"""
Plotter: how the atoms of a run move, from `analysers.dynamics`.

    plot_msd(result, figure=figure)            MSD against lag, with the fit
    plot_rdf(results, figure=figure)           g(r) and the coordination number
    plot_orientation(result, figure=figure)    P1/P2 decay, and where the axes point
"""
from __future__ import annotations

import numpy as np

from .style import PLOT_STYLE


def plot_msd(result, *, figure=None, title=None, log: bool = False):
    import matplotlib.pyplot as plt

    with plt.style.context(PLOT_STYLE):
        figure = figure or plt.figure(figsize=(6.4, 4.2))
        figure.clear()
        ax = figure.subplots()
        first, last = result.fit
        for name, curve in result.msd.items():
            line, = ax.plot(result.lag, curve, lw=1.4,
                            label=f"{name}   D = {result.diffusion[name]:.2e}"
                                  + (" cm²/s" if result.time_unit == "fs" else ""))
            keep = (result.lag >= first) & (result.lag <= last)
            if keep.sum() > 1:
                slope, offset = np.polyfit(result.lag[keep], curve[keep], 1)
                ax.plot(result.lag[keep], slope * result.lag[keep] + offset,
                        ls="--", lw=1, color=line.get_color())
        ax.axvspan(first, last, color="0.85", alpha=0.4, lw=0)
        ax.set_xlabel(f"lag ({result.time_unit})")
        ax.set_ylabel("MSD (Å²)")
        if log:
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.legend(fontsize=8)
        ax.set_title(title or "mean squared displacement")
    return figure


def plot_rdf(results, *, figure=None, title=None):
    import matplotlib.pyplot as plt

    results = results if isinstance(results, (list, tuple)) else [results]
    with plt.style.context(PLOT_STYLE):
        figure = figure or plt.figure(figsize=(6.4, 4.2))
        figure.clear()
        ax = figure.subplots()
        twin = ax.twinx()
        for result in results:
            a, b = result.pair
            line, = ax.plot(result.r, result.g, lw=1.4, label=f"g {a}–{b}")
            twin.plot(result.r, result.coordination, lw=1, ls=":",
                      color=line.get_color())
        ax.axhline(1.0, color="0.6", lw=0.8)
        ax.set_xlabel("r (Å)")
        ax.set_ylabel("g(r)")
        twin.set_ylabel("coordination number (dotted)")
        twin.grid(False)
        ax.legend(fontsize=8, loc="upper right")
        ax.set_title(title or "radial distribution")
    return figure


def plot_orientation(result, *, figure=None, title=None, bins: int = 36):
    import matplotlib.pyplot as plt

    from ..analysers.dynamics import orientation_angles

    with plt.style.context(PLOT_STYLE):
        figure = figure or plt.figure(figsize=(9.0, 3.8))
        figure.clear()
        decay, where = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1.2, 1]})
        for curve, name, tau in ((result.c1, "P1", result.tau1),
                                 (result.c2, "P2", result.tau2)):
            text = f"{name}   τ = {tau:.3g} {result.time_unit}" if np.isfinite(tau) \
                else f"{name}   τ: run too short"
            decay.plot(result.lag, curve, lw=1.4, label=text)
        decay.axhline(0, color="0.6", lw=0.8)
        decay.set_xlabel(f"lag ({result.time_unit})")
        decay.set_ylabel("orientational autocorrelation")
        decay.legend(fontsize=8)
        cos_theta, phi = orientation_angles(result.vectors)
        counts, xe, ye = np.histogram2d(phi, cos_theta, bins=[bins, bins // 2],
                                        range=[[-180, 180], [-1, 1]], density=True)
        image = where.pcolormesh(xe, ye, counts.T, cmap="viridis", shading="flat")
        where.set_xlabel("φ (°)")
        where.set_ylabel("cos θ  (θ from z)")
        where.grid(False)
        figure.colorbar(image, ax=where, label="density")
        figure.suptitle(title or f"orientation of {len(result.molecules)} molecules "
                                 f"({result.axis} axis)", fontsize=11)
    return figure
