"""
Plotter: the octahedra of a framework, from `analysers.octahedra`.

    plot_framework(found, ["angle_variance", "tilt_angle"], figure=figure)
    plot_framework(found, ["tilt"], kind="distribution", figure=figure)

Two ways of looking:

    series         one panel per quantity along the run: the mean over the
                   octahedra, and the band their middle two thirds span
    distribution   one panel per quantity: how the octahedra spread, over
                   every frame together

'tilt' stands for the three tilt components at once, about a, b and c, in
one panel; any other name is a quantity of `QUANTITIES` or, along a run,
of `FRAME_QUANTITIES` (the M-X-M angle, the dimensionality...).
"""
from __future__ import annotations

import numpy as np

from ..analysers.octahedra import BRIDGE_QUANTITIES, FRAME_QUANTITIES, QUANTITIES
from .style import PLOT_STYLE

KINDS = ("series", "distribution")
_SCALE = {"bond_length_distortion": 1e4}       # Delta d is quoted x 10^4


def plot_framework(found, quantities=("angle_variance", "tilt_angle"), *,
                   kind: str = "series", figure=None, title: str | None = None,
                   bins: int = 40, output_file=None):
    """
    Draw the descriptors of `found` into `figure` (a new one when None).

    Returns the figure.
    """
    import matplotlib.pyplot as plt

    if kind not in KINDS:
        raise ValueError(f"kind is one of {', '.join(KINDS)}, not {kind!r}")
    quantities = [quantities] if isinstance(quantities, str) else list(quantities)
    if not quantities:
        raise ValueError("choose at least one quantity to plot")
    for name in quantities:
        if name != "tilt" and name not in QUANTITIES and name not in FRAME_QUANTITIES:
            raise KeyError(f"no framework quantity called {name!r}; there is "
                           f"tilt, {', '.join(list(QUANTITIES) + list(FRAME_QUANTITIES))}")

    with plt.style.context(PLOT_STYLE):
        if figure is None:
            figure = plt.figure(figsize=(6.4, 2.2 * len(quantities) + 0.6))
        figure.clear()
        axes = figure.subplots(len(quantities), 1, squeeze=False,
                               sharex=(kind == "series"))[:, 0]
        x, xlabel = _x_axis(found)
        for ax, name in zip(axes, quantities):
            if kind == "series":
                _series(ax, found, name, x)
            else:
                _distribution(ax, found, name, bins)
        if kind == "series":
            axes[-1].set_xlabel(xlabel)
        figure.suptitle(title if title is not None else _title(found), fontsize=11)
    if output_file:
        figure.savefig(output_file, dpi=300, bbox_inches="tight")
    return figure


def _series(ax, found, name, x):
    if name == "tilt":
        for k, axis in enumerate(found.axis_names):
            values = [f.tilt[:, k] for f in found.frames]
            middle, low, high = _bands(values, absolute=True)
            ax.plot(x, middle, lw=1.3, label=f"|tilt about {axis}|")
            ax.fill_between(x, low, high, alpha=0.18)
        ax.set_ylabel("tilt (°)")
        ax.legend(fontsize=8, loc="best")
        return
    scale = _SCALE.get(name, 1.0)
    if name in FRAME_QUANTITIES:
        if name in BRIDGE_QUANTITIES:
            values = [f.bridge_values(name) for f in found.frames]
            middle, low, high = _bands(values)
            ax.plot(x, middle, lw=1.3)
            ax.fill_between(x, low, high, alpha=0.2)
        else:
            ax.plot(x, found.series()[name], lw=1.3, drawstyle="steps-mid")
    else:
        values = [_values(f, name) * scale for f in found.frames]
        middle, low, high = _bands(values)
        ax.plot(x, middle, lw=1.3)
        ax.fill_between(x, low, high, alpha=0.2)
    ax.set_ylabel(_label(name))


def _distribution(ax, found, name, bins):
    if name == "tilt":
        for k, axis in enumerate(found.axis_names):
            values = np.concatenate([f.tilt[:, k] for f in found.frames])
            values = values[np.isfinite(values)]
            if len(values):
                ax.hist(values, bins=bins, histtype="step", lw=1.3,
                        label=f"about {axis}")
        ax.set_xlabel("tilt (°)")
        ax.legend(fontsize=8)
    else:
        if name in BRIDGE_QUANTITIES:
            values = np.concatenate([f.bridge_values(name) for f in found.frames])
        elif name in FRAME_QUANTITIES:
            values = found.series()[name]
        else:
            values = np.concatenate([_values(f, name) for f in found.frames])
        values = np.asarray(values, float) * _SCALE.get(name, 1.0)
        values = values[np.isfinite(values)]
        if len(values):
            ax.hist(values, bins=bins, alpha=0.75)
            ax.axvline(values.mean(), color="k", lw=1, ls="--")
        ax.set_xlabel(_label(name))
    ax.set_ylabel("count")


def _values(frame, name):
    values = getattr(frame, name)
    if values is None:                     # in/out of plane: 2D frameworks only
        return np.full(frame.m, np.nan)
    return np.asarray(values, float)


def _bands(values, absolute=False):
    """Per frame: the mean, and the 1/6 and 5/6 quantiles of the octahedra."""
    middle, low, high = [], [], []
    for v in values:
        v = np.asarray(v, float)
        v = np.abs(v) if absolute else v
        v = v[np.isfinite(v)]
        if not len(v):
            middle.append(np.nan); low.append(np.nan); high.append(np.nan)
            continue
        middle.append(v.mean())
        low.append(np.quantile(v, 1 / 6))
        high.append(np.quantile(v, 5 / 6))
    return np.array(middle), np.array(low), np.array(high)


def _x_axis(found):
    if found.time is not None:
        return found.time, "time (fs)"
    if found.step is not None:
        return found.step, "step"
    return np.arange(len(found.frames)), "frame"


def _label(name):
    label, unit = {**QUANTITIES, **FRAME_QUANTITIES}[name]
    if name in _SCALE:
        unit = "×10⁻⁴"
    return f"{label} ({unit})" if unit else label


def _title(found):
    frame = found.frames[0] if found.frames else None
    if frame is None:
        return "no octahedra"
    six = int(np.sum(frame.n == 6))
    return (f"{frame.dimensionality}D framework, {six} octahedra"
            + (f", {len(found.frames)} frames" if len(found.frames) > 1 else ""))
