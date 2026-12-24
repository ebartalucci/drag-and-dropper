"""
Figures of the d2d seminar notebook (docs/presentation).

    python make_figures.py          # writes the PNGs next to this file

Schematic drawings only: nothing here reads data, so they can be redrawn
anywhere. One palette, one font size scale, no frames.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Arc

HERE = Path(__file__).resolve().parent

# categorical slots, in fixed order
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
INK, GREY, LIGHT = "#191919", "#666666", "#efefef"

plt.rcParams.update({
    "font.size": 12, "font.family": "DejaVu Sans", "axes.edgecolor": GREY,
    "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def tint(color, amount=0.82):
    """The colour mixed with white: fill for a box whose edge is `color`."""
    rgb = np.array(matplotlib.colors.to_rgb(color))
    return tuple(rgb + (1 - rgb) * amount)


def box(ax, x, y, w, h, title, body, color, title_size=13, body_size=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=tint(color), ec=color, lw=2))
    ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=title_size,
            fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h - 0.55, body, ha="center", va="top", fontsize=body_size,
            color=INK, linespacing=1.45)


def arrow(ax, start, end, color=GREY, text=None, offset=(0, 0.12), size=10, rad=0.0):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=16,
                                 lw=1.8, color=color, connectionstyle=f"arc3,rad={rad}"))
    if text:
        mid = (np.array(start) + np.array(end)) / 2 + np.array(offset)
        ax.text(*mid, text, ha="center", va="bottom", fontsize=size, color=GREY,
                style="italic")


def blank(figsize, xlim, ylim):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


# --------------------------------------------------------------------------- layers
def architecture():
    fig, ax = blank((13, 3.0), (0, 15.6), (0, 3.45))
    layers = [
        ("files", "vasprun.xml, OUTCAR\nCP2K .bs .pdos .ener\nQE .gnu, LAMMPS log\n"
                  "GROMACS .edr, .traj\nMACE .xyz, DeePMD", GREY),
        ("parsers", "one function per\n(code, data kind)\n\nunits converted\nhere, once",
         BLUE),
        ("core objects", "Structure\nTrajectory\nElectronicStructure\n"
                         "BandStructure, DOS\nThermodynamics", ORANGE),
        ("analysers", "band edges, Rashba\noctahedra, Δβ, tilts\nRDF, VDOS\n"
                      "equilibration", AQUA),
        ("plotters · GUI", "bands, DOS, PDOS\nframework series\n3D viewer\n"
                           "drag & drop window", VIOLET),
    ]
    w, gap = 2.6, 0.55
    for i, (title, body, color) in enumerate(layers):
        x = 0.2 + i * (w + gap)
        box(ax, x, 0.75, w, 2.55, title, body, color)
        if i:
            arrow(ax, (x - gap + 0.04, 2.0), (x - 0.04, 2.0))
    ax.text(0.2 + 1 * (w + gap) + w / 2, 0.3, "knows the code", ha="center",
            fontsize=11, color=BLUE, style="italic")
    ax.text(0.2 + 3 * (w + gap) + w / 2, 0.3, "never knows the code", ha="center",
            fontsize=11, color=AQUA, style="italic")
    fig.savefig(HERE / "architecture.png"); plt.close(fig)


# ---------------------------------------------------------------- folder -> object
def from_folder():
    fig, ax = blank((13, 3.8), (0, 15.6), (-0.6, 3.9))
    y, h = 1.3, 2.45
    box(ax, 0.2, y, 2.7, h, "a folder", "vasprun.xml\nKPOINTS\nOUTCAR\nCONTCAR …",
        GREY, body_size=11)
    box(ax, 3.7, y, 3.4, h, "detect",
        "match each parser's\nFILES patterns;\nrank: complete, saved,\n"
        "most specific name,\nnewest", BLUE)
    box(ax, 7.9, y, 3.4, h, "parse",
        "parse(code, kind,\n{role: path})\n\nread, convert units,\nfill the object",
        ORANGE)
    box(ax, 12.1, y, 3.3, h, "core object",
        "ElectronicStructure\n\neV, Å, 1/Å\nsame fields\nfor every code", AQUA)
    for x0, x1 in ((2.95, 3.65), (7.15, 7.85), (11.35, 12.05)):
        arrow(ax, (x0, 2.5), (x1, 2.5))
    # the cache, under parse
    ax.add_patch(FancyBboxPatch((6.9, -0.05), 5.4, 0.75, boxstyle="round,pad=0.02",
                                fc=tint(YELLOW), ec=YELLOW, lw=1.6))
    ax.text(9.6, 0.33, ".d2d_cache/<file>.<sha1>.d2d.npz", ha="center", va="center",
            fontsize=10.5, color=INK, family="monospace")
    ax.add_patch(FancyArrowPatch((9.6, 0.75), (9.6, 1.27), arrowstyle="<|-|>",
                                 mutation_scale=14, lw=1.6, color=YELLOW))
    ax.text(9.6, -0.35, "sha1 of: code, kind, every file's path, size and mtime, options",
            ha="center", va="top", fontsize=10, color=GREY, style="italic")
    fig.savefig(HERE / "from_folder.png"); plt.close(fig)


# ------------------------------------------------------------------------- k-path
def kpath():
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2),
                                      gridspec_kw={"width_ratios": [1, 1.9]})
    # a rectangular Brillouin zone, path Γ-X-M | Z-Γ
    left.set_aspect("equal"); left.axis("off")
    left.add_patch(plt.Rectangle((-1, -0.75), 2, 1.5, fc=LIGHT, ec=GREY, lw=1.5))
    pts = {"Γ": (0, 0), "X": (1, 0), "M": (1, 0.75), "Z": (0, 0.75)}
    path = [("Γ", "X", BLUE), ("X", "M", BLUE), ("Z", "Γ", ORANGE)]
    for a, b, col in path:
        p, q = np.array(pts[a]), np.array(pts[b])
        for t in np.linspace(0, 1, 7):
            left.plot(*(p + t * (q - p)), "o", ms=4, color=col)
        left.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6))
    left.plot([1, 0], [0.75, 0.75], ":", color=GREY, lw=1.8)
    for name, (x, y) in pts.items():
        left.text(x + (0.08 if x > 0 else -0.16), y + (0.07 if y > 0 else -0.2), name,
                  fontsize=14, color=INK)
    left.text(0.5, 1.0, "jump: no distance added", color=GREY, fontsize=10,
              style="italic", ha="center")
    left.set_xlim(-1.2, 1.4); left.set_ylim(-0.95, 1.2)
    left.set_title("path through the zone", fontsize=12, color=INK)

    # unrolled: cumulative distance, no distance across the jump
    seg = [1.0, 0.75]
    edges = np.array([0, 1.0, 1.75])
    k1 = np.linspace(0, 1.75, 50)
    z = np.linspace(1.75, 2.5, 20)
    band = lambda x: 0.8 - 0.6 * np.cos(2.2 * x)
    right.plot(k1, band(k1), color=BLUE, lw=2)
    right.plot(k1, band(k1) + 1.3 + 0.1 * np.sin(4 * k1), color=BLUE, lw=2)
    right.plot(z, 0.6 + 0.5 * (z - 2.5) ** 2, color=ORANGE, lw=2)
    right.plot(z, 1.9 - 0.4 * (z - 2.5) ** 2, color=ORANGE, lw=2)
    for e in (0, 1.0, 1.75, 2.5):
        right.axvline(e, color=GREY, lw=0.8)
    right.set_xticks([0, 1.0, 1.75, 2.5])
    right.set_xticklabels(["Γ", "X", "M|Z", "Γ"], fontsize=13)
    right.set_yticks([]); right.set_ylabel("E")
    right.set_xlabel("cumulative distance  $\\sum\\,|\\Delta\\mathbf{k}|$  (1/Å)")
    right.set_title("unrolled band axis", fontsize=12, color=INK)
    fig.tight_layout(); fig.savefig(HERE / "kpath.png"); plt.close(fig)


# ------------------------------------------------------------------------- Rashba
def rashba():
    m_term, alpha = 1.0, 0.6         # hbar^2/2m*, alpha_R (arbitrary units)
    k = np.linspace(-1, 1, 400)
    lower = m_term * k ** 2 - alpha * np.abs(k)
    upper = m_term * k ** 2 + alpha * np.abs(k)
    k0 = alpha / (2 * m_term)
    ER = alpha ** 2 / (4 * m_term)

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.axvspan(0, 0.62, color=tint(YELLOW, 0.75), lw=0)
    ax.text(0.31, 0.92, "fit window\n(one arm)", ha="center", va="top", fontsize=10,
            color=GREY, style="italic")
    ax.plot(k, upper, color=BLUE, lw=2.2, label="upper branch  $+\\alpha_R|k|$")
    ax.plot(k, lower, color=ORANGE, lw=2.2, label="lower branch  $-\\alpha_R|k|$")
    ax.plot(k, m_term * k ** 2, "--", color=GREY, lw=1, label="no spin–orbit")
    kk = np.linspace(0, 0.62, 9)
    ax.plot(kk, m_term * kk ** 2 - alpha * kk, "o", ms=6, color=ORANGE, mec="white", mew=1.5)

    ax.annotate("", (0, -ER), (k0, -ER), arrowprops=dict(arrowstyle="<->", color=INK))
    ax.text(k0 / 2, -ER - 0.035, "$k_0$", ha="center", va="top", fontsize=13)
    ax.plot([k0, k0], [-ER, 0], ":", color=INK, lw=1)
    ax.plot([0, k0 + 0.08], [0, 0], ":", color=INK, lw=1)
    ax.annotate("", (k0 + 0.05, 0), (k0 + 0.05, -ER), arrowprops=dict(arrowstyle="<->",
                                                                     color=INK))
    ax.text(k0 + 0.08, -ER / 2, "$E_R$", va="center", fontsize=13)
    ax.set_xlim(-1, 1); ax.set_ylim(-0.2, 1.0)
    ax.set_xticks([-k0, 0, k0]); ax.set_xticklabels(["$-k_0$", "Γ", "$k_0$"])
    ax.set_yticks([0]); ax.set_yticklabels(["$E_0$"])
    ax.set_xlabel("k along one direction"); ax.set_ylabel("E")
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    fig.tight_layout(); fig.savefig(HERE / "rashba.png"); plt.close(fig)


# ---------------------------------------------------------------------- octahedra
def octahedra():
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6),
                               gridspec_kw={"width_ratios": [1.45, 1]})
    for ax in (a, b):
        ax.set_aspect("equal"); ax.axis("off")

    # (a) top view of a layer: three octahedra sharing corners (the I), tilted
    # in turn; the central one is bent differently on its two sides
    pb = np.array([(-2.2, 0.0), (0.0, 0.0), (2.2, 0.0)])
    x1, x2 = np.array([-1.1, 0.32]), np.array([1.1, 0.12])      # the two bridges
    squares = [
        [(-3.3, -0.25), (-2.5, 1.05), x1, (-1.9, -1.05)],
        [x1, (0.3, 1.1), x2, (-0.3, -1.1)],
        [x2, (2.35, 1.1), (3.3, -0.05), (2.05, -1.1)],
    ]
    for corners, (cx, cy) in zip(squares, pb):
        a.add_patch(Polygon(corners, closed=True, fc=tint(BLUE, 0.7), ec=BLUE, lw=1.8))
        for c in corners:
            a.plot(*c, "o", ms=9, color=VIOLET, mec="white", mew=1.2, zorder=3)
    for (hx, hy), (p, q), label, col in zip((x1, x2), [(0, 1), (1, 2)],
                                           ["$\\beta_1$", "$\\beta_2$"], [ORANGE, MAGENTA]):
        for c in (pb[p], pb[q]):
            a.plot([c[0], hx], [c[1], hy], color=col, lw=2.4, zorder=2)
        a.plot(hx, hy, "o", ms=13, color=VIOLET, mec="white", mew=1.5, zorder=4)
        a.text(hx, hy + 0.28, label, ha="center", fontsize=15, color=col)
    a.plot(pb[:, 0], pb[:, 1], "o", ms=12, color=INK, zorder=4)
    a.text(0, -1.5, "Pb (black), I (violet):  Δβ = |β₁ − β₂| over the trans pair",
           ha="center", fontsize=11.5, color=INK)
    a.set_xlim(-3.5, 3.5); a.set_ylim(-1.85, 1.6)
    a.set_title("bridge angles of one octahedron (top view)", fontsize=12, color=INK)

    # (b) the bend of one bridge, split into in-plane and out-of-plane parts
    b.plot([-2, 2], [0, 0], color=GREY, lw=1)
    b.text(2.05, -0.05, "layer plane", fontsize=10, color=GREY, va="top", ha="right")
    b.annotate("", (0, 1.9), (0, 1.0), arrowprops=dict(arrowstyle="-|>", color=GREY))
    b.text(0.08, 1.75, "n", fontsize=12, color=GREY, style="italic")
    left_pb, right_pb, x = (-1.6, 0), (1.6, 0), (0, 0.75)
    for pb in (left_pb, right_pb):
        b.plot([pb[0], x[0]], [pb[1], x[1]], color=GREEN, lw=2.4)
        b.plot(*pb, "o", ms=13, color=INK)
    b.plot(*x, "o", ms=14, color=VIOLET, mec="white", mew=1.5)
    b.add_patch(Arc(x, 0.8, 0.8, theta1=205, theta2=335, color=GREEN, lw=1.6))
    b.text(0, 0.18, "$\\beta_{out}$", ha="center", fontsize=14, color=GREEN)
    b.text(0, -0.75,
           "β projected on the layer → β$_{in}$\n"
           "β projected on the plane of n and Pb···Pb → β$_{out}$",
           ha="center", fontsize=11, color=INK, linespacing=1.5)
    b.set_xlim(-2.2, 2.2); b.set_ylim(-1.3, 2.1)
    b.set_title("side view of one bridge", fontsize=12, color=INK)
    fig.tight_layout(); fig.savefig(HERE / "octahedra.png"); plt.close(fig)


if __name__ == "__main__":
    for draw in (architecture, from_folder, kpath, rashba, octahedra):
        draw()
        print("wrote", draw.__name__)
