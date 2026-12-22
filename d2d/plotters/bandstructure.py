"""
Code-agnostic band-structure plotting: works from the common
d2d.core.electronic.ElectronicStructure/BandStructure dataclasses, so it
does not care whether the data came from VASP, CP2K, QE, etc.

Two entry points:

- build_bandstructure_figure(structure, ...) -> Figure
  Pure builder. Never touches the filesystem or a GUI event loop (no
  show()/savefig()) - the right thing to call from a GUI, e.g. PyQt5:

      from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
      fig = build_bandstructure_figure(structure, backend="static", theme=my_theme)
      canvas = FigureCanvasQTAgg(fig)         # embed in a QWidget layout

      # interactive backend -> embed via a web view instead of a canvas:
      fig = build_bandstructure_figure(structure, backend="interactive")
      web_view.setHtml(fig.to_html(include_plotlyjs="cdn"))

  Rebuilding a static figure repeatedly (e.g. on every theme change) can
  accumulate matplotlib figures in memory - call plt.close(old_fig) before
  discarding one if it was never shown/embedded.

- plot_bandstructure(source, ...) -> Figure
  Convenience wrapper for scripts/CLI/notebooks: accepts a calculation path
  (auto-parsed via d2d.workflows.detect.load_electronic) or an already-parsed structure, and optionally
  saves/displays the result.

Both accept `theme=` to override any subset of DEFAULT_THEME.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from d2d.core.electronic import SpinType

# Default colour theme - a light look matching the thermodynamics plots (white
# background, matplotlib's own line colours, a subtle grey grid). Override any
# subset via the `theme=` argument, e.g.
#   plot_bandstructure(path, theme={"band_up": "green", "bg": "black"})
DEFAULT_THEME = dict(
    bg        = "white",
    axes_bg   = "white",
    band_up   = "#1f77b4",   # matplotlib blue – spin up / noncollinear / plain
    band_dn   = "#d62728",   # matplotlib red  – spin down
    fermi     = "#666666",   # grey dashed Fermi line
    hs_line   = "#999999",   # high-symmetry verticals
    grid      = "#cccccc",
    text      = "black",
    title     = "black",
    tick      = "black",
    spine     = "#333333",
)


@dataclass
class _BandPlotSpec:
    """Everything a backend needs to render one band structure figure."""
    bs: object
    eigenvalues: np.ndarray          # (Nspin, Nk0, Nb), already Fermi-shifted if requested
    efermi_plot: float
    spin_resolved: bool
    spin_type: SpinType
    title: str
    elim: tuple | None
    shift_efermi: bool
    theme: dict
    linewidth: float
    pickable: bool = False           # tag each band line for click-to-select in a GUI
    color_by: str | None = None      # 'sx'/'sy'/'sz': colour bands by a spin projection


def _normalize_source(structure):
    """
    Accept either an ElectronicStructure or a bare BandStructure (already run
    through BandStructure.build_kpath/build_label_positions) and return
    (band_structure, spin_type, fermi_level).
    """
    if hasattr(structure, "band_structure"):          # ElectronicStructure
        bs = structure.band_structure
        if bs is None:
            raise ValueError("ElectronicStructure has no band_structure to plot.")
        return bs, structure.spin_type, (structure.fermi_level or 0.0)
    if hasattr(structure, "eigenvalues"):              # bare BandStructure
        return structure, None, (structure.fermi_level or 0.0)
    raise TypeError(
        "Expected an ElectronicStructure or BandStructure, got "
        f"{type(structure).__name__}."
    )


def build_bandstructure_figure(structure, backend="static", shift_efermi=True,
                                elim=(-6, 6), title=None, theme=None, linewidth=0.9,
                                figure=None, pickable=False, color_by=None):
    """
    Pure figure builder - see module docstring for GUI-embedding usage.

    Parameters
    ----------
    structure    : ElectronicStructure or BandStructure (with k_distances/path_mask
                   already computed, i.e. as returned by a parser)
    backend      : "static"      – matplotlib, publication-style figure
                   "interactive" – plotly, zoomable/pannable figure with hover tooltips
    shift_efermi : bool – if True, shift eigenvalues so E_F = 0
    elim         : (emin, emax) tuple or None – initial y-axis energy window (eV)
    title        : str or None – figure title (auto-generated if None)
    theme        : dict or None – overrides any subset of DEFAULT_THEME colors
    linewidth    : float – band line width
    figure       : matplotlib.figure.Figure or None – static backend only. When
                   given, it is cleared and drawn into (the axes come from it), so
                   a long-lived GUI canvas is reused instead of a new figure being
                   made each time. Ignored by the interactive backend.

    Returns
    -------
    matplotlib.figure.Figure (backend="static") or plotly.graph_objects.Figure
    (backend="interactive"). Not saved, not shown, not closed - caller decides.
    """
    theme = {**DEFAULT_THEME, **(theme or {})}
    bs, spin_type, efermi = _normalize_source(structure)

    if bs.path_mask is None or bs.k_distances is None:
        raise ValueError(
            "BandStructure is missing k_distances/path_mask - call "
            "build_kpath(recip_lattice) [+ build_label_positions(...)] first."
        )

    eigenvalues = bs.eigenvalues[:, bs.path_mask, :]   # (Nspin, Nk0, Nb)
    if shift_efermi:
        eigenvalues = eigenvalues - efermi
        efermi_plot = 0.0
    else:
        efermi_plot = efermi

    # Noncollinear (SOC) runs also carry a leading axis of size 1, never 2 -
    # so any genuine 2-channel array is spin up/down, tagged or not.
    spin_resolved = eigenvalues.shape[0] == 2 and spin_type != SpinType.NONCOLLINEAR

    if title is None:
        mode = {
            SpinType.NONCOLLINEAR: "SOC",
            SpinType.SPINPOLARIZED: "Spin-polarised",
        }.get(spin_type, "Non-spin-polarised")
        title = f"Band Structure  [{mode}]"

    spec = _BandPlotSpec(
        bs=bs, eigenvalues=eigenvalues, efermi_plot=efermi_plot,
        spin_resolved=spin_resolved, spin_type=spin_type, title=title,
        elim=elim, shift_efermi=shift_efermi, theme=theme, linewidth=linewidth,
        pickable=pickable, color_by=color_by,
    )

    if backend == "static":
        return _build_static(spec, figure=figure)
    elif backend == "interactive":
        return _build_interactive(spec)
    else:
        raise ValueError(f"Unknown backend {backend!r}; expected 'static' or 'interactive'")


def plot_bandstructure(source, output_file=None, backend="static", code=None,
                        cache=False, show=None, shift_efermi=True, elim=(-6, 6),
                        title=None, theme=None, linewidth=0.9):
    """
    Convenience wrapper for scripts/CLI/notebooks - see module docstring.
    For GUI embedding, call build_bandstructure_figure() directly instead.

    Parameters
    ----------
    source       : str/Path (calculation dir or output file, see
                   d2d.workflows.detect.load_electronic) or an
                   already-parsed ElectronicStructure/BandStructure
    output_file  : str or Path or None
                   static backend      -> saved as png/pdf/svg (by extension)
                   interactive backend -> saved as .html, or .png/.pdf/.svg (static
                   snapshot, requires the `kaleido` package)
    backend      : "static" (matplotlib) or "interactive" (plotly)
    code         : str or None – which parser to use when `source` is a path
                   ("vasp", "cp2k", "qe"); auto-detected if omitted
    cache        : bool – when `source` is a path, cache the parsed result next
                   to it as a `.d2d.json` file and reuse it on later calls
                   instead of re-parsing. See d2d.workflows.detect.load_electronic.
    show         : bool or None – display the figure. Defaults to True when
                   output_file is None, False otherwise.
    shift_efermi, elim, title, theme, linewidth : see build_bandstructure_figure

    Returns
    -------
    The created figure object. Not auto-closed, so it stays usable afterwards.
    """
    if isinstance(source, (str, Path)):
        from d2d.workflows.detect import load_electronic
        structure = load_electronic(source, code=code, cache=cache)
    else:
        structure = source

    fig = build_bandstructure_figure(
        structure, backend=backend, shift_efermi=shift_efermi, elim=elim,
        title=title, theme=theme, linewidth=linewidth,
    )

    if show is None:
        show = output_file is None

    if backend == "static":
        if output_file:
            fig.savefig(output_file, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
            print(f"  Saved -> {output_file}")
        if show:
            import matplotlib.pyplot as plt
            plt.show()
    else:
        if output_file:
            output_file = str(output_file)
            if output_file.endswith(".html"):
                fig.write_html(output_file, include_plotlyjs="cdn")
            else:
                try:
                    fig.write_image(output_file, scale=2)
                except ValueError as exc:
                    raise ValueError(
                        f"Saving '{output_file}' as a static image requires the `kaleido` "
                        "package (pip install kaleido), or save as .html instead."
                    ) from exc
            print(f"  Saved -> {output_file}")
        if show:
            fig.show()

    return fig


# --------------------------------------------------------------------------
# Static backend (matplotlib)
# --------------------------------------------------------------------------

def _build_static(spec, figure=None):
    """
    Build (never save/show/close) the matplotlib figure for `spec`.

    When `figure` is given it is cleared and drawn into - what a GUI hands over
    so its one long-lived canvas is reused - otherwise a fresh figure is made.
    """
    import matplotlib.pyplot as plt

    from .style import PLOT_STYLE

    theme = spec.theme
    bs = spec.bs

    # Scoped to this figure's creation only - a plain plt.style.use(...) would
    # mutate global rcParams for the whole process, which is a problem once this
    # is called repeatedly from a long-lived GUI app.
    with plt.style.context(PLOT_STYLE):
        if spec.spin_resolved:
            if figure is None:
                fig, (ax_up, ax_dn) = plt.subplots(
                    1, 2, figsize=(12, 6), dpi=150, sharey=True,
                    gridspec_kw={"wspace": 0.05},
                )
            else:
                fig = figure
                fig.clear()
                ax_up, ax_dn = fig.subplots(
                    1, 2, sharey=True, gridspec_kw={"wspace": 0.05},
                )
            fig.patch.set_facecolor(theme["bg"])

            for ax, eig, spin_label, color in [
                (ax_up, spec.eigenvalues[0], "Spin ↑", theme["band_up"]),
                (ax_dn, spec.eigenvalues[1], "Spin ↓", theme["band_dn"]),
            ]:
                _mpl_style_axes(ax, theme)
                _mpl_draw_bands(ax, bs.k_distances, eig, color=color,
                                lw=spec.linewidth, pickable=spec.pickable)
                ax.axhline(spec.efermi_plot, color=theme["fermi"], lw=1.0, ls="--", alpha=0.85)
                _mpl_apply_kpath_decorations(ax, bs, spec.elim, theme)
                ax.set_title(spin_label, color=theme["text"], fontsize=11, pad=6)

            ax_up.set_ylabel("$E - E_F$ (eV)" if spec.shift_efermi else "Energy (eV)",
                              color=theme["text"], fontsize=12)
            ax_dn.set_yticklabels([])

            fig.suptitle(spec.title, color=theme["title"], fontsize=14,
                         fontweight="bold", y=1.01)

        else:
            if figure is None:
                fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
            else:
                fig = figure
                fig.clear()
                ax = fig.subplots()
            fig.patch.set_facecolor(theme["bg"])
            _mpl_style_axes(ax, theme)

            comp = {"sx": 0, "sy": 1, "sz": 2}.get(spec.color_by)
            spin = None if comp is None else _spin_along_path(bs, comp)
            if spin is not None:
                mappable = _mpl_draw_spin_bands(
                    ax, bs.k_distances, spec.eigenvalues[0], spin,
                    lw=max(spec.linewidth, 1.3))
                cbar = fig.colorbar(mappable, ax=ax, pad=0.02)
                cbar.set_label(rf"$S_{spec.color_by[1]}$ projection",
                               color=theme["text"], fontsize=11)
            else:
                _mpl_draw_bands(ax, bs.k_distances, spec.eigenvalues[0],
                                color=theme["band_up"], lw=spec.linewidth,
                                pickable=spec.pickable)
            ax.axhline(spec.efermi_plot, color=theme["fermi"], lw=1.0, ls="--", alpha=0.85)
            _mpl_apply_kpath_decorations(ax, bs, spec.elim, theme)

            ax.set_ylabel("$E - E_F$ (eV)" if spec.shift_efermi else "Energy (eV)",
                          color=theme["text"], fontsize=12)
            ax.set_title(spec.title, color=theme["title"], fontsize=13,
                         fontweight="bold", pad=10)

            if spec.spin_type == SpinType.NONCOLLINEAR:
                ax.text(0.99, 0.98, "SOC", transform=ax.transAxes,
                        color=theme["fermi"], fontsize=9, ha="right", va="top",
                        alpha=0.7)

        fig.tight_layout()

    return fig


def _mpl_style_axes(ax, theme):
    ax.set_facecolor(theme["axes_bg"])
    for spine in ax.spines.values():
        spine.set_edgecolor(theme["spine"])
    ax.tick_params(colors=theme["tick"], which="both", length=3)
    ax.yaxis.label.set_color(theme["text"])
    ax.xaxis.label.set_color(theme["text"])
    import matplotlib.ticker as ticker
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(axis="y", which="major", color=theme["grid"], lw=0.5, zorder=0)
    ax.grid(axis="y", which="minor", color=theme["grid"], lw=0.2, zorder=0)


def _mpl_draw_bands(ax, k_distances, energies, color, lw=0.9, alpha=0.9,
                    pickable=False):
    """Draw all bands (columns of energies) onto ax.

    With `pickable`, every band line is given a pick radius and tagged with its
    band index on `.d2d_band`, so a GUI can turn a click on a band into that
    index (see d2d.gui.analysis_tab click-to-select).
    """
    _, nb = energies.shape
    for ib in range(nb):
        line, = ax.plot(k_distances, energies[:, ib], color=color, lw=lw, alpha=alpha)
        if pickable:
            line.set_picker(True)       # enable click-to-select on this line
            line.set_pickradius(5)      # points; a click this close counts as a hit
            line.d2d_band = ib


def _spin_along_path(bs, comp):
    """The spin component `comp` (0=Sx,1=Sy,2=Sz) along the drawn band path.

    Masks the raw (Nk, Nband, 3) spin_projections to the band path exactly as
    the eigenvalues are, giving (Nk0, Nband) aligned with them. None when the
    run has no projections (i.e. not a noncollinear PROCAR/QE run).
    """
    proj = getattr(bs, "spin_projections", None)
    if proj is None:
        return None
    proj = np.asarray(proj)
    if bs.path_mask is not None:
        proj = proj[bs.path_mask]
    return proj[:, :, comp]


def _mpl_draw_spin_bands(ax, k_distances, energies, spin, cmap="coolwarm", lw=1.4):
    """
    Draw each band as a line coloured by a per-segment spin value.

    `energies` and `spin` are both (Nk, Nband). Each band becomes a
    LineCollection whose segments carry the average of the spin at their two
    ends, on a colour range symmetric about zero. Returns the last collection
    as the colorbar mappable.
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    finite = np.abs(spin)[np.isfinite(spin)]
    vmax = float(finite.max()) if finite.size else 1.0
    if vmax == 0:
        vmax = 1.0
    norm = plt.Normalize(-vmax, vmax)

    k = np.asarray(k_distances)
    mappable = None
    _, nb = energies.shape
    for ib in range(nb):
        pts = np.column_stack([k, energies[:, ib]]).reshape(-1, 1, 2)
        segments = np.concatenate([pts[:-1], pts[1:]], axis=1)
        seg_spin = 0.5 * (spin[:-1, ib] + spin[1:, ib])
        lc = LineCollection(segments, cmap=cmap, norm=norm, linewidth=lw, zorder=2)
        lc.set_array(seg_spin)
        ax.add_collection(lc)
        mappable = lc
    return mappable


def _mpl_apply_kpath_decorations(ax, bs, elim, theme):
    """Add vertical lines, x-ticks, and set x/y limits from a BandStructure."""
    k_distances = bs.k_distances
    ax.set_xlim(k_distances[0], k_distances[-1])
    if elim is not None:
        ax.set_ylim(elim)

    if bs.tick_positions:
        for x in bs.tick_positions:
            ax.axvline(x, color=theme["hs_line"], lw=0.8, zorder=1)
        ax.set_xticks(bs.tick_positions)
        ax.set_xticklabels(bs.tick_labels, color=theme["tick"], fontsize=10)
    else:
        # Fall back to detected segment breaks when no high-symmetry labels exist
        for i in bs.segment_breaks:
            ax.axvline(k_distances[i], color=theme["hs_line"], lw=0.8, zorder=1)
        ax.set_xticks([k_distances[i] for i in bs.segment_breaks])
        ax.set_xticklabels([f"K{j+1}" for j in range(len(bs.segment_breaks))],
                            color=theme["tick"], fontsize=9)


def overlay_rashba_fit(ax, bands, fit, energy_shift=0.0, color="#ff7f0e"):
    """
    Draw a d2d.analysers.rashba fit on top of an already-drawn band structure.

    For each branch that has an in-window minimum it draws the fitted parabola
    across the fit window, marks the offset minimum (k0) and the degeneracy
    point, and labels alpha_R. `energy_shift` must be the same value the bands
    were shifted by (the Fermi level when shift_efermi was on), so the overlay
    lands on the drawn curves rather than the raw eigenvalues.

    ax    : the Axes the bands were drawn on (single/SOC panel, or one spin panel)
    bands : the same BandStructure that was plotted (for its k_distances)
    fit   : a d2d.analysers.rashba.RashbaFit
    """
    k_distances = bands.k_distances
    hs_x = k_distances[fit.hs_kindex]
    arm_sign = 1 if fit.toward_kindex >= fit.hs_kindex else -1
    ks = np.linspace(0.0, arm_sign * fit.window, 60)

    def energy(poly, kk):
        a, b, c = poly
        return a * kk ** 2 + b * kk + c - energy_shift

    # the degeneracy point the branches share
    ax.plot([hs_x], [fit.E_cross - energy_shift], "o", color=color, ms=5, zorder=6)

    for branch in fit.branches:
        if not branch.has_extremum:
            continue
        ax.plot(hs_x + ks, energy(branch.poly, ks), color=color, lw=1.6,
                ls="--", alpha=0.95, zorder=5)
        kv = branch.k0
        ax.plot([hs_x + kv], [energy(branch.poly, kv)], "v", color=color,
                ms=7, zorder=6)
        ax.annotate(
            rf"$\alpha_R$={branch.alpha_R:.2f} eV$\cdot\AA$",
            xy=(hs_x + kv, energy(branch.poly, kv)),
            xytext=(6, -14), textcoords="offset points",
            color=color, fontsize=9, zorder=6,
        )
    return ax


# --------------------------------------------------------------------------
# Interactive backend (plotly) – zoom/pan, hover tooltips, legend toggling
# --------------------------------------------------------------------------

def _build_interactive(spec):
    """Build (never save/show) the plotly figure for `spec`."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as exc:
        raise ImportError(
            "backend='interactive' requires plotly (pip install plotly)."
        ) from exc

    theme = spec.theme
    bs = spec.bs

    if spec.spin_resolved:
        fig = make_subplots(
            rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.03,
            subplot_titles=("Spin ↑", "Spin ↓"),
        )
        _plotly_add_bands(fig, go, bs.k_distances, spec.eigenvalues[0],
                           theme["band_up"], "Spin ↑", spec.linewidth, row=1, col=1)
        _plotly_add_bands(fig, go, bs.k_distances, spec.eigenvalues[1],
                           theme["band_dn"], "Spin ↓", spec.linewidth, row=1, col=2)
        for col in (1, 2):
            fig.add_hline(y=spec.efermi_plot, line=dict(color=theme["fermi"], width=1, dash="dash"),
                           opacity=0.85, row=1, col=col)
            _plotly_apply_kpath_decorations(fig, bs, spec.elim, theme, row=1, col=col)
        fig.update_yaxes(matches="y", row=1, col=1)
        fig.update_yaxes(title_text="E - E_F (eV)" if spec.shift_efermi else "Energy (eV)",
                          row=1, col=1)
        fig.update_yaxes(showticklabels=False, row=1, col=2)
        for ann in fig.layout.annotations:
            ann.font.color = theme["text"]

    else:
        fig = go.Figure()
        _plotly_add_bands(fig, go, bs.k_distances, spec.eigenvalues[0],
                           theme["band_up"], "Bands", spec.linewidth)
        fig.add_hline(y=spec.efermi_plot, line=dict(color=theme["fermi"], width=1, dash="dash"),
                       opacity=0.85)
        _plotly_apply_kpath_decorations(fig, bs, spec.elim, theme)
        fig.update_yaxes(title_text="E - E_F (eV)" if spec.shift_efermi else "Energy (eV)")

        if spec.spin_type == SpinType.NONCOLLINEAR:
            fig.add_annotation(text="SOC", xref="paper", yref="paper", x=0.99, y=0.98,
                                showarrow=False, font=dict(color=theme["fermi"], size=11),
                                opacity=0.7)

    fig.update_layout(
        paper_bgcolor=theme["bg"],
        plot_bgcolor=theme["axes_bg"],
        font=dict(color=theme["text"]),
        title=dict(text=spec.title, font=dict(color=theme["title"], size=18), x=0.5),
        hovermode="closest",
        margin=dict(t=70, l=60, r=30, b=50),
        legend=dict(font=dict(color=theme["text"])),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=theme["spine"],
                      tickfont=dict(color=theme["tick"]))
    fig.update_yaxes(showgrid=True, gridcolor=theme["grid"], zeroline=False,
                      linecolor=theme["spine"], tickfont=dict(color=theme["tick"]))

    return fig


def _plotly_add_bands(fig, go, k_distances, energies, color, name, linewidth, row=None, col=None):
    """Add all bands (columns of energies) as one legend-grouped trace set."""
    _, nb = energies.shape
    for ib in range(nb):
        fig.add_trace(
            go.Scatter(
                x=k_distances, y=energies[:, ib],
                mode="lines",
                line=dict(color=color, width=linewidth),
                name=name,
                legendgroup=name,
                showlegend=(ib == 0),
                opacity=0.9,
                hovertemplate=f"{name}, band {ib + 1}<br>k = %{{x:.3f}}<br>E = %{{y:.3f}} eV<extra></extra>",
            ),
            row=row, col=col,
        )


def _plotly_apply_kpath_decorations(fig, bs, elim, theme, row=None, col=None):
    """Add vertical high-symmetry lines and x-ticks/limits from a BandStructure."""
    k_distances = bs.k_distances
    axis_kwargs = dict(range=[float(k_distances[0]), float(k_distances[-1])])

    if bs.tick_positions:
        for x in bs.tick_positions:
            fig.add_vline(x=x, line=dict(color=theme["hs_line"], width=0.8), row=row, col=col)
        axis_kwargs["tickvals"] = bs.tick_positions
        axis_kwargs["ticktext"] = bs.tick_labels
    else:
        for i in bs.segment_breaks:
            fig.add_vline(x=k_distances[i], line=dict(color=theme["hs_line"], width=0.8), row=row, col=col)
        axis_kwargs["tickvals"] = [k_distances[i] for i in bs.segment_breaks]
        axis_kwargs["ticktext"] = [f"K{j+1}" for j in range(len(bs.segment_breaks))]

    fig.update_xaxes(row=row, col=col, **axis_kwargs)
    if elim is not None:
        fig.update_yaxes(range=list(elim), row=row, col=col)
