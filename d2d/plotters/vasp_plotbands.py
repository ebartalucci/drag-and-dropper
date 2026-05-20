import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path

from d2d.core.electronic import ElectronicStructure, BandStructure
from .vasp import read_bands

def plot_bandstructure(calc_path, output_file=None, shift_efermi=True,
                       elim=(-6, 6), title=None):
    """
    Parameters
    ----------
    calc_path    : str or Path – folder containing vasprun.xml, or the file itself
    output_file  : str or None – save path (png/pdf/svg). None → interactive show
    shift_efermi : bool – if True, shift eigenvalues so E_F = 0
    elim         : (emin, emax) tuple or None – y-axis energy window (eV)
    title        : str or None – figure title (auto-generated if None)
    """
    data = read_bands(calc_path)

    efermi        = data["efermi"]
    ispin         = data["ispin"]
    lncl          = data["lnoncollinear"]
    recip_lattice = data["recip_lattice"]
    kpoints_frac  = data["kpoints"]
    weights       = data["weights"]
    labels_raw    = data["k_labels"]
    nbands        = data["nbands"]

    print(f"  ISPIN={ispin}  LNONCOLLINEAR={lncl}  NBANDS={nbands}  E_F={efermi:.4f} eV")

    # ── Select zero-weight k-points and build path ──────────────────────────
    mask, kpath_dist, seg_breaks = BandStructure.build_kpath(kpoints_frac, recip_lattice, weights)
    nk_path = int(mask.sum())
    print(f"  Band-structure k-points: {nk_path} / {len(weights)}")

    # ── Eigenvalues on path ─────────────────────────────────────────────────
    eig_up = data["eigenvalues_up"][mask]       # (Nk0, Nb)
    eig_dn = data["eigenvalues_dn"][mask] if data["eigenvalues_dn"] is not None else None

    if shift_efermi:
        eig_up = eig_up - efermi
        if eig_dn is not None:
            eig_dn = eig_dn - efermi
        efermi_plot = 0.0
    else:
        efermi_plot = efermi

    # ── High-symmetry tick labels ───────────────────────────────────────────
    tick_pos, tick_lbl = BandStructure.build_label_positions(labels_raw, mask, kpath_dist)

    # ── Auto title ─────────────────────────────────────────────────────────
    if title is None:
        mode = "SOC" if lncl else ("Spin-polarised" if ispin == 2 else "Non-spin-polarised")
        title = f"Band Structure  [{mode}]"

    # ── Figure layout ───────────────────────────────────────────────────────
    plt.style.use("default")

    if ispin == 2 and not lncl:
        # Two panels: spin up | spin down
        fig, (ax_up, ax_dn) = plt.subplots(
            1, 2, figsize=(12, 6), dpi=150, sharey=True,
            gridspec_kw={"wspace": 0.05}
        )
        fig.patch.set_facecolor(PALETTE["bg"])

        for ax, eig, spin_label, color in [
            (ax_up, eig_up, "Spin ↑", PALETTE["band_up"]),
            (ax_dn, eig_dn, "Spin ↓", PALETTE["band_dn"]),
        ]:
            _style_axes(ax)
            _draw_bands(ax, kpath_dist, eig, color=color)
            ax.axhline(efermi_plot, color=PALETTE["fermi"],
                       lw=1.0, ls="--", alpha=0.85, label="$E_F$")
            _apply_kpath_decorations(ax, kpath_dist, tick_pos, tick_lbl,
                                     seg_breaks, elim)
            ax.set_title(spin_label, color=PALETTE["text"], fontsize=11, pad=6)

        ax_up.set_ylabel("$E - E_F$ (eV)" if shift_efermi else "Energy (eV)",
                         color=PALETTE["text"], fontsize=12)
        ax_dn.set_yticklabels([])

        fig.suptitle(title, color=PALETTE["title"], fontsize=14,
                     fontweight="bold", y=1.01)

    else:
        # Single panel: non-spin-polarised or SOC
        fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
        fig.patch.set_facecolor(PALETTE["bg"])
        _style_axes(ax)

        color = PALETTE["band_up"]
        _draw_bands(ax, kpath_dist, eig_up, color=color)

        ax.axhline(efermi_plot, color=PALETTE["fermi"],
                   lw=1.0, ls="--", alpha=0.85, label="$E_F$")
        _apply_kpath_decorations(ax, kpath_dist, tick_pos, tick_lbl,
                                 seg_breaks, elim)

        ax.set_ylabel("$E - E_F$ (eV)" if shift_efermi else "Energy (eV)",
                      color=PALETTE["text"], fontsize=12)
        ax.set_title(title, color=PALETTE["title"], fontsize=13,
                     fontweight="bold", pad=10)

        if lncl:
            ax.text(0.99, 0.98, "SOC", transform=ax.transAxes,
                    color=PALETTE["fermi"], fontsize=9, ha="right", va="top",
                    alpha=0.7)

    plt.tight_layout()

    if output_file:
        plt.savefig(output_file, dpi=200, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"  Saved → {output_file}")
    else:
        plt.show()

    plt.close(fig)




# Colour palette (dark theme)
PALETTE = dict(
    bg        = "#0d1117",
    axes_bg   = "#0d1117",
    band_up   = "#4fc3f7",   # light blue  – spin up / noncollinear / plain
    band_dn   = "#ef9a9a",   # soft red    – spin down
    fermi     = "#ffb74d",   # amber
    hs_line   = "#30363d",
    grid      = "#161b22",
    text      = "#c9d1d9",
    title     = "#f0f6fc",
    tick      = "#8b949e",
    spine     = "#30363d",
)


def _style_axes(ax):
    ax.set_facecolor(PALETTE["axes_bg"])
    for spine in ax.spines.values():
        spine.set_edgecolor(PALETTE["spine"])
    ax.tick_params(colors=PALETTE["tick"], which="both", length=3)
    ax.yaxis.label.set_color(PALETTE["text"])
    ax.xaxis.label.set_color(PALETTE["text"])
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(axis="y", which="major", color=PALETTE["grid"], lw=0.5, zorder=0)
    ax.grid(axis="y", which="minor", color=PALETTE["grid"], lw=0.2, zorder=0)


def _draw_bands(ax, kpath_dist, energies, color, lw=0.9, alpha=0.9, label=None):
    """Draw all bands (columns of energies) onto ax."""
    nk, nb = energies.shape
    for ib in range(nb):
        ax.plot(kpath_dist, energies[:, ib],
                color=color, lw=lw, alpha=alpha,
                label=label if ib == 0 else "")


def _apply_kpath_decorations(ax, kpath_dist, tick_positions, tick_labels,
                              seg_breaks, elim):
    """Add vertical lines, x-ticks, and set x/y limits."""
    ax.set_xlim(kpath_dist[0], kpath_dist[-1])
    if elim is not None:
        ax.set_ylim(elim)

    # Vertical lines at high-sym points (use tick positions if available,
    # otherwise use segment breaks)
    if tick_positions:
        for x in tick_positions:
            ax.axvline(x, color=PALETTE["hs_line"], lw=0.8, zorder=1)
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, color=PALETTE["tick"], fontsize=10)
    else:
        # Fall back to detected segment breaks
        for i in seg_breaks:
            ax.axvline(kpath_dist[i], color=PALETTE["hs_line"], lw=0.8, zorder=1)
        ax.set_xticks([kpath_dist[i] for i in seg_breaks])
        ax.set_xticklabels([f"K{j+1}" for j in range(len(seg_breaks))],
                           color=PALETTE["tick"], fontsize=9)

