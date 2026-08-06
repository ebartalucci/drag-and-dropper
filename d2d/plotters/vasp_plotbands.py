import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from d2d.core.electronic import SpinType
from d2d.parsers.vasp import read_bands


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
    es = read_bands(calc_path)
    bs = es.band_structure
    efermi = es.fermi_level or 0.0

    eigenvalues = bs.eigenvalues[:, bs.path_mask, :]   # (Nspin, Nk0, Nb)
    if shift_efermi:
        eigenvalues = eigenvalues - efermi
        efermi_plot = 0.0
    else:
        efermi_plot = efermi

    spin_resolved = es.spin_type == SpinType.SPINPOLARIZED and eigenvalues.shape[0] == 2

    if title is None:
        mode = {
            SpinType.NONCOLLINEAR: "SOC",
            SpinType.SPINPOLARIZED: "Spin-polarised",
        }.get(es.spin_type, "Non-spin-polarised")
        title = f"Band Structure  [{mode}]"

    plt.style.use("default")

    if spin_resolved:
        fig, (ax_up, ax_dn) = plt.subplots(
            1, 2, figsize=(12, 6), dpi=150, sharey=True,
            gridspec_kw={"wspace": 0.05},
        )
        fig.patch.set_facecolor(PALETTE["bg"])

        for ax, eig, spin_label, color in [
            (ax_up, eigenvalues[0], "Spin ↑", PALETTE["band_up"]),
            (ax_dn, eigenvalues[1], "Spin ↓", PALETTE["band_dn"]),
        ]:
            _style_axes(ax)
            _draw_bands(ax, bs.k_distances, eig, color=color)
            ax.axhline(efermi_plot, color=PALETTE["fermi"], lw=1.0, ls="--", alpha=0.85)
            _apply_kpath_decorations(ax, bs, elim)
            ax.set_title(spin_label, color=PALETTE["text"], fontsize=11, pad=6)

        ax_up.set_ylabel("$E - E_F$ (eV)" if shift_efermi else "Energy (eV)",
                          color=PALETTE["text"], fontsize=12)
        ax_dn.set_yticklabels([])

        fig.suptitle(title, color=PALETTE["title"], fontsize=14,
                     fontweight="bold", y=1.01)

    else:
        fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
        fig.patch.set_facecolor(PALETTE["bg"])
        _style_axes(ax)

        _draw_bands(ax, bs.k_distances, eigenvalues[0], color=PALETTE["band_up"])
        ax.axhline(efermi_plot, color=PALETTE["fermi"], lw=1.0, ls="--", alpha=0.85)
        _apply_kpath_decorations(ax, bs, elim)

        ax.set_ylabel("$E - E_F$ (eV)" if shift_efermi else "Energy (eV)",
                      color=PALETTE["text"], fontsize=12)
        ax.set_title(title, color=PALETTE["title"], fontsize=13,
                     fontweight="bold", pad=10)

        if es.spin_type == SpinType.NONCOLLINEAR:
            ax.text(0.99, 0.98, "SOC", transform=ax.transAxes,
                    color=PALETTE["fermi"], fontsize=9, ha="right", va="top",
                    alpha=0.7)

    plt.tight_layout()

    if output_file:
        plt.savefig(output_file, dpi=200, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"  Saved -> {output_file}")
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


def _draw_bands(ax, k_distances, energies, color, lw=0.9, alpha=0.9):
    """Draw all bands (columns of energies) onto ax."""
    _, nb = energies.shape
    for ib in range(nb):
        ax.plot(k_distances, energies[:, ib], color=color, lw=lw, alpha=alpha)


def _apply_kpath_decorations(ax, bs, elim):
    """Add vertical lines, x-ticks, and set x/y limits from a BandStructure."""
    k_distances = bs.k_distances
    ax.set_xlim(k_distances[0], k_distances[-1])
    if elim is not None:
        ax.set_ylim(elim)

    if bs.tick_positions:
        for x in bs.tick_positions:
            ax.axvline(x, color=PALETTE["hs_line"], lw=0.8, zorder=1)
        ax.set_xticks(bs.tick_positions)
        ax.set_xticklabels(bs.tick_labels, color=PALETTE["tick"], fontsize=10)
    else:
        # Fall back to detected segment breaks when no high-symmetry labels exist
        for i in bs.segment_breaks:
            ax.axvline(k_distances[i], color=PALETTE["hs_line"], lw=0.8, zorder=1)
        ax.set_xticks([k_distances[i] for i in bs.segment_breaks])
        ax.set_xticklabels([f"K{j+1}" for j in range(len(bs.segment_breaks))],
                            color=PALETTE["tick"], fontsize=9)
