"""
Code-agnostic density-of-states plotting: works from the common
d2d.core.electronic.ElectronicStructure/DensityOfStates dataclasses, so it does
not care whether the data came from VASP, CP2K, QE, etc. The sibling of
bandstructure.py, and it shares that module's colour theme.

    build_dos_figure(structure, ...) -> Figure
      Pure builder. Never touches the filesystem or a GUI event loop (no
      show()/savefig()) - the right thing to call from a GUI. Pass `figure=` to
      draw into a canvas the GUI already owns instead of making a new one.

    plot_dos(source, ...) -> Figure
      Convenience wrapper for scripts/notebooks: draws and returns the figure.

What is drawn is chosen two ways, both software-independent:

    projection : "total"    one curve, everything summed
                 "element"  one curve per chemical element (H, C, Pb, ...)
                 "orbital"  one curve per orbital character (s, p, d, ...)
                 "fragment" one curve per named atom group (CP2K 'list N', ...)
    smear      : Gaussian-broaden the DOS with `smear_width` (eV). Needed to
                 turn a code's discrete eigenvalues (e.g. CP2K .pdos) into a
                 curve; optional extra broadening for an already-gridded DOS.

Override any subset of the colours via `theme=` (see bandstructure.DEFAULT_THEME).
"""
from __future__ import annotations

import numpy as np

from d2d.core.electronic import SpinType

from .bandstructure import DEFAULT_THEME

# Enough of the periodic table to recognise an element symbol at the front of a
# projection label ("Pb1" -> "Pb", "H50" -> "H"); anything unrecognised is
# treated as a fragment name (e.g. CP2K's "list1").
_ELEMENTS = {
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al",
    "Si", "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe",
    "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm",
    "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",
    "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
}

# distinct enough for several overlaid projections in the dark theme
_SERIES = ["#4fc3f7", "#ef9a9a", "#a5d6a7", "#ffcc80", "#ce93d8", "#80cbc4",
           "#f48fb1", "#fff59d", "#90caf9", "#bcaaa4"]


def gaussian_smear(energies, weights, width=0.2, npts=2000, grid=None):
    """
    Gaussian-broaden discrete (energy, weight) contributions onto a smooth grid.

    A delta at each energy, of unit area and dispersion `width`, scaled by its
    weight and summed - the standard smeared DOS, after Juan Garcia's
    get-smearing-pdos.py (CP2K). Works per spin channel: `weights` shaped (N,)
    returns (npts,), shaped (Nspin, N) returns (Nspin, npts).

    Parameters
    ----------
    energies : (N,) eigenvalue/grid energies in eV
    weights  : (N,) or (Nspin, N) the DOS weight at each energy
    width    : Gaussian dispersion in eV
    npts     : points in the output grid (ignored if `grid` is given)
    grid     : explicit output energy grid, else linspace over the input range

    Returns
    -------
    (grid, smeared) with grid shaped (npts,) and smeared matching `weights` rank.
    """
    energies = np.asarray(energies, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if grid is None:
        grid = np.linspace(energies.min(), energies.max(), npts)
    # (npts, N) normalised Gaussians, one column per input energy
    delta = np.exp(-((grid[:, None] - energies[None, :]) / width) ** 2)
    delta /= np.sqrt(np.pi) * width
    smeared = weights @ delta.T          # (...,N) @ (N,npts) -> (...,npts)
    return grid, smeared


def _element_of(label: str) -> str:
    """The chemical element a projection label starts with, or the label itself.

    'Pb1' -> 'Pb', 'H' -> 'H', 'list1' -> 'list1' (not an element, a fragment).
    """
    for take in (2, 1):                  # two-letter symbols first, then one
        head = label[:take]
        if head.capitalize() in _ELEMENTS and (
            len(label) == take or not label[take].isalpha()
        ):
            return head.capitalize()
    return label


def _is_fragment(label: str) -> bool:
    return _element_of(label) == label and label.capitalize() not in _ELEMENTS


def _projection_curves(dos, projection: str):
    """
    The named curves to draw for a projection mode: {label: weights (Nspin, N)}.

    Reads DensityOfStates.projected, laid out as {source: {orbital: (Nspin, N)}}
    where a source is a per-atom/per-element label ('Pb1', 'H') or a fragment
    ('list1'). Everything is summed to the requested granularity. Falls back to
    the plain total when there is nothing projected to break down.
    """
    projected = dos.projected or {}
    energies = np.asarray(dos.energies, dtype=float)

    def as_2d(arr):
        arr = np.asarray(arr, dtype=float)
        return arr[None, :] if arr.ndim == 1 else arr

    if not projected or projection == "total":
        if projected:
            total = None
            for orbitals in projected.values():
                for arr in orbitals.values():
                    a = as_2d(arr)
                    total = a if total is None else total + a
        else:
            total = as_2d(dos.total)
        return energies, {"Total": total}

    curves: dict = {}
    if projection == "element":
        for source, orbitals in projected.items():
            if _is_fragment(source):
                continue
            key = _element_of(source)
            summed = sum(as_2d(a) for a in orbitals.values())
            curves[key] = curves.get(key, 0) + summed
    elif projection == "orbital":
        for source, orbitals in projected.items():
            if _is_fragment(source):
                continue
            for orb, arr in orbitals.items():
                curves[orb] = curves.get(orb, 0) + as_2d(arr)
    elif projection == "fragment":
        for source, orbitals in projected.items():
            if not _is_fragment(source):
                continue
            curves[source] = sum(as_2d(a) for a in orbitals.values())
        if not curves:                   # no fragments defined -> fall back
            return _projection_curves(dos, "element")
    else:
        raise ValueError(
            f"projection is 'total', 'element', 'orbital' or 'fragment', "
            f"not {projection!r}"
        )
    return energies, curves


def _normalize_source(structure):
    """Accept an ElectronicStructure or a bare DensityOfStates -> (dos, spin_type)."""
    if hasattr(structure, "dos"):                     # ElectronicStructure
        dos = structure.dos
        if dos is None:
            raise ValueError("ElectronicStructure has no dos to plot.")
        return dos, structure.spin_type
    if hasattr(structure, "total") and hasattr(structure, "energies"):
        return structure, None
    raise TypeError(
        "Expected an ElectronicStructure or DensityOfStates, got "
        f"{type(structure).__name__}."
    )


def build_dos_figure(structure, projection="total", smear=False, smear_width=0.2,
                     shift_efermi=True, elim=(-6, 6), title=None, theme=None,
                     linewidth=1.1, figure=None):
    """
    Pure figure builder for a (projected) density of states.

    Parameters
    ----------
    structure    : ElectronicStructure or DensityOfStates
    projection   : "total" | "element" | "orbital" | "fragment"
    smear        : Gaussian-broaden the DOS (needed for discrete eigenvalues)
    smear_width  : Gaussian dispersion in eV when `smear` is on
    shift_efermi : put E_F at 0 on the energy axis
    elim         : (emin, emax) tuple or None – energy window (eV) shown
    title        : figure title (auto-generated if None)
    theme        : overrides any subset of DEFAULT_THEME colours
    linewidth    : DOS line width
    figure       : draw into this Figure (a GUI's canvas) instead of a new one

    Returns
    -------
    matplotlib.figure.Figure. Not saved, not shown, not closed - caller decides.
    """
    import matplotlib.pyplot as plt

    from .style import PLOT_STYLE

    theme = {**DEFAULT_THEME, **(theme or {})}
    dos, spin_type = _normalize_source(structure)

    efermi = dos.fermi_energy or 0.0
    energies, curves = _projection_curves(dos, projection)
    if shift_efermi:
        energies = energies - efermi

    # Two genuine spin channels are up/down; a leading axis of 4 is a
    # noncollinear run's (charge, mx, my, mz) - only its charge DOS is a DOS.
    def channel(arr):
        arr = np.asarray(arr, dtype=float)
        if arr.ndim == 1:
            return arr, None
        spin_resolved = arr.shape[0] == 2 and spin_type != SpinType.NONCOLLINEAR
        return (arr[0], arr[1]) if spin_resolved else (arr[0], None)

    if title is None:
        mode = {
            SpinType.NONCOLLINEAR: "SOC",
            SpinType.SPINPOLARIZED: "Spin-polarised",
        }.get(spin_type, "Non-spin-polarised")
        what = "DOS" if projection == "total" else f"PDOS by {projection}"
        title = f"{what}  [{mode}]"

    with plt.style.context(PLOT_STYLE):
        if figure is None:
            fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
        else:
            fig = figure
            fig.clear()
            ax = fig.subplots()
        fig.patch.set_facecolor(theme["bg"])
        _style_axes(ax, theme)

        single = len(curves) == 1
        for i, (label, weights) in enumerate(curves.items()):
            up, down = channel(weights)
            x = energies
            if smear:
                x, up = gaussian_smear(energies, up, width=smear_width)
                if down is not None:
                    _, down = gaussian_smear(energies, down, width=smear_width)
            color = theme["band_up"] if single else _SERIES[i % len(_SERIES)]
            ax.plot(x, up, color=color, lw=linewidth,
                    label=None if single else label)
            ax.fill_between(x, up, color=color, alpha=0.15)
            if down is not None:
                ax.plot(x, -down, color=color, lw=linewidth, ls="--")
                ax.fill_between(x, -down, color=color, alpha=0.10)

        if any(channel(w)[1] is not None for w in curves.values()):
            ax.axhline(0.0, color=theme["spine"], lw=0.8, alpha=0.8)

        ax.axvline(0.0 if shift_efermi else efermi, color=theme["fermi"],
                   lw=1.0, ls="--", alpha=0.85)

        ax.set_xlabel("$E - E_F$ (eV)" if shift_efermi else "Energy (eV)",
                      color=theme["text"], fontsize=12)
        ax.set_ylabel("DOS (states / eV)", color=theme["text"], fontsize=12)
        ax.set_title(title, color=theme["title"], fontsize=13,
                     fontweight="bold", pad=10)
        if not single:
            ax.legend(loc="upper right", frameon=False,
                      labelcolor=theme["text"], fontsize=9)
        if elim is not None:
            ax.set_xlim(*elim)

        fig.tight_layout()

    return fig


def _style_axes(ax, theme):
    """The dark-theme axes styling shared with the band-structure plotter."""
    ax.set_facecolor(theme["axes_bg"])
    ax.grid(True, color=theme["grid"], lw=0.6, alpha=0.7)
    ax.tick_params(colors=theme["tick"], labelsize=10)
    for spine in ax.spines.values():
        spine.set_color(theme["spine"])


def plot_dos(source, output_file=None, show=None, projection="total", smear=False,
             smear_width=0.2, shift_efermi=True, elim=(-6, 6), title=None,
             theme=None, linewidth=1.1):
    """
    Convenience wrapper for scripts/notebooks. For GUI embedding call
    build_dos_figure() directly with `figure=` instead.

    `source` is an already-parsed ElectronicStructure/DensityOfStates. The rest
    is as build_dos_figure(); `output_file` saves a png/pdf/svg by its extension
    and `show` defaults to True when nothing is saved.
    """
    fig = build_dos_figure(source, projection=projection, smear=smear,
                           smear_width=smear_width, shift_efermi=shift_efermi,
                           elim=elim, title=title, theme=theme,
                           linewidth=linewidth)
    if show is None:
        show = output_file is None
    if output_file:
        fig.savefig(output_file, dpi=200, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"  Saved -> {output_file}")
    if show:
        import matplotlib.pyplot as plt
        plt.show()
    return fig
