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

A curve can also be moved in energy, `shifts={"list2": (-0.3, 0.5)}` - a scissor
on one of the projections, which is how the band alignment of the two sides of
an interface is put where a measurement says it is - and called something the
reader will recognise, `names={"list1": "perovskite"}`. See `build_dos_figure`.

Override any subset of the colours via `theme=` (see bandstructure.DEFAULT_THEME).
"""
from __future__ import annotations

import numpy as np

from d2d.core.electronic import SpinType

from ..analysers.dos import gaussian_smear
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


# gaussian_smear now lives in analysers.dos (maths -> analysers, drawing ->
# plotters); re-exported here so d2d.plotters.dos.gaussian_smear still resolves.
__all__ = ["gaussian_smear", "build_dos_figure", "plot_dos"]


def _element_of(label: str) -> str:
    """The chemical element a projection label starts with, or the label itself.

    'Pb1' -> 'Pb', 'H' -> 'H', 'list1' -> 'list1' (not an element, a fragment).
    """
    for take in (2, 1):                  # two-letter symbols first, then one
        head = label[:take]
        if len(head) < take:             # 'H' is not two letters long
            continue
        if head.capitalize() in _ELEMENTS and (
            len(label) == take or not label[take].isalpha()
        ):
            return head.capitalize()
    return label


def _is_fragment(label: str) -> bool:
    return _element_of(label) == label and label.capitalize() not in _ELEMENTS


# The angular momenta an orbital column can belong to, in the order they are
# drawn. A code names its columns as it likes - CP2K writes 'py', 'd-2', VASP
# 'p_y', 'd_xy' - and all of them start with the shell they belong to.
_SHELLS = "spdfgh"


def _shell_of(orbital: str) -> str:
    """The shell an orbital column belongs to: 'py' -> 'p', 'd_xy' -> 'd'."""
    head = orbital[:1].lower()
    return head if head in _SHELLS else orbital


def _projection_curves(dos, projection: str):
    """
    The named curves to draw for a projection mode: {label: weights (Nspin, N)}.

    Reads DensityOfStates.projected, laid out as {source: {orbital: (Nspin, N)}}
    where a source is a per-atom/per-element label ('Pb1', 'H') or a fragment
    ('list1'). Everything is summed to the requested granularity. Falls back to
    the plain total when there is nothing projected to break down.

    A fragment names a group of atoms the run already counted elsewhere - CP2K's
    'list N' is a slice of the same cell its per-element projections cover - so
    it is left out of every mode but its own, and out of the total.
    """
    projected = dos.projected or {}
    energies = np.asarray(dos.energies, dtype=float)

    def as_2d(arr):
        arr = np.asarray(arr, dtype=float)
        return arr[None, :] if arr.ndim == 1 else arr

    if not projected or projection == "total":
        total = None
        if dos.total is not None:
            total = as_2d(dos.total)
        if total is None or total.shape[-1] != energies.size:
            total = None
            for source, orbitals in projected.items():
                if _is_fragment(source):
                    continue              # already in the per-element sources
                for arr in orbitals.values():
                    a = as_2d(arr)
                    total = a if total is None else total + a
        if total is None:
            raise ValueError("this DOS holds nothing to draw as a total.")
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
        # by shell, not by column: px/py/pz are one p curve, d-2...d+2 one d
        for source, orbitals in projected.items():
            if _is_fragment(source):
                continue
            for orb, arr in orbitals.items():
                shell = _shell_of(orb)
                curves[shell] = curves.get(shell, 0) + as_2d(arr)
        order = {shell: i for i, shell in enumerate(_SHELLS)}
        curves = {shell: curves[shell] for shell in
                  sorted(curves, key=lambda s: (order.get(s, len(_SHELLS)), s))}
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
                     linewidth=1.1, figure=None, shifts=None, names=None):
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
    shifts       : rigid energy shifts, in eV, per curve drawn:
                   {"list2": (-0.3, 0.5)} moves that curve's occupied states
                   down by 0.3 eV and its empty ones up by 0.5 - a scissor on
                   one fragment, which is how a computed band alignment is put
                   where a measurement says the two sides of an interface sit.
                   One number, {"list2": 0.4}, moves the whole curve. The key is
                   the curve as the data names it ('list1', 'Pb', 'Total'), or
                   as `names` renames it, so any number of them can be shifted
                   at once, and a shifted curve says so in the legend.
    names        : what to call a curve in the legend instead of what the run
                   called it: {"list1": "perovskite", "list2": "ligand"}. A
                   'list N' is a group of atoms the input file numbered, and
                   only the person who wrote it knows which group it is.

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
    names = _normalize_names(names, curves)
    shifts = _normalize_shifts(shifts, curves, names)
    # which states a shift takes to be valence and which conduction: the Fermi
    # level the run itself reported, wherever the axis is drawn from
    occupied = (energies - efermi) <= 0.0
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

        # one grid for every curve, over the window actually drawn: a run's
        # eigenvalues run hundreds of eV above the Fermi level, and a grid
        # stretched over all of them is coarser than the smearing width itself
        reach = max((max(abs(v), abs(c)) for v, c in shifts.values()), default=0.0)
        grid = _smear_grid(energies, elim, smear_width, reach) if smear else None

        single = len(curves) == 1
        for i, (label, weights) in enumerate(curves.items()):
            up, down = channel(weights)
            x = _shifted(energies, occupied, shifts.get(label))
            if smear:
                x, up = gaussian_smear(x, up, width=smear_width, grid=grid)
                if down is not None:
                    _, down = gaussian_smear(
                        _shifted(energies, occupied, shifts.get(label)),
                        down, width=smear_width, grid=grid,
                    )
            color = theme["band_up"] if single else _SERIES[i % len(_SERIES)]
            ax.plot(x, up, color=color, lw=linewidth,
                    label=None if single else
                    _legend(names.get(label, label), shifts.get(label)))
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


def _normalize_names(names, curves) -> dict:
    """
    What each curve is called in the legend, as {curve: name}.

    Only the curves actually drawn: renaming what is not there is a typo, and
    saying so beats a legend that quietly kept the old name.
    """
    if not names:
        return {}
    for label in names:
        _curve(label, curves)
    return {label: str(name) for label, name in names.items()}


def _curve(label: str, curves, names=None) -> str:
    """The curve a name refers to, whether it is the run's name or the new one."""
    if label in curves:
        return label
    for curve, name in (names or {}).items():
        if name == label:
            return curve
    known = ", ".join(f"{c} ({names[c]})" if names and c in names else c
                      for c in curves)
    raise ValueError(
        f"nothing drawn here is called {label!r}; this plot holds "
        f"{known or 'nothing'}"
    )


def _normalize_shifts(shifts, curves, names=None) -> dict:
    """
    The rigid shifts to draw with, as {curve: (valence, conduction)} in eV.

    A single number shifts a curve whole; a pair shifts its occupied and empty
    states apart, which is what opening or closing a fragment's gap means. A
    name that is not drawn is refused rather than ignored: a shift silently
    doing nothing is worse than being told it was meant for another projection.
    """
    if not shifts:
        return {}

    normalized = {}
    for label, value in shifts.items():
        label = _curve(label, curves, names)
        pair = (value, value) if np.isscalar(value) else tuple(value)
        if len(pair) != 2:
            raise ValueError(
                f"the shift of {label!r} is one number, or two (valence, "
                f"conduction), not {len(pair)}"
            )
        normalized[label] = (float(pair[0]), float(pair[1]))
    return normalized


def _shifted(energies, occupied, shift):
    """One curve's energy axis, its valence and conduction states moved."""
    if shift is None or shift == (0.0, 0.0):
        return energies
    valence, conduction = shift
    return energies + np.where(occupied, valence, conduction)


def _legend(label: str, shift) -> str:
    """A curve's legend entry, saying so when it is not where the run put it."""
    if shift is None or shift == (0.0, 0.0):
        return label
    valence, conduction = shift
    if valence == conduction:
        return f"{label} ({valence:+.2g} eV)"
    return f"{label} ({valence:+.2g}/{conduction:+.2g} eV)"


def _smear_grid(energies, elim, width, reach=0.0):
    """
    The energy grid a smeared DOS is worked out on: the window drawn, finely.

    Discrete eigenvalues (CP2K) span everything a run computed - tens of eV
    below the Fermi level and hundreds above - while a plot shows a few eV of
    it. Broadening over the whole span at a fixed number of points puts the
    grid spacing above the smearing width, which is what makes a smeared curve
    come out spiky; this covers the window with a spacing well under the width,
    a little beyond its edges so the curve stays smooth up to them.
    """
    if not width > 0:
        raise ValueError(f"smearing width must be above zero, got {width}")
    lo, hi = float(np.min(energies)) - reach, float(np.max(energies)) + reach
    if elim is not None:
        pad = 4 * width
        window_lo, window_hi = min(elim) - pad, max(elim) + pad
        if window_hi > lo and window_lo < hi:      # else nothing is in view
            lo, hi = max(lo, window_lo), min(hi, window_hi)
    if hi <= lo:
        hi = lo + max(width, 1e-6)
    npts = int(np.clip((hi - lo) / (width / 8), 400, 8000))
    return np.linspace(lo, hi, npts)


def _style_axes(ax, theme):
    """The dark-theme axes styling shared with the band-structure plotter."""
    ax.set_facecolor(theme["axes_bg"])
    ax.grid(True, color=theme["grid"], lw=0.6, alpha=0.7)
    ax.tick_params(colors=theme["tick"], labelsize=10)
    for spine in ax.spines.values():
        spine.set_color(theme["spine"])


def plot_dos(source, output_file=None, show=None, projection="total", smear=False,
             smear_width=0.2, shift_efermi=True, elim=(-6, 6), title=None,
             theme=None, linewidth=1.1, shifts=None, names=None):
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
                           linewidth=linewidth, shifts=shifts, names=names)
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
