"""
Plotter: vibrational spectra, from `analysers.vibrations` or anything else that
fills a `core.vibrations.VibrationalSpectrum`.

    plot_vdos(spectrum, figure=figure)                   one run, total and elements
    plot_vdos([aimd, mace, mace_ft], figure=figure)      any number of runs overlaid
    plot_vacf([aimd, mace], figure=figure)               the autocorrelations behind them

Each takes one spectrum or a list of them, of any length: one panel per curve
('total' first, then each element), every run drawn in every panel it has a
curve for. With more than one run, each panel's legend gives how much every
run overlaps the first (analysers.vibrations.overlap), so the first is the
reference: put the AIMD there.
"""
from __future__ import annotations

from .style import PLOT_STYLE


def plot_vdos(spectra, *, figure=None, title=None, elements=None, labels=None,
              unit: str = "cm-1", xlim=None, total: bool = True,
              show_overlap: bool = True):
    """
    elements
        Which partial spectra get a panel; None for every one any run has.
    labels
        One name per run; else each spectrum's metadata['label'], else 'run i'.
    unit
        Frequency axis in 'cm-1', 'THz' or 'meV'.
    xlim
        (low, high) of the frequency axis, in `unit`.
    total
        Whether the total spectrum gets a panel of its own, on top.
    """
    import matplotlib.pyplot as plt

    from ..analysers.vibrations import overlap

    spectra = _as_list(spectra)
    names = _names(spectra, labels)
    panels = (["total"] if total else []) + _elements(spectra, elements)

    with plt.style.context(PLOT_STYLE):
        figure = figure or plt.figure(figsize=(6.8, 1.2 + 1.7 * len(panels)))
        figure.clear()
        axes = figure.subplots(len(panels), 1, sharex=True, squeeze=False)[:, 0]
        for ax, panel in zip(axes, panels):
            reference = spectra[0].get(panel)
            for i, (spectrum, name) in enumerate(zip(spectra, names)):
                curve = spectrum.get(panel)
                if curve is None:
                    continue
                if show_overlap and i and reference is not None:
                    name = f"{name}   overlap {overlap(spectra[0], spectrum, panel):.2f}"
                ax.plot(spectrum.frequency_in(unit), curve, lw=1.2,
                        color=f"C{i}", label=name)
            ax.axhline(0, color="0.6", lw=0.6)
            ax.set_ylabel(panel, rotation=0, ha="right", va="center")
            ax.set_yticks([])
            if len(spectra) > 1 or panel == panels[0]:
                ax.legend(fontsize=7.5, loc="upper right", frameon=False)
        axes[-1].set_xlabel(f"frequency ({_unit_label(unit)})")
        axes[-1].set_xlim(*(xlim or (0, None)))
        axes[0].set_title(title or "vibrational density of states")
        figure.tight_layout(h_pad=0.2)
    return figure


def plot_vacf(spectra, *, figure=None, title=None, elements=None, labels=None,
              total: bool = True, xlim=None):
    """The normalised velocity autocorrelations, panels as in `plot_vdos`."""
    import matplotlib.pyplot as plt

    spectra = [s for s in _as_list(spectra) if s.vacf]
    if not spectra:
        raise ValueError("none of these spectra holds an autocorrelation")
    names = _names(spectra, labels)
    panels = (["total"] if total else []) + _elements(spectra, elements)

    with plt.style.context(PLOT_STYLE):
        figure = figure or plt.figure(figsize=(6.8, 1.2 + 1.5 * len(panels)))
        figure.clear()
        axes = figure.subplots(len(panels), 1, sharex=True, squeeze=False)[:, 0]
        for ax, panel in zip(axes, panels):
            for i, (spectrum, name) in enumerate(zip(spectra, names)):
                if panel in spectrum.vacf:
                    ax.plot(spectrum.lag / 1000.0, spectrum.vacf[panel], lw=1.1,
                            color=f"C{i}", label=name)
            ax.axhline(0, color="0.6", lw=0.6)
            ax.set_ylabel(panel, rotation=0, ha="right", va="center")
        axes[0].legend(fontsize=7.5, loc="upper right", frameon=False)
        axes[-1].set_xlabel("lag (ps)")
        if xlim:
            axes[-1].set_xlim(*xlim)
        axes[0].set_title(title or "velocity autocorrelation")
        figure.tight_layout(h_pad=0.2)
    return figure


def _as_list(spectra) -> list:
    return list(spectra) if isinstance(spectra, (list, tuple)) else [spectra]


def _names(spectra, labels) -> list[str]:
    labels = list(labels or [])
    return [labels[i] if i < len(labels) else (s.label or f"run {i + 1}")
            for i, s in enumerate(spectra)]


def _elements(spectra, elements) -> list[str]:
    if elements is not None:
        return elements.replace(",", " ").split() if isinstance(elements, str) \
            else list(elements)
    return list(dict.fromkeys(e for s in spectra for e in s.elements))


def _unit_label(unit: str) -> str:
    return {"cm-1": "cm⁻¹"}.get(unit, unit)
