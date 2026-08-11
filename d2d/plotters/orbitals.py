"""
Plotter: orbitals

Two views of the molecular orbitals of a calculation, both off the core
AtomicOrbitals and so the same call for any code that can fill one:

    plot_orbital  where one orbital sits, in 3D: every atom painted by how
                  much of the orbital is on it
    plot_levels   where the orbitals are in energy: the eigenvalue diagram,
                  occupied against empty, with one picked out

::

    plot_orbital(orbitals)                          # the HOMO
    plot_orbital(orbitals, mo="lumo+1")
    plot_orbital({"wfn": "run-RESTART.wfn", "ao": "run-ao_matrices-1_0_1.Log",
                  "topology": "run.pdb"}, "cp2k", mo="homo-1")
    plot_levels(orbitals, mo="homo", window=30)

The weight an atom carries is SCPA - the coefficient squared, normalised over
the orbital - so a wavefunction restart is enough and no overlap matrix is
needed. It runs from 0 to 1 and adds up to 1 over the atoms, which is what
makes two orbitals, or two calculations, comparable.

The 3D view is the general viewer of molecule3d.py with the weights in place
of the charges; the level diagram is an ordinary matplotlib figure, so the
window draws it in the same panel as any other curve.
"""
from __future__ import annotations

import numpy as np

from ..core.atomic_orbitals import AtomicOrbitals
from .molecule3d import view_molecule

# How many orbitals either side of the frontier a level diagram shows when it
# is not told otherwise: enough to see the gap and what surrounds it.
WINDOW = 20


def plot_orbital(
    data=None,
    software: str | None = None,
    mo="homo",
    *,
    spin: int = 0,
    colormap: str = "weight",
    size_by_weight: bool = True,
    label: str | None = None,
    title: str | None = None,
    output_file=None,
    show=None,
    parse_options: dict | None = None,
    **options,
):
    """
    Show where one orbital sits, atom by atom, in 3D.

    Parameters
    ----------
    data
        An AtomicOrbitals that is already parsed, or the {role: path} mapping
        to parse, in which case `software` says which code wrote it.
    software
        The code, 'cp2k'. Needed only when `data` is a mapping of files.
    mo
        Which orbital: a number, 'homo', 'lumo', or one with an offset such as
        'homo-1' or 'lumo+2'.
    spin
        Which spin channel, 0 or 1; only an open-shell run has a second.
    colormap
        'weight' by default: grey where the orbital is not, red where it is.
        Any map of `molecule3d.COLORMAPS` works.
    size_by_weight
        Draw the atoms carrying the orbital larger, which is what makes it
        readable at a glance in a big system. True by default.
    label, title
        What the colour scale and the page are called; taken from the orbital
        by default.
    output_file, show
        As in `plot_charges`: write the page, or open it in a browser.
    parse_options
        Options for the parsing layer when `data` is a mapping of files, e.g.
        ``{"matrix": "OVERLAP MATRIX"}``.
    **options
        Anything `molecule3d.view_molecule` takes: `style`, `vmin`/`vmax`,
        `bonds`, `show_cell`, `javascript`, ...

    Returns
    -------
    The HTML of the page, which is what the window shows in place.
    """
    orbitals = _orbitals_of(data, software, parse_options or {})
    index = orbitals.index(mo, spin)
    weights = orbitals.weights(index, spin)

    structure = orbitals.structure
    if structure is None:
        raise ValueError(
            "there is nowhere to draw these orbitals: the calculation was "
            "read without the structure file it was run on"
        )

    return view_molecule(
        structure,
        weights,
        colormap=colormap,
        vmin=options.pop("vmin", 0.0),
        vmax=options.pop("vmax", None),
        center=options.pop("center", None),
        size_by=weights if size_by_weight else None,
        label=label or f"weight in {orbitals.label(index, spin)}",
        title=title if title is not None else _title(orbitals, index, spin),
        notes=_breakdown(orbitals, index, spin),
        output_file=output_file,
        show=show,
        **options,
    )


def plot_levels(
    data=None,
    software: str | None = None,
    mo=None,
    *,
    spin=None,
    window: int | None = WINDOW,
    figure=None,
    output_file=None,
    title: str | None = None,
    parse_options: dict | None = None,
    **options,
):
    """
    Plot the orbital energies of a calculation: the level diagram.

    One column per spin channel, one line per orbital, occupied ones filled
    and empty ones open, with the gap between them written in.

    Parameters
    ----------
    data, software, parse_options
        As in `plot_orbital`.
    mo
        An orbital to pick out in red, the one a 3D view is showing; a number
        or 'homo', 'lumo', 'homo-1' as everywhere else. None picks out none.
    spin
        Which channel to draw; both by default.
    window
        How many orbitals either side of the frontier to show (20 by default).
        None shows every one there is.
    figure
        Draw into this Figure, cleared first, rather than making a new one:
        what the window passes to have the plot in its panel.
    output_file
        Save path (png/pdf/svg). None shows the figure instead.
    **options
        Passed on to `parse` when the files are read here.

    Returns
    -------
    The matplotlib Figure.
    """
    import matplotlib.pyplot as plt

    orbitals = _orbitals_of(data, software, parse_options or {}, **options)
    if orbitals.eigenvalues is None:
        raise LookupError(
            "this calculation holds no orbital energies to plot"
        )

    channels = range(orbitals.n_spin) if spin is None else [int(spin)]

    if figure is None:
        fig, axes = plt.subplots(
            1, len(channels), sharey=True, squeeze=False,
            figsize=(2.2 * len(channels) + 1.4, 5.0), dpi=120,
        )
    else:
        fig = figure
        fig.clear()
        axes = fig.subplots(1, len(channels), sharey=True, squeeze=False)
    axes = axes[0]

    for axis, channel in zip(axes, channels):
        _draw_levels(axis, orbitals, channel, mo, window)

    axes[0].set_ylabel("orbital energy (eV)")
    fig.suptitle(title if title is not None else _levels_title(orbitals),
                 fontsize=10)
    fig.tight_layout()

    if output_file:
        fig.savefig(output_file, bbox_inches="tight")
        print(f"  Saved → {output_file}")
    elif figure is None:
        plt.show()

    return fig


def _draw_levels(axis, orbitals, spin: int, mo, window) -> None:
    """One column of the diagram: the levels of a single spin channel."""
    energies = orbitals.eigenvalues[spin]
    homo, lumo = orbitals.homo(spin), orbitals.lumo(spin)

    low, high = _range(len(energies), homo, window)
    picked = None if mo is None else orbitals.index(mo, spin)

    for index in range(low, high + 1):
        filled = (orbitals.occupations is not None
                  and orbitals.occupations[spin][index] > 0.5)
        chosen = index == picked
        axis.hlines(
            energies[index], 0.1, 0.9,
            color="#c00000" if chosen else ("#3465a4" if filled else "#999999"),
            lw=2.4 if chosen else 1.2,
            zorder=3 if chosen else 2,
        )

    # the two names go either side of the gap rather than both on the middle
    # of their line: in a short panel the frontier levels are pixels apart and
    # centred labels land on top of each other
    for index, name, side in ((homo, "HOMO", "top"), (lumo, "LUMO", "bottom")):
        if index is not None and low <= index <= high:
            axis.annotate(f"{name}  {energies[index]:.2f}",
                          (0.92, energies[index]), fontsize=7,
                          va=side, color="#444444")

    if homo is not None and lumo is not None:
        gap = energies[lumo] - energies[homo]
        axis.set_xlabel(f"gap {gap:.2f} eV", fontsize=8)

    axis.set_xlim(0, 1.7)
    axis.set_xticks([])
    axis.set_title(_channel(orbitals, spin), fontsize=9)
    axis.grid(axis="y", alpha=0.25)


def _range(n_mo: int, homo, window) -> tuple[int, int]:
    """Which orbitals to draw: all of them, or those around the frontier."""
    if window is None or homo is None:
        return 0, n_mo - 1
    return max(0, homo - window), min(n_mo - 1, homo + window + 1)


def _channel(orbitals, spin: int) -> str:
    """What to call a spin channel, when there is more than one."""
    if orbitals.n_spin < 2:
        return "orbitals"
    return f"spin {'αβ'[spin] if spin < 2 else spin + 1}"


def _breakdown(orbitals, mo: int, spin: int) -> list[str] | None:
    """
    What each atom contributes, split by shell, for the hover of the viewer.

    'weight 0.412 = s 0.02 + p 0.39' says at a glance whether an orbital is
    the p system of a ring or a lone pair, which is most of what one looks at
    a picture like this for.
    """
    if orbitals.ao_label is None:
        return None

    shells = orbitals.shell_weights(mo, spin)
    notes = []
    for atom in range(orbitals.n_atoms):
        parts = [f"{name} {values[atom]:.3f}"
                 for name, values in shells.items() if values[atom] >= 5e-4]
        notes.append(" + ".join(parts))
    return notes


def _title(orbitals, mo: int, spin: int) -> str:
    """'MO 37 (HOMO), -11.41 eV, 2.00 e - monomer_A-sp-RESTART.wfn'."""
    parts = [orbitals.label(mo, spin)]
    if orbitals.n_spin > 1:
        parts.append(_channel(orbitals, spin))

    energy = orbitals.energy(mo, spin)
    if energy is not None:
        parts.append(f"{energy:.2f} eV")
    occupation = orbitals.occupation(mo, spin)
    if occupation is not None:
        parts.append(f"{occupation:.2f} e")

    source = _source(orbitals)
    return ", ".join(parts) + (f" - {source}" if source else "")


def _levels_title(orbitals) -> str:
    source = _source(orbitals)
    return f"{orbitals.describe()}{f' - {source}' if source else ''}"


def _source(orbitals) -> str:
    from pathlib import Path

    source = orbitals.metadata.get("source", "")
    return Path(source).name if source else ""


def _orbitals_of(data, software, parse_options: dict, **options):
    """The orbitals to draw: the ones given, or the ones the files hold."""
    if isinstance(data, AtomicOrbitals):
        if software is not None:
            # the second argument is the code that wrote the files, and there
            # are no files here: an orbital meant for `mo` usually lands here
            raise ValueError(
                f"this calculation is already parsed, so there is no code to "
                f"name: {software!r} went into the wrong place - an orbital "
                f"is given as mo={software!r}"
            )
        return data
    if software is None:
        raise ValueError(
            "say which code wrote these files, e.g. "
            "plot_orbital({'wfn': ..., 'ao': ..., 'topology': ...}, 'cp2k'), "
            "or pass an already parsed AtomicOrbitals"
        )

    from ..parsers import parse

    return parse(software, "atomic_orbitals", data, **parse_options, **options)


def weight_table(orbitals, mo, spin: int = 0, top: int = 10) -> list[tuple]:
    """
    The atoms carrying most of an orbital: [(atom, species, weight), ...].

    What a picture cannot say precisely, for a caller that wants the numbers:
    a script printing them, or a window listing them beside the view.
    """
    index = orbitals.index(mo, spin)
    weights = orbitals.weights(index, spin)
    species = (orbitals.structure.species if orbitals.structure is not None
               else None)

    order = np.argsort(weights)[::-1][:top]
    return [(int(atom),
             species[atom] if species is not None else "",
             float(weights[atom]))
            for atom in order]
