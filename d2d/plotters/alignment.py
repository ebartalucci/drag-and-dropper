"""
Plotter: band alignment

The two pictures that go with `analysers.alignment`::

    plot_potential(potential)                   # one planar average
    plot_alignment(lineup)                      # what the alignment made of two

The left panel is the planar-averaged electrostatic potential of both
calculations with the alignment shift applied, so the two interiors sit on top
of each other - which is the whole claim the alignment makes, and the one thing
worth looking at before trusting a number that came out of it. The average each
side was referenced to is drawn over the stretch it was taken from, and the
vacuum level across the cell.

The right panel is the level diagram: vacuum, conduction band and valence band
of each side on the common scale, with the offsets between them marked.

Both are pure builders that draw into a Figure and neither save nor show, like
every other plotter here; `plot_alignment` is the wrapper for a script.
"""
from __future__ import annotations

from ..analysers.alignment import Alignment, PotentialReference

BULK = "#3465a4"        # the side that provides the reference
SLAB = "#c00000"        # the side aligned onto it
VACUUM = "#4d7a2f"      # the vacuum level
AVERAGE = "#7a3fa0"     # the electrostatic reference each side was given
PLANES = "#b0b0b0"      # where the atomic planes are

__all__ = ["build_alignment_figure", "plot_alignment",
           "build_potential_figure", "plot_potential"]


# ------------------------------------------------------- one planar potential


def build_potential_figure(potential, *, reference=None, figure=None,
                           title=None, colour=BULK, show_planes=True,
                           macroscopic=True):
    """
    Draw one calculation's planar-averaged electrostatic potential.

    Parameters
    ----------
    potential
        An ElectrostaticPotential, or a PotentialReference, in which case what
        `analysers.alignment.reference` made of it is drawn over it.
    reference
        The PotentialReference for this potential, when it was made separately.
        Its average, its window, its atomic planes and its vacuum level are
        drawn on; without one only the curve is.
    figure
        Draw into this Figure, cleared first, rather than making a new one.
    title
        Heading; the potential's name by default.
    colour
        Colour of the curve.
    show_planes
        Mark the atomic planes the reference found.
    macroscopic
        Draw the macroscopic average too, when the reference took one.

    Returns
    -------
    The matplotlib Figure.
    """
    import matplotlib.pyplot as plt

    from .style import PLOT_STYLE

    potential, reference = _sides(potential, reference)

    with plt.style.context(PLOT_STYLE):
        fig = figure or plt.figure(figsize=(7.5, 4.0), dpi=120)
        if figure is not None:
            fig.clear()
        ax = fig.add_subplot(111)
        _draw_profile(ax, potential, reference, colour, show_planes, macroscopic,
                      label=potential.name or "potential")
        ax.set_xlabel("z (Å)")
        ax.set_ylabel("Electrostatic potential (eV)")
        ax.set_xlim(potential.coordinates[0], potential.coordinates[-1])
        _headroom(ax, [potential.profile.min(), potential.profile.max()])
        ax.set_title(title if title is not None
                     else (potential.name or "Planar-averaged potential"))
        _legend(ax)
        fig.tight_layout()
    return fig


def plot_potential(potential, output_file=None, show=None, **how):
    """
    Convenience wrapper for scripts and notebooks: `build_potential_figure`,
    then saved if `output_file` says so and shown if nothing was saved.
    """
    return _finish(build_potential_figure(potential, **how), output_file, show)


# ------------------------------------------------------------- the alignment


def build_alignment_figure(alignment: Alignment, *, figure=None, panels="both",
                           title=None, shift="slab", origin="centre",
                           show_planes=True, macroscopic=True):
    """
    Draw an alignment: the two potentials on one scale, and the levels that
    follow from putting them there.

    Parameters
    ----------
    alignment
        What `analysers.alignment.align` returned.
    figure
        Draw into this Figure, cleared first, rather than making a new one.
    panels
        'both' (default), 'profiles' for the potentials alone, or 'levels' for
        the diagram alone.
    title
        Heading; made from the two names by default.
    shift
        Which side is moved onto the other's zero for the drawing: 'slab'
        (default) moves the slab onto the bulk reference, 'bulk' the other way,
        'none' leaves both where their own calculation put them - which is what
        shows how far apart they were to begin with.
    origin
        What the two are lined up on along z, their cells rarely being the same
        height: 'centre' (default) puts z = 0 at the middle of each cell, where
        a slab built by hand usually is; 'planes' puts it at the middle of the
        atomic planes found, which is where the slab is when it is not centred;
        'cell' leaves each where its own calculation numbered it, which is the
        frame a `window` is typed in.
    show_planes
        Mark the atomic planes each side's reference found.
    macroscopic
        Draw the macroscopic average of a side that was referenced with one.

    Returns
    -------
    The matplotlib Figure.
    """
    import matplotlib.pyplot as plt

    from .style import PLOT_STYLE

    if panels not in ("both", "profiles", "levels"):
        raise ValueError(
            f"{panels!r} is not a panel; use 'both', 'profiles' or 'levels'"
        )
    if shift not in ("slab", "bulk", "none"):
        raise ValueError(
            f"{shift!r} is not a side to shift; use 'slab', 'bulk' or 'none'"
        )
    if origin not in ORIGINS:
        raise ValueError(
            f"{origin!r} is not a place to put z = 0; use "
            f"{', '.join(ORIGINS)}"
        )

    bulk_shift, slab_shift = _shifts(alignment, shift)
    drawable = (alignment.bulk.potential is not None
                or alignment.slab.potential is not None)
    if panels == "profiles" and not drawable:
        raise ValueError(
            "neither side kept its potential, so there is no profile to draw; "
            "make the references from ElectrostaticPotentials rather than "
            "from plain arrays, or draw panels='levels'"
        )
    if panels == "both" and not drawable:
        panels = "levels"

    with plt.style.context(PLOT_STYLE):
        fig = figure or plt.figure(
            figsize=(10.5, 4.2) if panels == "both" else (7.0, 4.2), dpi=120)
        if figure is not None:
            fig.clear()

        if panels == "both":
            axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [2.2, 1]})
            profiles, levels = axes
        elif panels == "profiles":
            profiles, levels = fig.add_subplot(111), None
        else:
            profiles, levels = None, fig.add_subplot(111)

        if profiles is not None:
            _draw_profiles(profiles, alignment, bulk_shift, slab_shift,
                           show_planes, macroscopic, origin)
        if levels is not None:
            _draw_levels(levels, alignment)

        small = fig.get_size_inches()[0] < 7.0
        fig.suptitle(title if title is not None else _title(alignment, small),
                     fontsize=9.5 if small else 12)
        fig.tight_layout()
    return fig


def plot_alignment(alignment, output_file=None, show=None, **how):
    """
    Convenience wrapper for scripts and notebooks: `build_alignment_figure`,
    then saved if `output_file` says so and shown if nothing was saved.
    """
    return _finish(build_alignment_figure(alignment, **how), output_file, show)


# ------------------------------------------------------------------- drawing


# Where z = 0 is put, so that two cells can be compared along z as well as in
# energy: label shown on the axis -> what it means.
ORIGINS = {
    "centre": "z from the middle of the cell (Å)",
    "planes": "z from the middle of the slab (Å)",
    "cell": "z (Å)",
}


def _draw_profiles(ax, alignment, bulk_shift, slab_shift, show_planes,
                   macroscopic, origin="centre"):
    """
    Both planar averages, each moved by its share of the alignment.

    Moved along z as well: two calculations rarely have the same cell height -
    a passivator adds to one of them - so drawing each from its own zero puts
    the two slabs side by side rather than on top of each other, and the
    superposition that is the whole check cannot be seen. `origin` says what
    the two are lined up on.
    """
    spans, levels = [], []
    for side, offset, colour, style, where in (
        (alignment.bulk, bulk_shift, BULK, "-", "left"),
        (alignment.slab, slab_shift, SLAB, "--", "right"),
    ):
        if side.potential is None:
            continue
        moved = side.potential.shifted(offset) if offset else side.potential
        along = -_origin(side, moved, origin)
        _draw_profile(ax, moved, side, colour, show_planes, macroscopic,
                      label=_label(side, offset), style=style, where=where,
                      average=side.average + offset, along=along,
                      vacuum=None if side.vacuum is None else side.vacuum + offset)
        spans.append((moved.coordinates[0] + along,
                      moved.coordinates[-1] + along))
        levels += [moved.profile.min(), moved.profile.max()]

    if spans:
        ax.set_xlim(min(s[0] for s in spans), max(s[1] for s in spans))
    _headroom(ax, levels)
    ax.set_xlabel(ORIGINS[origin])
    ax.set_ylabel("Electrostatic potential (eV)")
    _legend(ax)


def _origin(side, potential, how: str) -> float:
    """
    Where this side's z = 0 sits, in its own coordinates.

    'centre' is the middle of the cell, which is where a slab built by hand
    usually is; 'planes' is the middle of the atomic planes that were found,
    which is where it is when it is not; 'cell' leaves the coordinates as the
    calculation numbered them.
    """
    if how == "cell":
        return 0.0
    if how == "planes" and len(side.planes):
        return float((side.planes[0] + side.planes[-1]) / 2)
    return potential.height / 2


def _small(ax) -> bool:
    """
    Whether the figure is too small to annotate at full size.

    An Analysis panel showing four plots at once gives a plotter about five
    inches across, and the same drawing that reads well in a paper figure is
    then mostly text. Everything written on these axes asks here how big to be.
    """
    return ax.get_figure().get_size_inches()[0] < 7.0


def _legend(ax) -> None:
    """
    The curve names, in the headroom left for them at the top of the axes.

    Kept out of the layout: a legend counts towards a tight layout by default,
    and one as wide as these names are leaves an Analysis panel's axes a few
    pixels across. It sits over the vacuum plateau instead, where a planar
    potential has nothing.
    """
    small = _small(ax)
    legend = ax.legend(loc="upper center", ncol=1 if small else 2,
                       fontsize=7 if small else 8)
    if legend is not None:
        legend.set_in_layout(False)


def _headroom(ax, levels) -> None:
    """
    Leave the top of the axes clear, for the legend to sit in.

    A planar potential drops to the atomic cores and comes back to a vacuum
    plateau, so the space above that plateau is the only part of the axes with
    nothing in it - and a legend anywhere else is a legend over the data.
    """
    if not levels:
        return
    low, high = min(levels), max(levels)
    span = max(high - low, 1.0)
    ax.set_ylim(low - 0.04 * span, high + 0.30 * span)


def _draw_profile(ax, potential, reference, colour, show_planes, macroscopic,
                  label, style="-", average=None, vacuum=None, where="right",
                  along=0.0):
    """
    One curve, and whatever its reference has to say about it.

    The reference and the vacuum level are written next to the lines that draw
    them rather than put in the legend: after an alignment the two sides'
    references coincide - that being the whole point - and two identical
    legend entries say less than two numbers at the ends of one line. `where`
    is the end of the cell this side writes at, so the two do not collide.
    """
    z = potential.coordinates + along
    ax.plot(z, potential.profile, style, color=colour, label=label, zorder=3)

    if reference is None:
        return

    tag = label.split(" (")[0]          # the name without the shift after it
    at = -1 if where == "right" else 0
    align = "right" if where == "right" else "left"

    if macroscopic and reference.macroscopic is not None:
        offset = (average - reference.average) if average is not None else 0.0
        ax.plot(z, reference.macroscopic + offset, ":", color=colour,
                linewidth=1.6, alpha=0.9, zorder=4,
                label=f"{tag}, macroscopic average")

    if show_planes and len(reference.planes):
        for plane in reference.planes:
            ax.axvline(plane + along, color=PLANES, linewidth=0.6, alpha=0.7,
                       zorder=1)

    average = reference.average if average is None else average
    if reference.window is not None:
        low, high = (edge + along for edge in reference.window)
        ax.hlines(average, low, high, colors=AVERAGE, linestyles="dashed",
                  linewidth=1.6, zorder=5)
        _write(ax, (high if where == "right" else low), average,
               f"⟨V⟩ {average:.2f}", AVERAGE, align)
    else:
        ax.axhline(average, color=AVERAGE, linestyle="dashed", linewidth=1.6,
                   zorder=5)
        _write(ax, z[at], average, f"⟨V⟩ {average:.2f}", AVERAGE, align)

    vacuum = reference.vacuum if vacuum is None else vacuum
    if vacuum is not None:
        ax.axhline(vacuum, color=VACUUM, linestyle="dotted", linewidth=1.4,
                   zorder=5)
        _write(ax, z[at], vacuum, f"E$_{{vac}}$ {vacuum:.2f}", VACUUM, align)


def _write(ax, x, y, text, colour, align) -> None:
    """A number next to the line that carries it, just clear of the line."""
    ax.annotate(text, xy=(x, y),
                xytext=(-3 if align == "right" else 3, 3),
                textcoords="offset points", ha=align, va="bottom",
                fontsize=7 if _small(ax) else 8, color=colour, zorder=6)


def _draw_levels(ax, alignment: Alignment):
    """The level diagram: vacuum, CBM and VBM of each side, and the offsets."""
    columns = [("bulk", alignment.bulk, BULK, "right"),
               ("slab", alignment.slab, SLAB, "left")]
    width, gap = 0.62, 1.9
    small = _small(ax)
    size = 7 if small else 8
    levels: list[float] = []
    drawn = False

    for i, (which, side, colour, where) in enumerate(columns):
        x = i * gap
        edges = _edges_on_common_scale(alignment, which)
        vacuum = _vacuum_on_common_scale(alignment, which)
        if edges is None and vacuum is None:
            continue
        drawn = True
        ax.text(x, 1.02, _short(side.name or which, 10 if small else 12),
                ha="center", va="bottom", transform=ax.get_xaxis_transform(),
                fontsize=size, color=colour)

        marks = [] if vacuum is None else [(vacuum, "E$_{vac}$", VACUUM)]
        if edges is not None:
            vbm, cbm = edges
            ax.add_patch(_band(x - width / 2, width, vbm, cbm, colour))
            marks += [(cbm, "CBM", colour), (vbm, "VBM", colour)]

        for level, name, mark in marks:
            ax.hlines(level, x - width / 2, x + width / 2, colors=mark,
                      linewidth=2.0, zorder=4)
            # each column labels outwards, so the two never write over
            # each other however close their levels come
            side_of = -1 if where == "right" else 1
            ax.text(x + side_of * (width / 2 + 0.06), level,
                    f"{name} {level:.2f}", va="center", ha=where,
                    fontsize=size, color=mark)
            levels.append(level)

    if not drawn:
        ax.text(0.5, 0.5, "no levels were given", ha="center", va="center",
                transform=ax.transAxes, fontsize=9, color="#666666")
        ax.set_axis_off()
        return

    # room under the lowest level for the numbers the alignment produced
    low, high = min(levels), max(levels)
    span = max(high - low, 1.0)
    ax.set_ylim(low - 0.45 * span, high + 0.12 * span)
    _annotate_offsets(ax, alignment, size)

    ax.set_xlim(-2.1, gap + 2.1)
    ax.set_xticks([])
    # short, because the suptitle runs across the top of both panels and a
    # long label here is what it collides with
    ax.set_ylabel("Energy, aligned (eV)")
    ax.grid(axis="x", visible=False)


def _band(x, width, vbm, cbm, colour):
    """The gap of one side, as a shaded box between its two edges."""
    from matplotlib.patches import Rectangle

    return Rectangle((x, vbm), width, cbm - vbm, facecolor=colour, alpha=0.14,
                     edgecolor="none", zorder=2)


def _annotate_offsets(ax, alignment, size: int = 8):
    """The numbers that only exist because the two were aligned."""
    notes = [f"ΔV = {alignment.delta_v:+.2f} eV"]
    if alignment.valence_offset is not None:
        notes.append(f"ΔE$_V$ = {alignment.valence_offset:+.2f} eV")
    if alignment.conduction_offset is not None:
        notes.append(f"ΔE$_C$ = {alignment.conduction_offset:+.2f} eV")
    if alignment.delta_p is not None:
        notes.append(f"ΔE$_{{vac}}$ = {alignment.delta_p:+.2f} eV")
    if alignment.ionization_potential is not None:
        notes.append(f"IP = {alignment.ionization_potential:.2f} eV")
    if alignment.electron_affinity is not None:
        notes.append(f"EA = {alignment.electron_affinity:.2f} eV")
    if notes:
        rows = ["    ".join(notes[i:i + 2]) for i in range(0, len(notes), 2)]
        ax.text(0.5, 0.02, "\n".join(rows), transform=ax.transAxes,
                fontsize=size, va="bottom", ha="center", color="#333333")


def _edges_on_common_scale(alignment: Alignment, which: str):
    """
    (VBM, CBM) of one side, both put on the bulk's electrostatic zero.

    An edge is only comparable as the distance from its own calculation's
    average potential, so that is what is drawn, with the bulk's average added
    back to give the axis a scale someone can read.
    """
    side = alignment.bulk if which == "bulk" else alignment.slab
    if side.vbm is None and side.cbm is None:
        return None
    base = alignment.bulk.average - side.average
    vbm = None if side.vbm is None else side.vbm + base
    cbm = None if side.cbm is None else side.cbm + base
    if vbm is None:
        vbm = cbm - 0.001
    if cbm is None:
        cbm = vbm + 0.001
    return vbm, cbm


def _vacuum_on_common_scale(alignment: Alignment, which: str):
    side = alignment.bulk if which == "bulk" else alignment.slab
    if side.vacuum is None:
        return None
    return side.vacuum + (alignment.bulk.average - side.average)


def _shifts(alignment: Alignment, shift: str) -> tuple[float, float]:
    """How far each side is moved along the energy axis for the drawing."""
    if shift == "slab":
        return 0.0, alignment.delta_v
    if shift == "bulk":
        return -alignment.delta_v, 0.0
    return 0.0, 0.0


def _label(side: PotentialReference, offset: float) -> str:
    # cut, because a run is named after its files and a legend as wide as the
    # panel leaves the panel no room for the picture
    name = _short(side.name or "potential", 22)
    return f"{name} ({offset:+.2f} eV)" if abs(offset) > 1e-6 else name


def _title(alignment: Alignment, small: bool = False) -> str:
    limit = 14 if small else 28
    bulk = _short(alignment.bulk.name or "bulk", limit)
    slab = _short(alignment.slab.name or "slab", limit)
    return f"Band alignment: {slab} on {bulk}"


def _short(name: str, limit: int = 12) -> str:
    """
    A run's name, cut to something a column header can hold.

    A run is named after its files, and a CP2K cube's name is the whole of the
    calculation - too long for a heading two of them share, and said in full
    in the legend beside it and in the report underneath.
    """
    return name if len(name) <= limit else name[:limit - 1] + "…"


def _sides(potential, reference):
    """Sort out a (potential, reference) pair given either or both."""
    if isinstance(potential, PotentialReference):
        if reference is None:
            reference = potential
        if reference.potential is None:
            raise ValueError(
                f"{reference.name or 'this reference'} did not keep its "
                f"potential, so there is no curve to draw; make it from an "
                f"ElectrostaticPotential rather than from a plain array"
            )
        return reference.potential, reference
    return potential, reference


def _finish(fig, output_file, show):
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
