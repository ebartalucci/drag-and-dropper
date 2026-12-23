"""
Every figure the window draws, as a plain function of the runs and the values.

An analysis of the graphical interface is three things: the controls that ask
what is wanted, the runs it is given, and the call that draws. This is the
call, kept here rather than beside the controls so that it needs no Qt: a
script can draw exactly what a panel of the window drew, and that is what the
code saved next to a figure does (see `d2d.reproduce`)::

    from d2d.figures import Run, make
    from d2d.parsers import parse

    runs = {"thermodynamics": Run("npt", parse("cp2k", "thermodynamics",
                                               {"ener": "npt-1.ener"}))}
    figure, outcome = make("equilibration", runs, {"quantity": ["temperature"],
                                                   ...})

Each function is `(figure, runs, values) -> Outcome`, with `runs` a run per
slot of the analysis (anything with the parsed run as `.data` and a `.name`)
and `values` the panel's controls, both rows of them together, as a dict.
It draws into `figure`, or hands back the HTML of a page as `outcome.html`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .analysers.alignment import align, reference
from .analysers.polyhedra import (
    DEFAULT_CUTOFF,
    coordination_polyhedra,
    coordination_summary,
)
from .analysers.rashba import rashba_split
from .analysers.spin_texture import spin_texture
from .plotters import (
    build_alignment_figure,
    build_bandstructure_figure,
    build_dos_figure,
    build_potential_figure,
    build_spin_texture_figure,
    overlay_rashba_fit,
    plot_charges,
    plot_levels,
    plot_orbital,
    plot_thermo,
    view_molecule,
)
from .plotters.charges import LABELS, is_charge
from .plotters.molecule3d import render_side_plot
from .workflows import average_volume_snapshots, check_equilibration


@dataclass
class Outcome:
    """What came of running an analysis."""

    html: str | None = None      # the page, when it draws one
    summary: str = ""            # what it found, in words
    save: Callable | None = None # writes what it made, when it makes anything


def draw_thermo(figure, runs, values) -> Outcome:
    plot_thermo(values["quantity"], runs["thermodynamics"].data,
                x=values["x"], title=values["title"], figure=figure)
    return Outcome()


def draw_molecule(figure, runs, values) -> Outcome:
    """
    The page showing this structure in 3D, drawn by the library's plotters.

    A charge goes through `plot_charges`, so that it is named and given its
    unit in the legend the way it is from a script; anything else is the same
    viewer told which quantity to paint the atoms with.
    """
    dataset = runs.get("structure") or runs.get("trajectory")
    values = dict(values)
    quantity = values.pop("color_by")
    protons = values.pop("protons", None)
    side_kind = values.pop("side_plot", None)         # the choice, not the image
    side_quantity = values.pop("side_quantity", None)

    # a trajectory animates unless told not to; a single structure never does
    values.setdefault("animate", True)
    if side_kind is not None and _is_run(dataset):
        import numpy as np

        y, label = _side_series(side_kind, runs, dataset, side_quantity)
        # one marker per frame: hold the last value if the series is shorter than
        # the run (e.g. a thermodynamics file with fewer rows), trim if longer
        n = len(dataset.data)
        y = np.asarray(y, dtype=float).ravel()
        if y.size == 0:
            raise ValueError(f"the {side_kind} side plot has no values to draw")
        y = y[:n] if y.size >= n else np.concatenate(
            [y, np.full(n - y.size, y[-1])]
        )
        image, markers = render_side_plot(y, label)
        values["side_plot"] = image
        values["side_markers"] = markers

    summary = "\n".join(line for line in (
        _flat_summary(dataset, quantity, values.get("frame", 0)),
        _framework_summary(dataset, values),
    ) if line)
    if is_charge(quantity):
        return Outcome(html=plot_charges(dataset.data, charge=quantity,
                                         protons=protons, show=False, **values),
                       summary=summary)
    return Outcome(html=view_molecule(dataset.data, quantity, show=False,
                                      label=LABELS.get(quantity, quantity),
                                      **values),
                   summary=summary)


def _main_frame(dataset):
    """The structure a run is described by: its first frame, or itself."""
    return dataset.data[0] if _is_run(dataset) else dataset.data


def _constant_quantities(structure, names) -> dict:
    """Of `names`, those with one value on every atom of `structure`."""
    flat = {}
    for name in names:
        values = structure.get(name)
        if values is None:
            continue
        values = np.asarray(values, dtype=float)
        finite = values[np.isfinite(values)]
        if len(finite) and finite.min() == finite.max():
            flat[name] = float(finite[0])
    return flat


def _flat_summary(dataset, quantity, frame) -> str:
    """Why a picture painted by `quantity` is all one colour, when it is."""
    if quantity is None or dataset is None:
        return ""
    structure = dataset.data[frame] if _is_run(dataset) else dataset.data
    flat = _constant_quantities(structure, [quantity])
    if quantity not in flat:
        return ""
    if not _is_run(dataset):
        where = ""
    elif all(quantity in _constant_quantities(one, [quantity])
             for one in dataset.data):
        where = " in every frame"
    else:
        where = " in this frame"
    return (f"{quantity} is {flat[quantity]:.4g} on every atom{where}: the file "
            f"does not fill it in, so there is nothing to colour by. A .pdb "
            f"written by an MD code usually leaves the B-factor column at 0.")


def _framework_summary(dataset, values) -> str:
    """How many polyhedra the frame shown has, and of how many corners."""
    if not values.get("polyhedra"):
        return ""
    structure = (dataset.data[values.get("frame", 0)] if _is_run(dataset)
                 else dataset.data)
    found = coordination_polyhedra(
        structure, values.get("polyhedra_centers"),
        values.get("polyhedra_vertices"),
        values.get("polyhedra_cutoff", DEFAULT_CUTOFF),
    )
    if not found:
        return ("no polyhedra: no centre has three corners within "
                f"{values.get('polyhedra_cutoff', DEFAULT_CUTOFF):.2f} Å")
    counts = ", ".join(f"{count} × {n}-fold"
                       for n, count in sorted(coordination_summary(found).items(),
                                              reverse=True))
    return f"{len(found)} polyhedra in this frame: {counts}"


def _side_series(kind, runs, dataset, quantity):
    """The per-frame quantity the side plot follows, and how it is labelled."""
    import numpy as np

    if kind == "volume":
        from .analysers.volume import frame_volumes
        return np.asarray(frame_volumes(dataset.data), dtype=float), "volume (Å³)"

    if kind == "framework":                 # a descriptor of the octahedra
        from .analysers.octahedra import FRAME_QUANTITIES, QUANTITIES
        from .analysers.octahedra import framework_descriptors
        series = framework_descriptors(dataset.data).series()
        if quantity not in series:
            raise ValueError(f"no framework descriptor called {quantity!r}; "
                             f"there is {', '.join(series)}")
        label, unit = {**QUANTITIES, **FRAME_QUANTITIES}.get(
            quantity, (quantity.replace("_", " "), "°"))
        return series[quantity], f"{label} ({unit})" if unit else label

    thermo = runs.get("thermodynamics")
    if thermo is None:
        raise ValueError(
            f"load a thermodynamics run in the second slot to plot {kind}"
        )
    values = np.asarray(thermo.data.get(quantity), dtype=float)
    if kind == "equilibration":
        running = np.cumsum(values) / np.arange(1, len(values) + 1)
        return running, f"⟨{quantity}⟩ running mean"
    return values, quantity


def _is_run(dataset) -> bool:
    """Whether this dataset is a trajectory, so one of its frames is drawn."""
    return dataset is not None and hasattr(dataset.data, "frames")


def draw_orbital(figure, runs, values) -> Outcome:
    values = dict(values)
    dataset = runs["atomic_orbitals"]
    return Outcome(html=plot_orbital(dataset.data, mo=values.pop("mo"),
                                     show=False, **values))


def draw_levels(figure, runs, values) -> Outcome:
    plot_levels(
        runs["atomic_orbitals"].data,
        mo=values["mo"],
        spin=None if values["both"] else values["spin"],
        window=values["window"],
        figure=figure,
    )
    return Outcome()


def draw_bands(figure, runs, values) -> Outcome:
    build_bandstructure_figure(
        runs["electronic"].data,
        figure=figure,
        title=values["title"],
        elim=values["elim"],
        shift_efermi=values["shift_efermi"],
        color_by=values.get("color_by"),
    )
    return Outcome()


def draw_dos(figure, runs, values) -> Outcome:
    build_dos_figure(
        runs["electronic"].data,
        figure=figure,
        title=values["title"],
        elim=values["elim"],
        shift_efermi=values["shift_efermi"],
        projection=values["projection"],
        smear=values["smear"],
        smear_width=values["smear_width"],
        shifts=values["shifts"],
        names=values["names"],
    )
    return Outcome()


def draw_rashba(figure, runs, values) -> Outcome:
    import numpy as np

    es = runs["electronic"].data
    build_bandstructure_figure(
        es, figure=figure, title=values["title"], elim=values["elim"],
        shift_efermi=values["shift_efermi"], pickable=True,
    )
    if not values.get("rashba_compute"):
        return Outcome()

    bs = es.band_structure
    if bs is None:
        raise ValueError("this run has no band structure to fit.")
    if values["hs_pos"] is None or values["toward_pos"] is None:
        raise ValueError("choose a high-symmetry point and a direction to fit toward.")

    kdist = np.asarray(bs.k_distances)
    hs_kindex = int(np.argmin(np.abs(kdist - values["hs_pos"])))
    toward_kindex = int(np.argmin(np.abs(kdist - values["toward_pos"])))
    if toward_kindex == hs_kindex:
        raise ValueError("the direction point must differ from the high-symmetry point.")

    lower, upper = values["band_lower"], values["band_upper"]
    band_indices = (lower,) if lower == upper else (lower, upper)
    # bands below the Fermi level are a valence pair: their split rises to a
    # maximum rather than dipping to a minimum
    edge = "cbm"
    if es.fermi_level is not None:
        eig = np.asarray(bs.eigenvalues)
        if bs.path_mask is not None:
            eig = eig[:, np.asarray(bs.path_mask), :]
        if np.mean(eig[0, hs_kindex, list(band_indices)]) < es.fermi_level:
            edge = "vbm"
    fit = rashba_split(bs, band_indices, hs_kindex, toward_kindex,
                       window=values["window"], band_edge=edge)

    shift = (es.fermi_level or 0.0) if values["shift_efermi"] else 0.0
    axes = figure.get_axes()
    if axes:
        overlay_rashba_fit(axes[0], bs, fit, energy_shift=shift)

    summary = fit.summary()
    if fit.rashba is None:
        summary += ("\n(no branch dips within this window - check the bands and "
                    "direction, or widen the window; an avoided crossing will "
                    "not fit a Rashba parabola.)")
    return Outcome(summary=summary)


def draw_spin_texture(figure, runs, values) -> Outcome:
    es = runs["electronic"].data
    bs = es.band_structure
    if bs is None or getattr(bs, "spin_projections", None) is None:
        raise ValueError(
            "this run has no spin projections - a spin texture needs a "
            "noncollinear (SOC) VASP run with a PROCAR (LSORBIT=.TRUE., LORBIT=11)."
        )

    recip = getattr(es.structure, "reciprocal_lattice", None)
    band = None if values["st_all_bands"] else values["st_band"]
    sl = spin_texture(bs, band_index=band, energy=values["st_energy"],
                      width=values["st_width"], recip_lattice=recip)
    build_spin_texture_figure(
        sl, arrows=values["st_arrows"], figure=figure,
        title=f"Spin texture   E−E_F = {values['st_energy']:+.3f} eV",
    )
    where = "all bands" if band is None else f"band {band}"
    return Outcome(
        summary=f"{sl.n_points} k-points on the "
                f"E−E_F={values['st_energy']:+.3f} eV shell ({where})"
    )


def draw_alignment(figure, runs, values) -> Outcome:
    """
    Line the two potentials up, or - with only one chosen - draw that one and
    say what it was reduced to.

    The numbers go to the panel's summary rather than onto the picture: there
    are a dozen of them, and the picture is the check that they mean anything.
    """
    made = {}
    for which in ("slab", "bulk"):
        dataset = runs.get(which)
        if dataset is not None:
            made[which] = reference(dataset.data, name=dataset.name,
                                    **values["sides"][which],
                                    **values["levels"].get(which, {}))

    if "bulk" not in made:
        build_potential_figure(
            made["slab"], figure=figure, title=values["title"],
            show_planes=values["show_planes"],
            macroscopic=values["macroscopic"],
        )
        return Outcome(summary=made["slab"].describe())

    lineup = align(made["bulk"], made["slab"])
    build_alignment_figure(
        lineup, figure=figure, title=values["title"], panels=values["panels"],
        shift=values["shift"], origin=values["origin"],
        show_planes=values["show_planes"], macroscopic=values["macroscopic"],
    )
    return Outcome(summary=lineup.describe())


def run_equilibration(figure, runs, values) -> Outcome:
    result = check_equilibration(
        data=runs["thermodynamics"].data,
        quantities=values["quantities"], x=values["x"],
        cut=values["cut"], end=values["end"],
    )
    result.draw(figure=figure, title=values["title"], bins=values["bins"])
    return Outcome(summary=result.summary)


def run_snapshots(figure, runs, values) -> Outcome:
    thermo = runs.get("thermodynamics")
    result = average_volume_snapshots(
        trajectory=runs["trajectory"].data,
        thermodynamics=thermo.data if thermo is not None else None,
        quantity=values["quantity"], x=values["x"],
        n=values["n"], cut=values["cut"], end=values["end"],
        spacing=values["spacing"],
    )
    result.draw(figure=figure, title=values["title"], bins=values["bins"])
    return Outcome(summary=result.summary, save=result.save)


def draw_framework(figure, runs, values) -> Outcome:
    """
    The octahedra of a structure or a run: their distortion, tilt and links.

    values: centers, vertices, cutoff (which polyhedra), every (one frame in
    so many), quantities, kind ('series', 'distribution', or 'equilibration'
    for the equilibration check run on the descriptors), cut and end (the
    stretch that check averages over), title, bins.
    """
    from .analysers.octahedra import framework_descriptors
    from .plotters.framework import plot_framework

    dataset = runs.get("structure") or runs.get("trajectory")
    data = dataset.data
    every = int(values.get("every") or 1)
    if hasattr(data, "frames") and every > 1:
        data = data[::every]
    found = framework_descriptors(
        data, values.get("centers"), values.get("vertices"),
        values.get("cutoff", DEFAULT_CUTOFF),
    )
    if not found.frames or not found.frames[0].m:
        raise ValueError(
            "no polyhedra in this structure: no centre has three corners "
            f"within {values.get('cutoff', DEFAULT_CUTOFF):.2f} Å"
        )
    quantities = list(values.get("quantities") or ["angle_variance"])
    kind = values.get("kind", "series")

    if kind == "equilibration":
        thermo = found.as_thermodynamics()
        names = [name for q in quantities
                 for name in ((f"tilt_{a}" for a in found.axis_names)
                              if q == "tilt" else (q,))]
        result = check_equilibration(
            data=thermo, quantities=names,
            x="time" if found.time is not None else "step",
            cut=values.get("cut", "auto"), end=values.get("end"),
        )
        result.draw(figure=figure, title=values.get("title"),
                    bins=values.get("bins", 40))
        return Outcome(summary=found.summary + "\n\n" + result.summary)

    plot_framework(found, quantities, kind=kind, figure=figure,
                   title=values.get("title"), bins=values.get("bins", 40))
    return Outcome(summary=found.summary)


def draw_msd(figure, runs, values) -> Outcome:
    """MSD of the selected elements; values: select, timestep, fit, drift, log."""
    from .analysers.dynamics import msd
    from .plotters.dynamics import plot_msd

    run = runs["trajectory"].data[::max(1, int(values.get("every") or 1))]
    result = msd(run, values.get("select") or "all",
                 timestep=values.get("timestep"),
                 max_lag=values.get("max_lag", 0.5),
                 fit=tuple(values.get("fit") or (0.1, 0.5)),
                 remove_drift=values.get("remove_drift", True))
    plot_msd(result, figure=figure, title=values.get("title"),
             log=values.get("log", False))
    return Outcome(summary=result.summary)


def draw_rdf(figure, runs, values) -> Outcome:
    """g(r) of each pair in values['pairs'] ('Pb-I, I-I'); r_max, bins, every."""
    from .analysers.dynamics import rdf
    from .plotters.dynamics import plot_rdf

    pairs = values.get("pairs") or "Pb-I"
    if isinstance(pairs, str):
        pairs = [tuple(p.strip().split("-")) for p in pairs.split(",") if p.strip()]
    run = runs.get("trajectory") or runs.get("structure")
    data = run.data if hasattr(run.data, "frames") else _one_frame(run.data)
    results = []
    for pair in pairs:
        if len(pair) != 2 or not all(pair):
            raise ValueError(f"a pair is two elements joined by '-', like Pb-I, "
                             f"not {'-'.join(pair)!r}")
        results.append(rdf(data, pair[0], pair[1], r_max=values.get("r_max"),
                           bins=int(values.get("bins") or 200),
                           every=int(values.get("every") or 1)))
    plot_rdf(results, figure=figure, title=values.get("title"))
    return Outcome(summary="\n".join(r.summary for r in results))


def draw_orientation(figure, runs, values) -> Outcome:
    """How the molecules turn; values: axis, timestep, max_lag, every, bins."""
    from .analysers.dynamics import orientation
    from .plotters.dynamics import plot_orientation

    run = runs["trajectory"].data[::max(1, int(values.get("every") or 1))]
    result = orientation(run, values.get("axis", "auto"),
                         timestep=values.get("timestep"),
                         max_lag=values.get("max_lag", 0.5))
    plot_orientation(result, figure=figure, title=values.get("title"),
                     bins=int(values.get("bins") or 36))
    return Outcome(summary=result.summary)


def draw_vdos(figure, runs, values) -> Outcome:
    """
    Vibrational density of states of any number of runs, overlaid; the first
    is the reference every other one is compared with.

    runs: 'runs/00', 'runs/01', ... ; values: every, timestep, start (fs cut
    off the start of each run), max_lag, mass_weighted, remove_drift,
    smearing, show ('spectrum' or 'autocorrelation'), elements, total, unit,
    xlim, labels, title.
    """
    from .analysers.dynamics import _time
    from .analysers.vibrations import overlap, vdos
    from .plotters.vibrations import plot_vacf, plot_vdos

    members = [run for key, run in sorted(runs.items()) if key.startswith("runs/")]
    if not members:
        raise ValueError("tick at least one run")
    labels = [t.strip() for t in (values.get("labels") or "").split(",") if t.strip()]
    every = max(1, int(values.get("every") or 1))
    timestep = values.get("timestep")
    start = float(values.get("start") or 0.0)

    spectra = []
    for i, run in enumerate(members):
        data = run.data
        if start:
            time, unit = _time(data, timestep)
            if unit != "fs":
                raise ValueError(f"{run.name}: its frames carry no time, so the "
                                 f"start cannot be cut: give the frame time")
            data = data[int(np.searchsorted(time, start)):]
        spectra.append(vdos(
            data[::every], timestep=timestep * every if timestep else None,
            mass_weighted=values.get("mass_weighted", True),
            max_lag=values.get("max_lag", 0.5),
            smearing=values.get("smearing") or None,
            remove_drift=values.get("remove_drift", True),
            label=labels[i] if i < len(labels) else run.name,
        ))

    common = dict(figure=figure, title=values.get("title"),
                  elements=values.get("elements") or None,
                  total=values.get("total", True), xlim=values.get("xlim"))
    if values.get("show") == "autocorrelation":
        plot_vacf(spectra, **common)
    else:
        plot_vdos(spectra, unit=values.get("unit", "cm-1"), **common)

    lines = []
    for s in spectra:
        m = s.metadata
        lines.append(f"{s.label}: {m['n_frames']} frames of {m['timestep']:g} fs, "
                     f"{m['method']}, resolution {m['resolution']:.1f} cm⁻¹, "
                     f"up to {m['nyquist']:.0f} cm⁻¹")
    if len(spectra) > 1:
        ref = spectra[0]
        for s in spectra[1:]:
            shared = ["total", *[e for e in s.elements if e in ref.elements]]
            lines.append(f"overlap of {s.label} with {ref.label}: " + ", ".join(
                f"{name} {overlap(ref, s, name):.3f}" for name in shared))
    if len({s.metadata["method"] for s in spectra}) > 1:
        lines.append("careful: some runs have velocities and others finite "
                     "differences, which damp the fastest modes")
    return Outcome(summary="\n".join(lines))


def draw_series(figure, runs, values) -> Outcome:
    """
    One value per run of a series against what was varied.

    runs: 'series/00', 'series/01', ... ; values: parameters ({run name:
    {parameter: value}}), parameter, quantity, reduce, mode, tolerance,
    cut, end, every, title.
    """
    from .workflows.series import compare_series

    members = [run for key, run in sorted(runs.items()) if key.startswith("series/")]
    given = values.get("parameters") or {}
    missing = [run.name for run in members if run.name not in given]
    if missing:
        raise ValueError(f"no parameter for {', '.join(missing)}: give each run "
                         f"its value, as 'name: temperature=300'")
    result = compare_series(
        [(run.name, run.data, given[run.name]) for run in members],
        parameter=values.get("parameter") or None,
        quantity=values.get("quantity") or "volume",
        reduce=values.get("reduce", "mean"), cut=values.get("cut", "auto"),
        end=values.get("end"), every=int(values.get("every") or 1),
        mode=values.get("mode", "trend"), tolerance=values.get("tolerance"),
    )
    result.draw(figure, title=values.get("title"))
    return Outcome(summary=result.summary)


def _one_frame(structure):
    """A Structure as a run of one frame, for what takes runs."""
    from .core.trajectory import Trajectory
    return Trajectory([structure])


@dataclass
class Run:
    """A parsed run as the figures take it: what it is called, and its data."""

    name: str
    data: object
    structure: str = ""


# the key of every analysis of the window -> the function that draws it
FIGURES = {
    "thermodynamics": draw_thermo,
    "equilibration": run_equilibration,
    "molecule3d": draw_molecule,
    "snapshots": run_snapshots,
    "orbital3d": draw_orbital,
    "orbital_levels": draw_levels,
    "bands": draw_bands,
    "rashba": draw_rashba,
    "spin_texture": draw_spin_texture,
    "alignment": draw_alignment,
    "dos": draw_dos,
    "framework": draw_framework,
    "msd": draw_msd,
    "rdf": draw_rdf,
    "orientation": draw_orientation,
    "series": draw_series,
    "vdos": draw_vdos,
}


def make(key: str, runs: dict, values: dict, figure=None, size=(6.4, 4.8),
         preset: str | None = None, aspect: float | None = None):
    """
    Draw the analysis `key` as the window does: (figure, outcome).

    `figure` is drawn into when given, else a new one of `size` inches is
    made. It is laid out the way a panel lays it out once drawn, so a figure
    saved from it matches the one saved from the window.

    `preset` (see `plotters.style.PRESETS`: 'ACS single column', ...) draws
    it at the width of that journal column, text and lines scaled to it;
    `aspect` is then its height over its width (that of `size` by default).
    """
    if key not in FIGURES:
        raise KeyError(f"no figure called {key!r}; there is "
                       f"{', '.join(sorted(FIGURES))}")
    if preset is not None:
        from .plotters.style import preset_size
        size = preset_size(preset, aspect if aspect else size[1] / size[0])
    if figure is None:
        from matplotlib.figure import Figure
        figure = Figure(figsize=size)
    outcome = FIGURES[key](figure, runs, dict(values))
    if preset is not None:
        from .plotters.style import apply_preset
        apply_preset(figure, preset, size[1] / size[0])
    try:
        figure.set_layout_engine("tight")
    except AttributeError:              # matplotlib < 3.6
        figure.set_tight_layout(True)
    return figure, outcome
