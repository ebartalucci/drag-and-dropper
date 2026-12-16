"""
Plotters.

They work off the core data structures, never off a file, so one plotter
serves every code the parsers support::

    plot_thermo    a quantity of an MD run against another, into a Figure
    plot_charges   the charges of a structure in 3D, as a page
    plot_orbital   where one molecular orbital sits, in 3D, as a page
    plot_levels    the orbital energies of a calculation, into a Figure
    plot_potential the planar-averaged electrostatic potential of one run
    plot_alignment two runs put on one energy scale, and the levels that follow
    plot_framework the octahedra of a framework: distortion, tilt, links
    plot_msd, plot_rdf, plot_orientation   how the atoms of a run move
    plot_vdos, plot_vacf  vibrational spectra of any number of runs, overlaid
    view_molecule  the general 3D view plot_charges and plot_orbital are uses of

They are imported when they are asked for rather than here, so that the ones
needing matplotlib do not make it a requirement of the ones that do not: the
3D viewer is HTML and needs nothing but numpy.
"""
import importlib

_WHERE = {
    "plot_thermo": "thermodynamics",
    "plot_charges": "charges",
    "plot_orbital": "orbitals",
    "plot_levels": "orbitals",
    "view_molecule": "molecule3d",
    "molecule_html": "molecule3d",
    "plot_bandstructure": "bandstructure",
    "build_bandstructure_figure": "bandstructure",
    "overlay_rashba_fit": "bandstructure",
    "plot_dos": "dos",
    "build_dos_figure": "dos",
    "build_spin_texture_figure": "spin_texture",
    "plot_alignment": "alignment",
    "build_alignment_figure": "alignment",
    "plot_potential": "alignment",
    "build_potential_figure": "alignment",
    "plot_framework": "framework",
    "plot_msd": "dynamics",
    "plot_rdf": "dynamics",
    "plot_orientation": "dynamics",
    "plot_vdos": "vibrations",
    "plot_vacf": "vibrations",
}

__all__ = sorted(_WHERE)


def __getattr__(name: str):
    """A plotter, imported from its module the first time it is asked for."""
    if name not in _WHERE:
        raise AttributeError(f"d2d.plotters has no {name!r}")
    return getattr(importlib.import_module(f".{_WHERE[name]}", __name__), name)


def __dir__():
    return __all__
