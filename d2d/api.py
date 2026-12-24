"""
The front door: what other projects may import from d2d.

Everything listed here is a promise. It keeps its name and its call even when
the module behind it is moved, split or renamed; anything not listed here is
d2d's own business and may change without notice::

    from d2d.api import parse, framework_descriptors, rdf, Trajectory

    run = parse("cp2k", "trajectory", {"pos": "npt-pos-1.xyz", "cell": "npt-1.cell"})
    found = framework_descriptors(run)

Each name is imported when it is first used, not when this module is, so
`import d2d.api` costs nothing and a name whose optional dependency is
missing (matplotlib for the plotters, ASE for `parse("ase", ...)`) fails only
when that name is asked for.

The objects are the very ones the modules hold, not copies: going through
here changes no result, only where it is imported from.
"""
from __future__ import annotations

import importlib

# public name -> (module, name in that module)
_EXPORTS = {
    # core data structures
    "Structure": ("d2d.core.structure", "Structure"),
    "Trajectory": ("d2d.core.trajectory", "Trajectory"),
    "ElectronicStructure": ("d2d.core.electronic", "ElectronicStructure"),
    "BandStructure": ("d2d.core.electronic", "BandStructure"),
    "Thermodynamics": ("d2d.core.thermodynamics", "Thermodynamics"),

    # reading
    "parse": ("d2d.parsers", "parse"),
    "available": ("d2d.parsers", "available"),
    "file_roles": ("d2d.parsers", "file_roles"),
    "detect": ("d2d.workflows.detect", "detect"),
    "detect_one": ("d2d.workflows.detect", "detect_one"),
    "load_electronic": ("d2d.workflows.detect", "load_electronic"),
    "read_vasp_bands": ("d2d.parsers.vasp", "read_bands"),

    # writing
    "save": ("d2d.writers", "save"),
    "write_xyz": ("d2d.writers", "write_xyz"),
    "write_pdb": ("d2d.writers", "write_pdb"),
    "write_mace": ("d2d.writers.mlff", "write_mace"),
    "write_deepmd": ("d2d.writers.mlff", "write_deepmd"),

    # the inorganic framework: octahedra, tilts, chirality transfer
    "framework_descriptors": ("d2d.analysers.octahedra", "framework_descriptors"),
    "FrameworkDescriptors": ("d2d.analysers.octahedra", "FrameworkDescriptors"),
    "QUANTITIES": ("d2d.analysers.octahedra", "QUANTITIES"),
    "FRAME_QUANTITIES": ("d2d.analysers.octahedra", "FRAME_QUANTITIES"),
    "METALS": ("d2d.analysers.polyhedra", "METALS"),
    "HALIDES": ("d2d.analysers.polyhedra", "HALIDES"),
    "DEFAULT_CUTOFF": ("d2d.analysers.polyhedra", "DEFAULT_CUTOFF"),
    "symbols": ("d2d.analysers.polyhedra", "_symbols"),

    # dynamics and equilibration
    "rdf": ("d2d.analysers.dynamics", "rdf"),
    "equilibration": ("d2d.analysers.equilibration", "equilibration"),
    "check_equilibration": ("d2d.workflows", "check_equilibration"),

    # electronic structure
    "band_edges": ("d2d.analysers.band_edges", "band_edges"),
    "rashba_split": ("d2d.analysers.rashba", "rashba_split"),
    "find_rashba": ("d2d.analysers.rashba", "find_rashba"),
    "spin_texture": ("d2d.analysers.spin_texture", "spin_texture"),

    # figures (need matplotlib; molecule_html needs nothing)
    "build_bandstructure_figure": ("d2d.plotters", "build_bandstructure_figure"),
    "build_dos_figure": ("d2d.plotters", "build_dos_figure"),
    "plot_thermo": ("d2d.plotters", "plot_thermo"),
    "plot_framework": ("d2d.plotters.framework", "plot_framework"),
    "molecule_html": ("d2d.plotters", "molecule_html"),
    "PLOT_STYLE": ("d2d.plotters.style", "PLOT_STYLE"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    try:
        module, attribute = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"d2d.api has no {name!r}; it offers "
                             f"{', '.join(__all__)}") from None
    value = getattr(importlib.import_module(module), attribute)
    globals()[name] = value              # the next lookup is a plain one
    return value


def __dir__():
    return __all__
