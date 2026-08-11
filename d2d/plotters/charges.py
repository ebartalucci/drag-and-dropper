"""
Plotter: charges

The charges of a system in 3D, atom by atom: red where the charge is negative,
blue where it is positive, in a page a browser opens::

    plot_charges(structure)                                  # already parsed
    plot_charges({"mol2": "ligand.mol2"}, "mol2")            # a file to read
    plot_charges({"acf": "ACF.dat", "topology": "system.pdb"}, "bader")
    plot_charges(structure, output_file="charges.html")

Whatever the charges came from, the call is the same: the parsing layer hands
over a Structure and the charges are one of its per-atom arrays. `charge` says
which array when a structure carries several - a Bader analysis has both the
electrons in each volume and, once the valences are known, the net charge -
and by default the net charge is preferred over the electron count.

Everything else is the general 3D viewer in molecule3d.py, which this calls
with the defaults a charge wants; any other per-atom quantity is that viewer
called with the name of the quantity.
"""
from __future__ import annotations

import numpy as np

from ..core.elements import atomic_number
from ..core.structure import Structure
from .molecule3d import structure_of, view_molecule

# Per-atom arrays that hold a charge, best first: a net charge before the
# electron count a Bader analysis gives, which is not one.
CHARGES = (
    "charge",
    "resp_charge",
    "mulliken_charge",
    "hirshfeld_charge",
    "partial_charge",
    "bader_charge",
)

# What a charge is called in the legend, when its name does not say it.
LABELS = {
    "charge": "charge (e)",
    "bader_charge": "electrons in the Bader volume (e)",
}

# Arrays holding a number of electrons rather than a charge: subtracting them
# from the protons of the atom is what makes them one.
ELECTRONS = ("bader_charge", "n_electrons", "electrons", "population")

# What `protons` takes to mean 'every proton the atom has'.
ALL_ELECTRON = ("z", "full", "all", "all-electron", "atomic number")


def plot_charges(
    data=None,
    software: str | None = None,
    charge: str = "auto",
    *,
    protons=None,
    frame: int = 0,
    colormap: str = "bwr_r",
    label: str | None = None,
    output_file=None,
    show=None,
    parse_options: dict | None = None,
    **options,
):
    """
    Show the charges of a structure in 3D.

    Parameters
    ----------
    data
        Either a Structure or a Trajectory that is already parsed, or the
        {role: path} mapping to parse, in which case `software` says what
        wrote it.
    software
        What wrote the files, 'bader', 'mol2', 'pdb', 'cp2k', ... Needed only
        when `data` is a mapping of files.
    charge
        Which per-atom array holds the charge. 'auto' (default) takes the
        first of `CHARGES` the structure has, so a net charge when there is
        one and the Bader electron count otherwise; any other name is used as
        it is given.
    protons
        Turn an electron count into a charge, by taking it off the positive
        charge of the atom: 'Z' for every proton it has (an all-electron
        calculation), ``{"C": 4, "H": 1}`` for the valence a pseudopotential
        holds, or one number for every atom. Left as None, an electron count
        is plotted as the count it is, and said to be one in the legend.
    frame
        Which frame to draw, when `data` is a run of several.
    colormap
        Red for negative and blue for positive by default ('bwr_r'), the way
        an electrostatic potential is usually drawn; 'bwr' turns it round, and
        any other map of `molecule3d.COLORMAPS` works as well.
    label
        What the colour scale is called; taken from the name of the charge by
        default.
    output_file
        Where to write the page ('.html'). None shows it in a browser.
    show
        Open a browser on the page; by default only when nothing is written.
    parse_options
        Options for the parsing layer, when `data` is a mapping of files:
        ``{"valence": {"C": 4, "H": 1}}`` for a Bader analysis, whose net
        charges need the valences the pseudopotentials used, or
        ``{"convert_units": False}``.
    **options
        Anything `molecule3d.view_molecule` takes: `size_by`, `style`,
        `vmin`/`vmax`, `center`, `bonds`, `show_cell`, `javascript`, ...

    Returns
    -------
    The HTML of the page, which is what the window shows in place.
    """
    structure = structure_of(data, software, **(parse_options or {}))
    name = _charge_array(structure, charge, frame)

    quantity, called = name, LABELS.get(name, name)
    if protons is not None:
        one = structure if isinstance(structure, Structure) else structure[frame]
        if not is_electron_count(name):
            raise ValueError(
                f"{name!r} is a charge already; the protons are only put back "
                f"on an electron count ({', '.join(ELECTRONS)})"
            )
        quantity = net_charges(one, protons, name)
        called = LABELS["charge"]

        # 'size by the charge' means the charge just worked out, which is in
        # no array of the structure for the viewer to look up
        if is_charge(options.get("size_by")) and not one.has(options["size_by"]):
            options["size_by"] = quantity

    return view_molecule(
        structure,
        quantity,
        frame=frame,
        colormap=colormap,
        label=label or called,
        unit="e",
        output_file=output_file,
        show=show,
        **options,
    )


def net_charges(structure, protons, electrons: str = "auto") -> np.ndarray:
    """
    The net charge of every atom: its protons, less the electrons counted.

    A Bader analysis counts the electrons in the volume around each atom and
    nothing else; the charge is what is left once the positive side is put
    back, which the file cannot know. `protons` is that side:

        'Z'                   every proton the atom has, for an all-electron
                              calculation - taken from the periodic table, so
                              nothing has to be written out
        {'C': 4, 'H': 1}      the valence each pseudopotential holds, which is
                              what a plane-wave calculation leaves to Bader
        16                    the same number for every atom

    Parameters
    ----------
    structure
        A Structure with the electron counts and the species they belong to.
    protons
        As above.
    electrons
        Which array holds the electron count; the first of `ELECTRONS` the
        structure has by default.

    Returns
    -------
    (N,) array of net charges in e, positive where electrons are missing.
    """
    name = _electron_array(structure, electrons)
    counted = np.asarray(structure.get(name), dtype=float)
    return _protons_of(structure, protons) - counted


def is_charge(name) -> bool:
    """
    Whether a per-atom quantity is a charge, and so drawn as one.

    What decides, wherever something is given a quantity and has to choose
    between this plotter and the general 3D view: a name this module knows, or
    one a code made up that says charge anyway ('ddec_charge').
    """
    return bool(name) and (name in CHARGES or "charge" in str(name).lower())


def protons_from_text(text: str):
    """
    What `protons` means, written as a field or a command line takes it::

        ''             -> None            nothing to put back
        'Z'            -> 'Z'             every proton the atom has
        '6'            -> 6.0             the same for every atom
        'C=4 H=1 S=6'  -> {'C': 4.0, ...} the valence of each pseudopotential

    Raises ValueError on anything else, saying what the three forms are, since
    this is what someone typed.
    """
    text = (text or "").strip().replace(",", " ")
    if not text:
        return None
    if text.lower() in ALL_ELECTRON:
        return "Z"

    try:
        return float(text)
    except ValueError:
        pass

    protons = {}
    for item in text.split():
        species, sep, count = item.partition("=")
        try:
            if not sep:
                raise ValueError
            protons[species.strip()] = float(count)
        except ValueError:
            raise ValueError(
                f"the protons are 'Z' for the whole atom, one number for "
                f"every atom, or one per species like 'C=4 H=1'; "
                f"{item!r} is none of those"
            ) from None
    return protons


def is_electron_count(name) -> bool:
    """
    Whether an array counts electrons, so that protons turn it into a charge.

    What decides whether asking for the protons means anything: 'bader_charge'
    is a count however it is named, 'charge' is already a charge.
    """
    text = str(name or "").lower()
    return text in ELECTRONS or "electron" in text


def _protons_of(structure, protons) -> np.ndarray:
    """The positive charge of every atom, from what the caller said it is."""
    if isinstance(protons, (int, float)):
        return np.full(structure.n_atoms, float(protons))

    names = structure.species or structure.labels
    if not names:
        raise ValueError(
            "the protons can only be counted once the atoms are named: give "
            "the Bader analysis the structure file it was run on"
        )

    if isinstance(protons, str):
        if protons.strip().lower() not in ALL_ELECTRON:
            raise ValueError(
                f"protons is 'Z' for every proton of the atom, a number per "
                f"species like {{'C': 4}}, or one number for all; got "
                f"{protons!r}"
            )
        found = [atomic_number(name) for name in names]
        unknown = sorted({name for name, z in zip(names, found) if z is None})
        if unknown:
            raise LookupError(
                f"these are not elements, so their protons cannot be counted: "
                f"{', '.join(unknown)}; give a number per species instead"
            )
        return np.array(found, dtype=float)

    missing = sorted({name for name in names if name not in protons})
    if missing:
        raise LookupError(
            f"no proton count given for {', '.join(missing)}, which this "
            f"structure holds; it must name every species: "
            f"{', '.join(sorted(protons))} given"
        )
    return np.array([float(protons[name]) for name in names])


def _electron_array(structure, electrons: str) -> str:
    """Which array holds the electron count, complaining when none does."""
    if electrons.strip().lower() != "auto":
        if structure.get(electrons) is None:
            raise KeyError(
                f"this structure holds no {electrons!r}; it holds: "
                f"{', '.join(structure.available())}"
            )
        return electrons

    for name in ELECTRONS:
        if structure.has(name):
            return name
    raise KeyError(
        "this structure holds no electron count to turn into a charge; it "
        f"holds: {', '.join(structure.available())}"
    )


def _charge_array(structure, charge: str, frame: int) -> str:
    """
    The name of the array holding the charges, complaining when there is none.

    'auto' looks for the ones a charge is usually called, so that the same
    call works on a .mol2, on a Bader analysis and on whatever a code prints
    under its own name; anything else is taken as given.
    """
    if charge.strip().lower() != "auto":
        return charge

    one = structure if isinstance(structure, Structure) else structure[frame]
    for name in CHARGES:
        if one.has(name):
            return name

    raise KeyError(
        "this structure holds no charge to plot; it holds: "
        f"{', '.join(one.available())}. A Bader analysis needs its ACF.dat, a "
        "mol2 its charge column; name the array with charge='...' when a code "
        "calls it something else."
    )
