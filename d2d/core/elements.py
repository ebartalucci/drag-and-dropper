"""
Core component:
Elements

Author: Ettore Bartalucci, Evan Vasey, Alice Piantavigna
Affiliation: EPFL Lausanne

Description:
The chemical symbols and their masses, and the one thing every structure parser needs: turning
whatever a file calls an atom ('PB', 'Hnn', 'CA', 'C.ar', 'O1') into a chemical
symbol.

Formats disagree on how much they tell you. A .pdb has an element column, but
it is often left blank; a .mol2 gives a force-field atom type; a LAMMPS .dcd
gives nothing at all. So the symbol is taken from the file when the file says
it, and guessed from the atom name only when it does not.
"""
from __future__ import annotations


SYMBOLS = (
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)

# Standard atomic weights (IUPAC, conventional values), in the order of SYMBOLS;
# for an element with no stable isotope, the mass number of its longest-lived one.
MASSES = (
    1.008, 4.0026, 6.94, 9.0122, 10.81, 12.011, 14.007, 15.999, 18.998, 20.180,
    22.990, 24.305, 26.982, 28.085, 30.974, 32.06, 35.45, 39.948, 39.098, 40.078,
    44.956, 47.867, 50.942, 51.996, 54.938, 55.845, 58.933, 58.693, 63.546, 65.38,
    69.723, 72.630, 74.922, 78.971, 79.904, 83.798, 85.468, 87.62, 88.906, 91.224,
    92.906, 95.95, 98.0, 101.07, 102.91, 106.42, 107.87, 112.41, 114.82, 118.71,
    121.76, 127.60, 126.90, 131.29, 132.91, 137.33, 138.91, 140.12, 140.91, 144.24,
    145.0, 150.36, 151.96, 157.25, 158.93, 162.50, 164.93, 167.26, 168.93, 173.05,
    174.97, 178.49, 180.95, 183.84, 186.21, 190.23, 192.22, 195.08, 196.97, 200.59,
    204.38, 207.2, 208.98, 209.0, 210.0, 222.0, 223.0, 226.0, 227.0, 232.04,
    231.04, 238.03, 237.0, 244.0, 243.0, 247.0, 247.0, 251.0, 252.0, 257.0,
    258.0, 259.0, 266.0, 267.0, 268.0, 269.0, 270.0, 269.0, 278.0, 281.0,
    282.0, 285.0, 286.0, 289.0, 290.0, 293.0, 294.0, 294.0,
)

# lowercase symbol -> symbol, so 'PB', 'pb' and 'Pb' all come back as 'Pb'
_BY_LOWER = {name.lower(): name for name in SYMBOLS}

# symbol -> atomic number, which is its place in the table above
_NUMBERS = {name: index + 1 for index, name in enumerate(SYMBOLS)}

# Names a code may write for something that is not a chemical element.
_NOT_ELEMENTS = {"x", "xx", "du", "dummy", "lp", "tv", "m", "mw", "d"}


def symbol(name: str | None) -> str | None:
    """
    `name` as a chemical symbol, whatever its case; None if it is not one.

        symbol('PB') -> 'Pb',  symbol('c') -> 'C',  symbol('Hnn') -> None
    """
    if not name:
        return None
    return _BY_LOWER.get(name.strip().lower())


def atomic_number(name: str | None) -> int | None:
    """
    How many protons an atom has, None when its name is not an element.

    Takes whatever a file calls the atom, as `guess_symbol` does, so a Bader
    analysis of an all-electron calculation can be turned into charges without
    anyone having to write the periodic table out:

        atomic_number('S') -> 16,  atomic_number('CL1') -> 17
    """
    return _NUMBERS.get(symbol(name) or guess_symbol(name) or "")


def guess_symbol(name: str | None) -> str | None:
    """
    The chemical symbol an atom name most likely stands for, None if none does.

    Tried in turn: the name itself ('PB' -> 'Pb'), the part before a '.' or a
    '_' as force fields write it ('C.ar' -> 'C'), then its first two letters
    ('CL1' -> 'Cl'), then its first one ('Hnn' -> 'H').

    Names are ambiguous by construction: 'HG' is mercury in one file and a
    gamma hydrogen in the next, and nothing in the name settles it. Whatever a
    file states explicitly is therefore always to be preferred over this.
    """
    if not name:
        return None

    text = "".join(c for c in name.strip() if c.isalpha() or c in "._")
    if not text or text.split(".")[0].split("_")[0].lower() in _NOT_ELEMENTS:
        return None

    letters = text.split(".")[0].split("_")[0]
    for candidate in (text, letters, letters[:2], letters[:1]):
        found = symbol(candidate)
        if found is not None:
            return found
    return None


def symbol_of(number: int | None) -> str | None:
    """
    The chemical symbol of an atomic number, None when there is no such
    element; the counterpart of `atomic_number`, for the formats that give the
    proton count rather than a name (a Gaussian cube, a VASP POTCAR):

        symbol_of(82) -> 'Pb',  symbol_of(0) -> None
    """
    if number is None:
        return None
    index = int(number) - 1
    return SYMBOLS[index] if 0 <= index < len(SYMBOLS) else None


def atomic_mass(name: str | None) -> float | None:
    """
    The standard atomic weight of an atom, in g/mol (Dalton); None when its
    name is not an element. Takes whatever a file calls the atom, as
    `atomic_number` does:

        atomic_mass('Pb') -> 207.2,  atomic_mass('HN1') -> 1.008
    """
    number = atomic_number(name)
    return MASSES[number - 1] if number else None
