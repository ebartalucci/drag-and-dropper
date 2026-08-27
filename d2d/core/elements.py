"""
Core component:
Elements

Author: Ettore Bartalucci, Evan Vasey
Affiliation: EPFL Lausanne

Description:
The chemical symbols, and the one thing every structure parser needs: turning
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
