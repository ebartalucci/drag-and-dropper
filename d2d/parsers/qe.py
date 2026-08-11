"""
Quantum ESPRESSO readers for the electronic core data structures.

Band structure comes from the gnuplot-ready `bands.x` output (`*.dat.gnu`: one
blank-line-separated block per band, each row a `k-distance  energy(eV)` pair),
and the density of states from `dos.x`'s `*dos.dat` (`E(eV)  DOS  integrated`,
with the Fermi energy in the header). Neither needs the cell: `bands.x` already
prints the k-path distance, and both are already in eV.

    parse("qe", "electronic", {"bands": "run.dat.gnu", "dos": "run.dos.dat"})

High-symmetry labels are not in these files; they are left empty for now (a
software-aware k-path labeller is planned separately).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from d2d.core.electronic import (
    BandStructure,
    DensityOfStates,
    ElectronicStructure,
    SpinType,
)

FILES = {
    "electronic": {
        "bands": ("*.dat.gnu", "*bands.dat.gnu"),
        "dos": ("*dos.dat", "*.dos.dat"),
        "scf_out": ("*.scf.out", "*scf.out"),
    },
}


def electronic(bands=None, dos=None, scf_out=None, *, convert_units: bool = True):
    """
    A QE run's electronic structure: its band structure and/or density of
    states, whichever files are given, in one ElectronicStructure. This is what
    `parse("qe", "electronic", ...)` calls and what the GUI's band-structure and
    DOS analyses draw.

    `convert_units` is accepted for a uniform parser signature; QE's `bands.x`
    and `dos.x` already write eV, so there is nothing to convert.
    """
    if bands is None and dos is None:
        raise ValueError("qe.electronic needs a 'bands' and/or a 'dos' file.")

    fermi = _parse_fermi(scf_out) if scf_out else None
    spin_type = _parse_spin_type(scf_out) if scf_out else None

    band_structure = read_bands(bands, fermi=fermi) if bands else None
    density = read_dos(dos) if dos else None
    if density is not None and fermi is None:
        fermi = density.fermi_energy

    return ElectronicStructure(
        structure=None,                # geometry not read from these files
        energy=None,
        band_structure=band_structure,
        dos=density,
        fermi_level=fermi,
        spin_type=spin_type,
        metadata={"code": "QE"},
    )


def read_bands(gnu, fermi=None) -> BandStructure:
    """
    Parse a QE `bands.x` `*.dat.gnu` file into a BandStructure.

    The file is blank-line-separated blocks, one per band, each row a
    `k_distance  energy` pair; every block shares the same k-distance axis.
    """
    path = Path(gnu)
    blocks, current = [], []
    for line in path.read_text().splitlines():
        if line.strip():
            k, e = line.split()[:2]
            current.append((float(k), float(e)))
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    if not blocks:
        raise ValueError(f"No band data found in {path}.")

    per_band = np.array(blocks, dtype=float)      # (Nband, Nk, 2)
    k_distances = per_band[0, :, 0]               # shared k-axis
    eigenvalues = per_band[:, :, 1].T[None, :, :]  # (1, Nk, Nband)
    n_k = eigenvalues.shape[1]

    return BandStructure(
        k_points=np.zeros((n_k, 3)),              # crystal coords not in .gnu
        eigenvalues=eigenvalues,
        fermi_level=fermi,
        k_distances=k_distances,
        path_mask=np.ones(n_k, dtype=bool),       # every point is on the path
    )


def read_dos(dos) -> DensityOfStates:
    """Parse a QE `dos.x` `*dos.dat` file (E, DOS, integrated DOS) into a DOS."""
    path = Path(dos)
    fermi = _fermi_from_header(path)
    data = np.loadtxt(path, comments="#")
    energies = data[:, 0]
    total = data[:, 1][None, :]                   # (1, N)
    return DensityOfStates(
        energies=energies, total=total, projected={}, fermi_energy=fermi,
    )


def _fermi_from_header(path: Path) -> float | None:
    """The Fermi energy dos.x writes in the first line ('... EFermi = X eV')."""
    with path.open() as handle:
        header = handle.readline()
    if "EFermi" in header:
        after = header.split("EFermi")[1].lstrip(" =")
        try:
            return float(after.split()[0])
        except (ValueError, IndexError):
            return None
    return None


def _parse_fermi(scf_out) -> float | None:
    """The Fermi level from an scf/nscf output, however QE happened to word it."""
    text = Path(scf_out).read_text()
    for line in reversed(text.splitlines()):
        if "the Fermi energy is" in line:
            return float(line.split("is")[1].split()[0])
        if "highest occupied, lowest unoccupied" in line:
            return float(line.split(":")[1].split()[0])
        if "highest occupied level" in line:
            return float(line.split(":")[1].split()[0])
    return None


def _parse_spin_type(scf_out) -> SpinType | None:
    text = Path(scf_out).read_text().lower()
    if "spin-orbit" in text or "noncollinear" in text or "non-collinear" in text:
        return SpinType.NONCOLLINEAR
    if "nspin" in text and "= 2" in text.replace("=2", "= 2"):
        return SpinType.SPINPOLARIZED
    return None
