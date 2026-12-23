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

import logging
import re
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


log = logging.getLogger(__name__)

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
    alat = _parse_alat(scf_out) if scf_out else None

    band_structure = read_bands(bands, fermi=fermi, alat=alat) if bands else None
    if band_structure is not None and alat is None:
        log.warning("qe.electronic: no 'scf_out' (or no alat in it), so the "
                    "k-axis stays in 2*pi/alat - not 1/A; Rashba and spin-"
                    "texture numbers need the scf output to be right")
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
        metadata={"code": "QE",
                  "k_units": "1/Angstrom" if alat is not None or bands is None
                             else "2pi/alat"},
    )


def read_bands(gnu, fermi=None, alat=None) -> BandStructure:
    """
    Parse a QE `bands.x` `*.dat.gnu` file into a BandStructure.

    The file is blank-line-separated blocks, one per band, each row a
    `k_distance  energy` pair; every block shares the same k-distance axis.

    bands.x writes k (the distances and the filband's k-vectors) in units of
    2*pi/alat. With `alat` (bohr, from the scf output) they are turned into
    1/Angstrom like every other code's; without it they are left as written.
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

    bs = BandStructure(
        k_points=np.zeros((n_k, 3)),              # filled from the filband below
        eigenvalues=eigenvalues,
        fermi_level=fermi,
        k_distances=k_distances,
        path_mask=np.ones(n_k, dtype=bool),       # every point is on the path
    )

    # The `.gnu` carries only k-path distances. The raw `bands.x` filband it was
    # made from (`X.dat`, drop the `.gnu`) carries the real (kx,ky,kz), and its
    # spin siblings `X.dat.1/.2/.3` carry <Sx>,<Sy>,<Sz> per band - what a 2D
    # spin texture needs. Attach them when they are there; a plain path without
    # them just keeps zero k-vectors and no projections.
    _attach_filband(bs, path)
    if alat:
        to_inverse_angstrom = 2 * np.pi / (alat * BOHR_IN_ANGSTROM)
        bs.k_distances = bs.k_distances * to_inverse_angstrom
        bs.k_points = np.asarray(bs.k_points, dtype=float) * to_inverse_angstrom
    return bs


BOHR_IN_ANGSTROM = 0.529177210903


def _parse_alat(scf_out) -> float | None:
    """The lattice parameter alat, in bohr, from a pw.x output."""
    match = re.search(r"lattice parameter \(alat\)\s*=\s*([0-9.]+)",
                      Path(scf_out).read_text(errors="ignore"))
    return float(match.group(1)) if match else None


def read_filband(path):
    """
    Parse a raw QE `bands.x` filband file (not the `.gnu`): a
    `&plot nbnd=.., nks=.. /` header, then per k-point a `kx ky kz` line
    followed by nbnd values wrapped across lines.

    Returns
    -------
    (kvecs, values) with kvecs shaped (Nk, 3) - the k-vectors in QE's 2*pi/alat
    Cartesian units - and values shaped (Nk, Nband). Used for the eigenvalues in
    the main file and for a spin component in each `.1/.2/.3` sibling.
    """
    lines = Path(path).read_text(errors="ignore").splitlines()
    header = re.search(r"nbnd\s*=\s*(\d+).*?nks\s*=\s*(\d+)", lines[0])
    if header is None:
        raise ValueError(f"{path} is not a QE filband file (no nbnd/nks header).")
    nbnd, nks = int(header.group(1)), int(header.group(2))

    nums = []
    for line in lines[1:]:
        for token in line.split():
            try:
                nums.append(float(token))           # 'nan' parses fine; junk -> nan
            except ValueError:
                nums.append(np.nan)

    per_k = 3 + nbnd
    need = nks * per_k
    if len(nums) < need:
        raise ValueError(f"{path}: expected {need} numbers, found {len(nums)}.")
    block = np.asarray(nums[:need]).reshape(nks, per_k)
    return block[:, :3], block[:, 3:]


def _attach_filband(bs, gnu_path: Path) -> None:
    """Fill real k-vectors and spin projections from a `.gnu`'s raw siblings."""
    if not gnu_path.name.endswith(".gnu"):
        return
    raw = gnu_path.with_name(gnu_path.name[:-4])     # 'X.dat.gnu' -> 'X.dat'
    n_k, n_b = bs.eigenvalues.shape[1], bs.eigenvalues.shape[2]

    if raw.exists():
        try:
            kvecs, _ = read_filband(raw)
            if kvecs.shape[0] == n_k:
                bs.k_points = kvecs
        except Exception:
            pass

    components = []
    for i in (1, 2, 3):
        sibling = raw.with_name(raw.name + f".{i}")
        if not sibling.exists():
            return
        try:
            _, values = read_filband(sibling)
        except Exception:
            return
        if values.shape != (n_k, n_b):
            return
        components.append(values)
    bs.spin_projections = np.stack(components, axis=-1)   # (Nk, Nband, 3)


def read_dos(dos) -> DensityOfStates:
    """
    Parse a QE `dos.x` `*dos.dat` file into a DOS.

    Unpolarised it is (E, DOS, integrated DOS); spin-polarised (nspin=2) it is
    (E, DOS up, DOS down, integrated DOS), and both channels are kept.
    """
    path = Path(dos)
    fermi = _fermi_from_header(path)
    data = np.atleast_2d(np.loadtxt(path, comments="#"))
    energies = data[:, 0]
    if data.shape[1] >= 4:
        total = data[:, 1:3].T                    # (2, N): up, down
    else:
        total = data[:, 1][None, :]               # (1, N)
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
