"""
CP2K readers for the electronic core data structures - band structure from a
`.bs` file and (projected) density of states from `.pdos` files - so a CP2K run
plots through the same GUI analyses as VASP and QE, without the aim2dat
dependency the original scripts used.

    parse("cp2k", "electronic", {"bands": "run.bs", "out": "run.out"})
    parse("cp2k", "electronic", {"pdos": "run/pdos"})   # a folder of .pdos
    parse("cp2k", "electronic", {"hartree": "run-v_hartree-1_0.cube"})

The `.bs` file gives fractional k-points only, so the k-path distances need the
cell: it is read from the CP2K `.out` automatically (the `CELL| Vector` lines),
or passed in as `cell=`. The `.pdos` files are discrete KS eigenvalues with
per-orbital projections; they are stored as-is (Fermi-referenced, in eV) and
Gaussian-smeared at plot time - the smearing after Juan Garcia's CP2K
get-smearing-pdos.py, kept in d2d.analysers.dos.

The `hartree` file is the electrostatic potential cube CP2K writes when asked
for V_HARTREE_CUBE; it is read by `parsers.cube` into the planar average that
`analysers.alignment` lines two calculations up with.

`organize_pdos(run_dir)` gathers a run's scattered `.pdos` files into a single
`<run_dir>/pdos/` folder, which is what `read_pdos` then reads.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np

from . import cube
from ..core.electronic import (
    BandStructure,
    DensityOfStates,
    ElectronicStructure,
    SpinType,
)

HARTREE_TO_EV = 27.211386245988


# --------------------------------------------------------------- band structure


def read_band_structure(bs, out=None, cell=None) -> BandStructure:
    """
    Parse a CP2K `.bs` file into a BandStructure.

    The file is a run of "Set" blocks; each declares its special points (the
    high-symmetry labels) and then, per k-point, a `band / energy[eV] /
    occupation` table. `cell` (3x3, Angstrom, rows = a/b/c) fixes the physical
    k-path spacing; if omitted it is read from `out` (the CP2K `.out`), and if
    that is unavailable the spacing falls back to fractional distance.
    """
    path = Path(bs)
    kpoints, weights, labels = [], [], {}
    spins: dict[int, list] = {}
    specials: list[tuple[np.ndarray, str]] = []
    current_spin, current = None, None

    for line in path.read_text().splitlines():
        s = line.strip()
        if s.startswith("# Set"):
            specials = []
        elif s.startswith("# ") and "Special point" in s:
            nums = _floats(s)
            specials.append((np.array(nums[-3:]), _greek(s.split()[-1])))
        elif s.startswith("#") and "Point" in s and "Spin" in s:
            nums = _floats(s)
            coords = np.array(nums[-4:-1])
            current_spin = int(re.search(r"Spin\s+(\d+)", s).group(1))
            current = []
            spins.setdefault(current_spin, []).append(current)
            if current_spin == 1:                     # index k-points once
                idx = len(kpoints)
                kpoints.append(coords)
                weights.append(nums[-1])
                for sc, lbl in specials:
                    if np.allclose(sc, coords, atol=1e-6):
                        labels[idx] = lbl
        elif s.startswith("#"):
            continue                                  # a "# Band Energy ..." header
        elif s and current is not None:
            current.append(float(s.split()[1]))       # band index, ENERGY, occ

    if not kpoints:
        raise ValueError(f"No band k-points found in {path}.")

    n_spin = max(spins)
    eigenvalues = np.array([spins[sp] for sp in sorted(spins)])   # (Nspin, Nk, Nb)
    bstruct = BandStructure(
        k_points=np.array(kpoints),
        eigenvalues=eigenvalues,
        weights=np.array(weights),
        k_labels=labels,
    )

    if cell is None and out is not None:
        cell = _parse_cell_from_out(out)
    recip = _reciprocal(cell) if cell is not None else _reciprocal(np.eye(3))
    mask = bstruct.build_kpath(recip)
    bstruct.build_label_positions(labels, mask, bstruct.k_distances)
    # the path returning to a point makes "Γ|Γ" - show it once
    bstruct.tick_labels = [_collapse(t) for t in bstruct.tick_labels]
    return bstruct


# CP2K spells the high-symmetry points out; show the Greek ones as symbols.
_GREEK = {"GAMMA": "Γ", "G": "Γ", "DELTA": "Δ", "SIGMA": "Σ", "LAMBDA": "Λ"}


def _greek(label: str) -> str:
    return _GREEK.get(label.upper(), label)


def _collapse(tick: str) -> str:
    """Merge repeats in a '|'-joined tick label: 'Γ|Γ' -> 'Γ', 'X|Y' stays."""
    parts = tick.split("|")
    out: list[str] = []
    for p in parts:
        if not out or out[-1] != p:
            out.append(p)
    return "|".join(out)


def _parse_cell_from_out(out) -> np.ndarray | None:
    """The 3x3 cell (Angstrom, rows a/b/c) from a CP2K `.out` 'CELL| Vector' block."""
    vecs = []
    for line in Path(out).read_text().splitlines():
        if "CELL| Vector" in line and "[angstrom]" in line:
            vecs.append(_floats(line)[:3])
            if len(vecs) == 3:
                return np.array(vecs)
    return None


def _reciprocal(cell: np.ndarray) -> np.ndarray:
    """Reciprocal lattice (rows b1/b2/b3) from a real cell (rows a1/a2/a3)."""
    return 2 * np.pi * np.linalg.inv(cell).T


def _floats(text: str) -> list[float]:
    return [float(x) for x in re.findall(r"-?\d+\.\d+", text)]


# ------------------------------------------------------------ density of states


def read_pdos(pdos) -> DensityOfStates:
    """
    Parse CP2K `.pdos` files into a DensityOfStates with per-source projections.

    `pdos` is one `.pdos` file, or a folder holding several (its `pdos/`
    subfolder is used when the folder itself has none). A run writes one file
    per projection it was asked for, and all of them are read: each contributes
    one source keyed by its header - an element ('H', 'Pb'), a single atom
    ('H1') or a fragment ('list1') - with its orbital columns kept. Per-atom
    files are dropped when per-element files are present, so a total never
    double-counts, and so is every print but the last when a run printed its
    PDOS at several steps.

    A spin-polarised run writes an ALPHA and a BETA file per projection, whose
    eigenvalues differ; the two go into the two spin channels of one source, on
    a shared energy axis holding both sets (a channel simply weighs the other's
    eigenvalues zero, which smears to exactly the same curve).
    """
    files = _pdos_files(pdos)
    if not files:
        raise ValueError(f"No .pdos files found at {pdos}.")

    parsed = [_parse_pdos_file(f) for f in files]
    parsed = _latest_prints(parsed)
    labels = {p["label"] for p in parsed}
    has_element = any(_is_pure_element(lbl) for lbl in labels)
    kept = [p for p in parsed if not (has_element and _is_per_atom(p["label"]))]

    energies, blocks = _energy_axis(kept)
    n_spin = max((p["spin"] for p in kept), default=0) + 1
    fermi = kept[0]["fermi"]

    projected: dict = {}
    for p, (start, stop) in zip(kept, blocks):
        source = projected.setdefault(p["label"], {})
        for orb, vals in p["orbitals"].items():
            weights = source.get(orb)
            if weights is None:
                weights = source[orb] = np.zeros((n_spin, energies.size))
            weights[p["spin"], start:stop] += vals

    total = _total_of(projected)
    return DensityOfStates(
        energies=energies, total=total, projected=projected, fermi_energy=fermi,
    )


def _latest_prints(parsed: list[dict]) -> list[dict]:
    """
    One file per projection and spin: the last step a run printed it at.

    CP2K numbers its PDOS prints, so a geometry optimisation asked for one every
    step leaves '...-k1-1.pdos', '...-k1-2.pdos' beside each other. They are the
    same projection at different geometries, not two projections, and the one
    that describes the run as it ended is the last.
    """
    latest: dict[tuple[str, int], dict] = {}
    for p in parsed:
        key = (p["label"], p["spin"])
        if key not in latest or p["step"] >= latest[key]["step"]:
            latest[key] = p
    return list(latest.values())


def _energy_axis(parsed: list[dict]) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """
    The energy axis every source is laid out on, and each file's slice of it,
    in the order the files came.

    Files sharing eigenvalues - the usual case, every projection of one
    spin-restricted run - share one block, so the axis is just those
    eigenvalues. Files that do not (the two spin channels) get a block each.
    """
    axis: list[np.ndarray] = []
    starts: dict[bytes, int] = {}
    blocks: list[tuple[int, int]] = []
    offset = 0
    for p in parsed:
        energies = p["energies"]
        key = energies.tobytes()
        if key not in starts:
            starts[key] = offset
            axis.append(energies)
            offset += energies.size
        start = starts[key]
        blocks.append((start, start + energies.size))
    return np.concatenate(axis) if axis else np.empty(0), blocks


def _total_of(projected: dict) -> np.ndarray:
    """Sum every non-fragment source's orbitals - the plain total DOS weights."""
    total = None
    for label, orbitals in projected.items():
        if _is_fragment_label(label):
            continue
        summed = sum(orbitals.values())
        total = summed if total is None else total + summed
    if total is None:                                 # only fragments present
        for orbitals in projected.values():
            summed = sum(orbitals.values())
            total = summed if total is None else total + summed
    return total


def _parse_pdos_file(path: Path) -> dict:
    """
    One `.pdos` file -> what it projects on and what it holds.

    Keys: 'label' (the source), 'spin' (0, or 1 for a BETA file), 'step' (the
    print it comes from), 'fermi' (eV), 'energies' (eV) and 'orbitals'
    ({column: weights}). Columns of the same name are summed - a basis with
    several shells of one angular momentum prints them under one heading, and
    where it does not they still belong to the same orbital.
    """
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    header, columns = lines[0], lines[1]
    if not header.lstrip().startswith("#"):
        raise ValueError(f"{path} does not start with a CP2K .pdos header.")

    fermi = re.search(r"E\(Fermi\)\s*=\s*(-?\d+\.?\d*)", header)
    if fermi is None:
        raise ValueError(f"{path} names no Fermi energy in its header.")
    step = re.search(r"iteration step i\s*=\s*(\d+)", header)
    names = columns.split()[5:]                       # after '# MO Eigenvalue [a.u.] Occupation'

    data = np.array([row.split() for row in lines[2:]
                     if not row.lstrip().startswith("#")], dtype=float)
    if data.shape[1] != 3 + len(names):
        raise ValueError(
            f"{path} heads {len(names)} orbital columns but its rows hold "
            f"{max(data.shape[1] - 3, 0)}."
        )

    weights: dict[str, np.ndarray] = {}
    for i, orb in enumerate(names):
        column = data[:, 3 + i]
        weights[orb] = weights[orb] + column if orb in weights else column

    return {
        "label": _label_from_header(header),
        "spin": _spin_of(path),
        "step": int(step.group(1)) if step else 0,
        "fermi": float(fermi.group(1)) * HARTREE_TO_EV,
        "energies": data[:, 1] * HARTREE_TO_EV,
        "orbitals": weights,
    }


def _label_from_header(header: str) -> str:
    """The projection source a `.pdos` header names: 'H', 'H1', or 'list1'."""
    kind = re.search(r"for atomic kind (\S+)", header)
    if kind:
        return kind.group(1).rstrip(",")     # some versions punctuate the kind
    frag = re.search(r"for list (\d+)", header)
    if frag:
        return f"list{frag.group(1)}"
    return "unknown"


def _spin_of(path: Path) -> int:
    """
    Which spin channel a file is: 0 for a restricted run or its ALPHA file, 1
    for its BETA one. Only the file name says so; both headers read alike.
    """
    return 1 if re.search(r"(^|[-_])BETA[-_]", path.name, re.IGNORECASE) else 0


def _pdos_files(pdos) -> list[Path]:
    """
    The `.pdos` files a source resolves to.

    Given one `.pdos` file, every `.pdos` beside it is taken too - the run's
    files are centralised in one `pdos/` folder (see organize_pdos), so pointing
    at any one loads the whole set. Given a folder, its own `.pdos` files, or
    those in its `pdos/` subfolder.
    """
    path = Path(pdos)
    if path.is_file():
        return sorted(path.parent.glob("*.pdos"))
    files = sorted(path.glob("*.pdos"))
    if not files and (path / "pdos").is_dir():
        files = sorted((path / "pdos").glob("*.pdos"))
    return files


_ELEMENT_RE = re.compile(r"^[A-Z][a-z]?$")


def _is_pure_element(label: str) -> bool:
    return bool(_ELEMENT_RE.match(label))


def _is_per_atom(label: str) -> bool:
    return bool(re.match(r"^[A-Z][a-z]?\d+$", label))


def _is_fragment_label(label: str) -> bool:
    return label.startswith("list")


def organize_pdos(run_dir, move: bool = True) -> Path:
    """
    Gather a run's `.pdos` files into a single `<run_dir>/pdos/` folder.

    Point 'b' of the agreed layout: instead of `.pdos` (and any `*smeared*.dat`)
    files sitting loose in the run, centralise them. Returns the `pdos/` folder.
    `move=False` copies instead, leaving the originals in place.
    """
    run_dir = Path(run_dir)
    target = run_dir / "pdos"
    target.mkdir(exist_ok=True)
    transfer = shutil.move if move else shutil.copy2
    for pattern in ("*.pdos", "*smeared*.dat"):
        for f in run_dir.glob(pattern):
            if f.parent == target:
                continue
            transfer(str(f), str(target / f.name))
    return target


# ------------------------------------------------------------------- electronic


def electronic(bands=None, pdos=None, out=None, cell=None, hartree=None, *,
               convert_units: bool = True, axis: int | str = 2) -> ElectronicStructure:
    """
    A CP2K run's electronic structure: its band structure, its projected DOS
    and/or its electrostatic potential, whichever files are given, in one
    ElectronicStructure. This is what `parse("cp2k", "electronic", ...)` calls
    and what the GUI's band-structure and DOS analyses draw.

    `hartree` is a V_HARTREE_CUBE, read into the planar average
    `analysers.alignment` works from; `axis` says which cell vector that
    average runs along, the surface normal of a slab.

    `convert_units` is accepted for a uniform parser signature; the `.bs` file is
    already in eV and the `.pdos` energies are converted from Hartree on read.
    """
    if bands is None and pdos is None and hartree is None:
        raise ValueError(
            "cp2k.electronic needs a 'bands', 'pdos' and/or 'hartree' input."
        )

    band_structure = read_band_structure(bands, out=out, cell=cell) if bands else None
    density = read_pdos(pdos) if pdos else None
    fermi = density.fermi_energy if density is not None else None
    hartree = cube.potential(hartree, axis=axis) if hartree else None

    spin_type = None
    if band_structure is not None and band_structure.eigenvalues.shape[0] == 2:
        spin_type = SpinType.SPINPOLARIZED
    elif density is not None and density.n_spin == 2:
        spin_type = SpinType.SPINPOLARIZED    # ALPHA and BETA .pdos files

    return ElectronicStructure(
        structure=None,                # geometry not read from these files
        energy=None,
        band_structure=band_structure,
        dos=density,
        potential=hartree,
        fermi_level=fermi,
        spin_type=spin_type,
        metadata={"code": "CP2K"},
    )
