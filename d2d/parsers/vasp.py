from __future__ import annotations

from d2d.core.electronic import Structure, ElectronicStructure, SpinType, BandStructure, DensityOfStates
import xml.etree.ElementTree as ET
from pathlib import Path
import re
import numpy as np

from ..core.elements import guess_symbol, symbol
from ..core.trajectory import Trajectory
# The frame bookkeeping every structure format shares, kept in the one place
# so that a VASP frame comes back the same shape as an xyz one (see the
# conformance test in tests/test_structures.py).
from .structures import _metadata, _wanted

# What a VASP run's files are usually called, per core data structure it fills.
# Everything an electronic-structure plot needs lives in the one vasprun.xml.
#
# The geometry files are named rather than suffixed, so the patterns are names.
# Only XDATCAR is offered as a trajectory and only POSCAR/CONTCAR as a single
# structure, because that is what each of them usually is; the readers
# themselves take any of the three, so naming a file by hand still works - a
# frame of an XDATCAR is a perfectly good structure.
FILES = {
    "electronic": {"vasprun": "vasprun.xml"},
    "structure": {"pos": ("CONTCAR*", "POSCAR*")},
    "trajectory": {"pos": "XDATCAR*"},
}


def electronic(vasprun, *, convert_units: bool = True) -> ElectronicStructure:
    """
    A VASP run's electronic structure from its vasprun.xml: the band structure,
    the density of states, or both - whichever the file holds - in one
    ElectronicStructure. This is what `parse("vasp", "electronic", ...)` calls,
    and what the GUI's band-structure and DOS analyses draw.

    `convert_units` is accepted for a uniform parser signature; VASP already
    writes energies in eV, the canonical unit, so there is nothing to convert.
    """
    path = Path(vasprun)
    if path.is_dir():
        path = path / "vasprun.xml"
    if not path.exists():
        raise FileNotFoundError(f"Cannot find vasprun.xml at: {path}")

    # A band run has no <dos> and a DOS run no band path, so each half is
    # optional; only a file with neither is an error the caller should see.
    try:
        result = read_bands(path)
    except (ValueError, RuntimeError, KeyError, IndexError):
        result = None
    try:
        dos_result = read_dos(path)
    except (ValueError, RuntimeError, KeyError, IndexError):
        dos_result = None

    if result is None and dos_result is None:
        raise ValueError(
            f"{path} holds neither a band structure nor a density of states "
            "to read."
        )
    if result is None:
        return dos_result
    if dos_result is not None:
        result.dos = dos_result.dos
    return result


def read_bands(path: str | Path) -> ElectronicStructure:
    """
    Parse a vasprun.xml and return an ElectronicStructure containing
    a fully populated BandStructure.

    The BandStructure will have k_distances already computed.
    """
    path = Path(path)
    if path.is_dir():
        path = path / "vasprun.xml"
    if not path.exists():
        raise FileNotFoundError(f"Cannot find vasprun.xml at: {path}")

    tree = ET.parse(path)
    root = tree.getroot()

    recip_lattice  = _parse_recip_lattice(root)
    kpoints, weights = _parse_kpoints(root)
    k_labels       = _parse_labels(root, kpoints, weights, path.parent)
    efermi         = _parse_efermi(root)
    eigenvalues, occupations = _parse_eigenvalues(root, occupations=True)
    spin_type      = _parse_spin_type(root)
    species, positions, cell = _parse_structure(root)

    structure = Structure(
        species=species,
        positions=positions,
        cell=cell,
        pbc=(True, True, True),
        reciprocal_lattice=recip_lattice,
    )

    bs = BandStructure(
        k_points=kpoints,
        eigenvalues=eigenvalues,
        weights=weights,
        k_labels=k_labels,
        fermi_level=efermi,
        occupations=occupations,
    )

    # spin projections (Sx,Sy,Sz per k, band) live in a sibling PROCAR, not in
    # vasprun.xml - attach them when a matching noncollinear PROCAR is there.
    # Optional: a missing or unreadable PROCAR must never break band reading.
    try:
        spin = read_procar(path.parent)
        if (spin is not None
                and spin.shape[0] == eigenvalues.shape[1]
                and spin.shape[1] == eigenvalues.shape[2]):
            bs.spin_projections = spin
    except Exception:
        pass

    mask = bs.build_kpath(recip_lattice)
    tick_positions, tick_labels = bs.build_label_positions(bs.k_labels, mask, bs.k_distances)

    return ElectronicStructure(
        structure=structure,
        energy=_parse_total_energy(root),
        fermi_level=efermi,
        spin_type=spin_type,
        band_structure=bs,
        converged=_parse_converged(root),
        n_electrons=_parse_nelect(root),
        n_bands=int(eigenvalues.shape[2]),
        metadata={"source": str(path), "code": "VASP"},
    )


def read_procar(path: str | Path):
    """
    Read per-state spin projections from a VASP noncollinear (LSORBIT) PROCAR.

    A noncollinear PROCAR writes, for every k-point and band, four ion/orbital
    projection blocks: the charge, then the Sx, Sy and Sz magnetization. Each
    block ends with a "tot" line whose last column is that quantity summed over
    ions and orbitals - exactly the expectation value a spin texture needs.

    Returns
    -------
    (Nk, Nband, 3) array of <Sx>,<Sy>,<Sz> per k-point and band, or None if the
    file is missing, collinear (a charge block only, no spin), or unparsable.
    The k-point order matches vasprun.xml's, so it aligns with eigenvalues.
    """
    path = Path(path)
    if path.is_dir():
        path = path / "PROCAR"
    if not path.exists():
        return None

    text = path.read_text(errors="ignore")
    header = re.search(
        r"of k-points:\s*(\d+)\s+#\s*of bands:\s*(\d+)\s+#\s*of ions:\s*(\d+)", text)
    if header is None:
        return None
    nk, nb, _ni = (int(x) for x in header.groups())

    spins = np.zeros((nk, nb, 3), dtype=float)
    ki, bi, tot_seen, found = -1, -1, 0, False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("k-point"):
            m = re.match(r"k-point\s*(\d+)", s)
            ki = int(m.group(1)) - 1 if m else ki + 1
            bi = -1
        elif s.startswith("band"):
            m = re.match(r"band\s*(\d+)", s)
            bi = int(m.group(1)) - 1 if m else bi + 1
            tot_seen = 0
        elif s.startswith("tot") and 0 <= ki < nk and 0 <= bi < nb:
            try:
                last = float(s.split()[-1])
            except (ValueError, IndexError):
                continue
            tot_seen += 1
            # tot lines in order: 1 = charge, 2 = Sx, 3 = Sy, 4 = Sz
            if 2 <= tot_seen <= 4:
                spins[ki, bi, tot_seen - 2] = last
                found = True

    return spins if found else None


def read_dos(path: str | Path) -> ElectronicStructure:
    """
    Parse a vasprun.xml and return an ElectronicStructure containing a fully
    populated DensityOfStates: total DOS always, plus per-atom per-orbital
    projected DOS (DensityOfStates.projected) when the run used LORBIT in
    {10, 11, 12}. With LORBIT unset/0, `projected` comes back as {}.

    DensityOfStates.total's first axis is whatever VASP wrote as DOS "spin"
    sets: 2 for ISPIN=2 (up/down), but 4 for LNONCOLLINEAR/LSORBIT runs
    (total charge DOS, then mx/my/mz magnetization-resolved DOS - not spin
    up/down). For a plain total DOS in that case, use total[0].
    """
    path = Path(path)
    if path.is_dir():
        path = path / "vasprun.xml"
    if not path.exists():
        raise FileNotFoundError(f"Cannot find vasprun.xml at: {path}")

    tree = ET.parse(path)
    root = tree.getroot()

    dos_block = _find_dos_block(root)
    energies, total = _parse_dos_total(dos_block)
    species, positions, cell = _parse_structure(root)
    projected = _parse_dos_partial(dos_block, species)
    efermi = _parse_efermi(root)

    structure = Structure(
        species=species,
        positions=positions,
        cell=cell,
        pbc=(True, True, True),
    )

    dos = DensityOfStates(
        energies=energies,
        total=total,
        projected=projected,
        fermi_energy=efermi,
    )

    return ElectronicStructure(
        structure=structure,
        energy=_parse_total_energy(root),
        fermi_level=efermi,
        spin_type=_parse_spin_type(root),
        dos=dos,
        converged=_parse_converged(root),
        metadata={"source": str(path), "code": "VASP"},
    )


def _text_to_floats(text):
    return [float(x) for x in text.split()]


def _safe_float(token: str) -> float:
    """float(token), or NaN for VASP's fixed-width column-overflow markers
    (a run of '*') instead of raising."""
    try:
        return float(token)
    except ValueError:
        return float("nan")


def _parse_recip_lattice(root) -> np.ndarray:
    """
    Reciprocal lattice vectors (rows, 1/Angstrom, with the 2*pi) of finalpos.

    vasprun.xml's 'rec_basis' is the crystallographer's reciprocal basis,
    a_i . b_j = delta_ij, without the 2*pi; d2d's k-axes carry it everywhere
    (CP2K bands, EIGENVAL, `_reciprocal` in cp2k_electronic), so it is put
    back here. Rashba alpha, k0 and m* depend on it.
    """

    recip_lattice = None
    for struct in root.iter("structure"):
        if struct.get("name") == "finalpos":
            for crystal in struct.iter("crystal"):
                vecs = []
                for v in crystal.findall("varray"):
                    if v.get("name") == "rec_basis":
                        for row in v.findall("v"):
                            vecs.append(_text_to_floats(row.text))
                if vecs:
                    recip_lattice = np.array(vecs)   # shape (3,3)
            break

    if recip_lattice is None:
        # fallback: first structure
        for crystal in root.iter("crystal"):
            vecs = []
            for v in crystal.findall("varray"):
                if v.get("name") == "rec_basis":
                    for row in v.findall("v"):
                        vecs.append(_text_to_floats(row.text))
            if vecs:
                recip_lattice = np.array(vecs)
                break

    return None if recip_lattice is None else 2 * np.pi * recip_lattice


def _parse_kpoints(root) -> tuple[np.ndarray, np.ndarray]:
    """Returns kpoints (Nk,3) and weights (Nk,)."""
    kpoints_frac = []
    weights      = []
    for kptsblock in root.iter("kpoints"):
        for va in kptsblock.findall("varray"):
            if va.get("name") == "kpointlist":
                for v in va.findall("v"):
                    kpoints_frac.append(_text_to_floats(v.text))
        for va in kptsblock.findall("varray"):
            if va.get("name") == "weights":
                for v in va.findall("v"):
                    weights.append(float(v.text.split()[0]))
        break  # only the first <kpoints> block
    kpoints_frac = np.array(kpoints_frac)   # (Nk, 3)
    weights      = np.array(weights)         # (Nk,)

    return kpoints_frac, weights


_GAMMA = {"g", "gamma", "\\gamma", "γ", "Γ", "gm", "gam"}


def _parse_labels(root, kpoints, weights=None, folder=None) -> dict[int, str]:
    """
    High-symmetry labels, {global k-point index: label}, or {} when unknown.

    vasprun.xml does not keep the labels of a line-mode path, only its
    corner points; the labels are in the KPOINTS the run read ('0 0 0 ! G' or
    '0 0 0 1 GAMMA'). That file, next to vasprun.xml in `folder`, is read
    and its segments laid onto the band-structure k-points: N per segment,
    a segment's first and last point being its two labelled corners. When
    the count or (for a reciprocal path) the coordinates do not match the
    run's k-points, no label is given rather than a wrong one.
    """
    if folder is None:
        return {}
    path = Path(folder) / "KPOINTS"
    try:
        spec = read_kpoints_path(path) if path.is_file() else None
    except (OSError, ValueError):
        spec = None
    if spec is None:
        return {}
    per_segment, reciprocal, corners = spec

    weights = None if weights is None else np.asarray(weights)
    if weights is not None and np.any(weights == 0.0):
        band_points = np.flatnonzero(weights == 0.0)      # hybrid run: the path
    else:
        band_points = np.arange(len(kpoints))
    n_segments = len(corners) // 2
    if len(band_points) != n_segments * per_segment:
        return {}

    labels = {}
    for segment in range(n_segments):
        for (coord, label), local in ((corners[2 * segment], segment * per_segment),
                                      (corners[2 * segment + 1],
                                       (segment + 1) * per_segment - 1)):
            index = int(band_points[local])
            if reciprocal and not np.allclose(kpoints[index], coord, atol=1e-4):
                return {}
            labels[index] = label
    return labels


def read_kpoints_path(path):
    """
    A line-mode KPOINTS: (points per segment, reciprocal?, [(coord, label)]),
    the corners in file order, two per segment. None for any other KPOINTS.
    """
    lines = Path(path).read_text().splitlines()
    if len(lines) < 5 or not lines[2].strip().lower().startswith("l"):
        return None
    per_segment = int(lines[1].split()[0])
    reciprocal = lines[3].strip().lower().startswith("r")

    corners = []
    for line in lines[4:]:
        text, _, comment = line.partition("!")
        words = text.split()
        if len(words) < 3:
            continue
        coord = np.array([float(w) for w in words[:3]])
        label = comment.strip()
        if not label:
            extra = [w for w in words[3:] if _safe_label(w)]
            label = extra[-1] if extra else ""
        corners.append((coord, _nice_label(label)))
    if not corners or len(corners) % 2:
        raise ValueError(f"{path}: a line-mode path has two corners per segment")
    return per_segment, reciprocal, corners


def _safe_label(word: str) -> bool:
    try:
        float(word)
        return False
    except ValueError:
        return True


def _nice_label(label: str) -> str:
    label = label.strip()
    return "Γ" if label.lower() in _GAMMA else label


def _parse_efermi(root) -> float:
    efermi = 0.0
    for item in root.iter("i"):
        if item.get("name") == "efermi":
            efermi = float(item.text)
            break
    return efermi


def _parse_eigenvalues(root, occupations: bool = False):
    """
    Eigenvalues shaped (Nspin, Nk, Nbands); with `occupations`, the pair
    (eigenvalues, occupations), both of that shape.
    """
    # Located under <calculation><eigenvalues><array><set>
    # Structure: set spin="1"  →  set comment="kpoint 1"  →  r  (energy occ)
    eigenvalues_up = None
    eigenvalues_dn = None

    for calc in root.iter("calculation"):
        for eig_block in calc.findall("eigenvalues"):
            arr = eig_block.find("array")
            if arr is None:
                continue
            top_set = arr.find("set")
            if top_set is None:
                continue

            spin_sets = top_set.findall("set")   # one per spin channel
            all_spins = []
            for spin_set in spin_sets:
                kpt_sets = spin_set.findall("set")
                spin_eigs = []
                for kpt_set in kpt_sets:
                    # each <r> is 'energy occupation'
                    spin_eigs.append([_text_to_floats(r.text)[:2]
                                      for r in kpt_set.findall("r")])
                all_spins.append(np.array(spin_eigs))   # (Nk, Nb, 2)

            if len(all_spins) >= 1:
                eigenvalues_up = all_spins[0]
            if len(all_spins) >= 2:
                eigenvalues_dn = all_spins[1]
            break
        # no break: every <calculation> is read and the last one holding
        # eigenvalues wins, so a relaxation's bands belong to the final
        # geometry - the one the energy and the structure are taken from

    if eigenvalues_up is None:
        raise RuntimeError("Could not parse eigenvalues from vasprun.xml")
    
    if eigenvalues_dn is not None:
        both = np.stack([eigenvalues_up, eigenvalues_dn], axis=0)  # (2, Nk, Nb, 2)
    else:
        both = eigenvalues_up[np.newaxis, ...]                      # (1, Nk, Nb, 2)
    if both.shape[-1] < 2:                       # energies written without occupations
        return (both[..., 0], None) if occupations else both[..., 0]
    return (both[..., 0], both[..., 1]) if occupations else both[..., 0]


def _parse_nelect(root) -> float | None:
    """NELECT, the number of electrons, from the run's parameters."""
    for item in root.iter("i"):
        if item.get("name") == "NELECT":
            try:
                return float(item.text.split()[0])
            except (AttributeError, IndexError, ValueError):
                return None
    return None


def _parse_spin_type(root) -> SpinType:
    """Read ISPIN and LNONCOLLINEAR, return appropriate SpinType."""
    def get_param(name, section="parameters"):
        for sep in root.iter(section):
            for item in sep.iter("i"):
                if item.get("name") == name:
                    return item.text.strip()
        return None

    ispin_str = get_param("ISPIN")
    ispin = int(ispin_str) if ispin_str else 1
    lncl_str = get_param("LNONCOLLINEAR")
    lnoncollinear = lncl_str is not None and lncl_str.strip() in ("T", ".TRUE.", "true")

    if lnoncollinear:
        return SpinType.NONCOLLINEAR
    elif ispin == 2:
        return SpinType.SPINPOLARIZED
    else:
        return SpinType.NONSPINPOLARIZED
    


def _parse_structure(root) -> tuple[list, np.ndarray, np.ndarray]:
    """Returns species, cartesian positions (Å), and cell (3,3, Å) from finalpos."""
    species = []
    for atominfo in root.iter("atominfo"):
        for arr in atominfo.findall("array"):
            if arr.get("name") == "atoms":
                for rc in arr.find("set").findall("rc"):
                    species.append(rc.find("c").text.strip())
        if species:
            break

    cell = None
    positions_frac = []
    for struct in root.iter("structure"):
        if struct.get("name") == "finalpos":
            for v in struct.find("crystal").findall("varray"):
                if v.get("name") == "basis":
                    cell = np.array([_text_to_floats(row.text) for row in v.findall("v")])
            pos_varray = struct.find("varray")   # direct child, holds fractional positions
            positions_frac = [_text_to_floats(row.text) for row in pos_varray.findall("v")]
            break

    positions_frac = np.array(positions_frac)
    positions = positions_frac @ cell if cell is not None else positions_frac
    return species, positions, cell


def _parse_total_energy(root) -> float:
    """Return the total free energy (e_fr_energy) of the final ionic step, in eV."""
    energy = 0.0
    for calc in root.iter("calculation"):
        for en in calc.findall("energy"):
            for i in en.findall("i"):
                if i.get("name") == "e_fr_energy":
                    energy = float(i.text)
    return energy


def _parse_converged(root) -> bool:
    """Best-effort check: the final ionic step's SCF loop finished before
    hitting the NELM electronic-step limit."""
    nelm = None
    for params in root.iter("parameters"):
        for i in params.iter("i"):
            if i.get("name") == "NELM":
                nelm = int(i.text)

    calculations = list(root.iter("calculation"))
    if nelm is None or not calculations:
        return True

    n_scsteps = len(calculations[-1].findall("scstep"))
    return n_scsteps < nelm


def _find_dos_block(root):
    """The <dos> block (total + optional partial DOS) of the last ionic step having one."""
    found = None
    for calc in root.iter("calculation"):
        dos_block = calc.find("dos")
        if dos_block is not None:
            found = dos_block
    if found is not None:
        return found
    raise RuntimeError(
        "No <dos> block found in vasprun.xml - rerun VASP with ICHARG/NEDOS set "
        "up for a DOS calculation."
    )


def _parse_dos_total(dos_block) -> tuple[np.ndarray, np.ndarray]:
    """Returns energies (N_dos,) and total DOS (Nspin, N_dos) from <dos><total>.

    VASP's fixed-width DOS output sometimes overflows a column into a run of
    '*' (typically the cumulative "integrated" column at large values) - we
    only ever float-convert the "energy"/"total" columns we actually need, so
    that never matters; if it ever hits a column we do read, it becomes NaN
    instead of aborting the whole parse.
    """
    total_el = dos_block.find("total")
    if total_el is None:
        raise RuntimeError("<dos> block has no <total> DOS.")

    fields = [f.text.strip() for f in total_el.find("array").findall("field")]
    energy_idx = fields.index("energy")
    total_idx = fields.index("total")

    energies = None
    spin_totals = []
    for spin_set in total_el.find("array").find("set").findall("set"):
        energy_col, total_col = [], []
        for r in spin_set.findall("r"):
            tokens = r.text.split()
            energy_col.append(_safe_float(tokens[energy_idx]))
            total_col.append(_safe_float(tokens[total_idx]))
        if energies is None:
            energies = energy_col
        spin_totals.append(total_col)

    return np.array(energies), np.array(spin_totals)


def _parse_dos_partial(dos_block, species: list[str]) -> dict:
    """
    Returns {"<species><1-based ion index>": {orbital_name: (Nspin, N_dos)}}
    from <dos><partial>, or {} if the run didn't have LORBIT set to emit it.
    Orbital names are whatever VASP wrote as <field> (s, p_y, d_xy, ... -
    varies with LORBIT), so this needs no changes as LORBIT increases detail.
    """
    partial_el = dos_block.find("partial")
    if partial_el is None:
        return {}

    fields = [f.text.strip() for f in partial_el.find("array").findall("field")]
    orbital_fields = [f for f in fields if f != "energy"]
    orbital_idx = {f: i for i, f in enumerate(fields) if f != "energy"}

    projected = {}
    ion_sets = partial_el.find("array").find("set").findall("set")   # one per ion
    for ion_i, ion_set in enumerate(ion_sets):
        label = f"{species[ion_i]}{ion_i + 1}" if ion_i < len(species) else f"ion{ion_i + 1}"
        orbitals = {name: [] for name in orbital_fields}
        for spin_set in ion_set.findall("set"):   # one per spin channel
            spin_cols = {name: [] for name in orbital_fields}
            for r in spin_set.findall("r"):
                tokens = r.text.split()
                for name in orbital_fields:
                    spin_cols[name].append(_safe_float(tokens[orbital_idx[name]]))
            for name in orbital_fields:
                orbitals[name].append(spin_cols[name])
        projected[label] = {name: np.array(vals) for name, vals in orbitals.items()}  # (Nspin, N_dos)

    return projected




# --- POSCAR, CONTCAR, XDATCAR ---------------------------------------------
#
# Where the atoms are, as VASP writes it. POSCAR is the geometry a run starts
# from and CONTCAR the one it ended on - the same format, and which of the two
# a file is is its name and not its contents - while XDATCAR holds the ionic
# steps in between, which is what a geometry optimisation or an MD run looks
# like frame by frame.
#
# Everything comes out in Angstrom, which is what a Structure holds, so there
# is nothing to convert: the lattice is in Angstrom once the scaling factor on
# line 2 has been applied, and the coordinates are either fractions of it or
# Angstrom themselves.


def read_poscar(path, start: int = 0, stop: int | None = None,
                step: int = 1) -> Trajectory:
    """
    Parse a VASP 'POSCAR' or 'CONTCAR': one structure, as a Trajectory of one.

    The file is a comment line, a scaling factor, the three lattice vectors,
    the species and how many atoms there are of each, optionally the word
    'Selective dynamics', then whether the coordinates are direct or
    cartesian and one line per atom.

    A VASP 5 file names its species on line 6. A VASP 4 one does not - the
    names live in the POTCAR - and then `species` is left empty rather than
    guessed at, unless the comment line happens to be exactly the species.

    Parameters
    ----------
    path
        Path to the POSCAR or CONTCAR.
    start, stop, step
        Taken for the same call signature as every other reader here. A file
        holding one structure has only frame 0 to give.

    Returns
    -------
    Trajectory, of the one frame.
    """
    path = Path(path)

    with open(path) as handle:
        header = _poscar_header(handle, path, file_type="poscar")

        line = handle.readline()
        if not line.strip():
            raise ValueError(
                f"{path}: the file ends before it says whether its "
                f"coordinates are direct or cartesian"
            )
        # 'Selective dynamics' sits between the counts and that word, and says
        # only that every coordinate carries three T/F flags after it
        selective = line.strip()[:1] in ("S", "s")
        if selective:
            line = handle.readline()

        wanted = (stop is None or stop > 0) and _wanted(0, start, step)
        rows = _poscar_rows(handle, header["n_atoms"], path, 0, parse=wanted)

    frames = []
    if wanted:
        frames.append(_poscar_frame(header, rows, line, path, 0,
                                    selective=selective))
    return Trajectory(frames, _metadata(path, "poscar", 1, len(frames)))


def read_xdatcar(path, start: int = 0, stop: int | None = None,
                 step: int = 1) -> Trajectory:
    """
    Parse a VASP 'XDATCAR': the ionic steps of a relaxation or an MD run.

    The header is a POSCAR's, and every step after it is a line reading
    'Direct configuration=  N' and then one line per atom. A run whose cell
    moves (ISIF=3) writes the whole header again above every configuration
    instead of once at the top; both are read, and the cell that comes back
    with each frame is the one in force for it.

    Parameters
    ----------
    path
        Path to the XDATCAR.
    start, stop, step
        Frames to read, as a slice of the file: from `start`, up to but not
        including `stop`, every `step`th one. A frame that is not wanted is
        walked over rather than parsed, which is what makes a long relaxation
        cheap to look at.

    Returns
    -------
    Trajectory
    """
    path = Path(path)
    frames, index = [], 0

    with open(path) as handle:
        header = _poscar_header(handle, path, file_type="xdatcar")

        while True:
            line = handle.readline()
            if not line:
                break
            if not line.strip():
                continue

            if "configuration=" not in line.lower():
                # a moving cell writes its whole header above every frame;
                # this line is the comment at the top of one
                header = _poscar_header(handle, path, first=line,
                                        file_type="xdatcar")
                continue

            if stop is not None and index >= stop:
                break

            wanted = _wanted(index, start, step)
            rows = _poscar_rows(handle, header["n_atoms"], path, index,
                                parse=wanted)
            if wanted:
                frames.append(_poscar_frame(header, rows, line, path, index,
                                            info=_xdatcar_info(line)))
            index += 1

    return Trajectory(frames, _metadata(path, "xdatcar", index, len(frames)))


# What a VASP geometry file is called -> the reader that takes it. VASP names
# its files rather than giving them an extension, so this goes by the name.
READERS = {
    "XDATCAR": read_xdatcar,
    "CONTCAR": read_poscar,
    "POSCAR": read_poscar,
}


def read_vasp(path, **options) -> Trajectory:
    """
    Parse whichever of VASP's geometry files this is, picked by its name.

    The name is matched wherever it appears and whatever its case, so a
    'CONTCAR', a 'CONTCAR.relax2' and a 'run1_XDATCAR' are all recognised.
    Options are the reader's own (`start`, `stop`, `step`).
    """
    path = Path(path)
    name = path.name.upper()

    for known, reader in READERS.items():
        if known in name:
            return reader(path, **options)
    raise LookupError(
        f"{path.name} is not a VASP geometry file; there is a reader for "
        f"{', '.join(READERS)}, matched by name as VASP writes them"
    )


def _poscar_header(handle, path: Path, first: str | None = None,
                   file_type: str = "poscar") -> dict:
    """
    The seven lines above the coordinates, read into what a frame needs.

    `first` is the comment line when it has already been read, which is how a
    moving cell's repeated header is picked up mid-file. The line saying
    'Direct' or 'Cartesian' is left for the caller: an XDATCAR carries the
    frame number on it, and a POSCAR may have 'Selective dynamics' before it.
    """
    comment = handle.readline() if first is None else first
    if not comment:
        raise ValueError(f"{path}: this file is empty")

    scale = _floats(handle.readline(), path, "the scaling factor on line 2")
    if len(scale) not in (1, 3):
        raise ValueError(
            f"{path}: line 2 should be the scaling factor, one number or "
            f"three, and holds {len(scale)}"
        )

    lattice = np.array([
        _floats(handle.readline(), path, f"lattice vector {axis + 1}")[:3]
        for axis in range(3)
    ], dtype=float)
    if lattice.shape != (3, 3):
        raise ValueError(
            f"{path}: lines 3 to 5 should be the three lattice vectors, "
            f"three numbers each"
        )

    # VASP 5 names the species on line 6 and counts them on line 7; VASP 4
    # writes the counts alone and leaves the names to the POTCAR
    line = handle.readline()
    names = None
    if line.split() and not line.split()[0].lstrip("+-").isdigit():
        names = line.split()
        line = handle.readline()

    try:
        counts = [int(count) for count in line.split()]
    except ValueError:
        raise ValueError(
            f"{path}: this is not a VASP geometry file. The line after the "
            f"lattice should count the atoms of each species, and reads "
            f"{line.strip()[:60]!r}"
        ) from None
    if not counts or any(count < 0 for count in counts):
        raise ValueError(
            f"{path}: the atom counts should be positive whole numbers, and "
            f"read {line.strip()[:60]!r}"
        )

    species, labels = _poscar_species(names, counts, comment, path)
    factors = _poscar_scale(scale, lattice, path)
    return {
        # one factor per lattice vector, so a row is scaled as a whole
        "cell": lattice * factors.reshape(3, 1),
        "scale": factors,
        "species": species,
        "labels": labels,
        "n_atoms": sum(counts),
        "comment": comment.strip(),
        "file_type": file_type,
    }


def _poscar_scale(scale, lattice, path: Path) -> np.ndarray:
    """
    The scaling factor of line 2, as one factor per lattice vector.

    One number scales the whole cell; three scale a lattice vector each; and a
    single negative one is not a factor at all but the volume the cell is to
    have, which is what it works out to.
    """
    scale = np.asarray(scale, dtype=float)
    if scale.size == 3:
        return scale

    factor = float(scale.item())
    if factor < 0:
        volume = abs(float(np.linalg.det(lattice)))
        if volume == 0.0:
            raise ValueError(
                f"{path}: line 2 asks for a cell of volume {abs(factor)}, "
                f"and the lattice vectors on lines 3 to 5 are flat"
            )
        factor = (abs(factor) / volume) ** (1.0 / 3.0)
    return np.full(3, factor)


def _poscar_species(names, counts, comment: str, path: Path):
    """
    A chemical symbol and a raw name per atom, or (None, None) for neither.

    A VASP 4 file names no species. Its comment line often does, and just as
    often does not: 'Cubic BN' would be read as copper by anything willing to
    guess. So the comment is taken only when every word of it is exactly an
    element and there are as many words as there are species, and otherwise
    the atoms come back unnamed - which a Structure allows, and which is
    honest about the file not saying.
    """
    if names is None:
        words = comment.split()
        if len(words) == len(counts) and all(symbol(word) for word in words):
            names = words
        else:
            return None, None

    if len(names) != len(counts):
        raise ValueError(
            f"{path}: {len(names)} species are named ({', '.join(names)}) "
            f"and {len(counts)} counted"
        )

    species, labels = [], []
    for name, count in zip(names, counts):
        # 'Li_sv' and 'Fe_pv' are a potential, not an element
        species += [guess_symbol(name) or name] * count
        labels += [name] * count
    return species, labels


def _poscar_rows(handle, n_atoms: int, path: Path, index: int,
                 parse: bool = True) -> list[list[str]]:
    """The atom lines of one frame, split into columns; walked over if unwanted."""
    rows = []
    for atom in range(n_atoms):
        line = handle.readline()
        if not line:
            raise ValueError(
                f"{path}: frame {index} should hold {n_atoms} atoms and the "
                f"file ends after {atom}"
            )
        if parse:
            rows.append(line.split())
    return rows


def _poscar_frame(header: dict, rows, mode: str, path: Path, index: int,
                  selective: bool = False, info: dict | None = None) -> Structure:
    """One frame, from its atom lines and the line saying how to read them."""
    coordinates = np.empty((len(rows), 3), dtype=float)
    for atom, row in enumerate(rows):
        if len(row) < 3:
            raise ValueError(
                f"{path}: atom {atom + 1} of frame {index} should have three "
                f"coordinates and reads {' '.join(row)[:60]!r}"
            )
        try:
            coordinates[atom] = [float(value) for value in row[:3]]
        except ValueError:
            raise ValueError(
                f"{path}: atom {atom + 1} of frame {index} has a coordinate "
                f"that is not a number: {' '.join(row[:3])!r}"
            ) from None

    arrays = {}
    if selective:
        # the three T/F flags after each coordinate: which of them may move
        arrays["selective_dynamics"] = np.array(
            [[value.upper().startswith("T") for value in row[3:6]]
             if len(row) >= 6 else [True, True, True] for row in rows],
            dtype=bool,
        )

    fields = {
        "species": header["species"],
        "labels": header["labels"],
        "cell": header["cell"],
        "pbc": True,
        "arrays": arrays,
        "info": dict(info or {}),
        "metadata": {"source": str(path), "file_type": header["file_type"],
                     "frame": index},
    }

    # 'C', 'c', 'K' and 'k' all mean cartesian; anything else means direct
    if mode.strip()[:1] in ("C", "c", "K", "k"):
        return Structure(positions=coordinates * header["scale"], **fields)
    return Structure.from_fractional(coordinates, **fields)


def _xdatcar_info(line: str) -> dict:
    """The frame number off a 'Direct configuration=  12' line."""
    _, _, number = line.partition("=")
    try:
        return {"step": int(number.strip())}
    except ValueError:
        return {}


def _floats(line: str, path: Path, what: str) -> list[float]:
    """The numbers on one line, with an error naming what was expected."""
    if not line:
        raise ValueError(f"{path}: the file ends where {what} should be")
    try:
        return [float(value) for value in line.split()]
    except ValueError:
        raise ValueError(
            f"{path}: this is not a VASP geometry file. Expected {what}, and "
            f"the line reads {line.strip()[:60]!r}"
        ) from None


# --- core data structures -------------------------------------------------
#
# VASP writes Angstrom, which is what a Structure holds, so `convert_units`
# has nothing to convert; it is taken for the one call signature every parser
# has.


def trajectory(
    pos, *, convert_units: bool = True,
    start: int = 0, stop: int | None = None, step: int = 1,
) -> Trajectory:
    """
    Build a Trajectory out of a VASP run's geometry file.

    Files
    -----
    pos
        The 'XDATCAR' of a relaxation or an MD run, which is the one that
        holds every ionic step. A 'POSCAR' or 'CONTCAR' is taken too and
        gives the one frame it holds.

    Options
    -------
    start, stop, step
        Frames of the file to read, which is how a relaxation of thousands of
        steps is looked at without reading them all.
    """
    run = read_vasp(pos, start=start, stop=stop, step=step)
    run.metadata.update(code="VASP", pos=str(pos),
                        units="canonical" if convert_units else "native")
    return run


def structure(pos, *, convert_units: bool = True, index: int = 0) -> Structure:
    """
    Build a Structure out of one frame of a VASP run, the first by default.

    Files are those of `trajectory`: a 'CONTCAR' or 'POSCAR' is the usual one
    here, and a frame of an 'XDATCAR' is as good a structure as either.
    """
    run = trajectory(pos, convert_units=convert_units,
                     start=max(index, 0),
                     stop=index + 1 if index >= 0 else None)
    if not run.frames:
        raise ValueError(f"{pos} holds no frame {index}")
    return run[0 if index >= 0 else index]


# --- runs without a vasprun.xml: EIGENVAL + OUTCAR ----------------------------------
# A large SOC run's vasprun.xml (with LORBIT projections) is often not copied back
# from the cluster. EIGENVAL and OUTCAR are small and hold all a band-edge analysis
# needs: eigenvalues and occupations per k-point, the electron count, E-fermi, the
# total energy and whether the SCF converged.

_SCF_MARKERS = ("DAV:", "RMM:", "CGA:", "DIA:", "ALL:", "EDD:")


def read_eigenval(path: str | Path) -> BandStructure:
    """
    BandStructure from a VASP EIGENVAL: fractional k-points, weights, eigenvalues
    and occupations, both (Nspin, Nk, Nband). ISPIN=1 and noncollinear/SOC runs
    give one channel (idx E occ), ISPIN=2 two (idx E_up E_dn occ_up occ_dn).
    No k-path is built: an SCF mesh has none; a line-mode run's labels live in
    its KPOINTS, not here.
    """
    path = Path(path)
    if path.is_dir():
        path = path / "EIGENVAL"
    lines = path.read_text().splitlines()
    _, nk, nb = (int(float(x)) for x in lines[5].split()[:3])
    i, kpts, weights, E, O = 6, [], [], [], []
    for _ in range(nk):
        while not lines[i].strip():
            i += 1
        head = lines[i].split()
        kpts.append([float(x) for x in head[:3]])
        weights.append(float(head[3]) if len(head) > 3 else 1.0)
        block = np.array([l.split() for l in lines[i + 1:i + 1 + nb]], float)
        i += 1 + nb
        if block.shape[1] == 5:                 # ISPIN=2
            E.append(block[:, 1:3].T); O.append(block[:, 3:5].T)
        else:                                   # ISPIN=1 or SOC
            E.append(block[:, 1:2].T); O.append(block[:, 2:3].T)
    return BandStructure(
        k_points=np.array(kpts),
        eigenvalues=np.transpose(E, (1, 0, 2)),   # (Nspin, Nk, Nb)
        weights=np.array(weights),
        occupations=np.transpose(O, (1, 0, 2)),
    )


def read_outcar(path: str | Path) -> dict:
    """
    What an OUTCAR says about the run, as a plain dict:
    finished (timing footer written), converged (finished and EDIFF reached),
    scf_steps (electronic steps of the last ionic step), fermi_level, energy
    (last free energy TOTEN, eV), n_electrons (NELECT), n_bands, spin_type.
    Missing items are None.
    """
    path = Path(path)
    if path.is_dir():
        path = path / "OUTCAR"
    text = path.read_text(errors="replace")
    finished = "General timing" in text
    out = {
        "finished": finished,
        "converged": finished and "EDIFF is reached" in text and "EDIFF was not reached" not in text,
        "scf_steps": None, "fermi_level": None, "energy": None,
        "n_electrons": None, "n_bands": None, "spin_type": None,
    }
    ispin, lncl, steps = 1, False, 0
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("E-fermi :"):
            out["fermi_level"] = _safe_float(s.split()[2])
        elif s.startswith("free  energy   TOTEN"):
            out["energy"] = _safe_float(s.split()[4])
        elif s.startswith("NELECT =") and out["n_electrons"] is None:
            out["n_electrons"] = _safe_float(s.split()[2])
        elif "NBANDS=" in s and out["n_bands"] is None:
            out["n_bands"] = int(s.split("NBANDS=")[1].split()[0])
        elif s.startswith("ISPIN  ="):
            ispin = int(s.split()[2])
        elif s.startswith("LNONCOLLINEAR ="):
            lncl = s.split()[2] in ("T", ".TRUE.")
        elif "Iteration" in s and s.startswith("-"):
            m = re.search(r"Iteration\s+\d+\(\s*(\d+)\)", s)
            if m:
                steps = int(m.group(1))         # last ionic step's count wins
    out["scf_steps"] = steps or None
    out["spin_type"] = (SpinType.NONCOLLINEAR if lncl else
                        SpinType.SPINPOLARIZED if ispin == 2 else SpinType.NONSPINPOLARIZED)
    return out


def scf(folder: str | Path) -> ElectronicStructure:
    """
    ElectronicStructure of a VASP run folder from OUTCAR + EIGENVAL (+ CONTCAR or
    POSCAR for the structure), for runs whose vasprun.xml is not at hand.
    `converged` and the OUTCAR flags are filled; `metadata["finished"]` says whether
    the run ended. An unfinished run comes back without a band structure.
    The band edges are an analysis: see d2d.analysers.band_edges.
    """
    folder = Path(folder)
    info = read_outcar(folder / "OUTCAR")

    struct = None
    for name in ("CONTCAR", "POSCAR"):
        f = folder / name
        if f.is_file() and f.stat().st_size:
            struct = structure(f)
            if struct.cell is not None and struct.reciprocal_lattice is None:
                struct.reciprocal_lattice = 2 * np.pi * np.linalg.inv(np.asarray(struct.cell)).T
            break

    bands = None
    if info["finished"] and (folder / "EIGENVAL").is_file():
        bands = read_eigenval(folder / "EIGENVAL")
        bands.fermi_level = info["fermi_level"]

    return ElectronicStructure(
        structure=struct,
        energy=info["energy"],
        fermi_level=info["fermi_level"],
        n_electrons=info["n_electrons"],
        n_bands=bands.n_bands if bands is not None else info["n_bands"],
        k_points=bands.n_kpoints if bands is not None else None,
        spin_type=info["spin_type"],
        converged=info["converged"],
        band_structure=bands,
        metadata={"source": str(folder), "code": "VASP", "files": "OUTCAR+EIGENVAL",
                  "finished": info["finished"], "scf_steps": info["scf_steps"]},
    )
