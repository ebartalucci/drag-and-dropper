from __future__ import annotations

from d2d.core.electronic import Structure, ElectronicStructure, SpinType, BandStructure, DensityOfStates
import xml.etree.ElementTree as ET
from pathlib import Path
import re
import numpy as np

# What a VASP run's files are usually called, per core data structure it fills.
# Everything an electronic-structure plot needs lives in the one vasprun.xml.
FILES = {
    "electronic": {"vasprun": "vasprun.xml"},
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
    k_labels       = _parse_labels(root, kpoints)
    efermi         = _parse_efermi(root)
    eigenvalues    = _parse_eigenvalues(root)   # shape (Nspin, Nk, Nbands)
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
    """Extract reciprocal lattice vectors from finalpos block."""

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
    
    return recip_lattice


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


def _parse_labels(root, kpoints) -> dict[int, str]:
    """Extract high-symmetry labels, matched to kpoint indices."""
    labels = []   # list of (k_index, label_string)
    for kptsblock in root.iter("kpoints"):
        gen = kptsblock.find("generation")
        if gen is not None:
            # line-mode KPOINTS stores pairs of points; labels alternate
            pts_el = gen.findall("v")
            lbl_el = gen.findall("c")
            # pts_el are the actual listed k-points (not the interpolated ones)
            # We match them to indices in kpoints_frac
            for i, (pt_el, lbl_el_i) in enumerate(zip(pts_el, lbl_el)):
                coord = np.array(_text_to_floats(pt_el.text))
                label = lbl_el_i.text.strip() if lbl_el_i.text else f"K{i}"
                # find closest k-point index
                diffs = np.linalg.norm(kpoints - coord, axis=1)
                idx   = int(np.argmin(diffs))
                labels.append((idx, label))
        break

    return dict(labels)   # {k_index: label_string}


def _parse_efermi(root) -> float:
    efermi = 0.0
    for item in root.iter("i"):
        if item.get("name") == "efermi":
            efermi = float(item.text)
            break
    return efermi


def _parse_eigenvalues(root) -> np.ndarray:
    """Returns array of shape (Nspin, Nk, Nbands)."""
    # Located under <calculation><eigenvalues><array><set>
    # Structure: set spin="1"  →  set comment="kpoint 1"  →  r  (energy occ)
    eigenvalues_up = None
    eigenvalues_dn = None

    for calc in root.iter("calculation"):
        for eig_block in calc.iter("eigenvalues"):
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
                    band_eigs = []
                    for r in kpt_set.findall("r"):
                        vals = _text_to_floats(r.text)
                        band_eigs.append(vals[0])   # energy only
                    spin_eigs.append(band_eigs)
                all_spins.append(np.array(spin_eigs))   # (Nk, Nb)

            if len(all_spins) >= 1:
                eigenvalues_up = all_spins[0]
            if len(all_spins) >= 2:
                eigenvalues_dn = all_spins[1]
            break
        break   # only first <calculation>

    if eigenvalues_up is None:
        raise RuntimeError("Could not parse eigenvalues from vasprun.xml")
    
    nbands = eigenvalues_up.shape[1]
    
    if eigenvalues_dn is not None:
        return np.stack([eigenvalues_up, eigenvalues_dn], axis=0)  # (2, Nk, Nb)
    else:
        return eigenvalues_up[np.newaxis, ...]                      # (1, Nk, Nb)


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
    """Locate the <dos> block (total + optional partial DOS) in <calculation>."""
    for calc in root.iter("calculation"):
        dos_block = calc.find("dos")
        if dos_block is not None:
            return dos_block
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


