from __future__ import annotations

from d2d.core.electronic import Structure, ElectronicStructure, SpinType, BandStructure
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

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


def _text_to_floats(text):
    return [float(x) for x in text.split()]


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


