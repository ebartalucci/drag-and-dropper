<p align="center">
  <img src="docs/assets/d2d_icon.svg" alt="d2d icon" width="140">
</p>

<h1 align="center">drag-and-dropper (d2d)</h1>

<p align="center"><i>Drop a calculation folder in, get analyses and plots out.</i></p>

---

**d2d** is a Python library (plus an optional GUI including project status trackers) for post-processing computational chemistry runs. It reads the outputs of different codes and turns them into shared data structures. It centralises and performs general analysis protocols, and allows seemless integration of additional routines. You can then make plots, export training sets for machine-learned potentials, and move results to and from HPC clusters.

Supported compchem software: **VASP · CP2K · Quantum ESPRESSO · LAMMPS · GROMACS · ASE** (plus Bader and cube files), and the training data of **MACE** (extended xyz) and **DeePMD** (npy systems), read and written.

## How it works

```
 1. Select run folder 
 2. parsers
 3. core data classes
 4. analysers
 5. plotters
 6. writers (d2d's own format, xyz/pdb, MACE/DeePMD training sets)
 x. additional cluster sync ecc
```

- **`d2d.parsers`**: read a run into the core data classes with `parse(code, structure, files)`. `parse(..., cache=True)` keeps a `.d2d.npz` copy of large runs so that loading them again is instant.
- **`d2d.core`**: plain, flexible dataclasses (structure, trajectory, electronic structure, thermodynamics, …) that don't care which code the data came from.
- **`d2d.analysers`**: band edges and alignment, DOS, Rashba splitting, spin textures, octahedral/polyhedral distortions, volume, and MD equilibration.
- **`d2d.plotters`**: matplotlib/plotly figures and 3D molecule views (3Dmol.js).
- **`d2d.writers`**: save any core data structure (`.d2d.npz`), snapshots as xyz/pdb, and training sets with `write_mace` / `write_deepmd`.
- **`d2d.sync`**: rsync results from a cluster and push folders to it.
- **`d2d.workflows`**: finding what a folder holds (`detect`, `load_electronic`) and one-command pipelines (equilibration checks, snapshot extraction).
- **`d2d.api`**: the names other projects should import. They keep their name and call when d2d's insides move.
- **`d2d.gui`**: a PyQt window on top of everything above. The library itself never imports it.

## Install

```bash
pip install -e .            # core (numpy only)
pip install -e ".[all]"     # plots, GUI, ASE, GROMACS, dev tools
```

## Use

```bash
d2d-gui                                         # the drag-and-drop window
python scripts/workflow.py --detect runs/npt    # what's in this folder?
python scripts/workflow.py equilibration runs/npt -o equilibration.png
```

```python
from d2d.api import detect_one, parse, framework_descriptors, write_mace

detect_one("runs/pbe").describe()                 # -> "vasp electronic - vasprun.xml"
run = parse("cp2k", "trajectory", {"pos": "npt-pos-1.xyz", "cell": "npt-1.cell"})
framework_descriptors(run)                        # octahedral tilts, distortions, Δβ
write_mace(run, "train.xyz")                      # REF_energy / REF_forces / REF_stress
```

More details are in [`docs/`](docs/).

## Credits

Library design, conception and planning: Ettore Bartalucci, Evan Vasey, Alice Piantavigna (EPFL Lausanne, Laboratory of Computational Chemistry and Biochemistry).

Coding: The coding part of this project was written with heavy help from [Claude](https://claude.com/claude-code) (Anthropic, Opus 5.5 medium setting), which did much of the coding, refactoring and testing. It even drew the icon.
