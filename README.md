<p align="center">
  <img src="docs/assets/d2d_icon.svg" alt="d2d icon" width="140">
</p>

<h1 align="center">drag-and-dropper (d2d)</h1>

<p align="center"><i>Drop a calculation folder in, get analyses, plots and new inputs out.</i></p>

---

**d2d** is a Python library (plus an optional GUI including project status trackers) for post-processing computational chemistry runs. It reads the outputs of different codes and turns them into shared data structures. It centralises and performs general analysis protocols, and allows seemless integration of additional routines. You can then make plots, write new inputs, and move everything to and from HPC clusters.

Supported compchem software: **VASP · CP2K · Quantum ESPRESSO · LAMMPS · GROMACS · ASE · MACE · DeePMD** (plus Bader and cube files).

## How it works

```
 1. Select run folder 
 2. parsers
 3. core data classes
 4. analysers
 5. plotters
 6. input / writers
 x. additional cluster sync ecc
```

- **`d2d.parsers` / `d2d.io`**: recognise which code produced a folder and read it. Parsed runs are cached as `.d2d.json` so that loading them again is instant.
- **`d2d.core`**: plain, flexible dataclasses (structure, trajectory, electronic structure, thermodynamics, …) that don't care which code the data came from.
- **`d2d.analysers`**: band edges and alignment, DOS, Rashba splitting, spin textures, octahedral/polyhedral distortions, volume, and MD equilibration.
- **`d2d.plotters`**: matplotlib/plotly figures and 3D molecule views (3Dmol.js).
- **`d2d.inputs` / `d2d.writers`**: generate new inputs, derived runs and continuations for CP2K, LAMMPS and GROMACS.
- **`d2d.sync`**: rsync results from a cluster, push inputs to it and submit jobs.
- **`d2d.workflows`**: one-command pipelines (e.g. equilibration checks, snapshot extraction).
- **`d2d.gui`**: a PyQt window on top of everything above. The library itself never imports it.

## Install

```bash
pip install -e .            # core (numpy only)
pip install -e ".[all]"     # plots, GUI, extras, dev tools
```

## Use

```bash
d2d-gui                                         # the drag-and-drop window
python scripts/workflow.py --detect runs/npt    # what's in this folder?
python scripts/workflow.py equilibration runs/npt -o equilibration.png
```

```python
from d2d.io.loader import detect_code
detect_code("runs/pbe")   # -> "vasp"
```

More details are in [`docs/`](docs/).

## Credits

Library design, conception and planning: Ettore Bartalucci, Evan Vasey, Alice Piantavigna (EPFL Lausanne, Laboratory of Computational Chemistry and Biochemistry).

Coding: The coding part of this project was written with heavy help from [Claude](https://claude.com/claude-code) (Anthropic, Opus 5.5 medium setting), which did much of the coding, refactoring and testing. It even drew the icon.
