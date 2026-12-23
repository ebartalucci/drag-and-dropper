# drag-and-dropper — code audit

> Date: 2026-08-13 · Branch: `main` @ `5dc6b74` · Scope: whole repository (structure, library layering, test health, GUI)
>
> Working tree at audit time contained uncommitted GROMACS/LAMMPS input work (`d2d/inputs/gromacs*.py`, `d2d/inputs/lammps*.py`, `d2d/inputs/codes.py`, `d2d/inputs/errors.py`).

> **Update 2026-12-23:** input-file generation (`d2d/inputs/`, the Inputs tab, the send dialog) and `d2d/io/` have since been removed; d2d now only reads, analyses and plots. Sections below that refer to them are historical.

---

## Contents

1. [Overall structure](#1-overall-structure)
2. [Test health](#2-test-health)
3. [The GUI](#3-the-gui)
4. [Features worth adding, by community](#4-features-worth-adding-by-community)
5. [Two cross-cutting features](#5-two-cross-cutting-features)
6. [Priority list](#6-priority-list)

---

## 1. Overall structure

### The layering as it stands

```
core/        Structure, Trajectory, Thermodynamics, ElectronicStructure,
             AtomicOrbitals, units, quantities
parsers/     readers (per file format) -> builders (per code, per core type) -> parse()
io/          load_electronic_structure()          <- a second, parallel loading path
writers/     saved (.d2d.npz), structures (xyz/pdb), common (.d2d.json)
analysers/   pure maths on core objects (equilibration, volume, dos smearing)
plotters/    figures & 3D HTML pages
workflows/   detect() + folder -> answer pipelines
inputs/      deck read/write, recipes, series, continuation, launch,
             per-code Code objects
sync/        rsync down, push up, submit
projects.py  the project registry
gui/         Qt over all of the above
```

### What works, and should be defended

The `core -> parsers -> analysers -> plotters` spine is the right shape and unusually well
executed for a lab code. Three things in particular:

- **`Structure`/`Trajectory` demand nothing** (`d2d/core/structure.py`). The
  `arrays`/`info`/`metadata` escape hatches mean nothing read from a file is ever thrown
  away. This is the design decision most home-grown packages get wrong.
- **Units are converted exactly once, in the parser builders** (`d2d/core/units.py:17`).
  Everything downstream can assume eV / Å / fs. That invariant is worth defending
  aggressively.
- **`d2d/inputs/codes.py` is the best module in the repository.** Collapsing "what differs
  per code" onto one frozen dataclass, so the Inputs tab is a form over `series.plan`
  rather than a three-way branch, is exactly right. Adding a fourth code is one file plus
  one entry.

The docstrings do real architectural work. `parsers/base_parser.py` and
`workflows/detect.py` state the *"the library never guesses; `detect` is the one place
allowed to guess"* invariant explicitly. Keep that habit.

---

### (a) There are two loading systems for electronic structure — collapse them

This is the one real structural defect.

| Path | Entry point | Returns |
|---|---|---|
| parsing layer | `parse("vasp", "electronic", {"vasprun": ...})` -> `vasp.electronic()` | `ElectronicStructure` |
| io layer | `d2d.io.load_electronic_structure(path, code=...)` -> `module.read_bands(path)` | inconsistent (see below) |
| writers | `writers.common.read_electronic_structure(path)` | `ElectronicStructure` |

`d2d/io/loader.py` duplicates:

- **code detection** (`_DETECTION_MARKERS`) that `workflows/detect.py` already does
  properly, from each parser's own `FILES` table;
- **dispatch** that the `PARSERS` registry already does.

It has already drifted out of sync and is **currently broken for QE**:

- `d2d/io/loader.py:130` calls `module.read_bands(path)`
- `d2d/parsers/qe.py:69` is `read_bands(gnu, fermi=None) -> BandStructure` — a
  `BandStructure`, not an `ElectronicStructure`, and it takes a `.dat.gnu` file, not a
  directory

So `load_electronic_structure(dir, code="qe")` raises `IsADirectoryError` from inside
`pathlib`. This is the cause of the failing
`tests/io/test_loader.py::test_load_electronic_structure_not_yet_implemented[qe]`.

The `read_bands` name also carries two meanings across the codebase — "read a whole
calculation" (`vasp.py:54`) and "read a band structure" (`qe.py:69`). That ambiguity is
what let the drift happen silently.

**Recommendation.** Delete `d2d/io/` entirely. Move the caching — the only genuinely
useful thing in it — into `parse()` as a `cache=True` option, or into `workflows`. Then
`plotters/bandstructure.py:191` and `plotters/dos.py` stop reaching into `d2d.io`, and
there is one answer to "how do I load a calculation".

### (b) Plotters import parsers — this contradicts `d2d/CLAUDE.md`

`d2d/CLAUDE.md` states: *"The plotter and analyzer should take simple inputs, in the form
of the standardised data."* But:

| File | Import |
|---|---|
| `d2d/plotters/thermodynamics.py` | `from ..parsers import parse` |
| `d2d/plotters/molecule3d.py` | `from ..parsers import available, parse` |
| `d2d/plotters/orbitals.py` | `from ..parsers import parse` |
| `d2d/plotters/bandstructure.py` | `from d2d.io import load_electronic_structure` |

Each is a convenience "you can also pass me a path" branch (`_normalize_source`). It is
four copies of the same idea, it makes the plotters the widest layer in the dependency
graph, and it means a plotting bug can now be a parsing bug.

**Recommendation.** One helper — `workflows.read(source)` or similar — that turns "a path,
a folder, or an already-parsed object" into a core object. Called by the *scripts* and the
*GUI*, never by the plotters. Plotters take core objects, full stop. Roughly 80 lines
removed and one whole class of coupling gone.

### (c) `analysers/` vs `workflows/` costs a module pair per feature

Currently `analysers.equilibration.equilibration(thermo)` is the maths, and
`workflows.equilibration.check_equilibration(folder)` is find-files + maths + plot. The split
(pure vs. orchestration) is defensible and basically fine — but `analysers/__init__.py` is
**empty**, so the layer does not present itself at all, and as RDF, MSD and coordination
numbers arrive you will be writing roughly six files per feature (analyser, plotter,
workflow, GUI options widget, GUI run function, tests).

**Recommendation.** Do not restructure, but *populate* `analysers/__init__.py` with the
same registry treatment `parsers`, `workflows` and `gui.analyses` already have. Then
consider whether `workflows.X` can be a declarative `Workflow(...)` entry composing
`detect` + `analysers.X` + `plotters.X`, rather than a hand-written module each time.
Three registries already exist — make it four and the per-feature cost drops sharply.

### (d) Dead and stray files

| Path | Problem |
|---|---|
| `/config.py` | Header says `# d2d/config.py` but it sits at repo root, **nothing imports it**, and it uses `tomllib` (3.11+) while `pyproject.toml` declares `requires-python = ">=3.9"` |
| `/__init__.py` | Empty, 0 bytes; makes the *repo root* look like a package |
| `d2d/templates/__init__.py` | Empty package, nothing in it |
| `d2d/core/vibrations.py` | Exists, nothing references it — stub or dead code |
| `d2d/core/electronic.py:52` | Literally `# here some code` |
| `.pytest_cache/`, `.ruff_cache/` | Committed; belong in `.gitignore` |

A config file is a good idea — `config.py` just is not one yet. Either delete it or move it
into `d2d/` and wire it up.

### (e) Packaging: the library has no CLI

`pyproject.toml` ships only `d2d-gui`. Meanwhile `scripts/plot_thermo.py`,
`scripts/workflow.py` and `scripts/plot_orbitals.py` are excellent, self-documenting CLIs —
and they are invisible to anyone who `pip install`s the package. They even carry a
`sys.path` hack so they work when not installed.

**Recommendation.** One `d2d` console script with subcommands:

```
d2d plot thermo ...
d2d workflow equilibration runs/npt
d2d detect runs/npt
d2d gui
```

Cheap, and it is what makes the package usable in a job script on a cluster where no GUI
exists — which is where a large share of the users actually live.

### (f) Minor

- `d2d/parsers/vasp.py` and `d2d/parsers/qe.py` use absolute `from d2d.core...` imports
  while everything else uses relative `..core`. Cosmetic but inconsistent.
- `d2d/plotters/style.py` contains `from .style import PLOT_STYLE` — a self-import worth
  checking.
- `d2d/gui/analyses.py` (1110 lines) mixes the `Analysis` registry, ~16 Qt options widgets
  and the `draw_*` adapters. It grows with every new analysis. Split into
  `analyses/registry.py` + `analyses/options.py` + `analyses/draw.py` before it hits 2000.
- `d2d/gui/inputs_tab.py` (2266 lines, ~70 methods on one class). The docstring is superb;
  the natural seams are browser/tree, deck panel, series form, preview+edit panel.

---

## 2. Test health

`606 passed, 4 failed, 3 skipped` (85 s).

| Test | Cause |
|---|---|
| `tests/test_parsers.py::test_file_roles_says_what_a_parser_takes` | `gromacs.thermodynamics` now takes `edr`/`xvg` both optional; test still expects `{"xvg": True}` |
| `tests/test_parsers.py::test_every_parser_declares_at_least_one_file` | Same — asserts every parser has ≥1 *required* file; gromacs now has none |
| `tests/test_workflows.py::test_a_reference_run_is_found_and_checked[gromacs-gromacs]` | Needs `pyedr`, not in any extra, no skip guard |
| `tests/io/test_loader.py::test_load_electronic_structure_not_yet_implemented[qe]` | The io/parser drift described in §1(a) |

The first two come from the uncommitted GROMACS work. The "at least one required file"
invariant is a real one, and GROMACS genuinely violates it (either file will do). Either
relax it to "at least one file", or model "exactly one of these" explicitly in the role
system.

The third needs `pyedr` added to an optional extra plus a `pytest.importorskip`.

Also: `ruff` and `mypy` are declared in `[dev]` but ruff is not installed in the working
environment, there is no `[tool.ruff]` configuration, and there is no CI configuration
anywhere in the repository.

---

## 3. The GUI

Three tabs — Lab deck / Analysis / Inputs — over one shared `Session`. The concept is
right, and making Lab deck the first tab is an unusual and correct choice: it makes the app
about *the work*, not about *the files*.

### Improvements to what already exists

**1. Parsing blocks the UI thread.**
`Session.load()` -> `parse()` runs synchronously (`d2d/gui/session.py`). `sync_dialog.py`
and `send_dialog.py` both do the right thing with `QThread` workers; the actual data
loading does not. A 5 GB `.dcd` or a 40k-frame `-pos-1.xyz` freezes the window with no
feedback and looks like a crash. **Highest-impact GUI fix.** Reuse the existing
`PlanWorker` pattern, add a progress bar and cancel.

**2. Nothing persists between sessions.**
No `QSettings` anywhere. Window geometry, splitter positions, panel layout, which analyses
were open, the last folder, recent projects — all lost on close. Projects survive (they are
in the registry); everything else does not. Cheap to add, disproportionately improves how
the app feels.

**3. No way to get the numbers out.**
Export covers PNG/PDF/SVG/EPS/HTML and frames as xyz/pdb. There is no export of the *data*
behind a plot — no CSV anywhere in the codebase. Every user eventually wants the numbers
for Origin, Excel, or their own script. Add "Copy data" / "Export data (.csv)" to every
panel.

**4. One run per panel means no comparison.**
The biggest conceptual limit of the Analysis tab. Comparing *is* the job: T = 300 / 400 /
500, PBE vs PBE-D3, cell A vs cell B. Today that is four panels, four separate axes, four
different y-scales and no legend tying them together. **An overlay mode — N runs, one axes,
automatic legend, optional offset — is the feature that would most change how much the tab
gets used.**

**5. "Copy as Python".**
Every panel knows exactly the `parse(...)` + `plot_*(...)` call it just made. A button that
puts that on the clipboard turns the GUI into a teaching tool and a script generator, and
it is nearly free because the library API is already this clean. For a group tool this is
worth more than most new plot types.

**6. Errors are transient.**
`session.message` -> status bar is a one-line, vanishing channel. A parse failure on a
malformed file deserves a persistent log pane, with the traceback available on demand.

**7. The 3D viewer has no measurement tools.**
`web.py`'s out-of-process WebEngine probe is genuinely thoughtful defensive engineering.
But the viewer cannot measure: click two atoms for a distance, three for an angle, four for
a dihedral. That is the first thing people open a structure viewer to do.

**8. Discoverability.**
No menu bar, no keyboard shortcuts, no "what can I do with this folder?" affordance. The
`detect()` machinery is excellent and largely invisible. A summary panel — *"this folder
contains: a CP2K NPT run (12k frames), a Bader analysis, 3 restart files"* — would sell the
app in the first ten seconds.

---

## 4. Features worth adding, by community

### Solid-state / materials (VASP, CP2K, QE)

Closest to complete, and where the gaps are most glaring.

- **Band gap / band structure summary.** `vbm`, `cbm`, `homo`, `lumo`, `fermi_level` are
  parsed into `ElectronicStructure` and never reported. A one-line
  *"gap = 1.43 eV (indirect, Γ→X)"* readout under every band plot is ~30 lines and is the
  number everyone screenshots.
- **Band + DOS side by side** on a shared energy axis. The standard figure in this field.
  Both plotters exist; a composite does not.
- **Convergence scans** — cutoff, k-points, smearing. `analysers/equilibration` covers *MD*
  equilibration; SCF-parameter convergence is a different, equally universal chore, and
  `inputs/series.py` already generates exactly these run ladders. Closing the loop
  (generate ladder -> run -> read back -> plot E vs cutoff -> *"converged to 1 meV/atom at
  400 Ry"*) would be the app's flagship workflow.
- **Symmetry / space group.** `Structure.space_group` exists and is **never filled**.
  `spglib` is one small optional dependency giving space group, primitive cell, refined
  cell and Wyckoff positions. Very high value per line.
- **Equation of state / bulk modulus** from an E–V scan (Birch–Murnaghan). Again,
  `series.py` already generates the volume ladder.
- **Charge density / ELF isosurfaces** in the existing 3Dmol viewer (CHGCAR, cube files).
- **Formation energies / convex hull** for composition screening.
- **Phonons / IR / Raman.** `core/vibrations.py` is an empty promise. Even just parsing
  CP2K's `VIBRATIONAL_ANALYSIS` output, drawing a stick spectrum and animating a mode in
  the 3D viewer would be well received.

### MD / soft matter (LAMMPS, GROMACS, CP2K MD)

Currently: thermodynamics, equilibration, average-volume snapshots. The missing set, roughly
by how often it is needed:

- **RDF / g(r)**, with element-pair selection and PBC. The most-computed MD quantity that
  is currently absent.
- **MSD -> diffusion coefficient**, per species, with the Einstein fit and an honest error
  bar. The `statistical_inefficiency` machinery in `analysers/equilibration.py` is exactly
  what makes this trustworthy rather than decorative — this codebase is better positioned
  than most to do it *right*.
- **Coordination numbers, bond-length and bond-angle distributions.** For perovskites
  specifically (the test data is all FAPbI₃), the **octahedral tilt angle** is already
  stubbed in `ChiralDescriptors.octahedral_tilt_angle` and unimplemented — the group's own
  recurring task.
- **RMSD / RMSF** against a reference frame.
- **Density profiles along z** — essential for interfaces, slabs and membranes.
- **Velocity autocorrelation -> vibrational DOS** from an MD trajectory.
- **Block averaging** for error bars on any thermodynamic average.

### Bio / biomolecular (mostly GROMACS)

The thinnest area, and the one to deprioritise unless there are real users. The bio
community is well served by MDAnalysis / VMD / PyMOL and will not switch. A minimum
credible set would be: a selection language (`protein`, `resname LIG`, `within 5 of ...`),
hydrogen-bond analysis, secondary structure over time, radius of gyration, per-residue
contact maps. That is a large amount of work for a crowded niche.

**Opinion: do not chase bio.** The differentiator here is the *Lab deck + Inputs + sync*
half — nobody else offers "generate a temperature ladder, send it to the cluster, submit
it, sync it back, check equilibration" in one window. Bio users already have their analysis
tools; nobody has this workflow tool. Deepen materials/MD analysis, and make the workflow
half excellent.

---

## 5. Two cross-cutting features

### A. Close the loop between the Inputs tab and the Analysis tab

Today they are the two ends of the app with a cluster in between, and the human is the
wire. A run generated by `series.plan` already knows its own axis values (T = 300, 400,
500). If that provenance were written into the run folder (`.d2d/run.json`) and read back
by `detect`, the Analysis tab could offer *"plot volume vs temperature across this series"*
automatically.

This is the killer feature, and the codebase is already roughly 80 % of the way to it.

### B. A queue-aware run status view

The Lab deck's manual-by-design stance (`lab_deck_tab.py`: *"a job list that pretends to
know the queue is a job list that lies"*) is a defensible philosophy, but it is the wrong
trade for the one thing users check twenty times a day.

An explicit, user-triggered "Refresh queue" that runs `squeue -u $USER` over the ssh
already implemented in `sync/transfer.py`, timestamps the answer, and displays *"as of
14:32"* does not lie — it just saves twenty terminal round-trips. Same honesty, far less
friction.

---

## 6. Priority list

### Fix now — small, real

1. Delete `d2d/io/`, fold caching into `parse()` — kills the QE bug and a duplicate subsystem
2. Fix the 4 failing tests; add `pyedr` to an extra with `pytest.importorskip`
3. Delete `/config.py`, `/__init__.py`, `d2d/templates/`; gitignore the caches
4. Move parsers out of plotters (one `read(source)` helper)

### Next — structural, pays off with every feature

5. Thread the parsing in the GUI, with progress and cancel
6. Split `gui/analyses.py` and `gui/inputs_tab.py`
7. A `d2d` CLI with subcommands
8. Registry treatment for `analysers/` so a new analysis is ~1 file + 1 line

### Then — features, ranked by value / effort

9. Overlay/comparison mode in the Analysis tab
10. CSV export + "Copy as Python" on every panel
11. Band gap readout + band/DOS composite figure
12. RDF and MSD analysers
13. `QSettings` persistence
14. Series provenance -> automatic cross-run plots
15. `spglib` symmetry
16. Distance/angle measurement in the 3D viewer

---

## Summary

A well-architected codebase with clear invariants, unusually good documentation, and one
specific piece of architectural debt (`io/` vs `parsers/`) that is already causing real
breakage. The `inputs/` package is the strongest part and should be the model for how the
analysis side gets extended.

The GUI's concept is right; its gaps are all "obvious once someone uses it for a week" gaps
— threading, comparison, data export — rather than anything deep.
