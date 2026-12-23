# drag-and-dropper — roadmap

> Written 2026-08-20 · Sequenced from [`audit.md`](audit.md) (2026-08-13), re-checked against the
> working tree on 2026-08-20 · Horizon: 16 weeks, September–December 2026

> **Update 2026-12-23:** input-file generation (`d2d/inputs/`, the Inputs tab, the send dialog) and `d2d/io/` have since been removed; d2d now only reads, analyses and plots. Sections below that refer to them are historical.

A sequenced plan for the improvements identified in the August audit, ordered so that each phase
makes the next one cheaper. The first two weeks buy visibility; everything after that is only safe
once they land.

Day estimates are working days for part-time effort alongside research, and carry the usual
uncertainty. **Treat the ordering as the durable part of this plan, and the dates as negotiable.**

---

## Where things stand

| | |
|---|---|
| Code | 31k lines in `d2d/`, 9.6k in `tests/` |
| Tests | **11 failing** (4 a week ago), 477 passing, **101 skipped** |
| Why the skips | `tests/data/` is gitignored and absent from the checkout |
| CI | none — and `ruff`/`mypy` are declared in `[dev]` with no configuration |
| Coverage | 5 simulation packages (VASP, CP2K, QE, LAMMPS, GROMACS), 9 output formats |

None of the audit's "fix now" items had been started as of 2026-08-20.

---

## The schedule

```
                              Sep              Oct           Nov         Dec
week                    1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16
                      ┌───────────────────────────────────────────────────────────────┐
0  Ground truth       │███████◆                                                       │
1  Structural debt    │        ███████████◆                                           │
2  GUI survives a week│                ███████████████████◆                           │
3  Close the loop     │                        ███████████████████◆                   │
4  Analysis depth     │                                ███████████████████            │
5  Release & FAIR     │        ┄┄┄┄┄┄┄                             ███████████████◆   │
                      └───────────────────────────────────────────────────────────────┘
                                ↑ licence + README, pulled forward     ◆ = milestone
```

Overlaps are deliberate: phase 3 starts before phase 2 finishes because it consumes phase 2's
comparison mode.

---

## Phase 0 — Ground truth
**Weeks 1–2 · ~4 days**

Do this first or the rest is guesswork. The failure count went 4 → 11 unnoticed in a week, and the
suite reports a different verdict on every machine because `tests/data/` is gitignored and absent
from the checkout.

| Task | Effort |
|---|---|
| Commit a trimmed fixture set — a few hundred KB of real runs — or generate it in `tests/conftest.py` | 1.5 d |
| GitHub Actions running `pytest` and `ruff` on every push | 0.5 d |
| Add a `[tool.ruff]` section to `pyproject.toml` | 0.5 d |
| Fix the 11 failures; give every data-dependent test the same skip guard its neighbours have | 1.5 d |

**Ships:** a green suite that stays green, on any machine, without you looking.

---

## Phase 1 — Pay the structural debt
**Weeks 3–5 · ~5 days · needs phase 0**

There are two parallel systems for loading an electronic structure, and the second has already
drifted — `load_electronic_structure(dir, code="qe")` raises `IsADirectoryError`. Every feature
built before this is fixed is built on the fork.

| Task | Effort |
|---|---|
| Delete `d2d/io/`; fold its caching into `parse(cache=True)` | 1.5 d |
| One `workflows.read(source)` helper for "path, folder, or parsed object" | 1 d |
| Remove the parser imports from all four plotters — they take core objects only | 1.5 d |
| Give `analysers/__init__.py` the registry treatment the other three layers have | 1 d |
| Delete `/config.py`, the root `__init__.py`, `d2d/templates/`; gitignore the caches | 0.5 h |

Plotters currently reaching backwards: `plotters/bandstructure.py:191`, `plotters/orbitals.py:322`,
`plotters/thermodynamics.py:20`, `plotters/molecule3d.py:307`.

**Ships:** one answer to "how do I load a calculation", ~200 fewer lines, the QE bug gone.

*You cannot safely delete a subsystem without a trustworthy suite — hence the ordering.*

---

## Phase 2 — A GUI that survives a week of use
**Weeks 5–9 · ~10 days · needs phase 1**

These are the gaps that show up on day three, not day one. Comparing runs *is* the job —
T = 300 / 400 / 500, PBE vs PBE-D3 — and today that is four panels with four y-scales and no
shared legend.

| Task | Effort |
|---|---|
| Thread `Session.load()` with progress and cancel — copy the `QThread` worker in `sync_dialog.py` | 2 d |
| Overlay mode: N runs, one axes, automatic legend, optional offset | 4 d |
| CSV export and "Copy data" on every panel — there is no CSV anywhere in the codebase | 1.5 d |
| "Copy as Python" — each panel already knows the exact `parse()` + `plot_*()` it ran | 1 d |
| `QSettings` for geometry, splitters, last folder, open analyses | 1 d |
| A persistent log pane so a parse failure outlives the status bar | 0.5 d |

**Ships:** v0.2 — the first version worth handing to someone outside the group.

---

## Phase 3 — Close the loop
**Weeks 8–12 · ~10 days · needs phase 2's overlay mode**

**The strategic one.** A run generated by `series.plan` already knows its own axis value. Write that
into the run folder, read it back in `detect()`, and the human stops being the wire between the
Inputs tab and the Analysis tab. Nobody else offers this, and the codebase is most of the way there.

| Task | Effort |
|---|---|
| Write series provenance into `<run>/.d2d/run.json` at generation time | 2 d |
| Teach `workflows/detect.py` to recognise a series and read its axis back | 2.5 d |
| Cross-run plots: "plot volume vs temperature across this series", offered automatically | 3.5 d |
| Queue-aware status: a user-triggered `squeue -u $USER` over the existing ssh, stamped "as of 14:32" | 2 d |

**Ships:** generate a ladder → submit → sync → check equilibration → plot, without leaving the window.

*Cross-run plots are overlay plots with a known axis, which is why this follows phase 2 rather than
duplicating it.*

---

## Phase 4 — Analysis depth
**Weeks 10–14 · ~10 days · needs phase 1's analysers registry**

The widest gap in the project is between what d2d *parses* and what it *tells you*. `vbm`, `cbm` and
`fermi_level` are all parsed and never reported. Ordered by value per line.

| Task | Effort |
|---|---|
| Band gap readout — *"gap = 1.43 eV (indirect, Γ→X)"* under every band plot | 0.5 d |
| Band + DOS side by side on a shared energy axis — the standard figure in the field | 1.5 d |
| RDF / g(r) with element-pair selection and PBC | 2.5 d |
| MSD → diffusion coefficient, per species, with an error bar from `statistical_inefficiency` | 3 d |
| Octahedral tilt angle — stubbed in `ChiralDescriptors`, and the group's own recurring FAPbI₃ task | 2 d |
| `spglib` symmetry to fill `Structure.space_group`, which is never populated | 0.5 d |

**Ships:** the numbers people actually screenshot for papers.

*Without the registry from phase 1, each of these costs roughly six files instead of one.*

---

## Phase 5 — Release & FAIR
**Weeks 13–16 · ~6 days**

The licence and README are worth doing in **week 3** regardless — they cost an afternoon and they
are what makes a FAIR claim literally true rather than aspirational. The rest of this phase is what
makes d2d usable where there is no GUI: a cluster job script.

| Task | Effort |
|---|---|
| `LICENSE` (MIT or BSD) and a real `README.md` — it currently holds agent instructions | 0.5 d |
| Public repository, tagged release, Zenodo DOI to cite | 0.5 d |
| A `d2d` console script: `d2d workflow equilibration runs/npt`, `d2d detect`, `d2d gui` | 2 d |
| Split `gui/inputs_tab.py` (2483 lines) and `gui/analyses.py` along their natural seams | 3 d |

**Ships:** v1.0 — installable, citable, and runnable from a batch script.

---

## Milestones

Five checkpoints, each one a thing you can demonstrate rather than a percentage.

| End of | Milestone | How you know it happened |
|---|---|---|
| Week 2 | Green on arrival | A fresh clone runs the full suite and passes, with a CI badge to prove it |
| Week 5 | One loading path | `d2d/io/` is gone, QE loads, no plotter imports a parser |
| Week 9 | v0.2 — usable by someone else | Three runs overlaid on one axes, exported to CSV, without a freeze |
| Week 12 | The loop closes | A generated temperature ladder plots volume vs T with nobody typing a path |
| Week 16 | v1.0 — public and citable | A DOI, a licence, and `d2d workflow` running inside a Slurm script |

---

## One thing deliberately not on this plan

**Do not chase the bio / biomolecular community.** A credible offering there means a selection
language, hydrogen bonding, secondary structure and contact maps — a large amount of work in a niche
where MDAnalysis, VMD and PyMOL are entrenched and users will not switch.

The differentiator is the Lab deck + Inputs + sync half: nobody else offers "generate a temperature
ladder, send it to the cluster, submit it, sync it back, check equilibration" in one window. Deepen
materials and MD, and make the workflow half excellent.
