# Drag-and-dropper
## Library to perform post analysis of DFT calculations using common codes
> Authors: Ettore Bartalucci, Evan Vasey, Alice Piantavigna \
> Affiliation: EPFL Lausanne \


## Structures and trajectories
A `Structure` (`d2d/core/structure.py`) is one snapshot: species, cartesian
positions in Angstrom, a cell when the file gives one, and whatever else it
gave. Nothing is required, since no two formats say the same things. Per-atom
quantities with no field of their own (residue names, occupancies, atom types,
Bader volumes) live in `arrays`, per-frame ones (step, time, comment) in
`info`, so nothing read is thrown away:

    s.positions            # (N,3), Angstrom, cartesian; s.fractional converts
    s.species, s.labels    # ['C','H',...] and the names the file used
    s.cell, s.pbc          # (3,3) rows = A,B,C; s.cell_parameters() -> a,b,c,α,β,γ
    s.arrays['charge']     # per atom; s.get(name) for anything, None if absent
    s.bonds, s.bond_orders # (M,2) 0-based pairs, from a mol2 or a CONECT

A `Trajectory` (`d2d/core/trajectory.py`) is a sequence of them, and behaves
like one: `len(t)`, `t[0]`, `t[10:20]`, `for frame in t`. On top of the frame
axis it has `t.positions` (n_frames,N,3), `t.cells`, `t.get('time')` and
`t.set_cells(...)`, which is how a box read from a separate file (a CP2K
`.cell`) is put on the frames of the position file.

### Plain formats (no code owns them): `d2d/parsers/structures.py`
| Format | Reader | Read from it |
| --- | --- | --- |
| .xyz  | `read_xyz`  | plain or extended (`Lattice=`, `Properties=`), and the ` i = , time = , E = ` comment CP2K writes |
| .pdb  | `read_pdb`  | CRYST1 cell and space group, atom names, elements (guessed when the column is blank), residues, occupancy, B factor, CONECT bonds, one frame per MODEL or per END |
| .mol2 | `read_mol2` | one frame per `@<TRIPOS>MOLECULE`: atom types, partial charges, substructures, bonds with their order, CRYSIN cell |
| .dcd  | `read_dcd`  | positions and box of CHARMM/NAMD/LAMMPS; names nothing, so it takes an optional topology file |

Every reader takes `start`, `stop`, `step` and skips the frames it was not
asked for without parsing them, which is what makes a multi-GB `.dcd` or
`.xyz` usable: `read_dcd("out.dcd", topology="system.pdb", step=10)`.

### Through `parse`
    parse("xyz",  "trajectory", {"xyz": "run-pos-1.xyz"})
    parse("pdb",  "structure",  {"pdb": "system.pdb"})
    parse("mol2", "structure",  {"mol2": "ligand.mol2"})
    parse("dcd",  "trajectory", {"dcd": "out.dcd", "topology": "system.pdb"})
    parse("cp2k", "trajectory", {"pos": "run-pos-1.xyz", "cell": "run-1.cell"})
    parse("lammps", "trajectory", {"dcd": "out.dcd", "topology": "system.pdb"})

CP2K is the case where two files meet: the energy CP2K writes above each frame
is converted from Hartree to eV, and the `.cell` file gives every frame its
box, matched on the MD step so a strided read still lines up. Its `pos` file is
read in whatever format `MOTION%PRINT%TRAJECTORY%FORMAT` wrote it — `.xyz`,
`.pdb` or `.dcd` — picked by the extension.


## Charge 
plot charges of a molecule in 3D. For example you have resp fitted or bader analysis and want to see how the charges are distributed.

### Plotting them: `d2d/plotters/charges.py`
The same call whatever the charges came from, since the parsing layer hands
over a Structure and the charges are one of its per-atom arrays:

    plot_charges(structure)                                  # already parsed
    plot_charges({"mol2": "ligand.mol2"}, "mol2")            # files to read
    plot_charges({"acf": "ACF.dat", "topology": "s.pdb"}, "bader")
    plot_charges(structure, output_file="charges.html")

    python scripts/plot_charges.py -s mol2 -f mol2=ligand.mol2
    python scripts/plot_charges.py -s bader -f acf=ACF.dat -f topology=s.pdb \
                                   --protons 'C=4 H=1 S=6'

What comes out is a page: the atoms as spheres coloured by their charge, red
where it is negative and blue where it is positive as an electrostatic map is
drawn (`colormap="bwr"` turns it round), turned and zoomed with the mouse,
hovered for the value of one atom, `values on the atoms` for all of them, and
`png` for a picture of the view. It opens in a browser, or is written where
`output_file` says.

* `charge='auto'` (default) takes the first charge the structure has, so a net
  charge before the electron count of a Bader analysis; `charge='ddec'` names
  the array when a code calls it something else.
* `size_by='charge'` draws the atoms larger where the charge is larger, so the
  sign and the size are both there at a glance.

**A Bader analysis counts electrons, not charge.** ACF.dat holds the electrons
in the volume around each atom; the charge is what is left once the positive
side of the atom is put back, and the file cannot know how much of it the
calculation kept. `protons` is that side:

    plot_charges(bader, protons="Z")                 # all-electron: every
                                                     # proton, from the table
    plot_charges(bader, protons={"C": 4, "H": 1, "S": 6})   # pseudopotentials
    plot_charges(bader, protons=6)                   # the same for every atom

    net_charges(structure, "Z")                      # the numbers, no plot

Given it, the legend says `charge (e)` and the atoms are painted by the net
charge; left out, the electron count is plotted as the count it is and the
legend says so. On the command line it is `--protons 'C=4 H=1 S=6'` or
`--protons Z`; in the window it is the `protons` field, which appears next to
`colour by` whenever the chosen quantity is a count of electrons. The parser
can do it at load time instead - `parse(..., valence={"C": 4})` fills
`arrays['charge']` - which is the same subtraction one step earlier.
* Anything else per atom — a Bader volume, a B factor, a coordination number —
  is the general viewer with the name of that quantity, below.

### The 3D view itself: `d2d/plotters/molecule3d.py`
`plot_charges` is this viewer with the defaults a charge wants; it is general
and takes any structure and any per-atom quantity:

    view_molecule(structure)                     # coloured by element
    view_molecule(structure, "bader_volume", colormap="viridis", unit="A^3")
    view_molecule(trajectory, "charge", frame=10, style="spacefill")
    molecule_html(structure, "charge")           # the page, for embedding it

Everything that decides how the picture looks — the colour of each atom, its
radius, the legend, the text of every label — is worked out in Python and
handed to 3Dmol.js as plain data; the drawing is all it does. Options:
`color_by` (a name the structure holds, or an array of one number per atom),
`colormap` (`bwr`, `coolwarm`, `seismic`, `viridis`, `plasma`, `gray`, any
matplotlib one when matplotlib is installed, `_r` for the reverse), `vmin`,
`vmax`, `center` (0 by default when the values have both signs, so that the
middle colour means exactly zero), `size_by`, `style` (`ball and stick`,
`spacefill`, `stick`, `wireframe`), `bonds` (`auto` by distance, `file` as the
file states them, `none`), `show_cell`, `unit`, `title`, `background`.

For a trajectory, `animate=True` plays it (`max_frames` subsampled evenly,
`frame_interval` ms apart; the page has play, step, a slider and a speed
control). The cell is drawn per frame, so the box of an NPT run breathes as it
did rather than staying the first one.

The framework of a metal-halide material: `polyhedra=True` draws the
coordination polyhedra, by default the halides within `polyhedra_cutoff`
(3.8 Å) of every framework metal, so the PbI6 octahedra of a perovskite. A
centre that has fewer in reach - five next to a vacancy, four, three - gets
the polyhedron it actually has, nothing is completed. `polyhedra_centers`,
`polyhedra_vertices` (symbols), `polyhedra_color` (None: the centre's element
colour), `polyhedra_opacity`, `polyhedra_edges`. Across a periodic boundary a
polyhedron is drawn whole, next to its centre. `hide="H C N"` leaves elements
out of the picture, which with the polyhedra is the inorganic framework alone:

    view_molecule(trajectory, animate=True, polyhedra=True, hide="H C N")

Finding them is the analyser `d2d/analysers/polyhedra.py`, which works on any
Structure: `coordination_polyhedra(structure, centers, vertices, cutoff)`
gives one `Polyhedron` (centre, vertex indices, positions, distances, `n`) per
centre, and `coordination_summary` counts them by coordination number.

Nothing has to be installed for it: the page takes 3Dmol.js from a CDN. For a
page that needs no network — a cluster, a laptop on a train — put a copy next
to the plotter and it is inlined instead:

    curl -o d2d/plotters/assets/3Dmol-min.js \
         https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.0.4/3Dmol-min.js

or name one in `D2D_3DMOL`, or pass `javascript=<path>`; `javascript='cdn'`
forces the CDN back.

### Bader
* Files: ACF.dat, .pdb
* Values: charge (N), name (N), x (N), y (N), z (N)     where N is the number of atoms
* `parse("bader", "structure", {"acf": "ACF.dat", "topology": "system.pdb"})`
  gives a Structure with `arrays['bader_charge']` (electrons in the volume),
  `arrays['bader_volume']` and `arrays['min_dist']`. The atoms are named by
  the topology file, which ACF.dat does not name.
* Net charges need the valences the pseudopotentials used, which the file does
  not know: `parse(..., valence={"C": 4, "H": 1, "S": 6})` fills
  `arrays['charge']` with valence - electrons.
* Length unit: bader writes the unit of the density file it read, Angstrom for
  a VASP CHGCAR and Bohr for a cube, and says which nowhere. It is found by
  putting the positions next to the topology; `positions_unit='Bohr'` or
  `'Angstrom'` settles it by hand.
* `read_bcf` and `read_avf` read BCF.dat (one line per Bader maximum) and
  AVF.dat (the volumes each atom is made of).
### mol2
* Files: .mol2
* Values: charge (N), name (N), x (N), y (N), z (N)     where N is the number of atoms
* `read_mol2` puts them in `arrays['charge']`, with `info['charge_type']`
  saying which charge model wrote them.

## Orbitals, projection on AO
Plot in 3D the contribution of different AO to the Kohn-Sham orbitals from your DFT calc.

### The data structure: `d2d/core/atomic_orbitals.py`
`AtomicOrbitals` holds a calculation's molecular orbitals as the basis writes
them, and nothing is required of it, as everywhere else in the core:

* `coefficients` (n_spin, n_ao, n_mo), `eigenvalues` and `occupations`
  (n_spin, n_mo) — the energies in eV.
* `ao_atom`, `ao_label`, `ao_species`: which atom and which basis function each
  row of the coefficients is (`0`, `'3py'`, `'N'`). A restart file says none of
  this, which is why the AO matrix print is needed.
* `structure`: the geometry the orbitals belong to, a plain `Structure`.

The closed-shell case still has a spin axis, of length one, so nothing
downstream has to ask. What comes out of it:

    orbitals.homo(), orbitals.lumo()      from the occupations, so a smeared
                                          run does not shift them
    orbitals.index("homo-1")              orbitals by where they are
    orbitals.label(37)                    'MO 37 (HOMO)'
    orbitals.weights(37)                  (n_atoms,) how much sits on each atom
    orbitals.ao_weights(37)               the same per basis function
    orbitals.shell_weights(37)            {'s': (n_atoms,), 'p': ..., 'd': ...}

The weight is **SCPA**: the coefficient squared, normalised over the orbital.
It needs no overlap matrix, so a wavefunction restart is enough, and it runs
0..1 and sums to 1 over the atoms, which makes two orbitals — or two
calculations — comparable.

### CP2K
* Files: `-RESTART.wfn` (the coefficients), `-ao_matrices-*.Log` (what the rows
  are), `.pdb`/`.xyz` (where the atoms are; optional, but a 3D view needs it).
* `parse("cp2k", "atomic_orbitals", {"wfn": ..., "ao": ..., "topology": ...})`
* `read_wfn` reads the restart as unformatted Fortran records — written out
  here, so nothing beyond numpy is needed — and `read_ao_labels` reads the row
  headings of any printed AO matrix (`matrix="OVERLAP MATRIX"` picks one; the
  first there is by default). Only the first block of columns is read, so a
  20 MB per-iteration dump costs a fraction of a second.
* The restart is in Hartree and comes out in eV; `convert_units=False` keeps it.
* A wfn and an AO print from different runs are refused rather than silently
  mismatched, on the AO count.

### Plotting them: `d2d/plotters/orbitals.py`

    plot_orbital(orbitals)                     # the HOMO, in 3D
    plot_orbital(orbitals, mo="lumo+1", spin=1)
    plot_orbital({"wfn": ..., "ao": ..., "topology": ...}, "cp2k", mo="homo-1")
    plot_levels(orbitals, mo="homo", window=30)      # the eigenvalue diagram
    weight_table(orbitals, "homo", top=10)           # the numbers, no plot

    python scripts/plot_orbitals.py -s cp2k -f wfn=run-RESTART.wfn \
           -f ao=run-ao_matrices-1_0_1.Log -f topology=run.pdb --mo homo
    python scripts/plot_orbitals.py ... --levels     # the diagram
    python scripts/plot_orbitals.py ... --list       # the frontier orbitals
    python scripts/plot_orbitals.py ... --table      # atoms carrying the MO

`plot_orbital` is the 3D viewer of the charge plots with the weights in place
of the charges: grey where the orbital is not and red where it is (`colormap`),
the atoms carrying it drawn larger (`size_by_weight`), and the hover giving the
s/p/d split of each atom. `plot_levels` is an ordinary matplotlib figure — one
column per spin channel, occupied levels blue, empty grey, the chosen one red,
the gap written under it — so it lives in a plot panel like any curve.

Note the second argument of both is the *code*, needed only when files are
handed over; an orbital goes in `mo=`, and passing one positionally is refused
rather than quietly ignored.


## Band alignment
Where the band edges of one calculation sit relative to another's, and to the
vacuum: what a work function, an ionization potential or a valence band offset
is actually computed from.

A DFT eigenvalue has no absolute meaning — each calculation puts its zero
wherever its own electrostatics fell — so a VBM from a bulk cell and a vacuum
level from a slab cannot be subtracted as they stand. What transfers is a band
edge measured against the **average electrostatic potential of the material
around it**, and that average is the same quantity in both calculations. The
whole procedure is: compute that average on each side, subtract, and read
everything else off.

### The data structure: `d2d/core/electronic.py`
`ElectrostaticPotential` holds the potential of a calculation and, always, the
one curve the alignment needs out of it:

* `profile` (N,) the potential averaged over the plane perpendicular to the
  surface normal, in eV, and `coordinates` (N,) the distance along that normal
  in Angstrom.
* `axis` which cell vector the profile runs along, `cell`, `shape`.
* `grid` (nx, ny, nz) the full array — only when it was asked for, because a
  converged slab is tens of millions of points.
* `structure` the atoms the volumetric file carried, as a plain `Structure`.

`height` is the interlayer spacing rather than the length of the cell vector,
so a sheared cell measures the distance the profile really covers; `shifted(d)`
is the same potential moved in energy, which is what an alignment does to one.
An `ElectronicStructure` carries one as `potential`.

### Reading one: `d2d/parsers/cube.py`
A Gaussian cube belongs to no code, so the format stands on its own next to
`.xyz` and `.pdb`:

    parse("cube", "potential", {"cube": "run-v_hartree-1_0.cube"})
    parse("cube", "structure", {"cube": "run-v_hartree-1_0.cube"})   # header only
    parse("cp2k", "electronic", {"pdos": ..., "hartree": "run-v_hartree-1_0.cube"})

* The file is walked in blocks and the planar average accumulated as it goes,
  so a few hundred megabytes costs a few seconds and no memory; `keep_grid=True`
  keeps the whole array when a 3D plot wants it.
* Units come out canonical — a cube writes Hartree and Bohr (or Angstrom, which
  it says through the sign of its grid counts), and eV and Angstrom come back.
* `write_profile(potential, "run.dat")` writes the planar average out as a few
  kilobytes, and `parse("cube", "potential", {"cube": "run.dat"})` reads it back
  in a fraction of a second. That `.dat` is the format the plot_hartree_cube.py
  scripts used, so projections written by those are read here unchanged.

### The procedure: `d2d/analysers/alignment.py`
Three steps, each its own function so any one can be checked:

    planes = plane_minima(potential)         # where the atomic planes are
    period = layer_spacing(potential)        # and how far apart
    smooth = macroscopic_average(potential, period)

    bulk = reference(bulk_potential, method="whole", vbm=-4.31, cbm=-1.61)
    slab = reference(slab_potential, method="plateau", vacuum="right", fermi=-5.21)
    lineup = align(bulk, slab)
    print(lineup.describe())

`reference` reduces one calculation to what the alignment needs. How its
electrostatic reference is taken is the one real choice, and there are four:

| `method` | the average is | when |
|---|---|---|
| `whole` | the mean of the entire cell | a true bulk cell, where it is exact: a neutral periodic cell's planar average integrates to zero, so nothing is chosen by hand |
| `plateau` | the mean between two atomic planes, `planes=(1, -2)` saying which | the workaday choice for a slab |
| `window` | the mean over `window=(z0, z1)` in Angstrom | the most transparent one: say where the interior is |
| `macroscopic` | the [macroscopic average](https://doi.org/10.1103/PhysRevLett.61.734) — the profile convolved with a square window one lattice period wide — read in the middle | when the slab has enough layers for its middle to be bulk-like; insensitive to exactly where the middle is taken, which the other three are not |

`vacuum=` says which face the vacuum level is read from — `'auto'` (the higher
of the two), `'left'`, `'right'`, `'max'`, a number, or `None` for a cell with
no vacuum in it. Both faces are always kept: a slab with a dipole across it puts
the vacuum at a different height on each side, and `dipole` is how far apart.
The band edges come from `vbm=`/`cbm=`/`fermi=`/`band_gap=`, or from an already
parsed run with `levels=electronic_structure`.

`align(bulk, slab)` subtracts, and reports every difference that means
something once the two are on one scale:

    lineup.delta_v                 # the shift onto the bulk's zero — the whole of it
    lineup.delta_p                 # how far the slab moves the vacuum level
    lineup.delta_work_function     # which, for two slabs of the same material, is this
    lineup.fermi_offset            # and how far from that the two really are
    lineup.ionization_potential    # bulk VBM below the slab's vacuum
    lineup.electron_affinity       # and its CBM
    lineup.valence_offset          # the lineup between the two calculations' own edges
    lineup.conduction_offset
    lineup.values                  # all of them as plain numbers, for a script

`delta_work_function` is asked two ways depending on what it has. With only the
potentials it is `delta_p` — two slabs of the same material share an interior,
so on the common reference their Fermi levels coincide and the whole of the
change is in where they put the vacuum. Given **both** Fermi levels it is the
two work functions' difference instead, each taken inside its own calculation
where the vacuum and the Fermi level are already on one zero and no alignment
is needed. The two differ by exactly `fermi_offset`, so a `fermi_offset` far
from zero says the two interiors are not as alike as `delta_p` assumed, or that
a reference window is in the wrong place. The report says which route it took.

Nothing is required: a side that says nothing about its levels contributes
nothing to the report rather than raising.

Given raw potentials instead of references, `align` makes them itself, and the
two sides are told apart by a prefix:

    align(bulk_cube, slab_cube, bulk_method="whole", bulk_vbm=-4.31,
          slab_method="plateau", slab_vacuum="right")

### Plotting it: `d2d/plotters/alignment.py`

    plot_potential(reference)               # one planar average and its reference
    plot_alignment(lineup)                  # both, and the levels that follow
    plot_alignment(lineup, panels="levels", output_file="alignment.png")

    python scripts/band_alignment.py -b bulk-v_hartree-1_0.cube \
           -s slab-v_hartree-1_0.cube --bulk-vbm -4.31 --bulk-gap 2.70
    python scripts/band_alignment.py -s slab.cube --profile slab.dat   # cache it
    python scripts/band_alignment.py -b bulk.dat -s slab.dat -n        # numbers only

The left panel is both planar averages with the shift applied, so the two
interiors sit on top of each other — **that superposition is the check**: if
they do not, the numbers underneath mean nothing, and the window the reference
was taken over is the thing to move.

They are lined up along z as well as in energy, since two calculations rarely
have the same cell height — a passivator adds to one of them — and drawing each
from its own zero puts the two slabs side by side instead of on top of each
other. `origin` says what they are lined up on: `centre` (default) puts z = 0
at the middle of each cell, where a slab built by hand usually is; `planes` at
the middle of the atomic planes found, which is where the slab is when it is
not centred; `cell` leaves each where its own calculation numbered it, which is
the frame a `window` is typed in. The axis label says which frame is being
shown.

The right panel is the level diagram: vacuum, CBM and VBM of each side on the
common scale, with the offsets under it.

### In the window
`Band alignment` is on the Analysis panel's menu like any other plot. It is the
one analysis wanting two runs of the *same* kind, so it has two menus rather
than one: **slab** (the run being aligned) and **bulk** (the reference, and
optional — with only a slab, its profile is drawn and reduced on its own).

The top row of controls is one group per side — how its reference is taken,
whatever that method needs to know, and which face its vacuum is read from —
and then the band edges of both, typed as
`bulk vbm=-4.31 cbm=-1.61, slab fermi=-5.21`. The bottom row is the drawing:
which panels, which side is shifted in energy, what the two are lined up on
along z (`z from`), and whether the atomic planes and the macroscopic average
are marked. Everything the alignment found goes to the
panel's summary beside the picture, since there are a dozen numbers and the
picture is the check that they mean anything.

Each potential in the folder is offered as a run of its own (see *Detection*),
so two slabs written side by side are both on both menus and choosing one is
what reads it. Two calculations in two folders work as well: a run already read
stays loaded when the folder being looked at changes, so the second joins the
first rather than replacing it.


## Saving a parsed run: `d2d/writers/`
Parsing a 100 MB trajectory takes seconds, and a project that opens it in five
places pays that five times. So a core data structure can be written out as it
stands and read straight back:

    from d2d.writers import save

    save(trajectory, "run.d2d.npz")          # what it is decides how it is written
    save(thermo, project_folder)             # into <project>/.d2d/
    parse("d2d", "trajectory", {"file": "run.d2d.npz"})

On the reference CP2K run: 102 MB of `.xyz` + `.cell`, 2025 frames of 768
atoms — **3.7 s to parse, 0.2 s to load**, in a 35 MB file.

There is a writer per core data structure in `d2d/writers/saved.py`
(`structure`, `trajectory`, `thermodynamics`, `atomic_orbitals`) and a matching
reader in `d2d/parsers/saved.py`, registered as the software `d2d` so the
parsing layer treats a saved run like any other file:

    parse("d2d", "structure",       {"file": ...})
    parse("d2d", "thermodynamics",  {"file": ...})
    parse("d2d", "atomic_orbitals", {"file": ...})

`save` picks the writer from what it is given, so there is nothing to name;
`write(data, path, "trajectory")` says it out loud when that is wanted.

### The format
A numpy archive, so nothing but numpy is needed and `numpy.load` alone is
enough to look inside one. Every array goes in under its own name, and
everything that is not one — the flexible dicts, the scalars, which structure
this is — goes in as a single JSON entry:

    run.d2d.npz
      __d2d__        {"structure": "trajectory", "version": 1, "frames": "stacked", ...}
      positions      float64 (2025, 768, 3)
      cells          float64 (2025, 3, 3)
      species        <U2     (768,)
      arrays/charge  float64 (2025, 768)
      info/step      int64   (2025,)

Names are flat and '/' says where a value belongs: `arrays/charge` is per atom,
`info/step` per frame, `structure/positions` the geometry a set of orbitals is
drawn on. A run whose frames are alike — an MD run — is stacked along the frame
axis; one whose frames differ (a mol2 of two molecules) is written frame by
frame, and the header says which. A file from a newer d2d is refused rather
than read wrong, and asking for the wrong structure says which one it holds.

Nothing here detects anything: a saved file is loaded because it is named, the
way every other file is. Autodetection is left for later, as are the options
around it.

### In the window
The `Save…` button under the run list of the **Analysis** tab writes the
selected run to `<folder>/.d2d/<name>.d2d.npz`. The folder then offers it back
as the software `d2d` like any other run it holds — the same list, with no
special case anywhere; `Load run…` names it by hand when that is wanted.

## Workflows: `d2d/workflows/`
The steps taken over and over, each written down once. Point at the folder a
run is in and get the answer — no code named, no file roles filled in:

    from d2d.workflows import run_workflow, available

    result = run_workflow("equilibration", "runs/npt")
    print(result.summary)          # in words
    result.values                  # the same as numbers
    result.draw(figure)            # the picture that goes with it

    python scripts/workflow.py equilibration runs/npt -o equilibration.png
    python scripts/workflow.py --detect runs/npt     # what is in that folder
    python scripts/workflow.py --list                # what workflows there are

Nothing here needs the window, and the window adds nothing to it: a panel of
the Analysis tab calls exactly these functions.

### Detection: `d2d/workflows/detect.py`
The one place in the library allowed to guess, so that the parsing layer under
it stays exact.

    detect(folder)                      everything that could be read here
    detect(folder, "thermodynamics")    only what an equilibration check needs
    detect_one(folder, "thermodynamics")the best of them, or an error
    role_files(folder, "cp2k", "atomic_orbitals", "topology")
                                        the files a role was chosen from

**No code is named in it.** Each parser says what its own files are called, in
a `FILES` table next to the reader that takes them:

```python
# d2d/parsers/cp2k.py
FILES = {
    "thermodynamics": {"ener": "*.ener"},
    "trajectory": {"pos": ("*-pos-*.xyz", "*-pos-*.pdb"), "cell": "*.cell"},
}
```

so adding a code is one file to write — parser, roles and patterns together —
and the detector needs no edit. `parsers.file_patterns(software, structure)`
reads them back.

Candidates are ranked: complete before partial, then a saved run (below), then
how *particularly* the file was recognised — `ACF.dat` by name beats `*.pdb` by
extension, which is what keeps a GROMACS `md.log` from being read as LAMMPS —
then how many files matched, then the most recent. A parser none of whose
required files are present is not offered at all, so a lone `.pdb` does not
make a folder a Bader analysis.

**A folder need not be one run.** A passivation study writes the potential of
both slabs side by side, and a folder of two `.ener` files is two runs, so
each file that can play a parser's *main* role — the first it requires, or its
first of all when it requires none — is offered as a run of its own, newest
first:

    cube potential - passivated-v_hartree-1_0.cube
    cube potential - pristine-v_hartree-1_0.cube

Only the main role is varied. One candidate per file of *every* role at once
would be their product, and a folder of five `.pdos` and three `.out` is not
fifteen runs; every other role is filled by the most recently written file its
patterns match. That is a guess, and a run that wrote five `.pdb` is where it
goes wrong: `role_files(folder, software, structure, role)` gives all of them,
newest first — what the guess chose between — so that whatever offers a way of
changing it (the window's `Change files…`, see *Analysis*) can say what else
was there.

`*.xyz` cannot tell a folder of several runs from a folder of one run's
frames, so `most=` (25 by default) caps how many runs one parser may be
offered as, dropping the oldest. `detect_one` and the workflows still take the
newest, as they always did.

Only the files sitting in the folder are considered (and its `.d2d` folder),
not what its subfolders hold.

### Saved runs are preferred
A run already parsed and saved (see *Saving a parsed run*) is offered before
the files it came from — same data, a fraction of the time (15× on the
reference CP2K trajectory). `force_parse=True`, or the checkbox in the window,
ranks it last instead and reads the code's own files again, which is what to do
when the run has grown since it was saved.

### Equilibration: the first workflow
`d2d/analysers/equilibration.py` does the arithmetic, `d2d/plotters/equilibration.py`
draws it, and `d2d/workflows/equilibration.py` ties the two to a folder. For each
quantity (temperature and potential energy by default, any of them on request):

* **mean ± spread**, computed after equilibration, not over the whole run;
* **the error on that mean**, counting the correlation between frames — an MD
  run's frames are not independent samples, and `statistical_inefficiency`
  measures by how much (often a factor of 100);
* **the drift**, a straight line through the run, in units per picosecond, and
  whether it is large enough to matter against the run's own spread;
* **where the run settled**: the later of two answers — the cut leaving the most
  independent samples (the standard criterion, no threshold chosen) and the end
  of the ramp the run started with (`burn_in`). The second is needed because the
  first is fooled by a short, sharp transient in a long run that wanders slowly:
  dropping 3% of the frames buys no independent samples, so the criterion keeps
  them, and an average over the ramp is wrong all the same. `analysers/volume`
  has always used this pair; the equilibration check now does too. That is only
  the start of the range: `end=` closes the other end, for a run whose tail
  should not count — a job that was killed, a restart written into the same
  file. `end=None` (default) is the end of the run, `end=0.8` four fifths of
  the way in, `end=4000` a frame, `end=-200` two hundred frames from the end;
* **whether what is left looks like a bell curve** — skew and excess kurtosis —
  which is what an equilibrated run gives.

The plot puts the run on the left with the discarded transient greyed out *and
shaded*, a dashed line where the average starts labelled with the frame it falls
on (`equilibrated from frame 600 (300 fs, 30% in)`) — and another where it stops
when `end` was given — and the mean ± spread drawn over what lies between. Its
distribution is on the right, taken over **that stretch only**, sideways so it
shares the axis, titled with the frames that went into it, with the gaussian of
the same mean and spread over it. The frame numbers on the marks are what a
`cut=` or `end=` given by hand takes, so a guess that looks wrong can be read
off the picture and corrected.

### Snapshots at the average value
For an NpT run: what did the box settle to, and which frames look like it —
the structures worth carrying into the next calculation.

    from d2d.workflows import run_workflow

    result = run_workflow("snapshots", "runs/npt", n=10)
    print(result.summary)
    result.frames                          # the Structures, before anything is written
    result.save("snapshots", format="xyz") # snapshots_frame0512.xyz, ...
    result.save("snaps", format="pdb", one_file=True)

    python scripts/workflow.py snapshots runs/npt -n 10 --save snapshots
    python scripts/workflow.py snapshots runs/npt -n 5 --save s --as pdb --one-file

It takes the **trajectory** and, when there is one, the **thermodynamics**, and
works entirely off the core structures: a frame's volume is its own cell
(`Structure.volume`), and the average comes from whichever carries a volume
series — `Thermodynamics.volume` for LAMMPS and GROMACS, the frames themselves
for CP2K, whose `.ener` has no volume column and whose `.cell` file fills the
frames instead. Nothing about parsing appears anywhere in it.

The volume is the default, not the subject: `quantity=` takes any series the
run carries — the potential energy, the temperature, a column the code
invented — and the snapshots are then the frames sitting at *its* average
(`run_workflow("snapshots", folder, quantity="potential")`). Anything but the
volume comes from the thermodynamics, which an MD run prints more often than
its structures, so it is read at the frames by the step or the time both of
them say. `x=` says what the picture is drawn along — `frame` (default),
`step`, `time`, whichever the frames themselves carry — and changes no number,
only where they are put.

Two things decide which structures come out, and both are reported:

* **the average is taken over the equilibrated part.** `cut='auto'` takes the
  later of two answers: where the run starts sampling efficiently
  (`equilibration_cut`) and where it stops trending (`burn_in`). The second
  matters here in a way it does not for a plain average — a box on its way up
  passes through its own final volume, and a frame from that moment matches
  the average by coincidence while being nothing like the settled box. On the
  reference CP2K run this moves the first snapshot from frame 38 (mid-ramp) to
  frame 228. `cut=0.25` or `cut=400` says it by hand, and `end=` closes the
  range at the top the same way (`end=0.8`, `end=1500`, `end=-200`) — the
  snapshots then come only from between the two.
* **the snapshots are spaced.** Left alone, the N closest frames are
  consecutive — neighbours in an MD run have almost the same volume, so ten
  best are ten views of one moment. They are kept at least one correlation
  time apart (`statistical_inefficiency` of the volume); `spacing=1` allows
  neighbours, and a run too short to give N that way has the spacing relaxed
  rather than the list left short, with what was used reported.

The report also says when the box has not settled, so snapshots from a run
that is still moving are not passed off as equilibrated ones.

`analysers/volume.py` does the arithmetic, `plotters/volume.py` draws it (the
volume along the run with the chosen frames ringed, and its distribution), and
`workflows/snapshots.py` ties them to a folder. **Nothing is written until it
is asked for**: the frames come back first, and `result.save(...)` puts them
where they should go.

### Writing structures out: `d2d/writers/structures.py`
The counterpart of `parsers/structures.py` — the formats every other program
reads, for leaving this library rather than coming back to it:

    write_xyz(structure, "frame.xyz")     # cell in the comment, extended-xyz style
    write_pdb(structure, "frame.pdb")     # CRYST1, ATOM, CONECT
    write_frames(frames, "snapshots", format="xyz", indices=[512, 1204])
    save(structure, "frame.pdb")          # the format follows the name

`write_frames` names each file after the frame it came from —
`snapshots_frame0512.xyz`, zero-padded to the width of the largest index — or
puts them all in one file (`one_file=True`), an xyz after another and a pdb as
MODEL/ENDMDL. What is written is what this library reads: a frame written and
parsed again is the frame that went in, cell and bonds included.

### Adding a workflow
Write the function, and add a line to `WORKFLOWS` in
`d2d/workflows/base_workflow.py`:

```python
"snapshots": Workflow(key=..., label=..., description=...,
                      structures=("trajectory", "thermodynamics"),
                      optional=("thermodynamics",),
                      run=average_volume_snapshots),
```

`structures` says which core data structures it needs — several is fine, and
`read_runs` finds and reads them all, per structure, from a folder or from
files named by hand. It returns a `Result` (`.summary`, `.values`,
`.draw(figure)`, `.save(...)`, `.data`, `.runs`, `.files`, `.software`); a
workflow producing something worth keeping fills `.save`, and `Save the
structures…` appears on a panel's menu on its own. The window reads the same
registry, so a new workflow shows up among the analyses with one run menu per
structure it needs.

## Projects: `d2d/projects.py`
What is being worked on, where it lives, and where it got to. A project is a
name, its folders, and everything one keeps in one's head about it: the
status, the one thing to do next, what it is blocked on, the deadline, the
code and the environment, the jobs running, the checks to make, and a log.
None of it comes out of a calculation, so it lives beside the core data
structures rather than among them, and it needs neither Qt nor numpy:

    from d2d.projects import Projects

    projects = Projects()
    project = projects.add("CO2 reduction", "runs/co2rr")
    project.add_path("/scratch/$USER/co2rr-restarts")
    project.next_action = "re-run the stalled surfaces with dispersion"
    project.log("(211) freq job died — likely out of memory")
    projects.save_one(project)

**Its folders.** As many as the work is scattered over (`project.paths`): a
scratch tree, an archive, a share someone else fills. The first is the main
one (`project.path`) — what the window opens on, and where the project writes
itself — and `project.make_main(folder)` moves that. The rest are as much the
project as it is: a folder under any of them is recognised as this project's
(`Projects.by_path`), `project.root_of(folder)` says which one something is
being read under, and a search looks through all of them.

**Where it is kept.** The list is central, in `~/.d2d/projects.json` — that is
the one thing that has to be found without knowing where anything is, and it
is what survives closing the window. What is *about* a project is written a
second time into the project's main folder, `<project>/.d2d/project.json`, so
that it travels with the run: a folder copied to another machine arrives with
its log and its checklist. Both are read back and the newer one wins, which is
what one wants when a folder has been worked on somewhere else. A project need
not have a folder at all — one imported from the page, or one whose data sits
on a cluster — and is then kept centrally and nowhere else.

The record is the one the `lab-deck.html` page uses, key for key, so its JSON
exports read and write as they are (`Projects.export()`,
`Projects.import_from(path)`), and anything a file holds that this version does
not know about is kept rather than dropped.

## Graphical interface
Optional, and separate from the library: everything in `d2d/gui/` calls the same
`parse` and `plot_*` a script calls, and nothing outside that folder imports Qt.
Working from a terminal is unchanged (`scripts/plot_thermo.py`).

    python -m d2d.gui                    # start on the current folder
    python -m d2d.gui runs/pbe -s cp2k   # start on a folder, with a code chosen
    python scripts/d2d_gui.py            # same, without installing the package

Needs PyQt5 and matplotlib: `pip install 'd2d[gui]'`.

### Tabs
Three: **Lab deck**, **Analysis**, **Inputs**.

#### Lab deck
Every project on one screen, and what each of them is waiting for. Along the
top: how many projects are running, how many jobs are live and how many
failed, how many things are waiting to be checked, and the next deadline. Then
a search box, a chip per status with its count, and a card per project — the
name, the status, the priority, the one thing to do next, a progress bar for a
high-throughput campaign, and a line of small print (deadline, jobs running
and failed, things to check, whether it is blocked, its main folder and how
many others it has).

Clicking a card anywhere opens the project (a double click too): status,
priority, next action (`✓ Mark done` logs it and clears the field for the next
one), deadline, what it is waiting on, the software and environment, and
**project folders** — `+ Folder` adds one, `↑` makes one the main folder, `✕`
takes one off, and `Sync…` brings data down off a cluster into them. Below
that, four lists that grow a row at a time —
**jobs** (what it is, machine, job ID, state), **campaigns** for
high-throughput work (counts by state rather than a row per job, with a bar),
**to do / to check**, and a timestamped **log**.

Nothing polls a queue: a job list that pretends to know the queue is a job
list that lies. `Cluster check` shows the commands to read the queue with
(`squeue`, `sacct`, `qstat`, AiiDA, FireWorks, Snakemake) and the counts get
typed in. `Export` and `Import` read and write the whole deck as JSON, in the
shape the `lab-deck.html` page uses, so its `localStorage` exports come
straight in.

#### Analysis
The projects on the left, what one makes of them on the right.

*On the left*: the project being worked on — chosen, not edited: projects are
started, dropped and given their folders on the Lab deck, which is the one
place what a project is gets said — which of its folders to work in, a menu
that appears only for a project that is in more than one, a tree of that
folder's subfolders — one folder per run is the usual way to work, and
clicking one reads that folder rather than the whole project — and what that
folder holds. With no project chosen the tree is
rooted at the folder the window was started in, as the Inputs tab roots it,
and stays there while its subfolders are worked in; `Whole project` goes back
to the top of it. Runs already read and runs the folder merely looks
like it holds are one list, the second marked `⟨read⟩`; double-clicking one
reads it. `Load run…` opens the dialog that asks what the parsing layer asks:
which code, which core data structure, and a file per role (`parsers.file_roles`,
so a new parser shows up on its own), with a folder tree to double-click files
from and fields that take a dropped file. Each field also has a `▾` of the
files of the folder that could fill it (`workflows.role_files`), newest first,
which is what the guessing chose between.

`Change files…` is the same dialog opened on the run chosen, filled in with
the files it was read from — the guess put in front of you to be corrected, so
that a run writing five `.pdb` of which the newest is not the one meant is one
field to change rather than a form to fill in again. A run already read is
read again under its own name and keeps its place in the panels; a run the
folder merely offers is read for the first time, with the files named rather
than the files guessed. `Save…` writes a run out (see *Saving a parsed run*),
`Forget` takes it out of the panels, `Look again` re-reads the folder after it
has changed.

*On the right*: one to four panels. `Add panel` puts the next one on the grid;
the `✕` at the right of a panel takes that panel off, whichever one it is, and
the panels left close the gap — a panel taken off keeps its plot and is the one
that comes back when a panel is added again, unless it was the last on the grid,
in which case an empty grid is taken as asking for a clean slate and every panel
lets go of what it held. Each panel is an analysis, the run(s) it works on, and
two rows of controls:

    [ analysis ▾ ]  Run  Clear  Save… ▾  Options  ✕
    [ the run(s) it works on ]
    [ data-processing options ]        what the numbers are worked out from
    [ plotting options ]               what the drawing looks like
    [ the picture ]

so the closer a control is to the picture, the less it changes what is in it.
`Options` folds both rows away, which is what four panels on one screen need.
A run menu offers the runs already read and, after them, what the folder holds
and nothing has read yet — so pointing at a folder and pressing `Run` is
enough, and a run is parsed once however many panels ask for it. `Save… ▾`
holds the picture (png/pdf/svg/eps at a chosen dpi, or the page as `.html` or
`.png`), `Open in a browser`, and — for an analysis that produces structures —
`Save the structures…` as .xyz or .pdb.

*Saving a figure with its code*: tick `… with the code to reproduce it` on the
`Save… ▾` menu, and saving `fig2.png` also writes `fig2_reproduce/` beside it:

    fig2_reproduce/
        reproduce.py        python reproduce.py  ->  fig2_reproduced.png
        README.md           what it is, what made it (d2d commit, versions)
        requirements.txt    the numpy and matplotlib it was made with
        fig2.png            the figure as saved, to compare against
        data/<run>/...      a copy of every file the figure was read from
        d2d/                the library as it stood, without the window

The script is short and meant to be read: the same `parse(...)` call that
read each file, every setting of the panel written out as `VALUES`, and
`d2d.figures.make(key, runs, VALUES)` - the very call the panel made, since
the drawing of every analysis lives in `d2d/figures.py`, which needs no Qt.
It is the last *run* that is written, not the controls as they stand. Only
numpy and matplotlib need installing; the copy of d2d is the code as it was,
uncommitted changes included. Data past 500 MB is asked about: copy it in, or
point the script at where it is. From a script, `d2d.reproduce.write_bundle`
does the same.

Keys: `Ctrl+R` (or `Ctrl+Return`) runs the panel the cursor is in, `Run all`
or `Ctrl+Shift+R` every panel on the grid, `Ctrl+1/2/3` go to the Lab deck,
Analysis and Inputs tabs. A run menu with nothing to offer says so beside it.
The window is drawn with one style sheet (`d2d/gui/style.py`, the Lab deck's
palette); a panel's rows take the height of the analysis shown, not of the
tallest one.

What the analyses are:

* *Thermodynamic quantities*: its quantities, x axis and title.
* *Check equilibration*: the workflow. Processing: which quantities, against
  what, and `average over auto to end` — the range the mean, the drift and the
  verdict are taken over (`auto`, a fraction like `0.2`, a frame like `500`,
  or `-100` for a hundred frames from the end). Plotting: title and bins. The
  report is beside the picture.
* *Structure in 3D (charges, framework)*: processing is which frame; plotting is `colour
  by`, which offers everything the structure holds per atom and starts on its
  charges, so a `.mol2` or a Bader analysis draws its charges with no setting
  up. The plotting options are in four tabs: *colour* (`size by`, `colours`,
  the ends of the scale), *atoms* (style, atom and stick radius, bonds,
  elements to hide, background), *framework* (polyhedra on/off with their
  centres, corners, cutoff, opacity, colour and edges; the cell and its
  colour) and *trajectory* (play the run or draw one frame, how many frames,
  frame time, the side plot). With polyhedra on, the summary counts them by
  coordination number for the frame chosen.
  `protons` appears when the quantity is a count of electrons, as a Bader
  analysis gives: `Z` for an all-electron calculation, `C=4 H=1 S=6` for the
  valence of the pseudopotentials, and the colours become net charges.
* *Snapshots at the average value*: the workflow, which wants a trajectory
  and optionally a thermodynamics. Processing: the `quantity` the average is
  of (the volume, and every series the thermodynamics beside it carries), the
  `x axis` the run is drawn along (`frame`, and `step` and `time` when the
  frames say theirs), how many, the same `average over … to …` range, and how
  far apart they must be.
* *Orbitals in 3D*: processing is the orbital — a spin box that starts on the
  HOMO and says where it is (`HOMO-1, -12.25 eV, 2.00 e`), with a spin
  selector for an open-shell run; plotting is the colours, the style, whether
  to size the atoms by weight, and the cell.
* *Orbital levels*: the eigenvalue diagram of the same calculation, the
  orbital chosen above marked in red — so the two sit side by side and the
  diagram is how one picks the next orbital to look at.

#### Inputs
The deck a run is given, and the runs made out of it — the other end of the
window from Analysis. The deck is called the **main template** everywhere the
window says it out loud; below the surface, and in the rest of these notes, it
is still the deck. It is opened by clicking an input file in the project tree,
which then holds it in bold and marks it *← main template*, and its name is
said again at the top of the tab. Replacing it — another file clicked, *New
template*, or a change of code — is asked about first, and the question says
what goes with it: the runs previewed off it and whatever was typed into them,
while the launch script, the files added by hand and what varies all stay. The
first one opened is not asked about, because nothing is being given up yet.
The files it includes are followed, and the form under it is
`inputs.series.plan`:
what the runs are (a recipe), where they start (a run that has finished), what
is different between them (a series), and what queues them (a launch script).
Nothing is written until *Write runs*, and what is written is the whole run
folder — the deck, its includes, its system and its launcher — so a run stands
on its own wherever it is moved to. *Send to cluster…* is the step after, and
it does not need the runs to have been written in this session: with nothing
written it asks which folder, and every folder inside the one chosen is a run
(a folder with none inside it is a single run, sent as itself). Which of them
go up is ticked in the send window and the launch script is named there, so a
batch written last week and never sent — an expired key, a machine down — goes
up by pointing at it.

A file of a preview can be typed into, because it is not on the disk yet: it
is text the tab is holding, so changing it changes what will be written and
never the file it was read out of. *Apply to every run* is how the partition
in forty launchers is changed once, each folder still getting its own job name.

**Lines a copy should not keep.** A deck and a launcher written for one folder
carry a little of that folder with them, and under the launch script is a
button per such line — `codes.Code.fixes`, so a code with none shows none. For
CP2K there are two. *Comment out fill_template*: the launcher seds its template
into the deck it runs (`energy.inp` → `energy_run.inp`), and a folder made here
already holds the finished deck, so the call would overwrite what was made and
stop the job on a template that was never copied in. *Comment out
`&EXT_RESTART`*: the deck carries a run on off the `.restart` the last one
wrote, and a new run out of the same deck is not that run — restarting one is a
job for the folder it is already in. The wavefunction restart is left alone,
being a different thing: picking the density up saves the SCF and says nothing
about where the geometry came from. The buttons stay pressed, because the runs
are worked out again from the form on every *Preview*, and the lines are
commented rather than cut so that what was turned off can be read — and turned
back on — in the folder it lands in.

**Three codes, one tab.** *Code* at the top says whose deck is open — CP2K,
LAMMPS or GROMACS — and it is set by clicking a deck rather than chosen first:
a `lammps.in` clicked while the tab is on CP2K switches the tab and opens. The
three are one tab because they are one pipeline; only the ends differ, and the
ends live on a `Code` in `d2d/inputs/codes.py` rather than in branches in the
window:

| | CP2K | LAMMPS | GROMACS |
|---|---|---|---|
| the deck | `inputs/cp2k.py` — a tree, `FORCE_EVAL/DFT/SCF/EPS_SCF` | `inputs/lammps.py` — a list, `fix[2]`, `variable[temp]`, `pair_coeff[1 1]` | `inputs/gromacs.py` — `name = value`, `ref_t`, `nsteps` |
| its files | `*.inp`, `*.inc`, `*.restart` | `lammps.in`, `in.setup`, `*.lmp` | `*.mdp` |
| variables | `@SET` | `variable`; the free ones are the launcher's `-var`, and are read out of it | `define` flags, and the placeholders a templated file waits on |
| recipes | `inputs/derive.py` — run type, and the `&MOTION` it moves by | `inputs/lammps_derive.py` — swap an included block | `inputs/gromacs_derive.py` — the integrator, and the parameters merged in with it |
| a run starts | `inputs/continuation.py` — a frame, written as an `.xyz` | `inputs/lammps_continuation.py` — the data file the last run wrote, whole | `inputs/gromacs_continuation.py` — the `.gro` it ended on, and the `.cpt` beside it |
| saved blocks | `<project>/motion`, `~/.d2d/motion` | `<project>/lammps`, `~/.d2d/lammps` | `<project>/gromacs`, `~/.d2d/gromacs` |
| lines a copy drops | the launcher's `fill_template` calls; `&EXT_RESTART` | — | — |

Two of the three carry a run on with a file rather than a frame, for the same
reason each time. A LAMMPS data file is the whole system — atom types,
charges, bonds, box — and a frame of a `.dcd` holds none of that; a GROMACS
`.cpt` is the velocities, the thermostat and the step count, and nothing else
carries those. So what a finished run wrote is taken as it stands, and nothing
is converted or guessed.

**A LAMMPS script is half a script**, and the other half is the launch script
beside it: `read_data ${myfile}` here, `myfile=system_alpha.data` and `lmp -in
lammps.in -var myfile $myfile` there. So the launcher on the form is read as
well as copied — `inputs/launch.py` for the shell of it (what it assigns, what
it runs, comments and continuations dealt with) and
`lammps_derive.launcher_variables` for what those lines mean to a script — and
the variables panel shows `myfile = system_alpha.data   (from run_lmp.sh)`
instead of a `?` whose answer the window has already read. A commented-out
`mpirun` line is not a run that was done and is not read; a value only the
queue knows (`-var temp $TEMP`) is left open rather than invented.

The same reading catches the one way varying a LAMMPS variable quietly does
nothing: `-var temp 100` on the command line beats the `variable temp` in the
script, so a temperature ladder written against a variable the launcher also
passes would run every folder at 100 K. Where the deck and the launcher
disagree the run says so before anything is written. Nothing in the launcher
is rewritten — somebody's run script is theirs — it is a note, and the fix
(change it there too, or take that variable off the line) is in it.

GROMACS is also the one whose deck names no system: `grompp -f md.mdp -c
npt.gro -p topol.top` does, in somebody's launch script. So its
`PATHS['coord_file']` is empty, the *Read by* row is not shown, a continuation
copies the structure in and names the `grompp` line that has to pick it up,
and a series over the system is a file axis with no key at all (`@file =
a.gro, b.gro`). For the same reason a `.top` added under *What goes in every
run folder* brings the `.itp`s it `#include`s along — but only the ones beside
it, never GROMACS' own `amber99sb.ff/forcefield.itp`, which lives in its share
directory wherever the run happens.

None of the readers validates or knows any keywords, which is what lets a deck
written for another release, half-filled by somebody's launcher, or split
across included files be read at all. Every line keeps the text it came in as,
so reading a deck and writing it out gives the same bytes and changing a
temperature leaves the diff at one line.

**Adding a code** is a reader with the same handful of methods (`read`,
`find`, `get`/`set`, `add`, `remove`, `variables`, `set_variable`,
`free_variables`, `write`), its recipes, how one of its runs is carried on,
and one entry in `inputs/codes.py`. The window needs no change.

Tabs and panels are built once and kept, so switching between them changes
nothing: projects, paths typed, runs read and plots drawn are still there.
Same for a panel taken off the grid and put back.

### Adding an analysis to the window
An analysis is registered in `d2d/gui/analyses.py`: the core data structure(s)
it needs, what it draws on, a widget per row of controls, and a call that does
it with the library's own plotter or workflow. That is the only file to touch;
a panel knows nothing else about it.

```python
Analysis(key="bands", label="Band structure", structures=("electronic",),
         processing=None, plotting=BandsOptions, run=draw_bands)
```

`structures` is one slot per run it wants, main first; a slot may be a tuple
(`("structure", "trajectory")`) for one that takes either, and a slot named in
`optional` may be left empty. A control belongs to `processing` when it
changes what the numbers are, and to `plotting` when it only changes how they
are drawn. Both widgets answer `refresh(dataset)` and `values()`.

A slot is called after the structure it takes, which is enough until two of
them take the same one — a band alignment wants two potentials, and neither
the menus nor the drawing call can tell them apart by kind. Then `names` gives
each slot a name of its own, and that is what it is called on screen, in
`optional`, and as its key in `runs`:

```python
Analysis(key="alignment", label="Band alignment",
         structures=("potential", "potential"), names=("slab", "bulk"),
         optional=("bulk",), processing=AlignmentProcessing,
         plotting=AlignmentPlotting, run=draw_alignment)
```

    run(figure, runs, values) -> Outcome

`runs` is one read run per core data structure — or per slot name, when the
slots were named — `values` is both rows of controls together, and `Outcome` carries the page's HTML when the analysis
draws one (`canvas="page"`), what it found in words, and how to write out
anything it made. Library plotters take `figure=` or return their HTML, and in
both cases neither show nor save anything themselves. A panel holds a figure
and a page at once and shows whichever the analysis asks for, so a plot is
still there after switching analysis and back.

### Showing a page in the window
Qt WebEngine is a browser inside the window, and some builds of it do not get
on with the machine they are on: they do not draw a blank panel, they stop the
process with a segmentation fault and take every loaded run with it. Anaconda's
`qt-webengine` on an NVIDIA machine is one of them.

So it is never tried in the window. `d2d/gui/webprobe.py` opens a page in a
process of its own and reports whether WebGL drew — a colour put in a canvas
and read back out, since a broken build hands out a context that draws
nothing — and `d2d/gui/web.py` keeps the answer in
`~/.cache/d2d/webengine.json`, so it costs a few seconds once per machine.

* it works → the 3D view is drawn in the panel, and that is remembered.
* it crashed → the panel says so, `Plot` opens the page in your browser, and
  the crash is remembered too rather than run into again every time.
* it drew nothing → the browser again, but nothing is remembered: a screen
  that has gone to sleep takes the graphics context with it on some machines,
  so this is looked at afresh every time you plot.
* `D2D_WEBVIEW=off` chooses the browser whatever the probe says.

When the probe says the build is broken, the cure is a Qt from PyPI rather
than from conda, in an environment of its own so nothing else is disturbed:

    python -m venv ~/.venvs/d2d
    ~/.venvs/d2d/bin/pip install 'd2d[gui]'      # PyQt5 + PyQtWebEngine wheels

Without PyQtWebEngine at all, or on a machine with no screen, the same
browser path is taken — the plot itself depends on none of it.
