# Drag-and-dropper
## Library to perform post analysis of DFT calculations using common codes
> Authors: Ettore Bartalucci, Evan Vasey, Alice Piantavigna \
> Affiliation: EPFL Lausanne \



## Band Structure

### VASP
### CP2K




## PDOS
### CP2K
* Files: .pdos
* Values: Eigenvalues (N), projected weights (N,M) where N is the number of eigenvalues and M is the number of AO the DOS is projected onto

## Thermodynamic properties
The goal is to be able to plot all the major/available thermodynamic properties. Potentially also do some preprocessing to see convergence ? 
### LAMMPS
* Files: thermo.out
* Values: T, Pot., Kin., Vol., lattice params, Time, Pressure, etc. (N) where N is the number of steps where the value was printed
### GROMACS
* Files: .edr or .xvg
* Values: T, Pot., Kin., Vol., lattice params, Time, Pressure, etc. (N) where N is the number of steps where the value was printed
### CP2K
* Files: .ener, .cell
* Values: T, Pot., Kin., Vol., lattice params (N) where N is the number of steps where the value was printed


## Charge 
plot charges of a molecule in 3D. For example you have resp fitted or bader analysis and want to see how the charges are distributed.
I already have parsers and plotters for this from my library (evan)
### Bader
* Files: ACF.dat, .pdb
* Values: charge (N), name (N), x (N), y (N), z (N)     where N is the number of atoms 
### mol2
* Files: .mol2
* Values: charge (N), name (N), x (N), y (N), z (N)     where N is the number of atoms

## Orbitals, projection on AO
Plot in 3D the contribution of different AO to the Kohn-Sham orbitals from your DFT calc.
### CP2K
I already have, just need to merge with this code (evan)
* Files: ao_matrix.Log, .wfn, .pdb
* Values: labels (N), eigenvalues (N), AO weights (N,N), name (M), x (M), y (M), z (M)     where N is the number of AO and M the number of atoms
