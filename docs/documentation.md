# Drag-and-dropper
## Library to perform post analysis of DFT calculations using common codes
> Author: Ettore Bartalucci \
> Affiliation: EPFL Lausanne \



### VASP:
- OUTCAR
- EIGENVAL
- PROCAR
- vasprun.xml
- KPOINTS



## PDOS
### CP2K
* Files: .pdos
* Values: Eigenvalues (N), projected weights (N,M) where N is the number of eigenvalues and M is the number of AO the DOS is projected onto

## PLOT thermodynamic properties
### LAMMPS
* Files: thermo.out
* Values: T, Pot., Kin., Vol., lattice params, Time, Pressure, etc. (N) where N is the number of steps where the value was printed
### GROMACS
* Files: .edr
* Values: T, Pot., Kin., Vol., lattice params, Time, Pressure, etc. (N) where N is the number of steps where the value was printed
### CP2K
* Files: .ener, .cell
* Values: T, Pot., Kin., Vol., lattice params (N) where N is the number of steps where the value was printed
