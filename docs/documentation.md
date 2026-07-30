# Drag-and-dropper
## Library to perform post analysis of DFT calculations using common codes
> Authors: Ettore Bartalucci, Evan Vasey, Alice Piantavigna \
> Affiliation: EPFL Lausanne \



## Band Structure
Note: there are multiple options to get the bands, as well as multiple files containing complementary info. 
### VASP
* Files: vasprun.xml (usually large),
* Values: kpoints, eigenvalues (Nspin, Nk, Nbands)
* Script: already implemented for vasprun, needs testing

### CP2K
* Files: .bs
* Values: SET:       1                 TOTAL POINTS:      26
   POINT   1                     ********    ********    ********
..
       Nr.    1    Spin 1        K-Point  0.00000000  0.00000000  0.00000000
               20
           -73.66652408    -38.53370023    -37.80464132    -37.79327769
           -16.71308703    -16.11075946    -16.02553853     -1.43495530
            -1.34739188     -1.33357408      0.37912017      0.38948689
             0.39582882      0.40030859      0.46965212      0.47418816
             2.60728842      2.62105342      3.16044140      6.99806305 [...]
* Script: existing python script works. need to implement and test


## DOS
### VASP
* Files: DOSCAR
* Values: if non spin polarized Nx3 (energy,DOS,integrated DOS). If spin polarized Nx5 (energy,DOS(up),DOS(dwn),integrated DOS(up),integrated DOS(dwn))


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
