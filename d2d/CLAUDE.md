
# Project Guidelines
The goal of this code is to have an easy way to read, process and plot the outputs of different computational chemistry softwares, and to write training sets for machine-learned potentials (MACE, DeePMD). It also adds convenient options for computational chemistry projects in general like syncing data from and to clusters. Input-file generation was removed (Dec 2026); other projects should import from `d2d.api` only. 


## Code Style & Architecture
- The GUI should be separated from the rest of the library that should be self contained
- The core should contain general data structures in the form of classes that contain the standardised data coming from different softwares
- The data structures should be as flexible as possible. Every software contains different data. Unless in rare instances no data should be expected by default by the data structures
- The code should stay as simple as possible as most features should not be computationally expensive, it will make the understanding and maintenance of the code easier
- The plotter and analyzer should take simple inputs, in the form of the standardised data mentioned above




## Project Structure
- "/d2d/core/": standardised data structures
- "/d2d/gui/": GUI of the library
