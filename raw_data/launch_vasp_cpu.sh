#!/bin/bash -l
#SBATCH --job-name=bands_soc_r_mba
#SBATCH --time=24:00:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=18
#SBATCH --gpus-per-task=1
#SBATCH --account=lp132
#SBATCH --partition=normal
#SBATCH --hint=nomultithread
#SBATCH --exclusive
#SBATCH --uenv=vasp/v6.4.3:v1
#SBATCH --view=vasp:vasp

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MPICH_GPU_SUPPORT_ENABLED=1

# Run VASP
#path="/users/username/alps_files"                                   #update path to access mps-wrapper.sh
#srun --cpu-bind=socket $path/mps-wrapper.sh vasp_std                #use vasp_ncl for non collinear calulation (e.g. SOC)
srun --cpu-bind=socket ./mps-wrapper.sh vasp_ncl

