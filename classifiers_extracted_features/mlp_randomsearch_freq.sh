#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=./output/mlp_randomsearch_freq/slurm-%j.out
mpirun -np ${SLURM_NTASKS} python "./mlp_randomsearch_freq.py"