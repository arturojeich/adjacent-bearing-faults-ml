#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=./output/dtree_gridsearch_freq/slurm-%j.out
mpirun -np ${SLURM_NTASKS} python "./dtree_gridsearch_freq.py"