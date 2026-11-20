#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=./output/mlp_gridsearch_time/slurm-%j.out
mpirun -np ${SLURM_NTASKS} python "./mlp_gridsearch_time.py"