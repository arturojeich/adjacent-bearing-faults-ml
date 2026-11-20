#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=./output/svm_gridsearch_time/slurm-%j.out
mpirun -np ${SLURM_NTASKS} python "./svm_gridsearch_time.py"