#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=./output/lstm_bayessearch_full/slurm-%j.out
mpirun -np ${SLURM_NTASKS} python "./lstm_bayessearch_full.py"