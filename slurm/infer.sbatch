#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH -t 00:40:00
#SBATCH -J infer
cd $SLURM_SUBMIT_DIR
source env.sh
bash inference/run_infer.sh
