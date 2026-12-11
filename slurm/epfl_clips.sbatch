#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH -t 00:20:00
#SBATCH -J epflclip
# Usage: sbatch -o $P/logs/%x-%j.out slurm/epfl_clips.sbatch
cd $SLURM_SUBMIT_DIR
source env.sh
bash inference/run_epfl_clips.sh
