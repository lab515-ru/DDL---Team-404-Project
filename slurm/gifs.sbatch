#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH -t 00:30:00
#SBATCH -J gifs
# Usage: SET=val sbatch -o $P/logs/%x-%j.out slurm/gifs.sbatch     (SET=val or testing)
cd $SLURM_SUBMIT_DIR
source env.sh
bash inference/run_gifs.sh ${SET:-val}
