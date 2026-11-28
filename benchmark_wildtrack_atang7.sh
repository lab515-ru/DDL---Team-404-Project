#!/bin/bash
#SBATCH --job-name=atang7-wildtrack
#SBATCH --account=m4431_g
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
#SBATCH --output=/pscratch/sd/a/atang7/ddl_project/logs/%x-%j.out
#SBATCH --error=/pscratch/sd/a/atang7/ddl_project/logs/%x-%j.err

set -e

P=/pscratch/sd/l/leana_ab/perlmutter-class/project
U=/pscratch/sd/a/atang7/ddl_project

source /pscratch/sd/l/leana_ab/perlmutter-class/dist_dl/bin/activate

cd "$U/github-work"

STEPS=${STEPS:-600}
RUN=wildtrack_${STEPS}_${SLURM_JOB_ID}

srun torchrun --standalone --nnodes=1 --nproc-per-node=4 \
  train_fsdp.py \
  --dataset real \
  --real_set wildtrack \
  --data_root "$P/data/wildtrack/Wildtrack_dataset" \
  --cache "$P/data/wildtrack/wt_270x480.npy" \
  --fusion calibrated \
  --pos_weight 100 \
  --views 7 \
  --img_h 270 --img_w 480 \
  --grid_h 360 --grid_w 120 \
  --batch_per_gpu 8 \
  --workers 8 \
  --steps "$STEPS" \
  --holdout 40 \
  --gap 5 \
  --ckpt_every "$STEPS" \
  --prof_start 40 \
  --prof_steps 3 \
  --stats_skip 10 \
  --log_every 10 \
  --pretrained_path "$P/weights/vit_base_patch16_224.pth" \
  --run_name "$RUN" \
  --log_dir "$U/logs" \
  --ckpt_dir "$U/checkpoints/$RUN" \
  --node_hours_csv "$U/logs/$RUN.csv"
