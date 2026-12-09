#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH -t 00:45:00
#SBATCH -J testeval
# Evaluates a finished run's checkpoint on the TEST split. No training happens (steps == checkpoint step).
# Usage: SRC=bl_s2 [MODEL=..] [W=..] [THR="0.5 0.6 0.7"] sbatch -o $P/logs/%x-%j.out slurm/test_eval.sbatch
cd $SLURM_SUBMIT_DIR
source env.sh
SRC=${SRC:?set SRC=name of the trained run}
RUN=test_$SRC
STEPS=${STEPS:-10000}
MODEL=${MODEL:-vit_large_patch16_224}
W=${W:-$P/weights/vit_large_patch16_224.pth}
THR=${THR:-"0.5 0.6 0.7"}
D=$P/data
[ -d $P/ckpt/$SRC ] || { echo "no checkpoint dir for $SRC"; exit 1; }
mkdir -p $P/logs
echo "job $SLURM_JOB_ID eval $RUN from $SRC host $(hostname) start $(date +%T)"
torchrun --standalone --nproc-per-node=4 train_fsdp.py --dataset real --multi --domains all \
  --mmp_cache $D/mmptrack/cache5 --wt_root $D/wildtrack/Wildtrack_dataset --wt_cache $D/wildtrack/wt_270x480.npy \
  --mx_root $D/multiviewx/MultiviewX --mx_cache $D/multiviewx/mx_270x480.npy \
  --fusion calibrated --pos_weight 300 --img_h 270 --img_w 480 --batch_per_gpu 8 --workers 8 \
  --model $MODEL --pretrained_path $W --steps $STEPS --warmup 100 --sched cosine --lr 1e-4 --lr_backbone 1e-4 \
  --norm pretrained --small_dom_scale 0.5 \
  --eval_split test --val_stride 1 --eval_thr $THR --eval_every 0 --ckpt_every 100000000 --keep_ckpts 1 \
  --run_name $RUN --log_dir $P/logs --ckpt_dir $P/ckpt/$SRC --node_hours_csv $P/node_hours.csv \
  >> $P/logs/$RUN.out 2>&1
echo "end $(date +%T)"
