#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH -t 01:00:00
#SBATCH --requeue
#SBATCH -J vitl
# Usage (settings are environment variables):
#   RUN=tune_lrb3e-5 LRB=3e-5 sbatch -o $P/logs/%x-%j.out train_vitl.sbatch
# Rerunning with the same RUN resumes from the last checkpoint (unless RM_CKPT=1 deleted it after a finished run).
cd $SLURM_SUBMIT_DIR
source env.sh
RUN=${RUN:?set RUN=name}
STEPS=${STEPS:-3000}
LRB=${LRB:-3e-5}
PW=${PW:-300}
BPG=${BPG:-8}
MODEL=${MODEL:-vit_large_patch16_224}
W=${W:-$P/weights/vit_large_patch16_224.pth}
RM_CKPT=${RM_CKPT:-1}
CKE=${CKE:-1500}
D=$P/data
mkdir -p $P/logs
echo "job $SLURM_JOB_ID run $RUN host $(hostname) start $(date +%T)"
torchrun --standalone --nproc-per-node=4 train_fsdp.py --dataset real --multi --domains all \
  --mmp_cache $D/mmptrack/cache5 --wt_root $D/wildtrack/Wildtrack_dataset --wt_cache $D/wildtrack/wt_270x480.npy \
  --mx_root $D/multiviewx/MultiviewX --mx_cache $D/multiviewx/mx_270x480.npy \
  --fusion calibrated --pos_weight $PW --img_h 270 --img_w 480 --batch_per_gpu $BPG --workers 8 \
  --model $MODEL --pretrained_path $W \
  --steps $STEPS --warmup 100 --sched cosine --lr 1e-4 --lr_backbone $LRB \
  --aug --norm pretrained --small_dom_scale 0.5 \
  --eval_every 500 --val_stride_mid 16 --val_stride 4 --eval_thr 0.5 0.6 0.7 0.8 \
  --ckpt_every $CKE --keep_ckpts 1 --log_every 50 \
  --run_name $RUN --log_dir $P/logs --ckpt_dir $P/ckpt/$RUN --node_hours_csv $P/node_hours.csv \
  >> $P/logs/$RUN.out 2>&1
echo "end $(date +%T)"
if [ "$RM_CKPT" = "1" ] && [ -f $P/logs/$RUN/summary.json ]; then rm -rf $P/ckpt/$RUN; fi
