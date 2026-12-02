#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH -t 01:30:00
#SBATCH --requeue
#SBATCH -J vitl
# Usage: RUN=name [STEPS=..] [LRB=..] [LR=..] [PW=..] [SEED=..] [SDS=..] [EVE=..] [EXTRA="..."] \
#        sbatch -o $P/logs/%x-%j.out slurm/train_vitl.sbatch
# Re-submitting with the same RUN resumes from the last checkpoint.
cd $SLURM_SUBMIT_DIR
source env.sh
RUN=${RUN:?set RUN=name}
STEPS=${STEPS:-3000}
LRB=${LRB:-1e-4}
LR=${LR:-1e-4}
PW=${PW:-300}
BPG=${BPG:-8}
SEED=${SEED:-0}
SDS=${SDS:-0.5}
EVE=${EVE:-500}
CKE=${CKE:-2500}
MODEL=${MODEL:-vit_large_patch16_224}
W=${W:-$P/weights/vit_large_patch16_224.pth}
THR=${THR:-"0.4 0.5 0.6 0.7 0.8 0.9"}
RM_CKPT=${RM_CKPT:-0}
EXTRA=${EXTRA:-}
D=$P/data
mkdir -p $P/logs
echo "job $SLURM_JOB_ID run $RUN host $(hostname) start $(date +%T)"
torchrun --standalone --nproc-per-node=4 train_fsdp.py --dataset real --multi --domains all \
  --mmp_cache $D/mmptrack/cache5 --wt_root $D/wildtrack/Wildtrack_dataset --wt_cache $D/wildtrack/wt_270x480.npy \
  --mx_root $D/multiviewx/MultiviewX --mx_cache $D/multiviewx/mx_270x480.npy \
  --fusion calibrated --pos_weight $PW --img_h 270 --img_w 480 --batch_per_gpu $BPG --workers 8 \
  --model $MODEL --pretrained_path $W --seed $SEED \
  --steps $STEPS --warmup 100 --sched cosine --lr $LR --lr_backbone $LRB \
  --aug --norm pretrained --small_dom_scale $SDS \
  --eval_every $EVE --val_stride_mid 16 --val_stride 4 --eval_thr $THR \
  --ckpt_every $CKE --keep_ckpts 1 --log_every 50 \
  --run_name $RUN --log_dir $P/logs --ckpt_dir $P/ckpt/$RUN --node_hours_csv $P/node_hours.csv \
  $EXTRA >> $P/logs/$RUN.out 2>&1
echo "end $(date +%T)"
if [ "$RM_CKPT" = "1" ] && [ -f $P/logs/$RUN/summary.json ]; then rm -rf $P/ckpt/$RUN; fi
