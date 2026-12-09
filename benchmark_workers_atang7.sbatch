#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH -t 01:30:00
#SBATCH --requeue
#SBATCH -J eqs
# Full-length training on all 7 domains, 1+ nodes. Usage:
#   RUN=name SEED=2 STEPS=5000 EVE=1000 sbatch --dependency=singleton -N 2 -o $OUT/logs/%x-%j.out train_multi.sbatch
# Re-submitting with the same RUN resumes from the last checkpoint.
cd $SLURM_SUBMIT_DIR
source env.sh
set -e
export OUT=/pscratch/sd/a/atang7/ddl_project/experiments
mkdir -p "$OUT/logs" "$OUT/ckpt"
RUN=${RUN:?}; STEPS=${STEPS:?}; SEED=${SEED:-0}; EVE=${EVE:-1000}; BPG=${BPG:-8}
LR=${LR:-1e-4}; LRB=${LRB:-1e-4}; PW=${PW:-300}; SDS=${SDS:-0.5}; CKE=${CKE:-2500}
MODEL=${MODEL:-vit_large_patch16_224}
W=${W:-$P/weights/vit_large_patch16_224.pth}
THR=${THR:-"0.4 0.5 0.6 0.7 0.8 0.9"}
EXTRA=${EXTRA:-}
NN=$SLURM_NNODES
D=$P/data
mkdir -p $OUT/logs
echo "job $SLURM_JOB_ID run $RUN nodes $NN gpus $((NN*4)) steps $STEPS seed $SEED start $(date +%T)"
ARGS=(--dataset real --multi --domains all
  --mmp_cache $D/mmptrack/cache5 --wt_root $D/wildtrack/Wildtrack_dataset --wt_cache $D/wildtrack/wt_270x480.npy
  --mx_root $D/multiviewx/MultiviewX --mx_cache $D/multiviewx/mx_270x480.npy
  --fusion calibrated --pos_weight $PW --img_h 270 --img_w 480 --batch_per_gpu $BPG --workers ${WORKERS:-8}
  --model $MODEL --pretrained_path $W --seed $SEED
  --steps $STEPS --warmup 100 --sched cosine --lr $LR --lr_backbone $LRB
  --aug --norm pretrained --small_dom_scale $SDS
  --eval_every $EVE --val_stride_mid 16 --val_stride 4 --eval_thr $THR
  --ckpt_every $CKE --keep_ckpts 1 --log_every 50
  --run_name $RUN --log_dir $OUT/logs --ckpt_dir $OUT/ckpt/$RUN --node_hours_csv $OUT/node_hours.csv $EXTRA)
if [ "$NN" = "1" ]; then
  torchrun --standalone --nproc-per-node=4 train_fsdp.py "${ARGS[@]}" >> $OUT/logs/$RUN.out 2>&1
else
  srun --ntasks-per-node=1 torchrun --nnodes=$NN --nproc-per-node=4 --rdzv-backend=c10d \
    --rdzv-endpoint=$(hostname):29500 train_fsdp.py "${ARGS[@]}" >> $OUT/logs/$RUN.out 2>&1
fi
echo "end $(date +%T)"
