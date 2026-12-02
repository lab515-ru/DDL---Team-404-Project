#!/bin/bash
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH -t 00:25:00
#SBATCH -J sweep
# Usage: RUN=sw_weak_g4_s0 GPUS=4 BPG=8 sbatch -N 1 -o $P/logs/%x-%j.out slurm/sweep.sbatch
#   GPUS = total GPUs: 1, 2, 4 on -N 1; 8 on -N 2; 16 on -N 4. One fixed domain per sweep (DOM).
cd $SLURM_SUBMIT_DIR
source env.sh
RUN=${RUN:?}; GPUS=${GPUS:?}; BPG=${BPG:-8}; SEED=${SEED:-0}; STEPS=${STEPS:-300}
DOM=${DOM:-wildtrack}
MODEL=${MODEL:-vit_large_patch16_224}
W=${W:-$P/weights/vit_large_patch16_224.pth}
EXTRA=${EXTRA:-}
NN=$SLURM_NNODES
GPN=$(( GPUS / NN ))
D=$P/data
mkdir -p $P/logs
rm -rf $P/ckpt/$RUN $P/logs/$RUN $P/logs/$RUN.out
echo "job $SLURM_JOB_ID run $RUN nodes $NN gpus_per_node $GPN bpg $BPG dom $DOM start $(date +%T)"
ARGS=(--dataset real --multi --domains $DOM
  --mmp_cache $D/mmptrack/cache5 --wt_root $D/wildtrack/Wildtrack_dataset --wt_cache $D/wildtrack/wt_270x480.npy
  --mx_root $D/multiviewx/MultiviewX --mx_cache $D/multiviewx/mx_270x480.npy
  --fusion calibrated --pos_weight 300 --img_h 270 --img_w 480 --batch_per_gpu $BPG --workers 8
  --model $MODEL --pretrained_path $W --seed $SEED --norm pretrained
  --steps $STEPS --warmup 20 --sched const --lr 1e-4 --lr_backbone 1e-4
  --prof_start 100 --prof_steps 3 --stats_skip 30 --log_every 50
  --eval_every 0 --val_stride 1000 --eval_thr 0.6
  --ckpt_every 100000000 --keep_ckpts 1
  --run_name $RUN --log_dir $P/logs --ckpt_dir $P/ckpt/$RUN --node_hours_csv $P/node_hours.csv $EXTRA)
if [ "$NN" = "1" ]; then
  torchrun --standalone --nproc-per-node=$GPN train_fsdp.py "${ARGS[@]}" > $P/logs/$RUN.out 2>&1
else
  srun --ntasks-per-node=1 torchrun --nnodes=$NN --nproc-per-node=$GPN --rdzv-backend=c10d \
    --rdzv-endpoint=$(hostname):29500 train_fsdp.py "${ARGS[@]}" > $P/logs/$RUN.out 2>&1
fi
echo "end $(date +%T)"
rm -rf $P/ckpt/$RUN
