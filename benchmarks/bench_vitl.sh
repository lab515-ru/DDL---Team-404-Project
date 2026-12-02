#!/bin/bash
# ViT-L memory/speed benchmark on WILDTRACK (7 views = worst case). Stops at the first batch size that fits.
cd $P/code
source legacy/args.sh
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
for B in 8 4 2; do
  rm -rf $P/ckpt/vitl $P/logs/vitl_b$B
  echo "=== ViT-L batch_per_gpu $B, started $(date +%T)"
  torchrun --standalone --nproc-per-node=4 train_fsdp.py $ARGS \
    --model vit_large_patch16_224 --pretrained_path $P/weights/vit_large_patch16_224.pth \
    --batch_per_gpu $B --steps 60 \
    --run_name vitl_b$B --ckpt_dir $P/ckpt/vitl > $P/logs/vitl_b$B.out 2>&1
  rm -rf $P/ckpt/vitl
  if [ -f $P/logs/vitl_b$B/summary.json ]; then
    echo "OK at batch $B, finished $(date +%T)"
    break
  fi
  echo "FAILED at batch $B"
  grep -E "OutOfMemoryError|out of memory|Error" $P/logs/vitl_b$B.out | grep -v Warning | tail -3
done
python - <<'PY'
import json, glob, os
P = os.environ["P"]
for f in sorted(glob.glob(P + "/logs/vitl_b*/summary.json")):
    s = json.load(open(f)); l = s["latency_s"]
    print(os.path.basename(os.path.dirname(f)), "params_M", round(s["params_M"], 1),
          "samples/s", round(s["throughput_samples_per_s"], 1), "p50", round(l["step_p50"], 3),
          "p95", round(l["step_p95"], 3), "data_wait", round(l["data_wait_fraction"], 3),
          "peak_mem_GB", round(s["memory_GB"]["peak_allocated_max_over_ranks"], 1),
          "gpu_util", round(s["gpu_util_pct_mean"], 1), "mfu", round(s["mfu"], 3),
          "nccl_s", s["communication"]["nccl_kernel_s_per_step_profiled"],
          "node_h", round(s["node_hours_segment"], 3))
PY
