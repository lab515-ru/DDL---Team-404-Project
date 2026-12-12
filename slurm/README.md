# slurm/ : batch scripts
Submit from the repo root (each script does `cd $SLURM_SUBMIT_DIR; source env.sh`). Settings are environment variables.
Waiting in the queue costs nothing. A job killed at its time limit does NOT requeue: resubmit with the same RUN to
resume. If a checkpoint at step >= STEPS is in $P/ckpt/RUN, a rerun trains nothing and only evaluates: delete it first.

| Script | What it does | Main variables (defaults) |
|---|---|---|
| train_vitl.sbatch | 1 node / 4 GPUs, all 7 domains (bl_, vb_, tune_ runs) | RUN (required), SEED 0, STEPS 3000, LRB 1e-4, LR 1e-4, PW 300, BPG 8, SDS 0.5, EVE 500, MODEL, W, THR, RM_CKPT 0 |
| train_multi.sbatch | same recipe on 1-4 nodes (`-N`), checkpoints kept (eq_, ab_ runs) | RUN and STEPS (required), SEED, EVE, CKE, LR, LRB, PW, SDS, MODEL, W, THR, EXTRA |
| sweep.sbatch | timing only: fixed domain, 300 steps (sw_ runs) | RUN, GPUS (total; 8 needs -N 2, 16 needs -N 4), BPG 8, DOM wildtrack, STEPS 300 |
| test_eval.sbatch | test-split evaluation of a finished checkpoint, no training | SRC (run name); MODEL and W for ViT-B |
| infer.sbatch | EPFL-RLC zero-shot scoring (inference/run_infer.sh) | none |
| gifs.sbatch | comparison GIFs into results/val or results/testing | SET=val or testing |

Examples:
    RUN=bl_s2 SEED=2 STEPS=10000 EVE=1000 sbatch -o $P/logs/%x-%j.out slurm/train_vitl.sbatch
    env RUN=eq_g8_s2 SEED=2 STEPS=5000 EVE=1000 sbatch -N 2 -o $P/logs/%x-%j.out slurm/train_multi.sbatch
    SRC=bl_s2 sbatch -o $P/logs/%x-%j.out slurm/test_eval.sbatch
    SET=val sbatch -o $P/logs/%x-%j.out slurm/gifs.sbatch
Output folders ($P/logs, $P/ckpt) are hardcoded to Leana's project; teammates copy the script and change them.

## Alicia Tang — Additional Benchmark Job Scripts

Additional Slurm scripts used for the ViT-Base
experimental suite are maintained at the repository root.

| Script | Purpose |
|---|---|
| [train_multi_atang7.sbatch](../train_multi_atang7.sbatch) | Full-length multi-domain training and batch size ablation |
| [benchmark_workers_atang7.sbatch](../benchmark_workers_atang7.sbatch) | Data-loading worker sweep |
| [benchmark_scaling_atang7.sbatch](../benchmark_scaling_atang7.sbatch) | Activation checkpointing and multi-node weak scaling |

These scripts support comparisons of GPU memory,
throughput, utilization, and communication overhead.

See [experimental methodology](../analysis/atang7/README.md).
