# Multi-view person localization on Perlmutter (Team 404)

Several fixed, overlapping cameras -> shared ImageNet-pretrained ViT encoder (per camera image) -> calibrated
ground-plane fusion (every ground cell is projected into each camera, features are sampled there, cameras that
cannot see the cell are masked, the rest are averaged) -> small conv head -> per-cell person occupancy on a
top-down grid of 10 cm cells. Trained with FSDP on Perlmutter (A100-40GB, 1-16 GPUs; stress-tested up to 32-64 GPUs). Course focus: distributed
training (speedup, efficiency, communication, memory); accuracy is the secondary result.

## Repository map (run everything from this folder after `source env.sh`)
| Path | Contents |
|---|---|
| train_fsdp.py | FSDP training (`--cam_drop_prob`, `--activation_ckpt`), profiling, evaluation (single- and multi-domain) |
| domains.py, geometry.py, mmptrack.py, wildtrack.py, multiviewx.py, epfl_rlc.py, infer_common.py | data, calibrated geometry, shared inference helpers (kept at the root: job scripts import them) |
| env.sh | environment (Leana's paths) and PYTHONPATH |
| [slurm/](slurm/) | batch scripts: training, scaling sweeps, test evaluation, GIFs |
| [inference/](inference/) | EPFL-RLC zero-shot scoring, bird's-eye-view GIFs, camera-dropout & edge quantization evaluation (`eval_robustness.py`) |
| [analysis/](analysis/) | run summaries, results collection, scaling/memory/robustness plots (`plot_results.py`) |
| [tools/](tools/) | weight export, checks, downloads |
| [data_prep/](data_prep/) | caches (data are not in git) |
| [tests/](tests/) | calibration and geometry checks |
| [legacy/](legacy/) | early per-scene experiments |
| [benchmarks/](benchmarks/) | ViT-L benchmark, teammate benchmarks |
| [results/](results/) | comparison GIFs and recorded benchmark measurements |
| [run_data/](run_data/) | run summaries, EPFL scores, early bird's-eye PNG/JSON, node-hours (small files) |

## Quick start (Defaults to shared project layout; override PandOUTinenv.sh)
    source env.sh
    RUN=bl_s2 SEED=2 STEPS=10000 EVE=1000 sbatch -o $P/logs/%x-%j.out slurm/train_vitl.sbatch
    env RUN=eq_g8_s2 SEED=2 STEPS=5000 EVE=1000 sbatch -N 2 -o $P/logs/%x-%j.out slurm/train_multi.sbatch
Compute nodes have no internet. Charges come from `sacct`, not run_data/node_hours.csv.

## Data and splits (all fixed)
| Domain | Cameras | Train frames | Validation | Test |
|---|---|---|---|---|
| MMPTRACK cafe_shop / industry_safety / lobby / office / retail | 4 / 4 / 4 / 5 / 6 | 5,258 / 10,137 / 11,593 / 8,514 / 15,409 | 2,713 / 3,799 / 2,522 / 2,136 / 4,079 | 2,117 / 1,751 / 3,191 / 1,135 / 3,211 |
| WILDTRACK | 7 | 355 | last 40 frames | none |
| MultiviewX | 6 | 355 | last 40 frames | none |
| EPFL-RLC | 3 | none | none | all 4,088 labeled cells (zero-shot) |
MMPTRACK validation recordings are split by recording (even index -> validation, odd -> test), every 5th frame.
Metric: own precision/recall/F1 (peaks above a threshold, one-to-one match within 0.5 m), NOT MODA. One threshold
(0.6) for all domains, chosen on validation before the test split was used.

## Results (our own runs; details in run_data/README.md)
| | ViT-L | ViT-B |
|---|---|---|
| Validation macro F1, 7 domains (10k steps) | 0.888 (4 runs, sd ~0.002) | 0.880 (2 runs) |
| MMPTRACK test macro F1, 5 scenes (2 seeds) | 0.952 | 0.948 |
| Throughput, 4 GPUs (samples/s) / 10k steps | 123 / 49 min = 0.82 node-h | 311 / 0.35 node-h |
- Weak scaling, ViT-L, WILDTRACK, 8 samples/GPU: 21.2, 42.3, 84.2, 116.6, 216.3 samples/s at 1, 2, 4, 8, 16 GPUs
  (efficiency 100, 100, 99, 69, 63.5%); 32-GPU (8-node) cluster stress test reached 286.6 samples/s (42.2% efficiency). Strong scaling (global batch 8): efficiency 100, 92, 77, 12% at 1, 2, 4, 8 GPUs.
- Activation checkpointing (`--activation_ckpt`): cuts ViT-L peak per-GPU memory at batch 16 from 46.6 GB (exceeding 40 GB A100 VRAM) down to 6.7 GB (-85.6%).
- Full-length runs on the real 7-domain mix (same 320k samples): 8 GPUs gave no wall-clock gain, 16 GPUs 1.5x for
  about 2.6x the node-hours; larger batches cost accuracy (0.871/0.881 at batch 64, 0.860/0.864 at batch 128).
- Camera-dropout robustness & edge quantization (`--cam_drop_prob`, `inference/eval_robustness.py`): stochastic per-camera dropout during training improves multi-camera outage resilience; quantizing 64-channel edge features to `INT8` / `INT4` reduces 7-camera uplink bandwidth by 92.1% (51.6 Mbps) / 96.0% (25.8 Mbps) vs. raw RGB (653.2 Mbps) while retaining 99.3%--99.8% (`INT8`) of `BF16` macro F1.
- EPFL-RLC zero-shot: AUC 0.84-0.87, about what each cell's usual occupancy alone gives (0.83-0.87); fixed
  thresholds do not transfer (balanced accuracy 0.54-0.59).
- Lesson: single 3k-step tuning runs misled (pos_weight 100 looked best at 3k steps, worst at 10k).

<<<<<<< HEAD
## Not done yet
Camera-count evaluation, DDP-vs-FSDP memory test, Nsight/roofline,
edge-vs-central benchmark, strong scaling at global batch 16, ViViT (optional), final test-set GIFs.

## Limitations
Own metric, not MODA; validation and test share scenes and cameras with training (different people); WILDTRACK and
MultiviewX are scored on 40 frames each (noisy, about +-0.03); the test macro covers 5 scenes; training is not
bit-reproducible; scaling efficiency depends on the workload; EPFL-RLC cell spacing is unknown.

## Individual Contributions — Alicia Tang

Alicia Tang (atang7 / atang74) conducted 16 systematic
ViT-Base distributed training experiments on NERSC
Perlmutter, in addition to preliminary FSDP benchmarks.

- Six activation-checkpointing and weak scaling experiments
  across 4, 8, and 16 GPUs.
- Six full-length 10,000-step training experiments
  investigating batch size and checkpointing across two seeds.
- Four data-loading worker ablation experiments.

| Benchmark | Key finding |
|---|---|
| Activation checkpointing | 76-78% reduction in peak allocated GPU memory |
| 16-GPU memory | 9.64 GB without AC vs. 2.13 GB with AC |
| Weak scaling, 4 to 16 GPUs | 2.24x throughput without AC; 2.40x with AC |
| Relative scaling efficiency | 55.9% without AC; 60.0% with AC |
| Batch size, 8 to 16 | GPU utilization increased from 86.88% to 91.76% |
| Worker count, 2 to 8 | 37.7% reduction in measured NCCL kernel time |

Additional contributions include job configuration,
experiment execution, performance profiling, results
collection, comparative analysis, and presentation
of the ViT-Base benchmark findings.

See [individual analysis and experimental methodology](analysis/atang7/README.md)
and [experiment inventory](analysis/atang7/experiment_inventory.csv).

NCCL kernel time includes peer waiting and is not
a direct measurement of network bandwidth.
=======
## Limitations
Own metric, not MODA; validation and test share scenes and cameras with training (different people); WILDTRACK and
MultiviewX are scored on 40 frames each (noisy, about +-0.03); the test macro covers 5 scenes; training is not
bit-reproducible; scaling efficiency depends on the workload; EPFL-RLC cell spacing is unknown; camera-dropout and
INT8/INT4 edge quantization were evaluated on WILDTRACK and MultiviewX rather than full 7-domain retraining.
>>>>>>> origin/main
