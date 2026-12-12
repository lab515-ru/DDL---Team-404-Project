# Distributed Training Benchmark Analysis

## Experimental scope

The benchmark suite investigates:

- Activation checkpointing
- Per-GPU batch size
- Data-loading worker counts
- Multi-node weak scaling
- GPU memory and communication overhead

## Reproduction scripts

- train_multi_atang7.sbatch
- benchmark_workers_atang7.sbatch
- benchmark_scaling_atang7.sbatch

## Analysis files

- experiment_inventory.csv: consolidated measurements
- checkpointing.md: memory and communication tradeoffs
- batch_size.md: batch size and utilization
- worker_sweep.md: data-loading configurations
- scaling.md: throughput and scaling efficiency
- resource_usage.md: computational resource consumption

## Raw experimental evidence

Original measurements are stored under
results/atang7_experiments/.

The JSON and JSONL files contain generated experimental
measurements rather than manually authored source code.

## Reproducibility considerations

Record model architecture, random seed, GPU count,
batch size, worker count and checkpointing configuration
when comparing experiments.

Verify scheduler completion and inspect experiment
summaries before including results in comparisons.

Pending experiments must not be treated as completed
until their execution and outputs have been verified.

## Analysis assistance

AI assistance was used to prepare analysis documentation
and consolidate recorded experimental measurements.

## Individual Contributions — Alicia Tang

Alicia Tang (atang7 / atang74) conducted 16 completed
ViT-Base distributed training experiments on NERSC
Perlmutter, covering activation checkpointing,
batch size, data-loading workers, and weak scaling.

### Activation Checkpointing and Weak Scaling

Conducted six experiments using WILDTRACK with
8 samples per GPU, 600 training steps, and seed 2,
comparing checkpointing enabled and disabled across
4, 8, and 16 GPUs.

| GPUs | Memory AC Off (GB) | Memory AC On (GB) | Throughput AC Off (samples/s) | Throughput AC On (samples/s) |
|---|---:|---:|---:|---:|
| 4 | 9.83 | 2.32 | 204.66 | 183.55 |
| 8 | 9.70 | 2.20 | 253.01 | 243.81 |
| 16 | 9.64 | 2.13 | 457.48 | 440.21 |

Key findings:

- Activation checkpointing reduced peak allocated
  GPU memory by approximately 76-78%.
- Increasing from 4 to 16 GPUs improved throughput
  by 2.24x without checkpointing and 2.40x with it.
- Relative scaling efficiency was 55.9% without
  checkpointing and 60.0% with checkpointing.

### Batch Size Ablation

Conducted six full-length training experiments
using the seven-domain training mixture, 10,000
training steps, and seeds 2 and 3.

Compared batch size 8 with checkpointing enabled
and disabled, and batch size 16 with checkpointing
enabled.

| Samples per GPU (AC enabled) | Peak Memory (GB) | GPU Utilization |
|---|---:|---:|
| 8 | 2.32 | 86.88% |
| 16 | 4.35 | 91.76% |

Increasing batch size improved GPU utilization
by 4.88 percentage points while increasing peak
allocated memory by 87.5%.

### Data-Loading Worker Ablation

Conducted four experiments comparing 2, 4, 8,
and 16 data-loading workers.

| Workers | GPU Utilization | NCCL Time (s/step) |
|---|---:|---:|
| 2 | 72.12% | 0.1541 |
| 4 | 71.29% | 0.1044 |
| 8 | 67.42% | 0.0959 |
| 16 | 71.48% | 0.0990 |

Increasing from 2 to 8 workers reduced measured
NCCL kernel time by approximately 37.7%.
However, GPU utilization did not consistently
improve with additional workers.

NCCL kernel time includes peer waiting, so these
results do not independently establish improvements
in network bandwidth.

### Additional Contributions

- Configured and submitted distributed GPU jobs.
- Monitored experiment execution and completion.
- Collected and organized raw experimental metrics.
- Consolidated experimental results into analysis
  tables and documentation.
- Analyzed memory, throughput, utilization,
  communication overhead, and scaling efficiency.
- Prepared and presented ViT-Base benchmark findings
  in slides 18-20 of the final team presentation.

