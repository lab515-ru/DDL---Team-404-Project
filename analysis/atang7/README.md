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
