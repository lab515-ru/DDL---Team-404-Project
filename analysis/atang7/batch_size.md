# Batch Size Performance Analysis

## Activation checkpointing enabled

| Batch per GPU | Seed | Peak memory (GB) | GPU utilization (%) |
|---|---:|---:|---:|
| 8 | 2 | 2.320 | 86.55 |
| 8 | 3 | 2.319 | 87.22 |
| 16 | 2 | 4.354 | 92.00 |
| 16 | 3 | 4.354 | 91.52 |

## Findings

Increasing the batch size from 8 to 16 approximately
doubled the peak allocated GPU memory.

Mean GPU utilization increased from 86.88% to 91.76%,
an improvement of approximately 4.88 percentage points.

Peak memory measurements were consistent across
both random seeds.

## Limitations

Higher GPU utilization does not necessarily imply
higher training throughput or better model accuracy.

Equal training-step counts at different batch sizes
do not represent equal numbers of training samples.

Batch size 16 without activation checkpointing
is pending experimental evaluation.

Configuration equivalence should be verified against
the original training logs before attributing all
observed differences to batch size alone.

## Source

experiment_inventory.csv and experiment summaries.
