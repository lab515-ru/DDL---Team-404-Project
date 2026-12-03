# Activation Checkpointing Analysis

## Peak allocated GPU memory

| GPUs | AC off (GB) | AC on (GB) | Reduction |
|---|---:|---:|---:|
| 4 | 9.828 | 2.319 | 76.4% |
| 8 | 9.702 | 2.196 | 77.4% |
| 16 | 9.636 | 2.129 | 77.9% |

## Profiled NCCL kernel seconds per step

| GPUs | AC off | AC on |
|---|---:|---:|
| 4 | 0.0618 | 0.0846 |
| 8 | 0.4212 | 0.4954 |
| 16 | 0.4955 | 0.5738 |

## Findings

Activation checkpointing reduced peak allocated GPU
memory by approximately 76-78% across the tested
GPU counts.

Profiled NCCL kernel time increased with checkpointing
enabled in all three configurations.

NCCL kernel time includes peer waiting and may overlap
with computation. It should not be interpreted as pure
network transfer time.

## Limitations

These comparisons use the initial scaling experiments.
Additional random-seed replication is pending.
End-to-end throughput must also be evaluated before
drawing conclusions about overall performance.

## Source

experiment_inventory.csv and the corresponding
experiment summary.json files.
