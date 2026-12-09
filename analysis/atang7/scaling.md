# Multi-Node Weak Scaling Analysis

## Throughput (samples per second)

| GPUs | AC off | AC on |
|---:|---:|---:|
| 4 | 204.66 | 183.55 |
| 8 | 253.01 | 243.81 |
| 16 | 457.48 | 440.21 |

## Scaling efficiency

Efficiency = throughput / (baseline throughput * GPU count / 4)

| GPUs | AC off | AC on |
|---:|---:|---:|
| 4 | 100.0% | 100.0% |
| 8 | 61.8% | 66.4% |
| 16 | 55.9% | 60.0% |

## Model FLOPs utilization

| GPUs | AC off | AC on |
|---:|---:|---:|
| 4 | 28.50% | 25.56% |
| 8 | 17.61% | 16.97% |
| 16 | 15.92% | 15.32% |

## Findings

Increasing GPU count from 4 to 16 improved aggregate
throughput by approximately 2.24x without checkpointing
and 2.40x with checkpointing.

Scaling efficiency declined as GPU count increased.

Checkpointing reduced absolute throughput but achieved
higher relative scaling efficiency in these experiments.

MFU declined with increasing GPU count, consistent with
increased distributed execution overhead.

## Limitations

These are 600-step Wildtrack experiments with fixed
batch size per GPU. They measure weak scaling rather
than fixed-global-batch strong scaling.

The results represent one seed. Additional replication
has been submitted but is not yet complete.

Communication measurements do not isolate every
possible source of scaling inefficiency.

## Source

results/atang7_experiments/atang7_scale_*/summary.json
