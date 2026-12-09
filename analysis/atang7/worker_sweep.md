# Data Loading Worker Sweep

| Workers | GPU utilization (%) | Peak memory (GB) | NCCL seconds/step |
|---:|---:|---:|---:|
| 2 | 72.12 | 9.800 | 0.1541 |
| 4 | 71.29 | 9.800 | 0.1044 |
| 8 | 67.42 | 9.800 | 0.0959 |
| 16 | 71.48 | 9.800 | 0.0990 |

## Findings

Peak allocated GPU memory remained constant across
all four worker configurations.

Increasing the worker count from 2 to 8 reduced
profiled NCCL kernel time by approximately 37.7%.

Increasing the worker count to 16 did not produce
a further reduction in profiled NCCL kernel time.

GPU utilization did not increase monotonically
with the number of data-loading workers.

## Limitations

NCCL timing includes synchronization and peer waiting.
These measurements alone cannot establish the optimal
worker count or isolate data-loading overhead.

Throughput and data-wait measurements are required
to determine the most efficient configuration.

Additional seed replication has been submitted.

## Source

experiment_inventory.csv and corresponding
experiment summary.json files.
