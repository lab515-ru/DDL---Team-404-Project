# Computational Resource Usage

## Allocation snapshot

The Iris allocation report showed:

- Personal allocation: 50 node-hours
- Charged usage: 9.2 node-hours
- Remaining allocation: 40.8 node-hours
- Allocation utilization: 18.4%

## Completed benchmark workload

| Experiment group | Completed runs | Training steps |
|---|---:|---:|
| Batch size and checkpointing | 6 | 60000 |
| Worker sweep | 4 | 4800 |
| Weak scaling | 6 | 3600 |
| Total | 16 | 68400 |

## Resource efficiency

The scaling experiments demonstrate that increasing
GPU count improves aggregate throughput but reduces
throughput per GPU.

Consequently, larger distributed configurations
may reduce training time while increasing total
computational resource consumption per sample.

## Pending workload

Twelve additional experiments have been submitted
to complete missing configurations and evaluate
reproducibility across random seeds.

Actual resource consumption will be recorded after
the scheduler reports completed jobs.

## Limitations

The Iris allocation snapshot includes earlier
computational work beyond these 16 experiments.
It should not be interpreted as the isolated cost
of this benchmark suite.
