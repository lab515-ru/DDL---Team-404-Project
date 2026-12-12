# benchmarks/
- bench_vitl.sh : ViT-L memory/speed benchmark (WILDTRACK, 7 views, 4 GPUs, 60 steps): batch 8 per GPU fits with a peak of 23.7 GB on A100-40GB;
  83.2 samples/s, step p50 0.363 s.
- atang7/ : atang7's FSDP benchmarks. The synthetic-data runs (ViT-B, 224x384, 4 views, batch 2 per GPU) are pipeline checks and are NOT
  comparable with our WILDTRACK numbers. Their WILDTRACK scripts `cd` into their own clone and call train_fsdp.py at the repo root.

## Alicia Tang — ViT-Base Benchmarks

Preliminary synthetic FSDP benchmarks and real-data
WILDTRACK benchmarks were conducted on Perlmutter.

Supporting scripts:

- [Initial FSDP benchmark](atang7/benchmark_atang7.sh)
- [Extended FSDP benchmark](atang7/benchmark_atang7_200steps.sh)
- [Initial benchmark results](atang7/benchmark_atang7_results.txt)
- [WILDTRACK benchmark](atang7/benchmark_wildtrack_atang7.sh)
- [Multi-domain training](atang7/train_multi_atang7.sbatch)
- [Worker sweep](../benchmark_workers_atang7.sbatch)
- [Weak scaling sweep](../benchmark_scaling_atang7.sbatch)

The subsequent 16-experiment suite investigates
activation checkpointing, batch size, worker count,
and multi-node scaling.

See [detailed benchmark analysis](../analysis/atang7/README.md).
