# benchmarks/
- bench_vitl.sh : ViT-L memory/speed benchmark (WILDTRACK, 7 views, 4 GPUs, 60 steps): batch 8 per GPU fits with a peak of 23.7 GB on A100-40GB;
  83.2 samples/s, step p50 0.363 s.
- atang7/ : atang7's FSDP benchmarks. The synthetic-data runs (ViT-B, 224x384, 4 views, batch 2 per GPU) are pipeline checks and are NOT
  comparable with our WILDTRACK numbers. Their WILDTRACK scripts `cd` into their own clone and call train_fsdp.py at the repo root.
