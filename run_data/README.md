# run_data/ : small result files (no GIFs, no data, no weights)
Copied from $P/logs by analysis/collect_results.py and written by inference/epfl_score.py. Scratch is not backed up and is purged, so these are the backup.
- <run>/ : summary.json, eval_multi.json, eval_hist.jsonl per run. Prefixes: base_/bl_ ViT-L baseline, vb_ ViT-B, tune_ 3k-step tuning,
  ab_ full-length ablations, eq_ equal-samples 8/16-GPU runs, sw_ timing sweeps, test_ test-split evaluations.
- node_hours.csv : node-hours logged by the training script (training segment only, about 18% below the Slurm charge). Use sacct for charges.
- runs_table.csv : one row per run: throughput, p50/p95 step time, GPU utilization, peak memory, NCCL time, node-hours (script and Slurm).
- epfl/ : zero-shot EPFL-RLC scores (epfl_<run>.json, epfl_summary.json, occupancy figure).
- bev/ : PNG + JSON of the first map-only bird's-eye clips. The sidecars of the current two-panel clips stay in $P/logs/bev (not in git).

## Additional Benchmark Analysis — Alicia Tang

A separate consolidated inventory of 16 completed
ViT-Base experiments is maintained in
[analysis/atang7/experiment_inventory.csv](../analysis/atang7/experiment_inventory.csv).

Supporting documentation covers checkpointing,
batch size, worker counts, weak scaling, and
computational resource consumption.

See [individual benchmark documentation](../analysis/atang7/README.md).
