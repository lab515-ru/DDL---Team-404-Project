# Robustness, Scaling & Edge Quantization Results

JSON summaries and Slurm accounting logs from multi-camera dropout training (`--cam_drop_prob`), activation checkpointing (`--activation_ckpt`), 32-GPU weak scaling, and edge feature quantization (`inference/eval_robustness.py`).

## Files
- `baseline_s0_robustness.json`, `baseline_s1_robustness.json`, `baseline_10k_robustness.json`: Sensor-failure sweep (masking 1–6 cameras) and `BF16` / `INT8` / `INT4` edge-feature quantization F1 on standard models trained without camera dropout.
- `drop025_s0_robustness.json`, `drop025_s1_robustness.json`: Camera-failure and quantization evaluation for models trained with per-camera dropout $p = 0.25$ (2 seeds).
- `drop050_s0_robustness.json`, `drop050_s1_robustness.json`: Camera-failure and quantization evaluation for models trained with per-camera dropout $p = 0.50$ (2 seeds).
- `edge_central.json`: End-to-end edge-vs-central latency and uplink bandwidth comparison (`BF16`, `INT8`, `INT4` vs. raw RGB frames).
- `*_summary.json`: Per-run training/profiling summaries (throughput, peak VRAM with/without `--activation_ckpt`, and 32-GPU weak-scaling metrics).
- `node_hours.csv`: Perlmutter GPU node-hour log across completed runs.
