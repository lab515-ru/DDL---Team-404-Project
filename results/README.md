# results/
Small result files plus the comparison GIFs. Produced by analysis/ and inference/. ($P/results is a symlink to this folder.)
- <run>/ : summary.json, eval_multi.json, eval_hist.jsonl per run. Prefixes: base_/bl_ ViT-L baseline, vb_ ViT-B, tune_ 3k-step tuning,
  ab_ full-length ablations, eq_ equal-samples 8/16-GPU runs, sw_ timing sweeps, test_ test-split evaluations.
- node_hours.csv : node-hours logged by the training script (training segment only, about 18% below the Slurm charge): use sacct for charges.
- runs_table.csv : one row per run: throughput, p50/p95 step time, GPU utilization, peak memory, NCCL time, node-hours (script and Slurm).
- epfl/ : zero-shot EPFL-RLC scoring (epfl_<run>.json, epfl_summary.json, occupancy figure).
- bev/ : PNG + JSON of the first bird's-eye clips (map only). The two-panel PNG/JSON sidecars of the current clips are in $P/logs/bev.
- val/ : comparison GIFs on VALIDATION data (MMPTRACK validation recording 0 per scene, plus the 40 WILDTRACK and MultiviewX validation frames).
  Left: bird's-eye view, right: the same frame from camera C1 (bold on the map). One GIF per scene per model.
- testing/ : the same clips on the MMPTRACK TEST split; the final model comparison goes here, generated once when all models exist.
GIF names: <domain>_<split>_[rec0_]c<camera>_<model>_s<seed>.gif (model: vit-l, vit-b, vivit). Files that differ only in <model> show the same
frames, camera, window and threshold (0.6), so they compare one-to-one.
The GIFs contain camera frames from MMPTRACK, WILDTRACK and MultiviewX (CC BY-SA 4.0). Keep this repository private; git history keeps old
versions of every GIF, so do not re-commit re-rendered GIFs needlessly.
