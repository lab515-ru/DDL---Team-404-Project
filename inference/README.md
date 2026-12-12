# inference/ : EPFL-RLC scoring and bird's-eye-view GIFs
Run from the repo root after `source env.sh`. Needs exported weights in $P/weights/exports/<run>.pt (tools/export_weights.py).
- epfl_score.py : zero-shot EPFL-RLC scoring (default bl_s2, bl_s3, vb_s2, vb_s3): per-cell AUC with a frame-bootstrap
  interval, location-only baseline (0.874 all negatives / 0.831 inside the positives' region), split by the dataset's
  `pedestrian` flag, location-controlled AUC, TPR/FPR at fixed thresholds. Writes run_data/epfl/. The autoHardNeg files are
  not scored (no ground cell). The protocol was fixed before scoring; nothing is tuned on EPFL.
  - epfl_clip.py : EPFL-RLC zero-shot clip (3 camera views with the dataset's own cell boxes + predicted score grid; a cell is flagged when its score is above 0.6; flagged cells without a label are drawn in orange and not scored). run_epfl_clips.sh makes one clip per model into results/testing (slurm/epfl_clips.sbatch).
- bev.py : one clip -> GIF + PNG + JSON. Left: bird's-eye map (square window containing the grid, all cameras and the full
  field-of-view wedges; legend outside). Right: the same frame from one camera (`--cam`, bold on the map) with detections drawn
  at their foot positions. GIF -> --gif_dir (default $P/results/val), PNG+JSON -> --out_dir (default $P/logs/bev).
- run_gifs.sh val|testing : the fixed comparison clips for every model in its MODELS list (same frames, camera, window,
  threshold 0.6). `testing` = MMPTRACK TEST recording 0 per scene: run it for new models only (the clips are deterministic; nothing is tuned on them).
- run_infer.sh : the EPFL scoring job.
Adding a model: export weights to $P/weights/exports/<tag>.pt and add one line to MODELS in run_gifs.sh ("<tag> <timm arch> <label>").
A ViViT model needs its own loader (infer_common.build_model only builds the timm MultiViewViT) and clips that include the
preceding consecutive frames of the same target frames.
infer_common.py (repo root): build_model, predict, detect, match, mask_cameras (camera-count evaluation: encode once, fuse with masked geometry).
Caveats: the wedge is the geometric field of view (no occlusion model); ids/trails come from a greedy frame-to-frame match, not a tracker;
the room orientation was not checked against a floor plan.

## Camera-Dropout Robustness & Edge Quantization Evaluation

- **`inference/eval_robustness.py`**: Evaluates multi-camera BEV localization under simulated single- and multi-camera dropout (`1` to `5` cameras dropped) and INT8/INT4 feature quantization/compression (`653.2 Mbps` raw RGB down to `25.8 Mbps` 64-channel INT4).
- **`analysis/plot_results.py`**: Generates scaling, memory (`46.6 GB` $\rightarrow$ `6.7 GB` with activation checkpointing), and camera-dropout resilience figures.
- **`train_fsdp.py` (`--cam_drop_prob`)**: Supports random camera-dropout augmentation during distributed FSDP training (`--cam_drop_prob 0.25` / `0.50`).
