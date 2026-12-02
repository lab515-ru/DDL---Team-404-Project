# data_prep/ : caches and calibration samples (login node, no GPU; datasets and caches are not in git)
- cache_mmp.py : MMPTRACK -> one .npy (frames, cams, 3, 270, 480 uint8) + one .json (labels) per recording. Resumable (a recording is
  complete when its .json exists); the temporary file is unique per scene and split. cache5_chain.sh runs all scenes sequentially
  (every 5th frame, ~132 GB): never run two chains into one output folder.
- cache_wildtrack.py, cache_mx.py : pack WILDTRACK / MultiviewX frames into one .npy
- prep_mmp_test.py : extracts a few frames per scene for the calibration tests. draw_check.py : draws MultiviewX boxes for visual checks
Keep datasets and MMPTRACK-trained weights inside the team; never commit them.
