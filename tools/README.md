# tools/ : utilities and checks (run from the repo root after `source env.sh`)
- export_weights.py <ckpt_dir> <out.pt> : sharded FSDP checkpoint -> single model state dict for single-GPU inference.
  load_check.py <timm_arch> <file.pt> verifies that the keys load (0 missing / 0 unexpected).
- check_cache5.py : compares cache5 recording counts with the zip contents; prints frames per split and epochs per domain
- check_epfl_examples.py, check_epfl_prior.py : EPFL-RLC file structure and the location-only AUC baseline
- download_weights.py <timm_name> : download pretrained weights on a LOGIN node into $P/weights
- check_weights.py, check_vitl.py, check_vivit.py : loading checks (ViViT fails on 4-frame input: fixed 32-frame temporal embeddings)
- debug_mx.py : MultiviewX projection debug print
