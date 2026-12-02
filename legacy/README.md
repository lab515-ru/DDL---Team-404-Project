# legacy/ : the early per-scene experiments (ViT-B, 600-step runs)
Kept for the record; the final numbers do not use them. They run from the repo root (`bash legacy/run_th.sh`; the `source legacy/args.sh`
lines were patched when the files moved) and have not been re-run since the move.
- args.sh : shared WILDTRACK arguments. run_th.sh, run_pw.sh, run_office.sh, run_scenes.sh : threshold, pos_weight and per-scene sweeps (3 repeats each).
- run_multi_smoke.sh, run_smoke2.sh : the first multi-domain smoke tests.
- baseline_meanmap.py, baseline_mmp.py : "average training map" baselines (they read the old small cache).
