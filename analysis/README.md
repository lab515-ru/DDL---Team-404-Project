# analysis/ : summaries and result collection (read logs under $P/logs; no GPU)
Run from the repo root after `source env.sh`.
- sum_runs.py <prefix> : validation curves, final per-domain F1, throughput and memory for runs whose folder starts with the prefix (bl_, vb_, eq_, ab_, tune_, base_)
- sum_scale.py : weak/strong scaling table (sw_ runs): throughput, efficiency vs the smallest GPU count, p50/p95, NCCL time, memory
- sum_test.py : test-split results (test_bl_*, test_vb_*)
- sum_tune.py : the 3k-step tuning runs (tune_*)
- collect_results.py : copies run summaries into run_data/, rewrites run_data/node_hours.csv, builds run_data/runs_table.csv (script and Slurm node-hours)
- diag_office.py : office F1 per validation step (the probability cliff just below threshold 0.5)
- sum_th.py, sum_pw.py, sum_scenes.py : the early per-scene ViT-B experiments (legacy/)
- plot_results.py : generates scaling, activation-checkpointing memory, and camera-dropout resilience figures
