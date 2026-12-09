import glob, json, os, re
from collections import defaultdict
P = os.environ["P"]
runs = defaultdict(dict)
for f in sorted(glob.glob(P + "/logs/sw_*/summary.json")):
    run = os.path.basename(os.path.dirname(f))
    m = re.match(r"sw_([a-z0-9]+)_g(\d+)_s(\d+)", run)
    if m:
        runs[m.group(1)][(int(m.group(2)), int(m.group(3)))] = json.load(open(f))
REF = {"strong16": 2, "strong32": 4}      # reference = the weak-scaling point with the same global batch
for mode, g0 in REF.items():
    if mode in runs and "weak" in runs:
        for (g, s), r in runs["weak"].items():
            if g == g0:
                runs[mode].setdefault((g, s), r)
for mode, d in runs.items():
    print("==", mode)
    for (g, s), r in sorted(d.items()):
        g0 = min(g1 for (g1, s1) in d if s1 == s)
        t0 = d[(g0, s)]["throughput_samples_per_s"]
        t = r["throughput_samples_per_s"]; l = r["latency_s"]; c = r["communication"]
        nc = c["nccl_kernel_s_per_step_profiled"]
        print(f" gpus {g:2d} seed {s} nodes {r['nodes']} tput {t:6.1f} speedup vs {g0}-GPU {t / t0:.2f} "
              f"eff {100 * t / (g / g0 * t0):.0f}% | p50 {l['step_p50']:.3f} p95 {l['step_p95']:.3f} "
              f"data_wait {l['data_wait_fraction']:.3f} nccl_s {nc if nc is None else round(nc, 3)} "
              f"util {r['gpu_util_pct_mean']:.0f}% mem {r['memory_GB']['peak_allocated_max_over_ranks']:.1f}GB")
