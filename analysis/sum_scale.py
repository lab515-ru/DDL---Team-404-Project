import glob, json, os, re
from collections import defaultdict
P = os.environ["P"]
runs = defaultdict(dict)
for f in sorted(glob.glob(P + "/logs/sw_*/summary.json")):
    run = os.path.basename(os.path.dirname(f))
    m = re.match(r"sw_([a-z]+)_g(\d+)_s(\d+)", run)
    if m:
        runs[m.group(1)][(int(m.group(2)), int(m.group(3)))] = json.load(open(f))
for mode, d in runs.items():
    print("==", mode)
    for (g, s), r in sorted(d.items()):
        base = [x["throughput_samples_per_s"] for (g1, s1), x in d.items() if g1 == 1 and s1 == s]
        t = r["throughput_samples_per_s"]; l = r["latency_s"]; c = r["communication"]
        sp = f"speedup {t / base[0]:.2f} eff {100 * t / (g * base[0]):.0f}%" if base else "no 1-GPU run for this seed"
        nc = c["nccl_kernel_s_per_step_profiled"]
        print(f" gpus {g:2d} seed {s} nodes {r['nodes']} tput {t:6.1f} {sp} | p50 {l['step_p50']:.3f} p95 {l['step_p95']:.3f}"
              f" data_wait {l['data_wait_fraction']:.3f} nccl_s {nc if nc is None else round(nc, 3)}"
              f" util {r['gpu_util_pct_mean']:.0f}% mem {r['memory_GB']['peak_allocated_max_over_ranks']:.1f}GB"
              f" node_h {r['node_hours_segment']:.3f}")
