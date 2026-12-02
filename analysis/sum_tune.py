import glob, json, os
P = os.environ["P"]
for d in sorted(glob.glob(P + "/logs/tune_*/")):
    n = os.path.basename(d.rstrip("/"))
    print("==", n)
    try:
        for line in open(d + "eval_hist.jsonl"):
            r = json.loads(line)
            print("  step", r["step"], "macro F1", {t: round(x, 3) for t, x in r["macro_f1"].items()})
    except FileNotFoundError:
        print("  no eval_hist yet")
    try:
        e = json.load(open(d + "eval_multi.json"))
        print("  FINAL macro F1", {t: round(x, 3) for t, x in e["macro_f1"].items()})
        for k, v in e["domains"].items():
            print("    ", k.ljust(20), {t: round(x["f1"], 3) for t, x in v["by_threshold"].items()},
                  "val_loss", round(v["val_loss"], 3))
        s = json.load(open(d + "summary.json")); l = s["latency_s"]
        print("  throughput", round(s["throughput_samples_per_s"], 1), "p50", round(l["step_p50"], 3),
              "p95", round(l["step_p95"], 3), "data_wait", round(l["data_wait_fraction"], 3),
              "gpu_util", round(s["gpu_util_pct_mean"], 1),
              "peak_mem", round(s["memory_GB"]["peak_allocated_max_over_ranks"], 1),
              "node_h(script)", round(s["node_hours_segment"], 3))
    except FileNotFoundError:
        print("  not finished")
