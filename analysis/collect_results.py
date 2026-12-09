import csv, glob, json, os, shutil, subprocess
P = os.environ["P"]
R = P + "/code/run_data"
os.makedirs(R, exist_ok=True)
for d in sorted(glob.glob(P + "/logs/*/")):
    run = os.path.basename(d.rstrip("/"))
    if not os.path.exists(d + "summary.json"):
        continue
    os.makedirs(f"{R}/{run}", exist_ok=True)
    for f in ("summary.json", "eval.json", "eval_multi.json", "eval_hist.jsonl", "edge_central.json"):
        if os.path.exists(d + f):
            shutil.copy(d + f, f"{R}/{run}/{f}")
with open(P + "/node_hours.csv", newline="") as fh:
    rows = [r for r in csv.DictReader(fh) if r.get("run")]
with open(R + "/node_hours.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
by_run, jobs = {}, {}
for r in rows:
    by_run[r["run"]] = r
    jobs[r["job_id"]] = jobs.get(r["job_id"], 0) + 1
ids = sorted({r["job_id"] for r in rows if r["job_id"]})
el = {}
if ids:
    out = subprocess.run(["sacct", "-S", "2026-10-01", "-j", ",".join(ids), "-X", "-n", "-P",
                          "--format=JobID,ElapsedRaw,NNodes"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        p = line.split("|")
        if len(p) == 3 and p[1]:
            el[p[0]] = (int(p[1]), int(p[2]))
hdr = ["run", "model", "gpus", "nodes", "steps", "samples_per_s", "p50_s", "p95_s", "data_wait", "gpu_util_pct",
       "peak_mem_GB", "mfu", "nccl_s_per_step", "node_h_script", "job_id", "node_h_slurm", "note"]
table = []
for f in sorted(glob.glob(R + "/*/summary.json")):
    run = os.path.basename(os.path.dirname(f))
    try:
        s = json.load(open(f))
        l, c, m = s.get("latency_s", {}), s.get("communication", {}), s.get("memory_GB", {})
        j = by_run.get(run, {}).get("job_id", "")
        slurm, note = "", ""
        if j in el:
            if jobs.get(j, 0) > 1:
                note = "job ran several runs: no per-run slurm time"
            else:
                slurm = round(el[j][0] * el[j][1] / 3600, 4)
        table.append([run, s.get("model"), s.get("world_size"), s.get("nodes"), s.get("segment_steps"),
                      s.get("throughput_samples_per_s"), l.get("step_p50"), l.get("step_p95"),
                      l.get("data_wait_fraction"), s.get("gpu_util_pct_mean"),
                      m.get("peak_allocated_max_over_ranks"), s.get("mfu"),
                      c.get("nccl_kernel_s_per_step_profiled"), s.get("node_hours_segment"), j, slurm, note])
    except Exception as e:
        print("skipped", run, repr(e)[:80])
with open(R + "/runs_table.csv", "w", newline="") as fh:
    w = csv.writer(fh, lineterminator="\n")
    w.writerow(hdr)
    w.writerows(table)
print("runs in table:", len(table))
print("script node-hours, all CSV rows:", round(sum(float(r["node_hours"]) for r in rows), 2))
print("slurm node-hours, jobs listed in the CSV (each job once):", round(sum(v[0] * v[1] / 3600 for v in el.values()), 2))
