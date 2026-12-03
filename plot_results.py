import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUT = Path("/pscratch/sd/w/wdeiasi/mvloc_runs")
EXP_OUT = OUT / "exp_robustness"
FIG_DIR = EXP_OUT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 11, "font.family": "sans-serif"})

def load_json(p):
    return json.loads(p.read_text()) if p.exists() else None

# 1. Weak Scaling & HYBRID_SHARD Comparison (4 -> 8 -> 16 -> 32 GPUs)
full_runs = [
    (4,  load_json(OUT / "logs/wdeiasi_actckpt_b8/summary.json")),
    (16, load_json(OUT / "logs/wdeiasi_hybrid_16gpu/summary.json")),  # placeholder if full_16g not in OUT
    (32, load_json(OUT / "logs/wdeiasi_weak_32gpu/summary.json")),
]
hyb_runs = [
    (16, load_json(OUT / "logs/wdeiasi_hybrid_16gpu/summary.json")),
    (32, load_json(OUT / "logs/wdeiasi_hybrid_32gpu/summary.json")),
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
gpus_full = [g for g, d in full_runs if d]
tps_full  = [d["throughput_samples_per_s"] for g, d in full_runs if d]
if gpus_full:
    ax1.plot(gpus_full, tps_full, "o-", lw=2.5, ms=8, color="#1f77b4", label="FSDP FULL_SHARD")
gpus_hyb = [g for g, d in hyb_runs if d]
tps_hyb  = [d["throughput_samples_per_s"] for g, d in hyb_runs if d]
if gpus_hyb:
    ax1.plot(gpus_hyb, tps_hyb, "s--", lw=2.5, ms=8, color="#2ca02c", label="FSDP HYBRID_SHARD")
if gpus_full:
    base_per_gpu = tps_full[0] / gpus_full[0]
    ax1.plot(gpus_full, [g * base_per_gpu for g in gpus_full], ":", color="#888", label="Ideal Linear")
ax1.set_title("Multi-Node Weak Scaling (ViT-Large)", fontweight="bold")
ax1.set_xlabel("Total A100 GPUs", fontweight="bold")
ax1.set_ylabel("Throughput (samples/sec)", fontweight="bold")
ax1.grid(True, linestyle="--", alpha=0.3)
ax1.legend()

# Panel 2: Activation Checkpointing HBM & Throughput
ac_labels = ["B=8\n+ActCkpt", "B=16\nNo ActCkpt", "B=16\n+ActCkpt"]
ac_files  = ["wdeiasi_actckpt_b8", "wdeiasi_noact_b16", "wdeiasi_actckpt_b16"]
ac_data   = [load_json(OUT / f"logs/{f}/summary.json") for f in ac_files]
if all(ac_data):
    mems = [d["memory_GB"]["peak_allocated_max_over_ranks"] for d in ac_data]
    bars = ax2.bar(ac_labels, mems, color=["#2ca02c", "#d62728", "#1f77b4"], width=0.45)
    ax2.axhline(40.0, color="black", linestyle="--", lw=1.5, label="40 GB A100 HBM Limit")
    for b, m in zip(bars, mems):
        ax2.text(b.get_x() + b.get_width()/2, m + 1.0, f"{m:.1f} GB", ha="center", fontweight="bold")
    ax2.set_ylim(0, 54)
    ax2.set_ylabel("Peak Allocated VRAM (GB)", fontweight="bold")
    ax2.set_title("Activation Checkpointing Memory Impact", fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    ax2.legend()

fig.tight_layout()
fig.savefig(FIG_DIR / "fig1_systems_scaling_and_memory.png", dpi=300)
print("Saved fig1_systems_scaling_and_memory.png")

# 2. Camera-Dropout Failure Curve & Edge Quantization Pareto
rob_models = [
    ("Standard Training (p=0.0)", EXP_OUT / "serving/baseline_s0_robustness.json", "#d62728", "o-"),
    ("Cam-Dropout (p=0.25)",      EXP_OUT / "serving/drop025_s0_robustness.json",  "#1f77b4", "s-"),
    ("Cam-Dropout (p=0.50)",      EXP_OUT / "serving/drop050_s0_robustness.json",  "#2ca02c", "^-"),
]
fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(13, 5))
for label, path, col, style in rob_models:
    d = load_json(path)
    if not d:
        continue
    xs = list(range(6))
    ys = [d["camera_dropout_curve"][f"dropped_{k}_of_7"]["f1"] for k in xs]
    ax3.plot(xs, ys, style, color=col, lw=2.5, ms=7, label=label)
ax3.set_title("Sensor Failure Robustness (WILDTRACK Val)", fontweight="bold")
ax3.set_xlabel("Dropped Cameras at Inference (out of 7)", fontweight="bold")
ax3.set_ylabel("Macro F1 Score", fontweight="bold")
ax3.set_xticks(range(6))
ax3.grid(True, linestyle="--", alpha=0.3)
ax3.legend()

base_rob = load_json(EXP_OUT / "serving/baseline_s0_robustness.json")
if base_rob:
    q_keys = ["bf16", "int8", "int4"]
    q_names = ["BF16\n(103.2 Mbps)", "INT8\n(51.6 Mbps)", "INT4\n(25.8 Mbps)"]
    q_f1s = [base_rob["edge_quantization"][k]["f1"] for k in q_keys]
    bars = ax4.bar(q_names, q_f1s, color=["#1f77b4", "#2ca02c", "#ff7f0e"], width=0.45)
    for b, v in zip(bars, q_f1s):
        ax4.text(b.get_x() + b.get_width()/2, v + 0.015, f"{v:.3f}", ha="center", fontweight="bold")
    ax4.set_ylim(0, 1.0)
    ax4.set_ylabel("Macro F1 Score", fontweight="bold")
    ax4.set_title("Edge-to-Cloud Quantization Tradeoff", fontweight="bold")
    ax4.grid(axis="y", linestyle="--", alpha=0.3)

fig2.tight_layout()
fig2.savefig(FIG_DIR / "fig2_robustness_and_quantization.png", dpi=300)
print("Saved fig2_robustness_and_quantization.png")
