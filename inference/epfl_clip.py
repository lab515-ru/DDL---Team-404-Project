#!/usr/bin/env python3
"""EPFL-RLC zero-shot clip: 3 camera views + predicted occupancy grid (UNTESTED when written).
A cell is flagged when its score is above --thr (no peak suppression), the same rule as the TPR/FPR in the report.
Boxes are the dataset's own boxes (positions_55x45.json). Labels cover only some cells per frame:
flagged cells without a label are drawn in orange and are not scored. Grid units are cells (real size unknown)."""
import argparse, glob, json, os, re

import numpy as np
import torch
from PIL import Image
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle

from epfl_rlc import grid_shape, make_geometry_epfl
from infer_common import FEAT, IMG, build_model, predict

ap = argparse.ArgumentParser()
ap.add_argument("--export", default=None)
ap.add_argument("--arch", default="vit_large_patch16_224")
ap.add_argument("--tag", default=None, help="model label for file names: vit-l, vit-b, ...")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--stride", type=int, default=1)
ap.add_argument("--thr", type=float, default=0.6)
ap.add_argument("--gif_fps", type=float, default=2.0)
ap.add_argument("--max_flag_boxes", type=int, default=25)
ap.add_argument("--device", default="cuda")
ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--out_dir", default=None, help="PNG + JSON (default $P/logs/bev)")
ap.add_argument("--gif_dir", default=None, help="GIF (default $P/results/testing)")
a = ap.parse_args()
P = os.environ["P"]

pf = glob.glob(P + "/data/epfl_rlc/**/positions_55x45.json", recursive=True)[0]
root = os.path.dirname(os.path.dirname(pf))
(R, C), _ = grid_shape(root)


def load_boxes_local():
    pos = json.load(open(pf))
    box = np.full((len(pos), 3, 4), -1.0)
    for p in pos:
        for v in p["views"]:
            box[p["numPosition"], v["viewNum"]] = [v["xmin"], v["ymin"], v["xmax"], v["ymax"]]
    return box, (box[..., 3] >= 0) & (box[..., 2] > 0)


def load_set(name):
    out = {}
    for e in json.load(open(f"{root}/mv_examples/{name}.json")):
        fr = re.search(r"_(\d+)\.jpeg", e["views"][0]["imageFile"]).group(1)
        out.setdefault(fr, []).append(int(e["numPosition"]))
    return out


box, vis = load_boxes_local()
occ_all, free_all = load_set("positive"), load_set("negative")
frames = sorted(set(occ_all) | set(free_all), key=int)
sel = frames[a.start:a.start + a.n * a.stride:a.stride]
assert sel, "no frames selected"
print("labeled frames:", len(frames), "| clip frame ids:", sel[:8], "...", flush=True)

export = a.export or f"{P}/weights/exports/bl_s2.pt"
stem = os.path.basename(export)[:-3]
m_ = re.search(r"_(s\d+)$", stem)
seed = m_.group(1) if m_ else ""
auto = "vit-l" if "large" in a.arch else "vit-b" if "base" in a.arch else "vit-s" if "small" in a.arch else a.arch.replace("_", "-")
mtag = a.tag or auto
mlabel = mtag + ("_" + seed if seed else "")
pretty = {"vit-l": "ViT-L", "vit-b": "ViT-B", "vit-s": "ViT-S", "vivit": "ViViT"}.get(mtag, mtag) + (f" (seed {seed[1:]})" if seed else "")
model = build_model(a.arch, export, a.device)
geo = make_geometry_epfl(root, FEAT)


def load_views(fr):
    return np.stack([np.asarray(Image.open(f"{root}/frames/cam{c}/RLCAFTCONF-C{c}_{fr}.jpeg").convert("RGB"))
                     for c in range(3)])


recs = []
for s in range(0, len(sel), a.bs):
    chunk = sel[s:s + a.bs]
    arr = np.stack([load_views(f) for f in chunk])                     # (B,3,H,W,3)
    assert tuple(arr.shape[2:4]) == tuple(IMG), arr.shape
    views = torch.from_numpy(arr).permute(0, 1, 4, 2, 3).contiguous()
    probs = predict(model, views, geo, a.device).numpy()               # (B,R,C)
    for j, fr in enumerate(chunk):
        pr = probs[j]
        flagged = {int(r) * C + int(c) for r, c in np.argwhere(pr > a.thr)}
        occ, fre = set(occ_all.get(fr, [])), set(free_all.get(fr, []))
        unl = sorted(flagged - occ - fre, key=lambda c_: -pr[c_ // C, c_ % C])
        recs.append(dict(fr=fr, img=arr[j], prob=pr, found=sorted(occ & flagged), missed=sorted(occ - flagged),
                         fa=sorted(fre & flagged), quiet=sorted(fre - flagged), unl=unl))

cum, c0 = [], np.zeros(4, int)
for r in recs:
    c0 = c0 + [len(r["found"]), len(r["found"]) + len(r["missed"]), len(r["fa"]), len(r["fa"]) + len(r["quiet"])]
    cum.append(c0.copy())

GREEN, RED, CYAN, ORANGE = "lime", "red", "cyan", "orange"
handles = [Patch(facecolor="none", edgecolor=GREEN, linewidth=2.8, label="occupied cell, found (score above threshold)"),
           Patch(facecolor="none", edgecolor=GREEN, linewidth=1.6, linestyle="--", label="occupied cell, missed"),
           Patch(facecolor="none", edgecolor=RED, linewidth=2.8, label="free cell, flagged (false alarm)"),
           Patch(facecolor="none", edgecolor=CYAN, linewidth=1.2, label="free cell, not flagged"),
           Patch(facecolor="none", edgecolor=ORANGE, linewidth=2.2, label="flagged, cell has no label (not scored)")]


def draw_box(ax, cell, k, color, lw, ls="-", text=None):
    if not vis[cell, k]:
        return
    x0, y0, x1, y1 = box[cell, k]
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=color, linewidth=lw, linestyle=ls))
    if text:
        ax.annotate(text, (x0, y0), xytext=(1, 2), textcoords="offset points", fontsize=7, color=color,
                    fontweight="bold", va="bottom")


def render(k, rec):
    fig = Figure(figsize=(14, 8.6), dpi=70)
    canvas = FigureCanvasAgg(fig)
    pr = rec["prob"]
    for c_ in range(3):
        ax = fig.add_axes([0.02 + 0.325 * c_, 0.60, 0.31, 0.284])
        ax.imshow(rec["img"][c_])
        for cell in rec["quiet"]:
            draw_box(ax, cell, c_, CYAN, 1.0)
        for cell in rec["missed"]:
            draw_box(ax, cell, c_, GREEN, 1.6, "--")
        for cell in rec["found"]:
            draw_box(ax, cell, c_, GREEN, 2.8, "-", f"{pr[cell // C, cell % C]:.2f}")
        for cell in rec["fa"]:
            draw_box(ax, cell, c_, RED, 2.8, "-", f"{pr[cell // C, cell % C]:.2f}")
        for cell in rec["unl"][:a.max_flag_boxes]:
            draw_box(ax, cell, c_, ORANGE, 2.2, "-", f"{pr[cell // C, cell % C]:.2f}")
        ax.set_xlim(-0.5, IMG[1] - 0.5); ax.set_ylim(IMG[0] - 0.5, -0.5)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"Camera {c_ + 1}", fontsize=11, fontweight="bold")
    axm = fig.add_axes([0.06, 0.20, 0.271, 0.36])
    cax = fig.add_axes([0.343, 0.20, 0.010, 0.36])
    axm.imshow(pr, cmap="magma", vmin=0, vmax=1, interpolation="nearest")

    def xy(cells):
        return [c % C for c in cells], [c // C for c in cells]

    x, y = xy(rec["quiet"]);  axm.scatter(x, y, marker="x", color=CYAN, s=45, linewidths=1.5, zorder=3)
    x, y = xy(rec["missed"]); axm.scatter(x, y, marker="o", facecolors="none", edgecolors=GREEN, s=110, linewidths=1.2, zorder=4)
    x, y = xy(rec["found"]);  axm.scatter(x, y, marker="o", facecolors="none", edgecolors=GREEN, s=130, linewidths=2.8, zorder=5)
    x, y = xy(rec["fa"]);     axm.scatter(x, y, marker="s", facecolors="none", edgecolors=RED, s=130, linewidths=2.8, zorder=5)
    x, y = xy(rec["unl"]);    axm.scatter(x, y, marker="D", facecolors="none", edgecolors=ORANGE, s=60, linewidths=1.6, zorder=4)
    axm.set_xlim(-0.5, C - 0.5); axm.set_ylim(R - 0.5, -0.5)
    axm.set_xlabel("grid column (cells)", fontsize=9); axm.set_ylabel("grid row (cells)", fontsize=9)
    axm.tick_params(labelsize=8)
    axm.set_title(f"Predicted score on the {R} x {C} grid", fontsize=10)
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap="magma"), cax=cax)
    cb.set_label("model score", fontsize=9)
    cb.ax.axhline(a.thr, color="w", lw=1.5)
    nf, no = len(rec["found"]), len(rec["found"]) + len(rec["missed"])
    na, nn = len(rec["fa"]), len(rec["fa"]) + len(rec["quiet"])
    lines = [f"Frame {k + 1} of {len(recs)}   (EPFL frame id {rec['fr']})", "",
             "This frame (labeled cells only)",
             f"  occupied cells found : {nf} of {no}",
             f"  free cells flagged   : {na} of {nn}  (false alarms)",
             f"  flagged, no label    : {len(rec['unl'])}  (not scored)", "",
             f"All {k + 1} frames so far",
             f"  occupied cells found : {cum[k][0]} of {cum[k][1]}",
             f"  free cells flagged   : {cum[k][2]} of {cum[k][3]}"]
    fig.text(0.42, 0.555, "\n".join(lines), fontsize=10, family="monospace", va="top")
    fig.text(0.5, 0.965, f"{pretty} | EPFL-RLC, never seen in training | a cell is flagged when its score is above {a.thr}",
             ha="center", fontsize=12, fontweight="bold")
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.06))
    fig.text(0.5, 0.012, "A box is the dataset's own box for that grid cell in that camera. Only some cells are labeled in each frame. "
             "A free cell can still show a person. The real size of a grid cell is unknown.", ha="center", fontsize=8)
    canvas.draw()
    return Image.fromarray(np.asarray(canvas.buffer_rgba())[..., :3].copy())


out = a.out_dir or (P + "/logs/bev")
gif_dir = a.gif_dir or (P + "/results/testing")
os.makedirs(out, exist_ok=True)
os.makedirs(gif_dir, exist_ok=True)
name = f"{stem}_epfl_rlc_test"
gif_path = f"{gif_dir}/epfl_rlc_test_cams123_{mlabel}.gif"
imgs = [render(k, r) for k, r in enumerate(recs)]
imgs[0].save(gif_path, save_all=True, append_images=imgs[1:], duration=int(1000 / a.gif_fps), loop=0)
imgs[len(imgs) // 2].save(f"{out}/{name}.png")
tot = cum[-1]
res = {"name": name, "gif": gif_path, "model": pretty, "frames": len(recs), "frame_ids": [r["fr"] for r in recs],
       "thr": a.thr, "occupied_found": int(tot[0]), "occupied_total": int(tot[1]), "false_alarms": int(tot[2]),
       "free_total": int(tot[3]), "flagged_unlabeled": int(sum(len(r["unl"]) for r in recs)),
       "found_rate": float(tot[0]) / max(int(tot[1]), 1), "false_alarm_rate": float(tot[2]) / max(int(tot[3]), 1)}
json.dump(res, open(f"{out}/{name}.json", "w"), indent=2)
print("EPFLCLIP", json.dumps({k: v for k, v in res.items() if k != "frame_ids"}), flush=True)
