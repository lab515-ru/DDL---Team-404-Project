#!/usr/bin/env python3
"""Bird's-eye-view GIF + PNG of predicted people on the ground plane (UNTESTED when written).
Background = predicted probability map. Wedges = per-camera field of view from the visibility mask (geometric
FOV only; occlusion is NOT modelled). Marker colour = number of cameras whose FOV contains the cell; circle with
green edge = detection matched to ground truth within 0.5 m, square with red edge = unmatched detection;
black x = missed person. Trails and #ids come from a greedy frame-to-frame association heuristic
(NOT a tracker, NOT evaluated)."""
import argparse, glob, json, os

import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Wedge

from infer_common import FEAT, IMG, build_model, detect, match, predict

ap = argparse.ArgumentParser()
ap.add_argument("--domain", required=True, help="mmp_cafe_shop|mmp_industry_safety|mmp_lobby|mmp_office|mmp_retail|wildtrack|multiviewx")
ap.add_argument("--split", default=None, help="mmp: train|val|test (default test); wildtrack/multiviewx: val|train (default val)")
ap.add_argument("--rec", type=int, default=0, help="recording index within the split (MMPTRACK)")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--stride", type=int, default=1)
ap.add_argument("--export", default=None)
ap.add_argument("--arch", default="vit_large_patch16_224")
ap.add_argument("--thr", type=float, default=0.6)
ap.add_argument("--gate", type=float, default=8.0, help="max cells a person may move between frames to keep an id")
ap.add_argument("--gif_fps", type=float, default=3.0)
ap.add_argument("--device", default="cuda")
ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--out_dir", default=None)
a = ap.parse_args()
P = os.environ["P"]
dom = a.domain
split = a.split or ("test" if dom.startswith("mmp_") else "val")


def setup_mmp(scene, split):
    from mmptrack import MMPDataset, load_scene, make_geometry_mmp
    root = P + "/data/mmptrack/cache5"
    sp, cams, grid = load_scene(root, scene)
    pre = "train" if split == "train" else "validation"
    stems = sorted(os.path.basename(f)[:-5] for f in glob.glob(f"{root}/{pre}__*__{scene}_*.json"))
    stems = stems if split == "train" else (stems[::2] if split == "val" else stems[1::2])
    assert a.rec < len(stems), f"only {len(stems)} recordings in {scene}/{split}"
    ds = MMPDataset(root, scene, [stems[a.rec]], IMG)
    geo = make_geometry_mmp(root, scene, IMG, grid, FEAT)
    vox = sp["VoxelSizeInMM"]
    cell = 100 // vox
    Y = (sp["MinV"] + vox * cell * (np.arange(grid[0]) + 0.5)) / 1000.0
    X = (sp["MinU"] + vox * cell * (np.arange(grid[1]) + 0.5)) / 1000.0
    cam_pos = np.array([c["ExtrinsicParameters"]["Translation"][:2] for c in cams], float) / 1000.0
    return ds, geo, X, Y, cam_pos, f"{scene} {split} {stems[a.rec]}"


def setup_wt():
    from wildtrack import WildtrackDataset, load_calib
    from geometry import cell_points, make_geometry
    root, g = P + "/data/wildtrack/Wildtrack_dataset", (360, 120)
    ds = WildtrackDataset(root, IMG, g, cache=P + "/data/wildtrack/wt_270x480.npy")
    pts = cell_points("wildtrack", g).reshape(g[0], g[1], 3)
    cam_pos = np.array([(-R.T @ t)[:2] for K, R, t in load_calib(root)]) / 100.0     # cm -> m
    return ds, make_geometry("wildtrack", root, IMG, g, FEAT), pts[0, :, 0] / 100.0, pts[:, 0, 1] / 100.0, cam_pos, f"wildtrack {split}"


def setup_mx():
    from multiviewx import MultiviewXDataset, load_calib_mx
    from geometry import cell_points, make_geometry
    root, g = P + "/data/multiviewx/MultiviewX", (160, 250)
    ds = MultiviewXDataset(root, IMG, g, cache=P + "/data/multiviewx/mx_270x480.npy")
    pts = cell_points("multiviewx", g).reshape(g[0], g[1], 3)
    cam_pos = np.array([(-R.T @ t)[:2] for K, R, t in load_calib_mx(root)])           # metres
    return ds, make_geometry("multiviewx", root, IMG, g, FEAT), pts[0, :, 0], pts[:, 0, 1], cam_pos, f"multiviewx {split}"


if dom.startswith("mmp_"):
    ds, geo, X, Y, cam_pos, label = setup_mmp(dom[4:], split)
    base = list(range(len(ds)))
elif dom in ("wildtrack", "multiviewx"):
    assert split in ("val", "train"), "this dataset has no test split"
    ds, geo, X, Y, cam_pos, label = setup_wt() if dom == "wildtrack" else setup_mx()
    base = list(range(len(ds) - 40, len(ds))) if split == "val" else list(range(0, len(ds) - 45))
else:
    raise SystemExit("unknown domain " + dom)
idx = base[a.start:a.start + a.n * a.stride:a.stride]
assert idx, "no frames selected"
export = a.export or f"{P}/weights/exports/bl_s2.pt"
tag = os.path.basename(export)[:-3]
model = build_model(a.arch, export, a.device)
mask_np = geo[1].numpy()
nvis = mask_np.sum(0)
Vn = mask_np.shape[0]

recs, tracks, nid, tot = [], {}, 0, np.zeros(3, int)
for s in range(0, len(idx), a.bs):
    items = [ds[i] for i in idx[s:s + a.bs]]
    probs = predict(model, torch.stack([x[0] for x in items]), geo, a.device)
    for j, it in enumerate(items):
        prob = probs[j]
        gt = it[1][0].nonzero().numpy()
        rc, sc = detect(prob, a.thr)
        tp, hit = np.zeros(len(rc), bool), np.zeros(len(gt), bool)
        for i_, j_ in match(rc, gt):
            tp[i_], hit[j_] = True, True
        tot += [int(tp.sum()), int((~tp).sum()), int((~hit).sum())]
        ids = [-1] * len(rc)
        alive = [(k, h[-1]) for k, h in tracks.items()]
        if len(rc) and alive:
            dm = np.linalg.norm(rc[:, None].astype(float) - np.array([x[1] for x in alive], float)[None], axis=2)
            for i_, j_ in zip(*linear_sum_assignment(dm)):
                if dm[i_, j_] <= a.gate:
                    ids[i_] = alive[j_][0]
        new = {}
        for i_ in range(len(rc)):
            if ids[i_] < 0:
                ids[i_], nid = nid, nid + 1
            new[ids[i_]] = tracks.get(ids[i_], []) + [(int(rc[i_][0]), int(rc[i_][1]))]
        tracks = {k: v[-8:] for k, v in new.items()}
        recs.append(dict(prob=prob.numpy(), rc=rc, sc=sc, tp=tp, gt=gt, hit=hit, ids=ids,
                         trails={k: list(v) for k, v in tracks.items()}))

dx, dy = X[1] - X[0], Y[1] - Y[0]
ext = (X[0] - dx / 2, X[-1] + dx / 2, Y[0] - dy / 2, Y[-1] + dy / 2)


def fov(mask_k, pos_):
    ys, xs = np.nonzero(mask_k)
    if len(xs) < 5:
        return None
    ddx, ddy = X[xs] - pos_[0], Y[ys] - pos_[1]
    ang, dist = np.arctan2(ddy, ddx), np.hypot(ddx, ddy)
    mu = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())
    half = np.percentile(np.abs(np.angle(np.exp(1j * (ang - mu)))), 98)
    return float(np.degrees(mu - half)), float(np.degrees(mu + half)), float(np.percentile(dist, 95))


wedges = [fov(mask_np[k], cam_pos[k]) for k in range(Vn)]
vir, tab, ten = colormaps["viridis"], colormaps["tab20"], colormaps["tab10"]
handles = [Line2D([], [], marker="o", ls="", mfc="w", mec="lime", mew=2, label="detection matched to GT (<=0.5 m)"),
           Line2D([], [], marker="s", ls="", mfc="w", mec="red", mew=2, label="unmatched detection"),
           Line2D([], [], marker="x", ls="", c="k", label="missed person (GT)"),
           Line2D([], [], marker="^", ls="", c="gray", label="camera + field of view")]


def render(k, rec):
    fig = Figure(figsize=(6.4, 6.4), dpi=90)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.imshow(rec["prob"], origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1, alpha=0.6, interpolation="nearest")
    for c_, (cx, cy) in enumerate(cam_pos):
        col = ten(c_ % 10)
        if wedges[c_] is not None:
            t1, t2, rad = wedges[c_]
            ax.add_patch(Wedge((cx, cy), rad, t1, t2, facecolor=col, edgecolor=col, alpha=0.12, lw=0.8))
        ax.plot([cx], [cy], marker="^", ms=9, color=col, mec="k", zorder=6)
        ax.annotate(f"C{c_ + 1}", (cx, cy), xytext=(4, 4), textcoords="offset points", fontsize=8, zorder=6)
    for tid, hist in rec["trails"].items():
        if len(hist) > 1:
            ax.plot([X[c] for _, c in hist], [Y[r] for r, _ in hist], "-", lw=1.4, color=tab(tid % 20), alpha=0.9, zorder=3)
    miss = rec["gt"][~rec["hit"]]
    if len(miss):
        ax.scatter(X[miss[:, 1]], Y[miss[:, 0]], marker="x", c="k", s=55, zorder=4)
    for i, (r, c) in enumerate(rec["rc"]):
        n = nvis[r, c]
        col = vir((n - 1) / max(Vn - 1, 1)) if n >= 1 else (0.6, 0.6, 0.6, 1.0)
        ok = bool(rec["tp"][i])
        ax.scatter([X[c]], [Y[r]], s=70 + 260 * float(rec["sc"][i]), marker="o" if ok else "s", facecolor=col,
                   edgecolor="lime" if ok else "red", linewidths=2, zorder=5)
        ax.annotate(f"#{rec['ids'][i]} {rec['sc'][i]:.2f}", (X[c], Y[r]), xytext=(6, 6), textcoords="offset points",
                    fontsize=7, zorder=7)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect("equal")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ntp = int(rec["tp"].sum())
    ax.set_title(f"{label} | {k + 1}/{len(recs)} | thr {a.thr} | TP {ntp} FP {len(rec['rc']) - ntp} "
                 f"missed {int((~rec['hit']).sum())}", fontsize=7)
    ax.legend(handles=handles, loc="upper right", fontsize=6, framealpha=0.85)
    fig.colorbar(ScalarMappable(norm=Normalize(1, max(Vn, 2)), cmap="viridis"), ax=ax, fraction=0.04, pad=0.02,
                 label="cameras seeing the cell")
    canvas.draw()
    return Image.fromarray(np.asarray(canvas.buffer_rgba())[..., :3].copy())


out = a.out_dir or (P + "/logs/bev")
os.makedirs(out, exist_ok=True)
name = f"{tag}_{dom}_{split}" + (f"_rec{a.rec}" if dom.startswith("mmp_") else "")
imgs = [render(k, r) for k, r in enumerate(recs)]
imgs[0].save(f"{out}/{name}.gif", save_all=True, append_images=imgs[1:], duration=int(1000 / a.gif_fps), loop=0)
imgs[len(imgs) // 2].save(f"{out}/{name}.png")
tp_, fp_, fn_ = (int(x) for x in tot)
pr, rc_ = tp_ / max(tp_ + fp_, 1), tp_ / max(tp_ + fn_, 1)
res = {"name": name, "frames": len(recs), "thr": a.thr, "tp": tp_, "fp": fp_, "fn": fn_, "precision": pr,
       "recall": rc_, "f1": 2 * pr * rc_ / max(pr + rc_, 1e-9), "cams": Vn, "label": label}
json.dump(res, open(f"{out}/{name}.json", "w"), indent=2)
print("BEV", json.dumps(res), flush=True)
