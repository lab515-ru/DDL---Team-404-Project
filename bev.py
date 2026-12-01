#!/usr/bin/env python3
"""Bird's-eye-view GIF + PNG of predicted people, next to the raw frame of one camera (UNTESTED when written).
Left: ground-plane map (probability background, camera positions with field-of-view wedges, detections).
Right: the SAME frame from one camera (--cam), with the same detections drawn at their foot positions.
The chosen camera is bold on the map. Marker fill = number of cameras seeing the cell; circle with green edge =
matched to ground truth within 0.5 m, square with red edge = unmatched, black x = missed person.
The wedge is the angular extent of the cells a camera can see (geometric FOV, occlusion NOT modelled).
The window is a square containing the grid, all cameras and all wedges. Ids/trails come from a greedy
frame-to-frame association (NOT a tracker, NOT evaluated)."""
import argparse, glob, json, os, re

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
from matplotlib.patches import Rectangle, Wedge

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
ap.add_argument("--tag", default=None, help="model label for file names: vit-l, vit-b, vivit, ...")
ap.add_argument("--cam", type=int, default=0, help="camera shown at the right (0-based); bold on the map")
ap.add_argument("--thr", type=float, default=0.6)
ap.add_argument("--gate", type=float, default=8.0, help="max cells a person may move between frames to keep an id")
ap.add_argument("--gif_fps", type=float, default=3.0)
ap.add_argument("--device", default="cuda")
ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--out_dir", default=None, help="PNG + JSON (default $P/logs/bev)")
ap.add_argument("--gif_dir", default=None, help="GIF (default $P/results/val)")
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
stem = os.path.basename(export)[:-3]
m_ = re.search(r"_(s\d+)$", stem)
seed = m_.group(1) if m_ else ""
auto = "vit-l" if "large" in a.arch else "vit-b" if "base" in a.arch else "vit-s" if "small" in a.arch else a.arch.replace("_", "-")
mtag = a.tag or auto
mlabel = mtag + ("_" + seed if seed else "")
pretty = {"vit-l": "ViT-L", "vit-b": "ViT-B", "vit-s": "ViT-S", "vivit": "ViViT"}.get(mtag, mtag) + (f" (seed {seed[1:]})" if seed else "")
model = build_model(a.arch, export, a.device)
grid_np, mask_np = geo[0].numpy(), geo[1].numpy()
nvis = mask_np.sum(0)
Vn = mask_np.shape[0]
assert 0 <= a.cam < Vn, f"--cam must be in 0..{Vn - 1}"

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
        img = (it[0][a.cam].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        recs.append(dict(prob=prob.numpy(), rc=rc, sc=sc, tp=tp, gt=gt, hit=hit, ids=ids, img=img,
                         trails={k: list(v) for k, v in tracks.items()}))

dx, dy = X[1] - X[0], Y[1] - Y[0]
ext = (X[0] - dx / 2, X[-1] + dx / 2, Y[0] - dy / 2, Y[-1] + dy / 2)


def fov(mask_k, pos_):
    """(theta1, theta2, radius) in radians/metres covering ALL cells this camera can see."""
    ys, xs = np.nonzero(mask_k)
    if len(xs) < 5:
        return None
    ddx, ddy = X[xs] - pos_[0], Y[ys] - pos_[1]
    ang, dist = np.arctan2(ddy, ddx), np.hypot(ddx, ddy)
    mu = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())
    dev = np.angle(np.exp(1j * (ang - mu)))
    return float(mu + dev.min()), float(mu + dev.max()), float(dist.max())


wedges = [fov(mask_np[k], cam_pos[k]) for k in range(Vn)]
pts = [[ext[0], ext[2]], [ext[1], ext[3]]]
for k, (cx, cy) in enumerate(cam_pos):
    pts.append([cx, cy])
    if wedges[k] is not None:
        t1, t2, rad = wedges[k]
        th = np.linspace(t1, t2, 120)
        pts += np.stack([cx + rad * np.cos(th), cy + rad * np.sin(th)], 1).tolist()
pts = np.array(pts)
lo, hi = pts.min(0), pts.max(0)
mid, half = (lo + hi) / 2, (hi - lo).max() / 2 * 1.06
xlim, ylim = (mid[0] - half, mid[0] + half), (mid[1] - half, mid[1] + half)

vir, ten = colormaps["viridis"], colormaps["tab10"]
tab = colormaps["tab20"]
selcol = ten(a.cam % 10)
FW, FH, S = 14.0, 7.6, 5.5                                     # figure and square-map size (inches)
HC = 0.44 * FW * IMG[0] / IMG[1] / FH                          # camera panel height (figure fraction)
handles = [Line2D([], [], marker="o", ls="", mfc="w", mec="lime", mew=2, ms=9, label="matched detection (within 0.5 m of ground truth)"),
           Line2D([], [], marker="s", ls="", mfc="w", mec="red", mew=2, ms=9, label="unmatched detection"),
           Line2D([], [], marker="x", ls="", c="k", mew=2, ms=9, label="missed person (ground truth)"),
           Line2D([], [], marker="^", ls="", c="gray", mec="k", ms=10, label="camera + field of view (bold = shown at right)")]


def px(r, c):
    """Foot position of ground cell (r, c) in the shown camera's 480x270 image, or None if not visible."""
    if mask_np[a.cam, r, c] <= 0:
        return None
    gx, gy = grid_np[a.cam, r, c]
    return (gx + 1) / 2 * IMG[1], (gy + 1) / 2 * FEAT[0] * 16


def render(k, rec):
    fig = Figure(figsize=(FW, FH), dpi=70)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0.06, 0.20, S / FW, S / FH])
    cax = fig.add_axes([0.06 + S / FW + 0.012, 0.20, 0.010, S / FH])
    axc = fig.add_axes([0.54, 0.20 + (S / FH - HC) / 2, 0.44, HC])
    ax.imshow(rec["prob"], origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1, alpha=0.6, interpolation="nearest")
    ax.add_patch(Rectangle((ext[0], ext[2]), ext[1] - ext[0], ext[3] - ext[2], fill=False, ec="0.35", lw=0.8, ls="--"))
    for c_, (cx, cy) in enumerate(cam_pos):
        sel, col = c_ == a.cam, ten(c_ % 10)
        if wedges[c_] is not None:
            t1, t2, rad = wedges[c_]
            ax.add_patch(Wedge((cx, cy), rad, np.degrees(t1), np.degrees(t2),
                               facecolor=(*col[:3], 0.30 if sel else 0.10),
                               edgecolor=(*col[:3], 1.0 if sel else 0.5), lw=2.6 if sel else 0.8))
        ax.plot([cx], [cy], marker="^", ms=15 if sel else 8, color=col, mec="k", mew=2.2 if sel else 0.8, zorder=6)
        ax.annotate(f"C{c_ + 1}" + (" (right panel)" if sel else ""), (cx, cy), xytext=(5, 5), textcoords="offset points",
                    fontsize=11 if sel else 8, fontweight="bold" if sel else "normal", zorder=7)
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
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)", fontsize=9); ax.set_ylabel("y (m)", fontsize=9); ax.tick_params(labelsize=8)
    ntp, nfp, nms = int(rec["tp"].sum()), len(rec["rc"]) - int(rec["tp"].sum()), int((~rec["hit"]).sum())
    ax.set_title(f"Bird's-eye view | frame {k + 1}/{len(recs)} | TP {ntp}  FP {nfp}  missed {nms}", fontsize=10)
    cb = fig.colorbar(ScalarMappable(norm=Normalize(1, max(Vn, 2)), cmap="viridis"), cax=cax)
    cb.set_label("cameras seeing the cell", fontsize=9)
    cb.set_ticks(list(range(1, max(Vn, 2) + 1)))
    axc.imshow(rec["img"])
    for i, (r, c) in enumerate(rec["rc"]):
        p = px(int(r), int(c))
        if p is None:
            continue
        ok = bool(rec["tp"][i])
        axc.scatter([p[0]], [p[1]], s=90, marker="o" if ok else "s", facecolor="none",
                    edgecolor="lime" if ok else "red", linewidths=2.2, zorder=5)
        axc.annotate(f"#{rec['ids'][i]}", p, xytext=(6, -12), textcoords="offset points", fontsize=8, color="yellow", zorder=6)
    for r, c in rec["gt"][~rec["hit"]]:
        p = px(int(r), int(c))
        if p is not None:
            axc.scatter([p[0]], [p[1]], marker="x", c="w", s=95, linewidths=4, zorder=5)
            axc.scatter([p[0]], [p[1]], marker="x", c="k", s=60, linewidths=2, zorder=6)
    axc.set_xlim(-0.5, IMG[1] - 0.5); axc.set_ylim(IMG[0] - 0.5, -0.5)
    axc.set_xticks([]); axc.set_yticks([])
    for sp_ in axc.spines.values():
        sp_.set_edgecolor(selcol); sp_.set_linewidth(4)
    axc.set_title(f"Camera C{a.cam + 1} (same frame)", fontsize=11, fontweight="bold", color=selcol)
    axc.set_xlabel("markers = ground positions projected into this camera (only cells it can see)", fontsize=8)
    fig.text(0.5, 0.965, f"{pretty} | {label} | threshold {a.thr}", ha="center", fontsize=12, fontweight="bold")
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.045))
    fig.text(0.5, 0.012, "label on map = track #id and score; marker fill = number of cameras seeing the cell; "
             "transparent wedge = geometric field of view (no occlusion model)", ha="center", fontsize=8)
    canvas.draw()
    return Image.fromarray(np.asarray(canvas.buffer_rgba())[..., :3].copy())


out = a.out_dir or (P + "/logs/bev")
gif_dir = a.gif_dir or (P + "/results/val")
os.makedirs(out, exist_ok=True)
os.makedirs(gif_dir, exist_ok=True)
rtag = f"_rec{a.rec}" if dom.startswith("mmp_") else ""
name = f"{stem}_{dom}_{split}{rtag}"                                  # PNG/JSON names unchanged
gif_path = f"{gif_dir}/{dom}_{split}{rtag}_c{a.cam + 1}_{mlabel}.gif"   # GIF name contains the model
imgs = [render(k, r) for k, r in enumerate(recs)]
imgs[0].save(gif_path, save_all=True, append_images=imgs[1:], duration=int(1000 / a.gif_fps), loop=0)
imgs[len(imgs) // 2].save(f"{out}/{name}.png")
tp_, fp_, fn_ = (int(x) for x in tot)
pr, rc_ = tp_ / max(tp_ + fp_, 1), tp_ / max(tp_ + fn_, 1)
res = {"name": name, "gif": gif_path, "model": pretty, "frames": len(recs), "thr": a.thr, "tp": tp_, "fp": fp_, "fn": fn_,
       "precision": pr, "recall": rc_, "f1": 2 * pr * rc_ / max(pr + rc_, 1e-9), "cams": Vn, "cam_shown": a.cam + 1,
       "window_m": [list(xlim), list(ylim)], "label": label}
json.dump(res, open(f"{out}/{name}.json", "w"), indent=2)
print("BEV", json.dumps(res), flush=True)
