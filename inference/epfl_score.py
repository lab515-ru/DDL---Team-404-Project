#!/usr/bin/env python3
"""Zero-shot EPFL-RLC scoring of exported checkpoints (UNTESTED when written).
Protocol fixed before scoring: per-cell occupied/free AUC (frame-bootstrap CI), location-only baseline on the
same frames, split by the dataset's 'pedestrian' flag, location-controlled AUC, fixed-threshold accuracy.
autoHardNeg files are NOT scored (no ground cell). Real-world grid spacing is unknown."""
import argparse, glob, json, os, re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import uniform_filter
from scipy.stats import rankdata

from epfl_rlc import grid_shape, make_geometry_epfl
from infer_common import FEAT, build_model, predict

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", default=["bl_s2=vit_large_patch16_224", "bl_s3=vit_large_patch16_224",
                                              "vb_s2=vit_base_patch16_224", "vb_s3=vit_base_patch16_224"])
ap.add_argument("--device", default="cuda")
ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--bf16", action="store_true", help="bf16 autocast (training numerics); default fp32/TF32")
ap.add_argument("--max_frames", type=int, default=0, help="debug: use a subsample of frames")
ap.add_argument("--boot", type=int, default=300, help="bootstrap iterations (0 = skip)")
ap.add_argument("--thr", type=float, nargs="+", default=[0.5, 0.6, 0.7])
ap.add_argument("--out_dir", default=None)
a = ap.parse_args()

P = os.environ["P"]
pf = glob.glob(P + "/data/epfl_rlc/**/positions_55x45.json", recursive=True)[0]
d = os.path.dirname(pf)
root = os.path.dirname(d)
out_dir = a.out_dir or (P + "/code/run_data/epfl")
os.makedirs(out_dir, exist_ok=True)
(R, C), _ = grid_shape(root)
print("grid rows x cols:", R, C, "| root", root, flush=True)

frstr = {}


def load_set(name):
    out = []
    for e in json.load(open(f"{d}/{name}.json")):
        s = re.search(r"_(\d+)\.jpeg", e["views"][0]["imageFile"]).group(1)
        frstr[int(s)] = s
        out.append((int(s), int(e["numPosition"]), max(int(v.get("pedestrian", 0)) for v in e["views"])))
    return out


pos, neg = load_set("positive"), load_set("negative")
allx = pos + neg
ex_fr = np.array([x[0] for x in allx])
ex_cell = np.array([x[1] for x in allx])
ex_flag = np.array([x[2] for x in allx])
ex_lab = np.array([1] * len(pos) + [0] * len(neg))
POS, NEG = ex_lab == 1, ex_lab == 0
all_frames = sorted(set(ex_fr.tolist()))
cut = all_frames[len(all_frames) // 2]
frames = all_frames if not a.max_frames else all_frames[::max(1, len(all_frames) // a.max_frames)][:a.max_frames]
act = np.isin(ex_fr, frames)
second = ex_fr >= cut
print("labeled frames", len(all_frames), "| used", len(frames), "| examples", len(allx), flush=True)

# location priors (no images, no model)
prior = np.zeros((R, C))
for fr, c, _ in pos:
    if fr < cut:
        prior[c // C, c % C] += 1
prior = uniform_filter(prior, 3) + 1e-6 * np.random.RandomState(0).rand(R, C)
loc = prior.ravel()[ex_cell]                       # prior from first-half positives (clean for second half)
pa = np.zeros((R, C))
for fr, c, _ in pos:
    pa[c // C, c % C] += 1
strat = (uniform_filter(pa, 3) + 1e-6 * np.random.RandomState(1).rand(R, C)).ravel()[ex_cell]
pr_ = np.array([(c // C, c % C) for _, c, _ in pos])
rr, cc = ex_cell // C, ex_cell % C
inside = ((rr >= pr_[:, 0].min()) & (rr <= pr_[:, 0].max()) & (cc >= pr_[:, 1].min()) & (cc <= pr_[:, 1].max()))


def auc(pp, nn):
    if len(pp) == 0 or len(nn) == 0:
        return float("nan")
    r = rankdata(np.concatenate([pp, nn]))
    return float((r[:len(pp)].sum() - len(pp) * (len(pp) + 1) / 2) / (len(pp) * len(nn)))


def A(scr, mask):
    return auc(scr[mask & POS], scr[mask & NEG])


def boot(sc, mask):
    groups = {}
    for i in np.nonzero(mask)[0]:
        groups.setdefault(int(ex_fr[i]), []).append(i)
    arrs = [np.array(v) for v in groups.values()]
    if not arrs:
        return [float("nan")] * 2
    rng, vals = np.random.RandomState(0), []
    for _ in range(a.boot):
        ii = np.concatenate([arrs[k] for k in rng.randint(0, len(arrs), len(arrs))])
        v = auc(sc[ii][POS[ii]], sc[ii][NEG[ii]])
        if not np.isnan(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [float("nan")] * 2


def metrics(sc):
    sec, inreg = act & second, act & second & (POS | inside)
    m = {"n_frames": len(frames), "n_pos": int((act & POS).sum()), "n_neg": int((act & NEG).sum()),
         "auc_all": A(sc, act), "auc_all_ci95_frame_bootstrap": boot(sc, act) if a.boot else None,
         "second_half": {"model_auc_all_neg": A(sc, sec), "model_auc_neg_inside_region": A(sc, inreg),
                         "location_only_auc_all_neg": A(loc, sec),
                         "location_only_auc_neg_inside_region": A(loc, inreg)}}
    f1, f0 = NEG & (ex_flag == 1), NEG & (ex_flag == 0)
    m["pedestrian_flag"] = {
        "n_neg_flag1": int((act & f1).sum()), "n_neg_flag0": int((act & f0).sum()),
        "model_auc_vs_flag0": auc(sc[act & POS], sc[act & f0]),
        "model_auc_vs_flag1": auc(sc[act & POS], sc[act & f1]),
        "location_prior_in_sample_auc_vs_flag0": auc(strat[act & POS], strat[act & f0]),
        "location_prior_in_sample_auc_vs_flag1": auc(strat[act & POS], strat[act & f1])}
    per = []
    if act.sum() > 10:
        edges = np.quantile(strat[act], np.linspace(0, 1, 6)[1:-1])
        b = np.digitize(strat, edges)
        for k in range(5):
            mk = act & (b == k)
            npos, nneg = int((mk & POS).sum()), int((mk & NEG).sum())
            if npos >= 20 and nneg >= 20:
                per.append({"bin": k, "n_pos": npos, "n_neg": nneg, "auc": A(sc, mk)})
    m["location_controlled"] = {"bins": per, "weighted_auc": float(
        np.average([x["auc"] for x in per], weights=[x["n_pos"] * x["n_neg"] for x in per])) if per else float("nan")}
    m["threshold"] = {}
    for t in a.thr:
        tpr, fpr = float((sc[act & POS] > t).mean()), float((sc[act & NEG] > t).mean())
        m["threshold"][str(t)] = {"tpr": tpr, "fpr": fpr, "balanced_acc": (tpr + 1 - fpr) / 2}
    return m


def load_u8(fr):
    return np.stack([np.asarray(Image.open(f"{root}/frames/cam{c}/RLCAFTCONF-C{c}_{frstr[fr]}.jpeg").convert("RGB"))
                     for c in range(3)])


print("loading images ...", flush=True)
with ThreadPoolExecutor(16) as pool:
    imgs = np.stack(list(pool.map(load_u8, frames)))             # (N,3,H,W,3)
imgs = torch.from_numpy(imgs).permute(0, 1, 4, 2, 3).contiguous()   # (N,3,3,H,W) uint8
assert tuple(imgs.shape[-2:]) == (270, 480), imgs.shape
geo = make_geometry_epfl(root, FEAT)
idx_by_fr = {}
for i, f in enumerate(ex_fr.tolist()):
    idx_by_fr.setdefault(f, []).append(i)
cnt = {f: int(((ex_fr == f) & POS).sum()) for f in frames}
fig_frames = set(sorted(frames, key=lambda f: -cnt[f])[:6])


def figure(maps, tag):
    try:
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
    except Exception as e:
        print("no matplotlib, figure skipped:", e)
        return
    fs = sorted(maps)
    rows, cols = (len(fs) + 2) // 3, min(3, len(fs))
    fig = Figure(figsize=(4 * cols, 3.2 * rows), dpi=100)
    FigureCanvasAgg(fig)
    for k, f in enumerate(fs):
        ax = fig.add_subplot(rows, cols, k + 1)
        ax.imshow(maps[f], vmin=0, vmax=1, cmap="magma")
        for c_ in ex_cell[(ex_fr == f) & POS]:
            ax.plot(c_ % C, c_ // C, "o", mfc="none", mec="lime", ms=8)
        for c_ in ex_cell[(ex_fr == f) & NEG]:
            ax.plot(c_ % C, c_ // C, "x", c="cyan", ms=6)
        ax.set_title(f"frame {f}", fontsize=8)
        ax.tick_params(labelsize=6)
    fig.suptitle(f"{tag}: predicted occupancy on the EPFL grid (green o = occupied cell, cyan x = free cell)", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/epfl_maps_{tag}.png")


results = {}
for n, spec in enumerate(a.runs):
    tag, arch = spec.split("=")
    model = build_model(arch, f"{P}/weights/exports/{tag}.pt", a.device)
    score, maps = np.full(len(ex_cell), np.nan), {}
    for s in range(0, len(frames), a.bs):
        prob = predict(model, imgs[s:s + a.bs], geo, a.device, a.bf16)
        for j, f in enumerate(frames[s:s + a.bs]):
            flat = prob[j].flatten().numpy()
            ii = idx_by_fr[f]
            score[ii] = flat[ex_cell[ii]]
            if f in fig_frames:
                maps[f] = prob[j].numpy()
    del model
    torch.cuda.empty_cache()
    m = metrics(score)
    results[tag] = m
    json.dump({"tag": tag, "arch": arch, "cut_frame": cut, "metrics": m}, open(f"{out_dir}/epfl_{tag}.json", "w"), indent=2)
    if n == 0:
        figure(maps, tag)
    sh, pf_ = m["second_half"], m["pedestrian_flag"]
    print(f"EPFL {tag}: AUC all {m['auc_all']:.3f} ci95 {m['auc_all_ci95_frame_bootstrap']} | 2nd half: model "
          f"{sh['model_auc_all_neg']:.3f} / inside-region {sh['model_auc_neg_inside_region']:.3f} vs location-only "
          f"{sh['location_only_auc_all_neg']:.3f} / {sh['location_only_auc_neg_inside_region']:.3f} | flag0 "
          f"{pf_['model_auc_vs_flag0']:.3f} flag1 {pf_['model_auc_vs_flag1']:.3f} (n {pf_['n_neg_flag0']}/"
          f"{pf_['n_neg_flag1']}) | loc-controlled {m['location_controlled']['weighted_auc']:.3f} | "
          f"bal.acc {({k: round(v['balanced_acc'], 3) for k, v in m['threshold'].items()})}", flush=True)

fam = {}
for tag, m in results.items():
    fam.setdefault(tag.split("_s")[0], []).append(m)
paths = {"auc_all": ("auc_all",), "second_half_all_neg": ("second_half", "model_auc_all_neg"),
         "second_half_inside_region": ("second_half", "model_auc_neg_inside_region"),
         "vs_flag0": ("pedestrian_flag", "model_auc_vs_flag0"), "vs_flag1": ("pedestrian_flag", "model_auc_vs_flag1"),
         "location_controlled": ("location_controlled", "weighted_auc")}


def get(m, path):
    for k in path:
        m = m[k]
    return m


summary = {f: {k: float(np.nanmean([get(m, pth) for m in ms])) for k, pth in paths.items()} | {"n_runs": len(ms)}
           for f, ms in fam.items()}
first = next(iter(results.values()))["second_half"]
summary["location_only_reference"] = {"second_half_all_neg": first["location_only_auc_all_neg"],
                                      "second_half_inside_region": first["location_only_auc_neg_inside_region"]}
json.dump(summary, open(f"{out_dir}/epfl_summary.json", "w"), indent=2)
print("EPFL SUMMARY", json.dumps(summary, indent=1))
