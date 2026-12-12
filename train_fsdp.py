#!/usr/bin/env python3
"""
Multi-view ViT people-localization training with FSDP, plus performance tracking
(latency, bandwidth, memory/compute-bound indicators, node-hours) for later comparison.

Launch (single node):
    torchrun --standalone --nproc-per-node=4 train_fsdp.py --model vit_base_patch16_224 --steps 500 --run_name x
Two nodes:
    srun --ntasks-per-node=1 torchrun --nnodes=2 --nproc-per-node=4 --rdzv-backend=c10d \
         --rdzv-endpoint=$(hostname):29500 train_fsdp.py ...
The script saves a checkpoint on SIGUSR1 and exits; rerun the same command to resume.
NOTE: if --ckpt_dir already holds a checkpoint at step >= --steps, no training happens (evaluation only).

Edge-vs-central latency / bandwidth benchmark (single GPU, no training):
    python train_fsdp.py --bench_only --model vit_base_patch16_224 --views 4 --fps 10

Records (rank 0, in <log_dir>/<run_name>/): metrics.jsonl, summary.json, eval_multi.json,
eval_hist.jsonl (mid-training validation), and one row in <node_hours_csv>.
"""
import argparse
import csv
import getpass
import json
import math
import os
import shutil
import signal
import threading
import time
import random
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Subset

import timm
from timm.models.vision_transformer import Block

STOP_FLAG = {"stop": False}


# --------------------------------------------------------------------------- args
def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--multi", action="store_true")
    p.add_argument("--domains", default="all")
    p.add_argument("--mmp_cache", default=None)
    p.add_argument("--wt_root", default=None); p.add_argument("--wt_cache", default=None)
    p.add_argument("--mx_root", default=None); p.add_argument("--mx_cache", default=None)
    p.add_argument("--dom_holdout", type=int, default=40)
    p.add_argument("--eval_split", default="val", choices=["val", "test"])
    p.add_argument("--val_stride", type=int, default=1)
    p.add_argument("--val_stride_mid", type=int, default=16, help="stride for mid-training validation")
    p.add_argument("--eval_every", type=int, default=0, help="multi mode: validate every N steps (0 = only at end)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mmp_scene", default=None)
    p.add_argument("--mmp_train", default="", help="comma list of cache stems")
    p.add_argument("--mmp_val", default="")
    p.add_argument("--epfl_root", default=None)
    p.add_argument("--holdout", type=int, default=0, help="last N frames for validation")
    p.add_argument("--gap", type=int, default=5, help="frames dropped between train and val")
    p.add_argument("--eval_thr", type=float, nargs="+", default=[0.3, 0.5, 0.7, 0.9])
    p.add_argument("--pos_weight", type=float, default=1.0)
    p.add_argument("--fusion", default="mean", choices=["mean", "calibrated"])
    p.add_argument("--cam_drop_prob", type=float, default=0.0, help="per-camera dropout prob during training")
    p.add_argument("--real_set", default="wildtrack", choices=["wildtrack", "multiviewx", "mmptrack"])
    p.add_argument("--cache", default=None, help="packed .npy from cache_wildtrack.py")
    p.add_argument("--model", default="vit_base_patch16_224")
    p.add_argument("--pretrained_path", default=None, help="local timm weights file")
    p.add_argument("--img_h", type=int, default=224)
    p.add_argument("--img_w", type=int, default=384)
    p.add_argument("--views", type=int, default=4)
    p.add_argument("--grid_h", type=int, default=80, help="ground-plane map height")
    p.add_argument("--grid_w", type=int, default=120, help="ground-plane map width")
    p.add_argument("--proj_ch", type=int, default=64)
    p.add_argument("--batch_per_gpu", type=int, default=2)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-4, help="lr for projection + head")
    p.add_argument("--lr_backbone", type=float, default=None, help="lr for the ViT encoder (default: same as --lr)")
    p.add_argument("--sched", default="const", choices=["const", "cosine"])
    p.add_argument("--min_lr_frac", type=float, default=0.02, help="cosine floor as fraction of lr")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--aug", action="store_true", help="photometric jitter per camera image (training only)")
    p.add_argument("--norm", default="none", choices=["none", "pretrained"],
                   help="normalise pixels with the encoder's pretrained mean/std")
    p.add_argument("--small_dom_scale", type=float, default=1.0,
                   help="multiplier on the sampling weight of wildtrack and multiviewx")
    p.add_argument("--activation_ckpt", action="store_true")
    p.add_argument("--dataset", default="synthetic", choices=["synthetic", "real"])
    p.add_argument("--data_root", default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--run_name", default="run")
    p.add_argument("--log_dir", default="logs")
    p.add_argument("--ckpt_dir", default="ckpt")
    p.add_argument("--ckpt_every", type=int, default=100)
    p.add_argument("--keep_ckpts", type=int, default=2, help="keep only the newest N checkpoints")
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--stats_skip", type=int, default=10, help="warmup steps ignored in stats")
    p.add_argument("--prof_start", type=int, default=20)
    p.add_argument("--prof_steps", type=int, default=5)
    p.add_argument("--peak_tflops", type=float, default=312.0, help="A100 bf16 dense")
    p.add_argument("--node_hours_csv", default="node_hours.csv")
    p.add_argument("--bench_only", action="store_true")
    p.add_argument("--fps", type=float, default=10.0, help="camera frame rate for bandwidth calc")
    return p.parse_args()


# --------------------------------------------------------------------------- model
class MultiViewViT(nn.Module):
    """Shared ViT encoder per camera -> 1x1 projection -> fuse views -> ground-plane head."""

    def __init__(self, a):
        super().__init__()
        kw = dict(pretrained=False, num_classes=0, img_size=(a.img_h, a.img_w))
        if a.pretrained_path:
            kw.update(pretrained=True, pretrained_cfg_overlay=dict(file=a.pretrained_path, custom_load=False))
        self.encoder = timm.create_model(a.model, **kw)
        cfg = getattr(self.encoder, "pretrained_cfg", None) or {}
        mean = tuple(cfg.get("mean") or (0.5, 0.5, 0.5))
        std = tuple(cfg.get("std") or (0.5, 0.5, 0.5))
        self.use_norm = getattr(a, "norm", "none") == "pretrained"
        self.register_buffer("px_mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("px_std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)
        self.gh, self.gw = self.encoder.patch_embed.grid_size
        d = self.encoder.embed_dim
        self.proj = nn.Conv2d(d, a.proj_ch, 1)
        self.head = nn.Sequential(
            nn.Conv2d(a.proj_ch, a.proj_ch, 3, padding=1), nn.ReLU(),
            nn.Conv2d(a.proj_ch, 1, 1))
        self.grid = (a.grid_h, a.grid_w)
        self.cam_drop_prob = getattr(a, "cam_drop_prob", 0.0)
        self.geos = None
        self.geo = None
        if getattr(a, "fusion", "mean") == "calibrated" and not getattr(a, "multi", False):
            if a.real_set == "mmptrack":
                from mmptrack import make_geometry_mmp
                self.geo = make_geometry_mmp(a.data_root, a.mmp_scene, (a.img_h, a.img_w),
                                             (a.grid_h, a.grid_w), (self.gh, self.gw))
            else:
                from geometry import make_geometry
                self.geo = make_geometry(a.real_set, a.data_root, (a.img_h, a.img_w),
                                         (a.grid_h, a.grid_w), (self.gh, self.gw))

    def encode(self, x):  # x: (N,3,H,W) -> (N,C,gh,gw)
        if self.use_norm:
            x = (x - self.px_mean.to(x.dtype)) / self.px_std.to(x.dtype)
        tok = self.encoder.forward_features(x)
        tok = tok[:, self.encoder.num_prefix_tokens:]
        n, _, d = tok.shape
        return self.proj(tok.transpose(1, 2).reshape(n, d, self.gh, self.gw))

    def fuse(self, f, b, v, geo=None):
        geo = geo if geo is not None else self.geo
        if geo is None:
            f = f.view(b, v, *f.shape[1:]).mean(1)
            f = F.interpolate(f, size=self.grid, mode="bilinear", align_corners=False)
            return self.head(f)
        grid, mask = geo
        dt = f.dtype
        grid, mask = grid.to(f.device), mask.to(f.device)
        H, W = grid.shape[1:3]
        s = F.grid_sample(f.float(), grid.repeat(b, 1, 1, 1), mode="bilinear",
                          padding_mode="zeros", align_corners=False)
        m = mask.repeat(b, 1, 1).unsqueeze(1)
        s = (s * m).view(b, v, *s.shape[1:])
        m = m.view(b, v, *m.shape[1:])
        if self.training and self.cam_drop_prob > 0.0 and v > 1:
            keep = (torch.rand(b, v, 1, 1, 1, device=s.device) > self.cam_drop_prob).to(m.dtype)
            all_dropped = (keep.sum(dim=1, keepdim=True) == 0)
            keep = torch.where(all_dropped, torch.ones_like(keep), keep)
            s = s * keep
            m = m * keep
        return self.head((s.sum(1) / m.sum(1).clamp(min=1)).to(dt))

    def forward(self, views, dom=0):       # (B,V,3,H,W)
        b, v = views.shape[:2]
        geo = self.geos[dom] if self.geos is not None else None
        return self.fuse(self.encode(views.flatten(0, 1)), b, v, geo)


# --------------------------------------------------------------------------- data
class SyntheticMultiView(Dataset):
    def __init__(self, a, n=4096):
        self.a, self.n = a, n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i)
        a = self.a
        views = torch.randn(a.views, 3, a.img_h, a.img_w, generator=g)
        target = (torch.rand(1, a.grid_h, a.grid_w, generator=g) > 0.98).float()
        return views, target


class RealMultiView(Dataset):
    def __init__(self, a):
        if a.real_set == "mmptrack":
            from mmptrack import MMPDataset
            self.ds = MMPDataset(a.data_root, a.mmp_scene, a.mmp_train.split(","), (a.img_h, a.img_w))
            return
        if a.real_set == "multiviewx":
            from multiviewx import MultiviewXDataset
            self.ds = MultiviewXDataset(a.data_root, img_hw=(a.img_h, a.img_w),
                                        grid_hw=(a.grid_h, a.grid_w), cache=a.cache)
        else:
            from wildtrack import WildtrackDataset
            self.ds = WildtrackDataset(a.data_root, img_hw=(a.img_h, a.img_w),
                                       grid_hw=(a.grid_h, a.grid_w), cache=a.cache)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[i]


# --------------------------------------------------------------------------- utils
def setup_dist():
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    return rank, world, local


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


class GpuSampler(threading.Thread):
    """Samples GPU util % and memory-controller util % (rough memory-bound indicator)."""

    def __init__(self, idx, period=0.5):
        super().__init__(daemon=True)
        self.ok, self.u, self.m, self.period = False, [], [], period
        self.evt = threading.Event()
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv, self.h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(idx)
            self.ok = True
        except Exception:
            pass

    def run(self):
        while self.ok and not self.evt.is_set():
            r = self.nv.nvmlDeviceGetUtilizationRates(self.h)
            self.u.append(r.gpu)
            self.m.append(r.memory)
            time.sleep(self.period)


def nccl_time_s(prof):
    """Sum of NCCL kernel device time in the profiled window (includes waiting on peers)."""
    tot = 0.0
    for e in prof.key_averages():
        if "nccl" in e.key.lower():
            t = getattr(e, "self_device_time_total", None)
            if t is None:
                t = getattr(e, "self_cuda_time_total", 0)
            tot += t
    return tot / 1e6


def nccl_microbench(world, size_mb=256, iters=20):
    if world == 1:
        return {}
    n = size_mb * 1024 * 1024 // 2
    size_b = n * 2
    x = torch.ones(n, dtype=torch.bfloat16, device="cuda")
    shard = torch.ones(n // world, dtype=torch.bfloat16, device="cuda")
    full = torch.empty(n, dtype=torch.bfloat16, device="cuda")
    out_shard = torch.empty(n // world, dtype=torch.bfloat16, device="cuda")

    def run(fn):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        dist.barrier()
        t = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t) / iters

    ar = run(lambda: dist.all_reduce(x))
    ag = run(lambda: dist.all_gather_into_tensor(full, shard))
    rs = run(lambda: dist.reduce_scatter_tensor(out_shard, full))
    f = (world - 1) / world
    return {
        "msg_MB": size_mb,
        "allreduce_ms": ar * 1e3, "allreduce_busbw_GBps": 2 * f * size_b / ar / 1e9,
        "allgather_ms": ag * 1e3, "allgather_busbw_GBps": f * size_b / ag / 1e9,
        "reducescatter_ms": rs * 1e3, "reducescatter_busbw_GBps": f * size_b / rs / 1e9,
    }


def init_optim_state(opt):
    """Adam state is lazy; create it so a checkpoint can be loaded into it."""
    lrs = [g["lr"] for g in opt.param_groups]
    for g in opt.param_groups:
        g["lr"] = 0.0
        for p in g["params"]:
            p.grad = torch.zeros_like(p)
    opt.step()
    opt.zero_grad(set_to_none=True)
    for g, lr in zip(opt.param_groups, lrs):
        g["lr"] = lr


def latest_ckpt(ckpt_dir):
    f = Path(ckpt_dir) / "latest"
    if not f.exists():
        return None, 0
    name = f.read_text().strip()
    return Path(ckpt_dir) / name, int(name.split("_")[1])


def save_ckpt(model, opt, step, ckpt_dir, rank, keep=2):
    path = Path(ckpt_dir) / f"step_{step:07d}"
    msd, osd = get_state_dict(model, opt)
    dcp.save({"model": msd, "optim": osd}, checkpoint_id=str(path))
    if dist.is_initialized():
        dist.barrier()
    if rank == 0:
        (Path(ckpt_dir) / "latest").write_text(path.name)
        dirs = sorted(p for p in Path(ckpt_dir).glob("step_*") if p.is_dir())
        for old in dirs[:-max(keep, 1)]:
            shutil.rmtree(old, ignore_errors=True)


def load_ckpt(model, opt, path):
    msd, osd = get_state_dict(model, opt)
    pg = osd.pop("param_groups", None)
    sd = {"model": msd, "optim": osd}
    dcp.load(sd, checkpoint_id=str(path))
    if pg is not None:
        sd["optim"]["param_groups"] = pg
    set_state_dict(model, opt, model_state_dict=sd["model"], optim_state_dict=sd["optim"])


# --------------------------------------------------------------------------- edge vs central
@torch.no_grad()
def edge_central_bench(a):
    """Latency and bytes for: camera-side encoder -> network -> central fusion.
    Latency does not depend on weights, so an untrained model is used."""
    dev, bf = "cuda", torch.bfloat16
    model = MultiViewViT(a).to(dev, bf).eval()
    H, W, V = a.img_h, a.img_w, a.views

    def timeit(fn, n=50, warm=10):
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t) / n * 1e3

    one = torch.randn(1, 3, H, W, device=dev, dtype=bf)
    enc_ms = timeit(lambda: model.encode(one))
    feats = model.encode(torch.randn(V, 3, H, W, device=dev, dtype=bf))
    fuse_ms = timeit(lambda: model.fuse(feats, 1, V))
    n_tok = model.gh * model.gw
    d = model.encoder.embed_dim
    sizes = {  # bytes per camera frame, by what you send
        "raw_frame_uint8": 3 * H * W,
        "encoder_tokens_bf16": (n_tok + 1) * d * 2,
        "projected_features_bf16": a.proj_ch * n_tok * 2,
        "detections_only_approx": 64,  # a few coordinates per person; edit as needed
    }
    report = {"encoder_ms_per_camera": enc_ms, "fusion_ms_for_V_views": fuse_ms,
              "views": V, "fps": a.fps, "bytes_per_frame": sizes, "needed_Mbps": {},
              "transfer_ms_per_frame_set": {}}
    for k, b in sizes.items():
        report["needed_Mbps"][k] = b * V * a.fps * 8 / 1e6
        report["transfer_ms_per_frame_set"][k] = {
            f"{g}Gbps": b * V * 8 / (g * 1e9) * 1e3 for g in (0.1, 1, 10)}
    out = Path(a.log_dir) / a.run_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "edge_central.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


@torch.no_grad()
def evaluate(model, val_ds, a, rank, dom=0):
    """All ranks run the same frames (FSDP needs every rank in forward). Rank 0 scores."""
    import numpy as np
    try:
        from scipy.optimize import linear_sum_assignment
    except Exception:
        linear_sum_assignment = None
    model.eval()
    res = {t: [0, 0, 0] for t in a.eval_thr}
    loss_sum = 0.0
    for i in range(0, len(val_ds), 4):
        items = [val_ds[j] for j in range(i, min(i + 4, len(val_ds)))]
        v = torch.stack([x[0] for x in items]).cuda()
        t = torch.stack([x[1] for x in items]).cuda()
        logits = model(v, dom).float()
        loss_sum += F.binary_cross_entropy_with_logits(
            logits, t, pos_weight=torch.tensor(a.pos_weight, device=t.device)).item() * len(items)
        prob = torch.sigmoid(logits)
        peak = (prob == F.max_pool2d(prob, 5, 1, 2))
        for b in range(len(items)):
            gt = t[b, 0].nonzero().float().cpu().numpy()
            for thr in a.eval_thr:
                pr = (peak[b, 0] & (prob[b, 0] > thr)).nonzero().float().cpu().numpy()
                tp = 0
                if len(gt) and len(pr):
                    d = np.linalg.norm(pr[:, None] - gt[None], axis=2)
                    if linear_sum_assignment:
                        r, c = linear_sum_assignment(d)
                        tp = int((d[r, c] <= 5).sum())
                    else:
                        tp = int(min((d.min(1) <= 5).sum(), len(gt)))
                res[thr][0] += tp
                res[thr][1] += len(pr) - tp
                res[thr][2] += len(gt) - tp
    model.train()
    if rank != 0:
        return None
    out = {"val_loss": loss_sum / len(val_ds), "by_threshold": {}}
    for thr, (tp, fp, fn) in res.items():
        p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
        out["by_threshold"][str(thr)] = {"precision": p, "recall": r,
                                         "f1": 2 * p * r / max(p + r, 1e-9), "tp": tp, "fp": fp, "fn": fn}
    return out


# --------------------------------------------------------------------------- main
def main():
    a = parse()
    random.seed(a.seed); torch.manual_seed(a.seed)
    doms = None
    if a.multi:
        from domains import build_domains
        doms = build_domains(a)
    if a.bench_only:
        edge_central_bench(a)
        return

    rank, world, local = setup_dist()
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", world))
    nnodes = max(1, world // local_world)
    out = Path(a.log_dir) / a.run_name
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        Path(a.ckpt_dir).mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGUSR1, lambda *_: STOP_FLAG.update(stop=True))

    # model
    model = MultiViewViT(a)
    if rank == 0:
        cfg = getattr(model.encoder, "pretrained_cfg", None) or {}
        print("pixel cfg: encoder mean/std", cfg.get("mean"), cfg.get("std"), "| --norm", a.norm, flush=True)
    if doms:
        model.geos = [d.geo for d in doms]
    n_params = sum(p.numel() for p in model.parameters())
    n_enc = sum(p.numel() for p in model.encoder.parameters())
    model = model.cuda()
    mp = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16,
                        buffer_dtype=torch.bfloat16)
    model = FSDP(
        model, sharding_strategy=ShardingStrategy.FULL_SHARD, mixed_precision=mp,
        auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls={Block}),
        device_id=local, use_orig_params=True)
    if a.activation_ckpt:
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            apply_activation_checkpointing, checkpoint_wrapper)
        apply_activation_checkpointing(model, checkpoint_wrapper_fn=checkpoint_wrapper,
                                       check_fn=lambda m: isinstance(m, Block))

    bb, hd = [], []
    for pname, prm in model.named_parameters():
        (bb if "encoder." in pname else hd).append(prm)
    assert bb and hd, "parameter grouping failed (backbone/head)"
    lr_b = a.lr_backbone if a.lr_backbone is not None else a.lr
    opt = torch.optim.AdamW([{"params": bb, "lr": lr_b}, {"params": hd, "lr": a.lr}], weight_decay=0.05)
    if rank == 0:
        print(f"optimizer: {len(bb)} backbone tensors lr {lr_b}, {len(hd)} head tensors lr {a.lr}, "
              f"sched {a.sched}", flush=True)

    def lr_lambda(s):
        w = min(1.0, (s + 1) / a.warmup)
        if a.sched == "cosine":
            prog = min(1.0, s / max(1, a.steps))
            return w * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * prog)))
        return w

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # resume
    start = 0
    ck, start = latest_ckpt(a.ckpt_dir)
    if ck is not None:
        init_optim_state(opt)
        load_ckpt(model, opt, ck)
        if rank == 0:
            print(f"Resumed from {ck} at step {start}")
            if start >= a.steps:
                print(f"NOTE: checkpoint step {start} >= --steps {a.steps}: no training will happen "
                      "(evaluation only). Delete the ckpt dir for a fresh run.", flush=True)
        for _ in range(start):
            sched.step()

    # data
    if a.multi:
        from domains import MultiDS, MultiDomainBatchSampler
        ds = MultiDS(doms)
        sizes = [len(d.train) for d in doms]
        wts = [math.sqrt(s) * (a.small_dom_scale if d.name in ("wildtrack", "multiviewx") else 1.0)
               for s, d in zip(sizes, doms)]
        if rank == 0:
            print("sampling share:", {d.name: round(w_ / sum(wts), 3) for d, w_ in zip(doms, wts)}, flush=True)
        bsamp = MultiDomainBatchSampler(sizes, wts, a.batch_per_gpu,
                                        rank, world, a.steps, start, a.seed)
        loader = DataLoader(ds, batch_sampler=bsamp, num_workers=a.workers, pin_memory=True,
                            persistent_workers=a.workers > 0)
        sampler, val_ds = None, None
    else:
        ds = SyntheticMultiView(a) if a.dataset == "synthetic" else RealMultiView(a)
        val_ds = None
        if a.holdout > 0:
            n = len(ds)
            val_ds = Subset(ds, range(n - a.holdout, n))
            ds = Subset(ds, range(0, n - a.holdout - a.gap))
        if a.real_set == "mmptrack" and a.mmp_val:
            from mmptrack import MMPDataset
            val_ds = MMPDataset(a.data_root, a.mmp_scene, a.mmp_val.split(","), (a.img_h, a.img_w))
        sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True) if world > 1 else None
        loader = DataLoader(ds, batch_size=a.batch_per_gpu, sampler=sampler, shuffle=sampler is None,
                            num_workers=a.workers, pin_memory=True, drop_last=True,
                            persistent_workers=a.workers > 0)
    it, epoch = iter(loader), 0

    # constants for estimates
    n_tok = model.module.gh * model.module.gw if hasattr(model, "module") else 0
    f = (world - 1) / world
    comm_bytes_fsdp = 3 * f * n_params * 2          # 2 all-gathers + 1 reduce-scatter, bf16
    comm_bytes_ddp = 2 * f * n_params * 4           # ring all-reduce of fp32 grads
    mem_state_fsdp_gb = 16 * n_params / max(world, 1) / 1e9   # fp32 w + g + Adam(2) = 16 B/param
    mem_state_ddp_gb = 16 * n_params / 1e9

    micro = nccl_microbench(world)
    sampler_gpu = GpuSampler(local)
    sampler_gpu.start()

    rows, win_step = {k: [] for k in ("data", "fwd", "bwd", "opt", "total", "mfu", "sps")}, []
    nccl_per_step, prof = None, None
    jsonl = open(out / "metrics.jsonl", "a") if rank == 0 else None
    t_seg = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    aug_gen = torch.Generator(device="cuda")
    aug_gen.manual_seed(a.seed + 1000 + rank)
    step = start

    while step < a.steps:
        if step == a.prof_start and prof is None:
            prof = torch.profiler.profile(activities=[
                torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
            prof.start()

        t0 = time.perf_counter()
        try:
            batch = next(it)
        except StopIteration:
            epoch += 1
            if sampler is not None:
                sampler.set_epoch(epoch)
            it = iter(loader)
            batch = next(it)
        views, target = batch[0], batch[1]
        dom = int(batch[2][0]) if len(batch) > 2 else 0
        data_s = time.perf_counter() - t0
        views, target = views.cuda(non_blocking=True), target.cuda(non_blocking=True)
        if a.aug:
            nb, nv_ = views.shape[:2]
            br = 1 + 0.25 * (2 * torch.rand(nb, nv_, 1, 1, 1, device=views.device, generator=aug_gen) - 1)
            off = 0.06 * (2 * torch.rand(nb, nv_, 1, 1, 1, device=views.device, generator=aug_gen) - 1)
            views = (views * br + off).clamp_(0, 1)

        ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        ev[0].record()
        logits = model(views, dom)
        loss = F.binary_cross_entropy_with_logits(
            logits.float(), target,
            pos_weight=torch.tensor(a.pos_weight, device=logits.device))
        ev[1].record()
        loss.backward()
        ev[2].record()
        model.clip_grad_norm_(1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        ev[3].record()
        ev[3].synchronize()
        fwd, bwd, opt_s = (ev[0].elapsed_time(ev[1]) / 1e3, ev[1].elapsed_time(ev[2]) / 1e3,
                           ev[2].elapsed_time(ev[3]) / 1e3)
        total = time.perf_counter() - t0
        step += 1

        if prof is not None and step == a.prof_start + a.prof_steps:
            prof.stop()
            nccl_per_step = nccl_time_s(prof) / a.prof_steps
            prof = None

        if step > start + a.stats_skip:
            sps = a.batch_per_gpu * world / total
            mfu = (6 * n_enc * a.batch_per_gpu * views.shape[1] * (n_tok + 1)
                   / total / (a.peak_tflops * 1e12))
            for k, val in zip(rows, (data_s, fwd, bwd, opt_s, total, mfu, sps)):
                rows[k].append(val)
            win_step.append(total)

        if rank == 0:
            jsonl.write(json.dumps({
                "step": step, "loss": loss.item(), "data_s": data_s, "fwd_s": fwd, "bwd_s": bwd, "dom": dom,
                "opt_s": opt_s, "step_s": total, "peak_mem_GB": torch.cuda.max_memory_allocated() / 1e9,
            }) + "\n")
            jsonl.flush()

        if step % a.log_every == 0 and win_step:
            t = torch.tensor([mean(win_step)], device="cuda")
            tmax, tmin = t.clone(), t.clone()
            if world > 1:
                dist.all_reduce(tmax, op=dist.ReduceOp.MAX)
                dist.all_reduce(tmin, op=dist.ReduceOp.MIN)
            win_step.clear()
            if rank == 0:
                print(f"step {step} loss {loss.item():.4f} step_s {total:.3f} "
                      f"(straggler gap {tmax.item() - tmin.item():.3f}s) "
                      f"mem {torch.cuda.max_memory_allocated() / 1e9:.1f}GB", flush=True)

        # mid-training validation (multi mode); all ranks take part
        if a.multi and a.eval_every > 0 and step % a.eval_every == 0 and step < a.steps:
            dom_res = {}
            for di, d in enumerate(doms):
                vs = d.val
                if vs is None or len(vs) == 0:
                    continue
                vs = Subset(vs, range(0, len(vs), max(1, min(a.val_stride_mid, len(vs) // 40))))
                evr = evaluate(model, vs, a, rank, dom=di)
                if rank == 0:
                    dom_res[d.name] = evr
            if rank == 0 and dom_res:
                macro = {t: sum(r_["by_threshold"][t]["f1"] for r_ in dom_res.values()) / len(dom_res)
                         for t in next(iter(dom_res.values()))["by_threshold"]}
                rec = {"step": step, "macro_f1": macro,
                       "domains": {n_: {"val_loss": r_["val_loss"],
                                        "f1": {t: x["f1"] for t, x in r_["by_threshold"].items()}}
                                   for n_, r_ in dom_res.items()}}
                with open(out / "eval_hist.jsonl", "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print("EVALMID step", step, "macro F1", {t: round(x, 3) for t, x in macro.items()}, flush=True)

        # checkpoint / stop (all ranks must agree)
        stop = torch.tensor([1.0 if STOP_FLAG["stop"] else 0.0], device="cuda")
        if world > 1 and step % 10 == 0:
            dist.all_reduce(stop, op=dist.ReduceOp.MAX)
        if step % a.ckpt_every == 0 or stop.item() > 0 or step == a.steps:
            save_ckpt(model, opt, step, a.ckpt_dir, rank, a.keep_ckpts)
        if stop.item() > 0:
            if rank == 0:
                print("SIGUSR1: checkpoint saved, exiting for requeue")
            break
    if a.multi:
        allv = {}
        for di, d in enumerate(doms):
            vs = getattr(d, a.eval_split)
            if vs is None or len(vs) == 0:
                continue
            vs = Subset(vs, range(0, len(vs), max(1, min(a.val_stride, len(vs) // 40))))
            evr = evaluate(model, vs, a, rank, dom=di)
            if rank == 0:
                allv[d.name] = evr
        if rank == 0:
            macro = {t: sum(v_["by_threshold"][t]["f1"] for v_ in allv.values()) / len(allv)
                     for t in next(iter(allv.values()))["by_threshold"]}
            (out / "eval_multi.json").write_text(json.dumps({"domains": allv, "macro_f1": macro}, indent=2))
            print("EVALMULTI macro F1 by threshold", {t: round(x, 3) for t, x in macro.items()})
            for n_, v_ in allv.items():
                print("EVALMULTI", n_, {t: round(x["f1"], 3) for t, x in v_["by_threshold"].items()})
    elif val_ds is not None and len(val_ds) > 0:
        evr = evaluate(model, val_ds, a, rank, dom=0)
        if rank == 0:
            (out / "eval.json").write_text(json.dumps(evr, indent=2))
            print("EVAL", {t: round(x["f1"], 3) for t, x in evr["by_threshold"].items()}, flush=True)
    if a.epfl_root:
        from epfl_rlc import evaluate_epfl
        r = evaluate_epfl(model, a.epfl_root, rank)
        if rank == 0:
            (out / "epfl.json").write_text(json.dumps(r, indent=2))
            print("EPFL", json.dumps(r), flush=True)

    # ---- summary
    wall = time.perf_counter() - t_seg
    sampler_gpu.evt.set()
    ranks_max_mem = torch.tensor([torch.cuda.max_memory_allocated() / 1e9], device="cuda")
    if world > 1:
        dist.all_reduce(ranks_max_mem, op=dist.ReduceOp.MAX)
    if rank == 0:
        step_mean = mean(rows["total"])
        summary = {
            "run": a.run_name, "model": a.model, "params_M": n_params / 1e6, "world_size": world,
            "nodes": nnodes, "segment_steps": step - start, "segment_wall_s": wall,
            "node_hours_segment": wall / 3600 * nnodes,
            "gpu_hours_segment": wall / 3600 * world,
            "latency_s": {
                "step_mean": step_mean, "step_p50": pct(rows["total"], 0.5),
                "step_p95": pct(rows["total"], 0.95), "data": mean(rows["data"]),
                "forward": mean(rows["fwd"]), "backward": mean(rows["bwd"]),
                "optimizer": mean(rows["opt"]),
                "data_wait_fraction": mean(rows["data"]) / step_mean if step_mean else None},
            "throughput_samples_per_s": mean(rows["sps"]),
            "mfu": mean(rows["mfu"]),
            "memory_GB": {"peak_allocated_max_over_ranks": ranks_max_mem.item(),
                          "est_state_fsdp_per_gpu": mem_state_fsdp_gb,
                          "est_state_ddp_per_gpu": mem_state_ddp_gb},
            "communication": {
                "nccl_kernel_s_per_step_profiled": nccl_per_step,
                "est_volume_bytes_per_step_fsdp": comm_bytes_fsdp,
                "est_volume_bytes_per_step_ddp_equiv": comm_bytes_ddp,
                "effective_bw_GBps_vs_step_time": comm_bytes_fsdp / step_mean / 1e9 if step_mean else None,
                "effective_bw_GBps_vs_nccl_time": (comm_bytes_fsdp / nccl_per_step / 1e9
                                                   if nccl_per_step else None),
                "nccl_microbench": micro},
            "gpu_util_pct_mean": mean(sampler_gpu.u) if sampler_gpu.ok else None,
            "gpu_mem_ctrl_util_pct_mean": mean(sampler_gpu.m) if sampler_gpu.ok else None,
            "note": "NCCL kernel time includes waiting on peers and overlaps with compute; "
                    "it upper-bounds pure transfer time. MFU = 6*encoder_params*tokens (approximate).",
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        new = not Path(a.node_hours_csv).exists()
        with open(a.node_hours_csv, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["user", "job_id", "run", "nodes", "wall_s", "node_hours", "steps"])
            w.writerow([getpass.getuser(), os.environ.get("SLURM_JOB_ID", ""), a.run_name, nnodes,
                        f"{wall:.0f}", f"{wall / 3600 * nnodes:.3f}", step - start])
        jsonl.close()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()