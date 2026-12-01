"""Shared helpers for single-GPU inference with exported weights (UNTESTED when written)."""
from contextlib import nullcontext
from types import SimpleNamespace as NS

import numpy as np
import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
IMG, FEAT = (270, 480), (16, 30)


def build_model(arch, path, device):
    from train_fsdp import MultiViewViT
    a = NS(model=arch, pretrained_path=None, img_h=IMG[0], img_w=IMG[1], proj_ch=64, grid_h=60, grid_w=60,
           fusion="mean", multi=True, norm="pretrained")
    m = MultiViewViT(a)
    r = m.load_state_dict(torch.load(path, map_location="cpu", weights_only=False), strict=False)
    assert not r.missing_keys and not r.unexpected_keys, (r.missing_keys[:3], r.unexpected_keys[:3])
    print("model", arch, "| pixel mean", [round(x, 3) for x in m.px_mean.flatten().tolist()],
          "std", [round(x, 3) for x in m.px_std.flatten().tolist()], flush=True)
    return m.to(device).eval()


def mask_cameras(geo, keep):
    """geo = (grid[V,H,W,2], mask[V,H,W]); keep = camera indices to keep (camera-count evaluation)."""
    grid, mask = geo
    m = torch.zeros_like(mask)
    k = list(keep)
    m[k] = mask[k]
    return grid, m


@torch.no_grad()
def predict(model, views, geo, device, bf16=False):
    """views (B,V,3,H,W) float in [0,1] or uint8; returns probabilities (B,H,W) on CPU."""
    x = views.float() / 255 if views.dtype == torch.uint8 else views
    model.geo, model.geos = geo, None
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if (bf16 and str(device).startswith("cuda")) else nullcontext()
    with amp:
        logits = model(x.to(device), 0)
    return torch.sigmoid(logits.float())[:, 0].cpu()


def detect(prob, thr):
    """Peaks (5x5 max-pool NMS) above thr. prob (H,W) tensor -> (rows/cols (n,2), scores (n,))."""
    pr = prob[None, None]
    pk = (pr == F.max_pool2d(pr, 5, 1, 2)) & (pr > thr)
    rc = pk[0, 0].nonzero()
    return rc.numpy(), prob[rc[:, 0], rc[:, 1]].numpy()


def match(pred_rc, gt_rc, radius=5.0):
    """One-to-one Hungarian match within radius cells -> list of (pred index, gt index)."""
    from scipy.optimize import linear_sum_assignment
    if len(pred_rc) == 0 or len(gt_rc) == 0:
        return []
    d = np.linalg.norm(pred_rc[:, None].astype(float) - gt_rc[None].astype(float), axis=2)
    r, c = linear_sum_assignment(d)
    return [(int(i), int(j)) for i, j in zip(r, c) if d[i, j] <= radius]
