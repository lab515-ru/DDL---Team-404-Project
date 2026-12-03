import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed.checkpoint as dcp
from train_fsdp import MultiViewViT, RealMultiView

def quantize_sim(tensor, bits):
    if bits >= 16:
        return tensor
    qmax = (1 << (bits - 1)) - 1
    scale = tensor.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8) / qmax
    q = torch.clamp(torch.round(tensor / scale), -qmax, qmax)
    return q * scale

@torch.no_grad()
def score_dataset(model, ds, geo, drop_cams=0, quant_bits=16, thr=0.5, stride=2):
    tp = fp = fn = 0
    g = torch.Generator().manual_seed(42)
    for idx in range(0, len(ds), stride):
        views, target = ds[idx]
        views = views.unsqueeze(0).to("cuda", torch.bfloat16)
        target = target.to("cuda")
        b, v = views.shape[:2]
        feats = model.encode(views.flatten(0, 1))
        if quant_bits < 16:
            feats = quantize_sim(feats, quant_bits)
        grid, mask = geo
        grid, mask = grid.to(feats.device), mask.to(feats.device)
        s = F.grid_sample(feats.float(), grid.repeat(b, 1, 1, 1), mode="bilinear", padding_mode="zeros", align_corners=False)
        m = mask.repeat(b, 1, 1).unsqueeze(1)
        s = (s * m).view(b, v, *s.shape[1:])
        m = m.view(b, v, *m.shape[1:])
        if drop_cams > 0 and drop_cams < v:
            perm = torch.randperm(v, generator=g)[:drop_cams]
            s[:, perm] = 0.0
            m[:, perm] = 0.0
        logits = model.head((s.sum(1) / m.sum(1).clamp(min=1)).to(feats.dtype))
        pred = (torch.sigmoid(logits[0, 0]) > thr)
        gt = (target[0] > 0.5)
        tp += int((pred & gt).sum().item())
        fp += int((pred & ~gt).sum().item())
        fn += int((~pred & gt).sum().item())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    return {"f1": round(f1, 4), "precision": round(prec, 4), "recall": round(rec, 4)}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--out_json", required=True)
    p.add_argument("--wt_root", required=True); p.add_argument("--wt_cache", required=True)
    p.add_argument("--mx_root", required=True); p.add_argument("--mx_cache", required=True)
    p.add_argument("--model", default="vit_large_patch16_224")
    p.add_argument("--pretrained_path", default=None)
    p.add_argument("--img_h", type=int, default=270); p.add_argument("--img_w", type=int, default=480)
    p.add_argument("--grid_h", type=int, default=360); p.add_argument("--grid_w", type=int, default=120)
    p.add_argument("--proj_ch", type=int, default=64); p.add_argument("--fps", type=int, default=30)
    a = p.parse_args()
    a.fusion, a.multi, a.norm = "calibrated", True, "pretrained"

    model = MultiViewViT(a).to("cuda", torch.bfloat16).eval()
    sd = {"model": model.state_dict()}
    dcp.load(sd, checkpoint_id=str(a.ckpt_dir))
    model.load_state_dict(sd["model"])

    from geometry import make_geometry
    a.real_set, a.data_root, a.cache = "wildtrack", a.wt_root, a.wt_cache
    full_ds = RealMultiView(a)
    wt_ds = torch.utils.data.Subset(full_ds, range(len(full_ds) - 40, len(full_ds)))
    wt_geo = make_geometry("wildtrack", a.wt_root, (a.img_h, a.img_w), (a.grid_h, a.grid_w), (model.gh, model.gw))

    results = {"ckpt": a.ckpt_dir, "camera_dropout_curve": {}, "edge_quantization": {}}
    for k in range(6):
        results["camera_dropout_curve"][f"dropped_{k}_of_7"] = score_dataset(model, wt_ds, wt_geo, drop_cams=k)

    n_tok = model.gh * model.gw
    for bits in (16, 8, 4):
        mbps = (a.proj_ch * n_tok * bits / 8) * 7 * a.fps * 8 / 1e6
        metrics = score_dataset(model, wt_ds, wt_geo, drop_cams=0, quant_bits=bits)
        metrics["needed_Mbps_7cams_30fps"] = round(mbps, 2)
        results["edge_quantization"][f"int{bits}" if bits < 16 else "bf16"] = metrics

    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
