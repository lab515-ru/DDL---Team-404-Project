import argparse, base64, io, json, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed.checkpoint as dcp
from PIL import Image
from train_fsdp import MultiViewViT, RealMultiView
from eval_robustness import quantize_sim
from geometry import make_geometry

STATE = {}

HTML_PAGE = """<!doctype html>
<html><head><title>Team 404 BEV Edge Serving Demo</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 24px; background: #0f172a; color: #f8fafc; }
  .row { display: flex; gap: 24px; flex-wrap: wrap; align-items: flex-start; }
  .card { background: #1e293b; padding: 16px; border-radius: 10px; }
  button { padding: 8px 14px; border-radius: 6px; border: none; background: #3b82f6; color: white; cursor: pointer; font-weight: 600; }
  label { margin-right: 12px; }
</style></head><body>
<h2>Team 404 — Multi-Camera BEV Localization & Edge Quantization Server</h2>
<div class="card" style="margin-bottom:18px;">
  Frame Index: <input id="idx" type="number" value="0" min="0" max="39" style="width:60px;">
  Precision: <select id="bits"><option value="16">BF16 (103.2 Mbps)</option><option value="8">INT8 (51.6 Mbps)</option><option value="4">INT4 (25.8 Mbps)</option></select>
  <button onclick="runInfer()">Run BEV Inference</button>
  <div style="margin-top:10px;">Active Cameras: <span id="cams"></span></div>
  <p id="stats" style="color:#38bdf8;font-weight:600;"></p>
</div>
<div class="row">
  <div class="card"><h3>Predicted BEV Occupancy (Left) vs. Ground Truth (Right)</h3><img id="bev" width="480"/></div>
  <div class="card"><h3>Camera Views (Cameras 1–4 of 7)</h3><img id="strip" width="640"/></div>
</div>
<script>
const camDiv = document.getElementById("cams");
for (let c = 0; c < 7; c++) {
  camDiv.innerHTML += `<label><input type="checkbox" id="cam_${c}" checked onchange="runInfer()">Cam ${c+1}</label>`;
}
async function runInfer() {
  const idx = document.getElementById("idx").value;
  const bits = document.getElementById("bits").value;
  const active = [0,1,2,3,4,5,6].filter(c => document.getElementById("cam_"+c).checked).join(",");
  const res = await fetch(`/predict?idx=${idx}&bits=${bits}&active=${active}`);
  const data = await res.json();
  document.getElementById("bev").src = "data:image/png;base64," + data.bev_png;
  document.getElementById("strip").src = "data:image/png;base64," + data.strip_png;
  document.getElementById("stats").innerText =
    `Latency: ${data.latency_ms.toFixed(2)} ms | Precision: ${data.precision} | Bandwidth (7 cams @ 30 FPS): ${data.mbps} Mbps | Active Views: ${data.active_count}/7`;
}
runInfer();
</script></body></html>"""

def tensor_to_b64_png(arr_uint8):
    buf = io.BytesIO()
    Image.fromarray(arr_uint8).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")

@torch.no_grad()
def run_predict(idx: int, bits: int, active: str):
    model, ds, geo, dev = STATE["model"], STATE["ds"], STATE["geo"], STATE["dev"]
    views, target = ds[idx % len(ds)]
    v_in = views.unsqueeze(0).to(dev, torch.bfloat16)
    active_ids = [int(x) for x in active.split(",") if x.strip().isdigit()]

    t0 = time.perf_counter()
    feats = model.encode(v_in.flatten(0, 1))
    if bits < 16:
        feats = quantize_sim(feats, bits)
    grid, mask = geo
    s = F.grid_sample(feats.float(), grid.repeat(1, 1, 1, 1), mode="bilinear", padding_mode="zeros", align_corners=False)
    m = mask.repeat(1, 1, 1).unsqueeze(1)
    s = (s * m).view(1, 7, *s.shape[1:])
    m = m.view(1, 7, *m.shape[1:])
    keep = torch.zeros((1, 7, 1, 1, 1), device=dev)
    for c in active_ids:
        if 0 <= c < 7:
            keep[:, c] = 1.0
    logits = model.head(((s * keep).sum(1) / (m * keep).sum(1).clamp(min=1)).to(feats.dtype))
    if dev == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1e3

    prob = torch.sigmoid(logits[0, 0]).float().cpu().numpy()
    gt = target[0].numpy()
    pred_rgb = np.stack([np.clip(prob * 255, 0, 255), np.clip(prob * 180, 0, 255), np.zeros_like(prob)], axis=-1).astype(np.uint8)
    gt_rgb   = np.stack([np.zeros_like(gt), np.clip(gt * 255, 0, 255), np.clip(gt * 180, 0, 255)], axis=-1).astype(np.uint8)
    bev_vis  = np.concatenate([pred_rgb, gt_rgb], axis=1)

    cams = []
    for c in range(7):
        im = (views[c].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
        if c not in active_ids:
            im = (im * 0.25).astype(np.uint8)
        cams.append(im)
    strip = np.concatenate(cams[:4], axis=1)

    mbps = round((64 * (model.gh * model.gw) * bits / 8) * 7 * 30 * 8 / 1e6, 1)
    return {
        "latency_ms": ms,
        "precision": f"INT{bits}" if bits < 16 else "BF16",
        "mbps": mbps,
        "active_count": len(active_ids),
        "bev_png": tensor_to_b64_png(bev_vis),
        "strip_png": tensor_to_b64_png(strip),
    }

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif parsed.path == "/predict":
            qs = parse_qs(parsed.query)
            idx = int(qs.get("idx", ["0"])[0])
            bits = int(qs.get("bits", ["16"])[0])
            active = qs.get("active", ["0,1,2,3,4,5,6"])[0]
            body = json.dumps(run_predict(idx, bits, active)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def log_message(self, fmt, *args):
        pass

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--wt_root", required=True)
    p.add_argument("--wt_cache", required=True)
    p.add_argument("--pretrained_path", default=None)
    p.add_argument("--port", type=int, default=8080)
    a = p.parse_args()
    a.model, a.fusion, a.multi, a.norm = "vit_large_patch16_224", "calibrated", True, "pretrained"
    a.img_h, a.img_w, a.grid_h, a.grid_w, a.proj_ch = 270, 480, 360, 120, 64
    a.real_set, a.data_root, a.cache = 'wildtrack', a.wt_root, a.wt_cache

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = MultiViewViT(a).to(dev, torch.bfloat16).eval()
    sd = {"model": model.state_dict()}
    dcp.load(sd, checkpoint_id=str(a.ckpt_dir))
    model.load_state_dict(sd["model"])

    STATE["dev"] = dev
    STATE["model"] = model
    full_ds = RealMultiView(a)
    STATE["ds"] = torch.utils.data.Subset(full_ds, range(len(full_ds) - 40, len(full_ds)))
    g, m = make_geometry("wildtrack", a.wt_root, (270, 480), (360, 120), (model.gh, model.gw))
    STATE["geo"] = (g.to(dev), m.to(dev))

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"BEV server running on http://127.0.0.1:{a.port} (device={dev})")
    srv.serve_forever()

if __name__ == "__main__":
    main()
