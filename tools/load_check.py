import sys, torch
from types import SimpleNamespace as NS
from train_fsdp import MultiViewViT
name, path = sys.argv[1], sys.argv[2]
a = NS(model=name, pretrained_path=None, img_h=270, img_w=480, proj_ch=64,
       grid_h=60, grid_w=60, fusion="mean", multi=True, norm="pretrained")
m = MultiViewViT(a)
r = m.load_state_dict(torch.load(path, map_location="cpu", weights_only=False), strict=False)
print(path.split("/")[-1], "| missing", len(r.missing_keys), "| unexpected", len(r.unexpected_keys))
print("  missing sample:", r.missing_keys[:3], "| unexpected sample:", r.unexpected_keys[:3])
