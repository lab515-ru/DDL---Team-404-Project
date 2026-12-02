import os, sys, torch
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save
src, dst = sys.argv[1], sys.argv[2]
name = open(f"{src}/latest").read().strip()
tmp = dst + ".full"
dcp_to_torch_save(f"{src}/{name}", tmp)
sd = torch.load(tmp, map_location="cpu", weights_only=False)
model = sd["model"]
torch.save(dict(model), dst)
os.remove(tmp)
print("exported", dst, "from", name, "|", len(model), "tensors,",
      round(sum(v.numel() for v in model.values()) / 1e6, 1), "M params")
print("first keys:", list(model)[:3])
