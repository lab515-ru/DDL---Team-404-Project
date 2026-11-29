import os, timm
w = os.environ["P"] + "/weights/vit_large_patch16_224.pth"
m = timm.create_model("vit_large_patch16_224", pretrained=True, num_classes=0,
                      img_size=(270, 480), pretrained_cfg_overlay=dict(file=w, custom_load=False))
print("ViT-L loaded OK:", round(sum(p.numel() for p in m.parameters()) / 1e6, 1),
      "M params, patch grid", m.patch_embed.grid_size)
