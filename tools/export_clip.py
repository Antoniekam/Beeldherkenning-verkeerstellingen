"""Zet het CLIP-beeldmodel (open_clip ViT-B/16, LAION-400M, MIT-licentie) om naar ONNX.

Gebruik: python tools/export_clip.py <uitvoermap>
Vereist: pip install torch open_clip_torch onnx
"""
import sys
import urllib.request
from pathlib import Path

import numpy as np
import open_clip
import torch

WEIGHTS = "https://github.com/mlfoundations/open_clip/releases/download/v0.2-weights/vit_b_16-laion400m_e32-55e67d44.pt"

out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
out.mkdir(parents=True, exist_ok=True)
weights = out / "vit_b_16_laion400m.pt"
if not weights.exists():
    urllib.request.urlretrieve(WEIGHTS, weights)
model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained=str(weights))
model.eval()


class Vision(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        f = self.m.encode_image(x)
        return f / f.norm(dim=-1, keepdim=True)


x = torch.randn(2, 3, 224, 224)
target = out / "clip_vision.onnx"
torch.onnx.export(Vision(model), x, str(target), input_names=["image"], output_names=["embedding"],
                  dynamic_axes={"image": {0: "n"}, "embedding": {0: "n"}}, opset_version=17, dynamo=False)
weights.unlink()
print("geschreven:", target, target.stat().st_size // 2**20, "MB")
