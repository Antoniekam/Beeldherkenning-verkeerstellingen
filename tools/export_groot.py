"""Zet het grote beeldmodel (open_clip ViT-L/14, DataComp-XL, MIT-licentie) met de bijgetrainde laatste laag om
naar ONNX. Dit tweede model beslist samen met de beeldlaag van het gewone model over de voertuigklasse
(gemeten winst en kosten: docs/klassen.md).

Gebruik: python tools/export_groot.py <uitvoermap> [beeldlaag_groot.npz]
Vereist: pip install torch open_clip_torch onnx
"""
import sys
from pathlib import Path

import numpy as np
import open_clip
import torch

FINE = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / "meten" / "klassen" / "beeldlaag_groot.npz"

out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
out.mkdir(parents=True, exist_ok=True)
model, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained="datacomp_xl_s13b_b90k")
v = model.visual.float().eval()
fine = np.load(FINE, allow_pickle=False)


def t(name):
    return torch.tensor(fine[name].astype(np.float32))


# Laatste blok, eindnorm en projectie vervangen door de bijgetrainde versie (tools/meten/klassen/beeldlaag/ft5.py).
v.transformer.resblocks[-1].load_state_dict({k[6:]: t(k) for k in fine.files if k.startswith("blk.0.")})
v.ln_post.load_state_dict({k[3:]: t(k) for k in fine.files if k.startswith("ln.")})
v.proj.data = t("proj")
head = torch.nn.Linear(fine["head.weight"].shape[1], fine["head.bias"].shape[0])
head.weight.data, head.bias.data = t("head.weight"), t("head.bias")


class Groot(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.v, self.head = v, head

    def forward(self, x):
        e = self.v(x)
        e = e / e.norm(dim=-1, keepdim=True)
        return torch.softmax(self.head(e), dim=-1)


target = out / "clip_groot.onnx"
x = torch.randn(2, 3, 224, 224)
torch.onnx.export(Groot().eval(), x, str(target), input_names=["image"], output_names=["klassen"],
                  dynamic_axes={"image": {0: "n"}, "klassen": {0: "n"}}, opset_version=17, dynamo=False)
print("geschreven:", target, target.stat().st_size // 2**20, "MB")
