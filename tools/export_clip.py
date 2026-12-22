"""Zet het CLIP-beeldmodel (open_clip ViT-B/16, LAION-400M, MIT-licentie) om naar ONNX.

Gebruik: python tools/export_clip.py <uitvoermap> [beeldlaag.npz]
Vereist: pip install torch open_clip_torch onnx
"""
import copy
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
# Het gewichtenbestand is in het oude torch-formaat; nieuwere versies van torch/open_clip weigeren dat via
# `pretrained=`. Daarom zelf inlezen (bron: de officiële open_clip-release hierboven) en in het model zetten.
model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained=None)
state = torch.load(weights, map_location="cpu", weights_only=False)
state = state if isinstance(state, dict) else state.state_dict()
state = {k: v for k, v in state.items() if k not in ("input_resolution", "context_length", "vocab_size")}
model.load_state_dict(state)
model = model.float().eval()


# Tweede argument: een ander gewichtenbestand (tools/leerkring/bijtrainen.py); standaard dat van de repository.
FINE = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / "meten" / "klassen" / "beeldlaag.npz"


class Vision(torch.nn.Module):
    """Geeft per uitsnede de CLIP-vector (ongewijzigd, voor beschrijvingen en eigen voorbeelden) en, als de
    bijgetrainde beeldlaag er is, de kans per voertuigklasse. De beeldlaag is een bijgetrainde kopie van het
    laatste blok van het beeldmodel met een eigen klassenlaag (tools/meten/klassen/train_beeld.py); de eerste
    elf blokken worden gedeeld, dus het kost nauwelijks extra rekentijd."""

    def __init__(self, m, fine=None):
        super().__init__()
        self.v = m.visual
        self.bf = getattr(self.v.transformer, "batch_first", True)
        self.fine = None
        if fine is not None:
            self.blk = copy.deepcopy(self.v.transformer.resblocks[-1])
            self.ln = copy.deepcopy(self.v.ln_post)
            self.blk.load_state_dict({k[6:]: torch.tensor(fine[k].astype(np.float32)) for k in fine.files if k.startswith("blk.0.")})
            self.ln.load_state_dict({k[3:]: torch.tensor(fine[k].astype(np.float32)) for k in fine.files if k.startswith("ln.")})
            self.proj = torch.nn.Parameter(torch.tensor(fine["proj"].astype(np.float32)))
            self.head = torch.nn.Linear(512, fine["head.bias"].shape[0])
            self.head.weight.data = torch.tensor(fine["head.weight"].astype(np.float32))
            self.head.bias.data = torch.tensor(fine["head.bias"].astype(np.float32))
            self.fine = True

    def block(self, blk, x):
        if not self.bf:
            return blk(x.permute(1, 0, 2)).permute(1, 0, 2)
        return blk(x)

    def forward(self, x):
        v = self.v
        x = v.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = v.class_embedding.to(x.dtype).expand(x.shape[0], 1, -1)
        x = v.ln_pre(torch.cat([cls, x], 1) + v.positional_embedding.to(x.dtype))
        for blk in v.transformer.resblocks[:-1]:
            x = self.block(blk, x)
        e = v.ln_post(self.block(v.transformer.resblocks[-1], x)[:, 0]) @ v.proj
        e = e / e.norm(dim=-1, keepdim=True)
        if self.fine is None:
            return e
        f = self.ln(self.block(self.blk, x)[:, 0]) @ self.proj
        f = f / f.norm(dim=-1, keepdim=True)
        return e, torch.softmax(self.head(f), dim=-1)


x = torch.randn(2, 3, 224, 224)
fine = np.load(FINE, allow_pickle=False) if FINE.exists() else None
vision = Vision(model, fine).eval()
with torch.no_grad():
    # De vector moet precies die van het oorspronkelijke model blijven (eigen voorbeelden en beschrijvingen).
    ref = model.encode_image(x)
    ref = ref / ref.norm(dim=-1, keepdim=True)
    got = vision(x)
    got = got[0] if fine is not None else got
    assert float((ref * got).sum(1).min()) > 0.9999, "vector wijkt af van het oorspronkelijke beeldmodel"
target = out / "clip_vision.onnx"
names = ["embedding", "klassen"] if fine is not None else ["embedding"]
torch.onnx.export(vision, x, str(target), input_names=["image"], output_names=names,
                  dynamic_axes={n: {0: "n"} for n in ["image"] + names}, opset_version=17, dynamo=False)
weights.unlink()
print("geschreven:", target, target.stat().st_size // 2**20, "MB")
