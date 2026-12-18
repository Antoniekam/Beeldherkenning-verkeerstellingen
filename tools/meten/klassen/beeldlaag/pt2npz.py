"""pt2npz.py ft3.pt uit.npz : zet de bijgetrainde beeldlaag om naar het bestand dat tools/export_clip.py leest."""
import sys, torch, numpy as np
sd = torch.load(sys.argv[1], map_location='cpu')
np.savez_compressed(sys.argv[2], **{k: v.numpy().astype(np.float16) for k, v in sd.items()})
print({k: tuple(v.shape) for k, v in sd.items()})
