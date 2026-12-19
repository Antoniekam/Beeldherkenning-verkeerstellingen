"""dino1.py: DINOv2-vector per gelabelde uitsnede (dino.npy, volgorde ft3.items()) voor vergelijking met CLIP."""
import sys, json, numpy as np, cv2, torch, timm
sys.path.insert(0, '/home/user/work/t'); import ft3
it = ft3.items(); json.dump([r['path'] for r in it], open('dino_paths.json', 'w'))
m = timm.create_model('vit_base_patch14_dinov2.lvd142m', pretrained=True, img_size=224, num_classes=0).eval()
mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)
def prep(c):
    h, w = c.shape[:2]; s = 224 / max(h, w); c = cv2.resize(c, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    p = np.full((224, 224, 3), 114, np.uint8); y, x = (224 - c.shape[0]) // 2, (224 - c.shape[1]) // 2; p[y:y + c.shape[0], x:x + c.shape[1]] = c
    return ((p[:, :, ::-1].astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1)
out = np.zeros((len(it), 768), np.float32)
with torch.no_grad():
    for i in range(0, len(it), 32):
        x = torch.from_numpy(np.stack([prep(cv2.imread(r['path'])) for r in it[i:i + 32]])); out[i:i + 32] = m(x).numpy()
        if i % 640 == 0: print(i, len(it), flush=True); np.save('dino.npy', out)
np.save('dino.npy', out); print('klaar', flush=True)
