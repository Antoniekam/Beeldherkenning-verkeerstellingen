"""big1.py: vector van een groter beeldmodel (CLIP ViT-L/14, datacomp_xl) per gelabelde uitsnede (big.npy, volgorde ft3.items())."""
import sys, json, os, numpy as np, cv2, torch, open_clip
sys.path.insert(0, '/home/user/work/t'); import ft3
torch.set_num_threads(int(os.environ.get('TH', 2)))
it = ft3.items(); json.dump([r['path'] for r in it], open('big_paths.json', 'w'))
m, _, _ = open_clip.create_model_and_transforms('ViT-L-14', pretrained='datacomp_xl_s13b_b90k'); m = m.visual.eval()
mean = np.array([0.48145466, 0.4578275, 0.40821073], np.float32); std = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
def prep(c):
    h, w = c.shape[:2]; s = 224 / max(h, w); c = cv2.resize(c, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    p = np.full((224, 224, 3), 114, np.uint8); y, x = (224 - c.shape[0]) // 2, (224 - c.shape[1]) // 2; p[y:y + c.shape[0], x:x + c.shape[1]] = c
    return ((p[:, :, ::-1].astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1)
out = np.zeros((len(it), 768), np.float32); st = 0
if os.path.exists('big.npy') and os.path.exists('big_done.txt'): out = np.load('big.npy'); st = int(open('big_done.txt').read())
with torch.no_grad():
    for i in range(st, len(it), 32):
        x = torch.from_numpy(np.stack([prep(cv2.imread(r['path'])) for r in it[i:i + 32]])); out[i:i + 32] = m(x).numpy()
        if i % 320 == 0: print(i, len(it), flush=True); np.save('big.npy', out); open('big_done.txt', 'w').write(str(i + 32))
np.save('big.npy', out); open('big_done.txt', 'w').write(str(len(it))); print('klaar', flush=True)
