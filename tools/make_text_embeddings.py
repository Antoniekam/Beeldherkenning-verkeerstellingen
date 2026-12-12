import torch, open_clip, numpy as np, json
model, _, _ = open_clip.create_model_and_transforms('ViT-B-16', pretrained='/home/claude/testdata/vit_b_16_laion400m.pt')
tok = open_clip.get_tokenizer('ViT-B-16'); model.eval()
P = {
 'Licht': ['a passenger car', 'a hatchback car', 'a station wagon car', 'an SUV', 'a delivery van', 'a minivan', 'a pickup truck', 'a small van'],
 'Middelzwaar': ['a box truck', 'a dump truck', 'a garbage truck', 'a flatbed truck', 'a tow truck', 'a concrete mixer truck', 'a fire engine'],
 'Zwaar': ['a semi-trailer truck', 'an articulated lorry', 'an 18-wheeler truck', 'a tanker semi-trailer truck', 'a truck with a long trailer', 'a container truck with trailer', 'a low loader truck carrying machinery', 'a car transporter truck'],
 'Bus': ['a city bus', 'a coach bus', 'a public transport bus'],
 'Motor': ['a motorcycle with a rider', 'a touring motorcycle with panniers', 'a sport motorcycle', 'a large motorbike on a highway'],
 'Brom-/snorfiets': ['a small moped with a rider', 'a step-through motor scooter with a rider', 'a vespa scooter', 'a small 50cc scooter'],
 'Fiets': ['a person riding a bicycle', 'a cyclist', 'a person on an e-bike', 'a cargo bike'],
 'Voetganger': ['a person walking', 'a pedestrian', 'a person walking a dog', 'a jogger'],
 'Landbouwvoertuig': ['a farm tractor', 'a tractor pulling a farm trailer', 'a combine harvester', 'agricultural machinery driving on the road', 'a tractor with big wheels'],
}
T = ['a photo of {}', 'a traffic camera image of {}', 'a blurry surveillance camera image of {}', 'a black and white photo of {}', 'a low resolution photo of {}, seen from above']
embs, cats, names = [], [], []
with torch.no_grad():
    for c, ps in P.items():
        for p in ps:
            e = model.encode_text(tok([t.format(p) for t in T])); e = e / e.norm(dim=-1, keepdim=True)
            e = e.mean(0); e = e / e.norm(); embs.append(e.numpy()); cats.append(c); names.append(p)
np.savez('clip_text.npz', emb=np.stack(embs).astype(np.float32), cat=np.array(cats), prompt=np.array(names), scale=float(model.logit_scale.exp()))
print(np.stack(embs).shape, float(model.logit_scale.exp()))
