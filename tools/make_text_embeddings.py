"""Maakt verkeerstelling/clip_text.npz: de beschrijvingen per klasse als tekstvector van het CLIP-model.
En verkeerstelling/aanhanger_tekst.npz: een losse aanhanger tegenover een voertuig (Classifier.aanhanger).

Gebruik: python tools/make_text_embeddings.py <map met vit_b_16_laion400m.pt>   (zie tools/export_clip.py)
Vereist: pip install torch open_clip_torch
"""
import sys
from pathlib import Path

import numpy as np
import open_clip
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verkeerstelling import categories as cat

P = {
    cat.VOETGANGER: ['a person walking', 'a pedestrian', 'a person walking a dog', 'a jogger',
                     'a person pushing a stroller'],
    cat.FIETS: ['a person riding a bicycle', 'a cyclist', 'a person on an e-bike', 'a racing cyclist',
                'a child on a bicycle'],
    cat.BAKFIETS: ['a cargo bike with a box in front', 'a person riding a cargo bicycle with children in the box',
                   'a long cargo bicycle', 'a delivery cargo trike bicycle'],
    cat.BROMFIETS: ['a small moped with a rider', 'a step-through motor scooter with a rider', 'a vespa scooter',
                    'a small 50cc scooter'],
    cat.MOTOR: ['a motorcycle with a rider', 'a touring motorcycle with panniers', 'a sport motorcycle',
                'a large motorbike on a highway', 'a motorcycle with a sidecar'],
    cat.BROMMOBIEL: ['a tiny microcar', 'a very small two-seater quadricycle car', 'a three-wheeled trike motorcycle',
                     'a quad bike on the road', 'a small enclosed mobility scooter car'],
    cat.PERSONENAUTO: ['a passenger car', 'a hatchback car', 'a station wagon car', 'an SUV', 'a sedan car',
                       'a minivan with windows all around', 'a small city car', 'a taxi'],
    cat.BESTEL: ['a delivery van', 'a white panel van without rear side windows', 'a large high-roof cargo van',
                 'a small panel van', 'a pickup truck', 'a van with an open flatbed', 'a parcel delivery van',
                 'a camper van'],
    cat.AUTO_AANHANGER: ['a car towing a trailer', 'a car towing a caravan', 'a van towing a trailer',
                         'a car pulling a horse trailer', 'a car with a small utility trailer behind it',
                         'a pickup truck towing a trailer with a car on it'],
    cat.VRACHT: ['a box truck', 'a rigid truck', 'a dump truck', 'a garbage truck', 'a flatbed truck',
                 'a tow truck', 'a concrete mixer truck', 'a fire engine', 'a rigid tanker truck'],
    cat.TREKKER: ['a semi truck tractor unit without a trailer', 'a truck cab driving without a trailer',
                  'a bobtail tractor unit'],
    cat.OPLEGGER: ['a semi-trailer truck', 'an articulated lorry', 'an 18-wheeler truck',
                   'a tanker semi-trailer truck', 'a tractor unit with a long curtain-side trailer',
                   'a container truck with semi-trailer', 'a low loader truck carrying machinery',
                   'a car transporter truck'],
    cat.VRACHT_AANHANGER: ['a rigid truck pulling a drawbar trailer', 'a box truck towing a second box trailer',
                           'a truck and trailer road train', 'a lorry with a drawbar trailer'],
    cat.LZV: ['a very long truck with two trailers', 'a longer heavier vehicle with a semi-trailer and an extra trailer',
              'a 25 metre long road train truck', 'a truck pulling a semi-trailer and a second trailer'],
    cat.BUS: ['a city bus', 'a coach bus', 'a public transport bus', 'a touring coach'],
    cat.GELEDE_BUS: ['an articulated bus', 'a bendy bus with an accordion joint', 'a long articulated city bus'],
    cat.LANDBOUW: ['a farm tractor', 'a tractor pulling a farm trailer', 'a combine harvester',
                   'agricultural machinery driving on the road', 'a tractor with big wheels', 'a wheel loader',
                   'a mobile crane', 'an excavator driving on the road'],
}
T = ['a photo of {}', 'a traffic camera image of {}', 'a blurry surveillance camera image of {}',
     'a black and white photo of {}', 'a low resolution photo of {}, seen from above']

weights = Path(sys.argv[1] if len(sys.argv) > 1 else '.') / 'vit_b_16_laion400m.pt'
model, _, _ = open_clip.create_model_and_transforms('ViT-B-16', pretrained=str(weights))
tok = open_clip.get_tokenizer('ViT-B-16')
model.eval()
embs, cats, names = [], [], []
with torch.no_grad():
    for c, ps in P.items():
        for p in ps:
            e = model.encode_text(tok([t.format(p) for t in T]))
            e = e / e.norm(dim=-1, keepdim=True)
            e = e.mean(0)
            embs.append((e / e.norm()).numpy()); cats.append(c); names.append(p)
out = Path(__file__).resolve().parents[1] / 'verkeerstelling' / 'clip_text.npz'
np.savez(out, emb=np.stack(embs).astype(np.float32), cat=np.array(cats), prompt=np.array(names),
         scale=float(model.logit_scale.exp()))
print(np.stack(embs).shape, float(model.logit_scale.exp()))


# Is het kader achter een auto een losse aanhanger of een voertuig? (Classifier.aanhanger) De voertuigen met een open
# laadbak of opbouw staan er met nadruk op de cabine bij: zonder die beschrijvingen leek een bestelauto met open
# laadbak op een aanhanger (gemeten op de trainingsbibliotheek, tools/meten/telling/README.md).
A = {
    'aanhanger': ['a small empty utility trailer', 'a car trailer without a car', 'a small box trailer',
                  'a flatbed trailer being towed', 'a trailer loaded with garden waste',
                  'a small trailer with a tarpaulin cover', 'a caravan trailer', 'a horse trailer', 'a boat on a trailer',
                  'a trailer with a load, seen from behind', 'a small two-wheeled luggage trailer',
                  'the back of a trailer on the road'],
    'voertuig': ['a passenger car', 'a hatchback car', 'a station wagon car', 'an SUV', 'a sedan car', 'a small city car',
                 'a delivery van', 'a small panel van', 'a minivan', 'a pickup truck', 'the front of a car',
                 'the rear of a car', 'a car seen from the side', 'a white van',
                 'a van with an open flatbed and a driver cab', 'a flatbed truck with a cab', 'a tipper van with a cab',
                 'a camper van', 'a motorhome', 'a box van with a cab', 'a pickup truck with a loaded bed', 'a truck',
                 'a bus', 'a farm tractor'],
    'anders': ['a motorcycle with a rider', 'a cyclist', 'an empty road', 'a road surface with a shadow'],
}
embs, cats, names = [], [], []
with torch.no_grad():
    for c, ps in A.items():
        for p in ps:
            e = model.encode_text(tok([t.format(p) for t in T]))
            e = e / e.norm(dim=-1, keepdim=True)
            e = e.mean(0)
            embs.append((e / e.norm()).numpy()); cats.append(c); names.append(p)
out = Path(__file__).resolve().parents[1] / 'verkeerstelling' / 'aanhanger_tekst.npz'
np.savez(out, emb=np.stack(embs).astype(np.float32), cat=np.array(cats), prompt=np.array(names))
print(out.name, np.stack(embs).shape)
