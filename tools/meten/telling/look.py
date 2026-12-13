import json, sys
from common import *; from runcount import count; from tview import tview
def look(frag, items, v=1, out=None, **kw):
    """items: [(label, lijn, beeld, t)]"""
    cl = json.load(open(f'{GT}/{frag}_clusters.json')); runs = {f'st{v}': count(frag, stride=v, ret_tracks=True)}
    return tview(frag, [(a, b, c, d, f'st{v}') for a, b, c, d in items], runs, cl, out or f'{GT}/look_{frag}', **kw)
