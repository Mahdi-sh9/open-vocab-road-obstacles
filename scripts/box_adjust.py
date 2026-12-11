"""Box adjustments (no GPU). Box order of RUN_OLD and RUN_SAM must match (refine_sam keeps it).
mode pad: grow every box of RUN by k px per side; mode mean: average RUN_OLD and RUN_SAM boxes, then pad by k.
Usage: $PY scripts/box_adjust.py OUT_RUN --mode pad --run RUN --k 1
       $PY scripts/box_adjust.py OUT_RUN --mode mean --old RUN_OLD --sam RUN_SAM --k 0"""
import argparse, json, os
D = os.environ['OVD_DATA']
p = argparse.ArgumentParser()
p.add_argument('out_run'); p.add_argument('--mode', choices=['pad', 'mean'], default='pad')
p.add_argument('--run'); p.add_argument('--old'); p.add_argument('--sam'); p.add_argument('--k', type=float, default=1.0)
a = p.parse_args()
base = a.run if a.mode == 'pad' else a.old
cfg = json.load(open(f'{D}/runs/{base}/config.json')); cfg.update(adjust=vars(a))
os.makedirs(f'{D}/runs/{a.out_run}', exist_ok=True)
json.dump(cfg, open(f'{D}/runs/{a.out_run}/config.json', 'w'), indent=1)
for d in ['roadobstacle', 'roadanomaly', 'fishyscapes']:
    if not os.path.exists(f'{D}/runs/{base}/{d}.json'):
        continue
    P = json.load(open(f'{D}/runs/{base}/{d}.json'))
    S = json.load(open(f'{D}/runs/{a.sam}/{d}.json')) if a.mode == 'mean' else P
    out = []
    for q, s in zip(P, S):
        x, y, w, h = q['bbox']
        if a.mode == 'mean':
            sx, sy, sw, sh = s['bbox']
            x1, y1, x2, y2 = (x + sx) / 2, (y + sy) / 2, (x + w + sx + sw) / 2, (y + h + sy + sh) / 2
        else:
            x1, y1, x2, y2 = x, y, x + w, y + h
        x1, y1, x2, y2 = x1 - a.k, y1 - a.k, x2 + a.k, y2 + a.k
        out.append(dict(q, bbox=[round(x1, 2), round(y1, 2), round(max(x2 - x1, 1), 2), round(max(y2 - y1, 1), 2)]))
    json.dump(out, open(f'{D}/runs/{a.out_run}/{d}.json', 'w'))
