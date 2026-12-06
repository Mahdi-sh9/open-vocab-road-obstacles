"""Re-score boxes with road information (from road_maps.py).
mode b: score * support^beta    mode c: score * support^beta * mean anomaly inside the box
support = mean P(road) in a strip below and beside the box (lower half of the box height, not inside it).
Usage: $PY scripts/road_rescore.py IN_RUN OUT_RUN --mode b --beta 1"""
import argparse, json, os, numpy as np
from PIL import Image

DATA = os.environ['OVD_DATA']
IMAGE_DIRS = {'roadobstacle': 'smiyc/RoadObstacle21/images', 'roadanomaly': 'smiyc/RoadAnomaly21/images',
              'fishyscapes': 'fishyscapes'}
p = argparse.ArgumentParser()
p.add_argument('in_run'); p.add_argument('out_run')
p.add_argument('--mode', default='b', choices=['b', 'c'])
p.add_argument('--beta', type=float, default=1.0)
a = p.parse_args()

cfg = json.load(open(f'{DATA}/runs/{a.in_run}/config.json'))
cfg.update(road_from=a.in_run, road_mode=a.mode, road_beta=a.beta)
out_dir = f'{DATA}/runs/{a.out_run}'; os.makedirs(out_dir, exist_ok=True)
json.dump(cfg, open(f'{out_dir}/config.json', 'w'), indent=1)

for d in IMAGE_DIRS:
    src = f'{DATA}/runs/{a.in_run}/{d}.json'
    if not os.path.exists(src):
        continue
    info = {}
    for e in open(f'splits/{d}_{cfg["split"]}.txt').read().split():
        name = os.path.basename(e)
        iid = name if d == 'fishyscapes' else os.path.splitext(name)[0] + '.png'
        info[iid] = (Image.open(f'{DATA}/{IMAGE_DIRS[d]}/{e}').size, os.path.splitext(name)[0])
    cache, out = {}, []
    for q in json.load(open(src)):
        (W, H), stem = info[q['image_id']]
        if stem not in cache:
            z = np.load(f'{DATA}/road/{d}/{stem}.npz')
            cache[stem] = (z['road'].astype(np.float32), z['anom'].astype(np.float32))
        road, anom = cache[stem]
        h4, w4 = road.shape
        sx, sy = w4 / W, h4 / H
        x, y, w, h = q['bbox']
        mx, my = max(0.5 * w, 4), max(0.5 * h, 4)
        X1, X2 = max(0, int((x - mx) * sx)), min(w4, int(np.ceil((x + w + mx) * sx)))
        Y1, Y2 = max(0, int((y + h / 2) * sy)), min(h4, int(np.ceil((y + h + my) * sy)))
        bx1, bx2 = int(x * sx), int(np.ceil((x + w) * sx))
        by1, by2 = int(y * sy), int(np.ceil((y + h) * sy))
        region = np.ones((max(Y2 - Y1, 0), max(X2 - X1, 0)), bool)
        region[max(by1 - Y1, 0):max(by2 - Y1, 0), max(bx1 - X1, 0):max(bx2 - X1, 0)] = False   # not inside the box
        vals = road[Y1:Y2, X1:X2][region] if region.size else np.array([])
        support = float(vals.mean()) if vals.size else float(road[min(h4 - 1, by2), min(w4 - 1, (bx1 + bx2) // 2)])
        s = q['score'] * support ** a.beta
        if a.mode == 'c':
            inside = anom[min(by1, h4 - 1):max(by2, by1 + 1), min(bx1, w4 - 1):max(bx2, bx1 + 1)]
            s *= float(inside.mean()) if inside.size else 0.0
        out.append(dict(q, score=round(s, 6)))
    json.dump(out, open(f'{out_dir}/{d}.json', 'w'))
    print(f'{d}: {len(out)} boxes re-scored')
