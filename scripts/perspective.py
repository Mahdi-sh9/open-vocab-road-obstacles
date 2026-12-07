"""E4: perspective check on a flat road. Horizon per image = highest row with road (SegFormer map, middle half of columns).
r = box height / (box bottom - horizon). Real obstacles: r about 0.03-1.0 (object height / camera height).
Usage: $PY scripts/perspective.py RUN   -> $OVD_DATA/persp/<run>/<dataset>.json (r per box; -1 = above horizon; null = no road)"""
import collections, json, os, sys, numpy as np
from PIL import Image

DATA = os.environ['OVD_DATA']
IMAGE_DIRS = {'roadobstacle': 'smiyc/RoadObstacle21/images', 'roadanomaly': 'smiyc/RoadAnomaly21/images',
              'fishyscapes': 'fishyscapes'}
run = sys.argv[1]
cfg = json.load(open(f'{DATA}/runs/{run}/config.json'))
os.makedirs(f'{DATA}/persp/{run}', exist_ok=True)
for d in IMAGE_DIRS:
    src = f'{DATA}/runs/{run}/{d}.json'
    if not os.path.exists(src):
        continue
    horizon = {}
    for e in open(f'splits/{d}_{cfg["split"]}.txt').read().split():
        name = os.path.basename(e)
        iid = name if d == 'fishyscapes' else os.path.splitext(name)[0] + '.png'
        W, H = Image.open(f'{DATA}/{IMAGE_DIRS[d]}/{e}').size
        road = np.load(f'{DATA}/road/{d}/{os.path.splitext(name)[0]}.npz')['road'].astype(np.float32)
        h4, w4 = road.shape
        rows = np.where((road[:, w4 // 4: 3 * w4 // 4] > 0.5).mean(1) > 0.02)[0]
        horizon[iid] = rows.min() * H / h4 if len(rows) else None
    out = []
    for q in json.load(open(src)):
        hz = horizon.get(q['image_id'])
        x, y, w, h = q['bbox']
        if hz is None:
            out.append(None)
        elif y + h <= hz:
            out.append(-1.0)
        else:
            out.append(h / (y + h - hz))
    json.dump(out, open(f'{DATA}/persp/{run}/{d}.json', 'w'))
    found = sum(v is not None for v in horizon.values())
    print(f'{d}: horizon found in {found}/{len(horizon)} images')
