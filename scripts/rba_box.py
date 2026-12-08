"""RbA anomaly per box. --stat q90 (90th percentile), mean, or frac (share of pixels with RbA > -0.1).
On val also prints AUROC real-vs-false per dataset and size class (0.5 = no signal, 1 = perfect).
Usage: $PY scripts/rba_box.py RUN --stat frac   -> $OVD_DATA/rbabox/<run>_<stat>/<dataset>.json"""
import argparse, collections, json, os, numpy as np
from PIL import Image

DATA = os.environ['OVD_DATA']
IMAGE_DIRS = {'roadobstacle': 'smiyc/RoadObstacle21/images', 'roadanomaly': 'smiyc/RoadAnomaly21/images',
              'fishyscapes': 'fishyscapes'}
p = argparse.ArgumentParser(); p.add_argument('run'); p.add_argument('--stat', default='frac', choices=['q90', 'mean', 'frac'])
a = p.parse_args()
cfg = json.load(open(f'{DATA}/runs/{a.run}/config.json'))
out_dir = f'{DATA}/rbabox/{a.run}_{a.stat}'; os.makedirs(out_dir, exist_ok=True)


def iou(x, y):
    w = max(0, min(x[0]+x[2], y[0]+y[2]) - max(x[0], y[0])); h = max(0, min(x[1]+x[3], y[1]+y[3]) - max(x[1], y[1]))
    return w * h / (x[2]*x[3] + y[2]*y[3] - w * h + 1e-9)


def auroc(pos, neg):
    neg = np.sort(neg)
    lt = np.searchsorted(neg, pos, 'left'); le = np.searchsorted(neg, pos, 'right')
    return float(np.mean((lt + le) / 2) / len(neg))


for d in IMAGE_DIRS:
    info = {}
    for e in open(f'splits/{d}_{cfg["split"]}.txt').read().split():
        name = os.path.basename(e)
        iid = name if d == 'fishyscapes' else os.path.splitext(name)[0] + '.png'
        info[iid] = (Image.open(f'{DATA}/{IMAGE_DIRS[d]}/{e}').size, os.path.splitext(name)[0])
    if not os.path.exists(f'{DATA}/runs/{a.run}/{d}.json'):
        continue
    preds, cache, vals = json.load(open(f'{DATA}/runs/{a.run}/{d}.json')), {}, []
    for q in preds:
        (W, H), stem = info[q['image_id']]
        if stem not in cache:
            cache[stem] = np.load(f'{DATA}/rba/{d}/{stem}.npz')['rba'].astype(np.float32)
        m = cache[stem]; h2, w2 = m.shape
        x, y, w, h = q['bbox']
        x1, x2 = int(x * w2 / W), max(int(np.ceil((x + w) * w2 / W)), int(x * w2 / W) + 1)
        y1, y2 = int(y * h2 / H), max(int(np.ceil((y + h) * h2 / H)), int(y * h2 / H) + 1)
        inside = m[max(0, y1):min(h2, y2), max(0, x1):min(w2, x2)]
        if not inside.size:
            vals.append(0.0 if a.stat == 'frac' else float(m.min())); continue
        vals.append(float(np.percentile(inside, 90)) if a.stat == 'q90' else
                    float(inside.mean()) if a.stat == 'mean' else float((inside > -0.1).mean()))
    json.dump(vals, open(f'{out_dir}/{d}.json', 'w'))
    if cfg['split'] == 'val':
        gt = collections.defaultdict(list)
        for x in json.load(open(f'{DATA}/val_labels/{d}_label.json'))['annotations']:
            gt[x['image_id']].append(x['bbox'])
        for lo, hi, nm in [(0, 32**2, 'small'), (32**2, 1e12, 'larger')]:
            tp, fp = [], []
            for q, v in zip(preds, vals):
                if lo <= q['bbox'][2] * q['bbox'][3] < hi:
                    (tp if any(iou(q['bbox'], g) >= 0.5 for g in gt[q['image_id']]) else fp).append(v)
            if tp and fp:
                print(f'{a.stat:4s} {d:13s} {nm:6s} real {len(tp):4d} median {np.median(tp):6.2f} | false {len(fp):6d} '
                      f'median {np.median(fp):6.2f} | AUROC {auroc(np.array(tp), np.array(fp)):.2f}')
