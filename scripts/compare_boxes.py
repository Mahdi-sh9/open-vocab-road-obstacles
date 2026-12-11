"""Compare box precision before/after refinement for found objects (same box order in both runs).
Per size class: mean IoU with GT before/after, share improved, and mean signed edge offsets after (px).
Usage: $PY scripts/compare_boxes.py RUN_BEFORE RUN_AFTER DATASET"""
import collections, json, os, sys, numpy as np
D = os.environ['OVD_DATA']
before, after, d = sys.argv[1], sys.argv[2], sys.argv[3]


def iou(x, y):
    w = max(0, min(x[0]+x[2], y[0]+y[2]) - max(x[0], y[0])); h = max(0, min(x[1]+x[3], y[1]+y[3]) - max(x[1], y[1]))
    return w * h / (x[2]*x[3] + y[2]*y[3] - w * h + 1e-9)


gt = collections.defaultdict(list)
for a in json.load(open(f'{D}/val_labels/{d}_label.json'))['annotations']:
    gt[a['image_id']].append(a['bbox'])
B, A = json.load(open(f'{D}/runs/{before}/{d}.json')), json.load(open(f'{D}/runs/{after}/{d}.json'))
rows = collections.defaultdict(list)
for qb, qa in zip(B, A):
    if qb['bbox'] == qa['bbox']:
        continue                                  # not refined
    g = max(gt.get(qb['image_id'], []), key=lambda b: iou(qb['bbox'], b), default=None)
    if g is None or iou(qb['bbox'], g) < 0.5:
        continue                                  # only found objects
    area = g[2] * g[3]
    cls = 'small' if area < 32 ** 2 else 'medium' if area < 96 ** 2 else 'large'
    ib, ia = iou(qb['bbox'], g), iou(qa['bbox'], g)
    x, y, w, h = qa['bbox']
    off = [x - g[0], y - g[1], (x + w) - (g[0] + g[2]), (y + h) - (g[1] + g[3])]   # left, top, right, bottom
    rows[cls].append((ib, ia, *off))
for cls in ['small', 'medium', 'large']:
    r = np.array(rows[cls])
    if not len(r):
        continue
    print(f'{d:13s} {cls:6s} n {len(r):5d} | IoU before {r[:, 0].mean():.3f} after {r[:, 1].mean():.3f} | improved {np.mean(r[:, 1] > r[:, 0]):4.0%}'
          f' | edge offsets after (left, top, right, bottom) px: {r[:, 2].mean():+.1f} {r[:, 3].mean():+.1f} {r[:, 4].mean():+.1f} {r[:, 5].mean():+.1f}')
