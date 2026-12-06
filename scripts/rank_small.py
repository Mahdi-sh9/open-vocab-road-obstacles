"""Median global rank of the true small objects (< 32x32 px): for each, the best box with IoU >= 0.5.
Lower = better. Usage: $PY scripts/rank_small.py RUN [RUN ...]"""
import collections, json, os, statistics as st, sys
DATA = os.environ['OVD_DATA']


def iou(x, y):
    ax2, ay2, bx2, by2 = x[0] + x[2], x[1] + x[3], y[0] + y[2], y[1] + y[3]
    w = max(0, min(ax2, bx2) - max(x[0], y[0])); h = max(0, min(ay2, by2) - max(x[1], y[1]))
    return w * h / (x[2] * x[3] + y[2] * y[3] - w * h + 1e-9)


gt = [x for x in json.load(open(f'{DATA}/val_labels/fishyscapes_label.json'))['annotations']
      if x['bbox'][2] * x['bbox'][3] < 32 ** 2]
for run in sys.argv[1:]:
    preds = sorted(json.load(open(f'{DATA}/runs/{run}/fishyscapes.json')), key=lambda q: -q['score'])
    by_img = collections.defaultdict(list)
    for r, q in enumerate(preds, 1):
        by_img[q['image_id']].append((r, q['bbox']))
    ranks = [min((r for r, b in by_img[g['image_id']] if iou(g['bbox'], b) >= 0.5), default=None) for g in gt]
    found = [r for r in ranks if r is not None]
    print(f'{run:22s} small objects found {len(found)}/{len(gt)} | median global rank {st.median(found):.0f}')
