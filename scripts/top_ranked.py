"""Global ranking quality: of the K highest-scoring boxes in a dataset, how many are real objects (IoU >= 0.5)?
Usage: $PY scripts/top_ranked.py RUN DATASET [K]"""
import collections, json, os, sys
DATA = os.environ['OVD_DATA']
run, dataset = sys.argv[1], sys.argv[2]
K = int(sys.argv[3]) if len(sys.argv) > 3 else 20


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    w = max(0, min(ax2, bx2) - max(a[0], b[0])); h = max(0, min(ay2, by2) - max(a[1], b[1]))
    return w * h / (a[2] * a[3] + b[2] * b[3] - w * h + 1e-9)


gt = collections.defaultdict(list)
for x in json.load(open(f'{DATA}/val_labels/{dataset}_label.json'))['annotations']:
    gt[x['image_id']].append(x['bbox'])
total = sum(len(v) for v in gt.values())
preds = sorted(json.load(open(f'{DATA}/runs/{run}/{dataset}.json')), key=lambda q: -q['score'])[:K]
used, hits, line = set(), 0, ''
for q in preds:
    m = [(iou(g, q['bbox']), (q['image_id'], k)) for k, g in enumerate(gt[q['image_id']]) if (q['image_id'], k) not in used]
    best = max(m, default=(0, None))
    if best[0] >= 0.5:
        used.add(best[1]); hits += 1; line += 'T'
    else:
        w, h = q['bbox'][2], q['bbox'][3]
        line += 'f'
print(f'{run:22s} top {K}: {hits} real objects (of {total}) | order: {line}')
