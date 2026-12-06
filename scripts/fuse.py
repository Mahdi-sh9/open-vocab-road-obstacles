"""Fuse two detector runs: rank-normalise scores, match boxes (IoU), add weighted scores.
Usage: $PY scripts/fuse.py RUN_A RUN_B OUT_RUN --w 0.5 --iou 0.5
Fused score: matched = w*a + (1-w)*b ; only in A = w*a ; only in B = (1-w)*b.
Scores are percentile ranks within each model and dataset (no labels used)."""
import argparse, collections, json, os

DATA = os.environ['OVD_DATA']
DATASETS = ['roadobstacle', 'roadanomaly', 'fishyscapes']


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    w = max(0, min(ax2, bx2) - max(a[0], b[0])); h = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = w * h
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def rank_normalise(preds):
    order = sorted(range(len(preds)), key=lambda i: preds[i]['score'])
    n = max(len(preds) - 1, 1)
    out = [dict(p) for p in preds]
    for r, i in enumerate(order):
        out[i]['score'] = r / n
    return out


def by_image(preds):
    g = collections.defaultdict(list)
    for p in preds:
        g[p['image_id']].append(p)
    return g


p = argparse.ArgumentParser()
p.add_argument('run_a'); p.add_argument('run_b'); p.add_argument('out_run')
p.add_argument('--w', type=float, default=0.5, help='weight of run A')
p.add_argument('--iou', type=float, default=0.5)
a = p.parse_args()

cfg = json.load(open(f'{DATA}/runs/{a.run_a}/config.json'))
cfg.update(prompt=cfg['prompt'] + ' [fused]', fuse_a=a.run_a, fuse_b=a.run_b, fuse_w=a.w, fuse_iou=a.iou)
out_dir = f'{DATA}/runs/{a.out_run}'
os.makedirs(out_dir, exist_ok=True)
json.dump(cfg, open(f'{out_dir}/config.json', 'w'), indent=1)

for d in DATASETS:
    fa, fb = f'{DATA}/runs/{a.run_a}/{d}.json', f'{DATA}/runs/{a.run_b}/{d}.json'
    if not (os.path.exists(fa) and os.path.exists(fb)):
        continue
    A, B = by_image(rank_normalise(json.load(open(fa)))), by_image(rank_normalise(json.load(open(fb))))
    out = []
    for iid in set(A) | set(B):
        la = sorted(A.get(iid, []), key=lambda q: -q['score'])
        lb = list(B.get(iid, []))
        used = set()
        for qa in la:
            best, bj = 0.0, None
            for j, qb in enumerate(lb):
                if j not in used:
                    v = iou(qa['bbox'], qb['bbox'])
                    if v > best:
                        best, bj = v, j
            if bj is not None and best >= a.iou:
                used.add(bj)
                qb = lb[bj]
                box = qa['bbox'] if a.w * qa['score'] >= (1 - a.w) * qb['score'] else qb['bbox']
                out.append(dict(qa, bbox=box, score=round(a.w * qa['score'] + (1 - a.w) * qb['score'], 6)))
            else:
                out.append(dict(qa, score=round(a.w * qa['score'], 6)))
        for j, qb in enumerate(lb):
            if j not in used:
                out.append(dict(qb, score=round((1 - a.w) * qb['score'], 6)))
    json.dump(out, open(f'{out_dir}/{d}.json', 'w'))
    print(f'{d}: {len(out)} boxes')
