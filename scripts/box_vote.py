"""Box voting: refine each box of a run by averaging it with the best-overlapping box (IoU >= thr)
from each source run (same dataset). Scores unchanged. Only the top-100 boxes per image are refined.
Usage: $PY scripts/box_vote.py OUT_RUN --base RUN --dataset D --sources R1 R2 ... [--iou 0.6]"""
import argparse, collections, json, os, numpy as np
D = os.environ['OVD_DATA']
p = argparse.ArgumentParser()
p.add_argument('out_run'); p.add_argument('--base', required=True); p.add_argument('--dataset', required=True)
p.add_argument('--sources', nargs='+', required=True); p.add_argument('--iou', type=float, default=0.6)
a = p.parse_args()


def xyxy(b):
    b = np.asarray(b, float).reshape(-1, 4)
    return np.stack([b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]], 1)


def iou_matrix(A, B):
    x1 = np.maximum(A[:, None, 0], B[None, :, 0]); y1 = np.maximum(A[:, None, 1], B[None, :, 1])
    x2 = np.minimum(A[:, None, 2], B[None, :, 2]); y2 = np.minimum(A[:, None, 3], B[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda X: (X[:, 2] - X[:, 0]) * (X[:, 3] - X[:, 1])
    return inter / (area(A)[:, None] + area(B)[None, :] - inter + 1e-9)


def by_image(preds):
    g = collections.defaultdict(list)
    for q in preds:
        g[q['image_id']].append(q['bbox'])
    return {k: xyxy(v) for k, v in g.items()}


base = json.load(open(f'{D}/runs/{a.base}/{a.dataset}.json'))
srcs = [by_image(json.load(open(f'{D}/runs/{r}/{a.dataset}.json'))) for r in a.sources]
idx = collections.defaultdict(list)
for n, q in enumerate(base):
    idx[q['image_id']].append(n)
votes = []
for iid, ns in idx.items():
    top = sorted(ns, key=lambda n: -base[n]['score'])[:100]
    B = xyxy([base[n]['bbox'] for n in top])
    acc, cnt = B.copy(), np.ones(len(top))
    for S in srcs:
        if iid not in S or not len(S[iid]):
            continue
        M = iou_matrix(B, S[iid])
        j = M.argmax(1); ok = M[np.arange(len(top)), j] >= a.iou
        acc[ok] += S[iid][j[ok]]; cnt[ok] += 1
    acc /= cnt[:, None]
    votes += list(cnt)
    for n, (x1, y1, x2, y2) in zip(top, acc):
        base[n] = dict(base[n], bbox=[round(float(x1), 2), round(float(y1), 2), round(float(x2 - x1), 2), round(float(y2 - y1), 2)])
cfg = json.load(open(f'{D}/runs/{a.base}/config.json')); cfg.update(vote=vars(a))
os.makedirs(f'{D}/runs/{a.out_run}', exist_ok=True)
json.dump(cfg, open(f'{D}/runs/{a.out_run}/config.json', 'w'), indent=1)
json.dump(base, open(f'{D}/runs/{a.out_run}/{a.dataset}.json', 'w'))
print(f'{a.dataset}: mean boxes averaged per box {np.mean(votes):.2f}')
