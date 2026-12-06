"""Label-free agreement between two detectors, per dataset.
For each image: the share of A's top-ka boxes confirmed by one of B's top-kb boxes (IoU >= iou), and the reverse.
Usage: $PY scripts/agreement.py RUN_A RUN_B [--ka 5 --kb 20 --iou 0.3]"""
import argparse, collections, json, os, statistics as st

DATA = os.environ['OVD_DATA']
p = argparse.ArgumentParser()
p.add_argument('run_a'); p.add_argument('run_b')
p.add_argument('--ka', type=int, default=5); p.add_argument('--kb', type=int, default=20)
p.add_argument('--iou', type=float, default=0.3)
a = p.parse_args()


def iou(x, y):
    ax2, ay2, bx2, by2 = x[0] + x[2], x[1] + x[3], y[0] + y[2], y[1] + y[3]
    w = max(0, min(ax2, bx2) - max(x[0], y[0])); h = max(0, min(ay2, by2) - max(x[1], y[1]))
    return w * h / (x[2] * x[3] + y[2] * y[3] - w * h + 1e-9)


def top(run, d, k):
    g = collections.defaultdict(list)
    for q in json.load(open(f'{DATA}/runs/{run}/{d}.json')):
        g[q['image_id']].append(q)
    return {i: [q['bbox'] for q in sorted(v, key=lambda q: -q['score'])[:k]] for i, v in g.items()}


def confirmed(src, ref):
    vals = []
    for i, boxes in src.items():
        if boxes:
            vals.append(sum(any(iou(b, r) >= a.iou for r in ref.get(i, [])) for b in boxes) / len(boxes))
    return vals


print(f'A = {a.run_a}, B = {a.run_b}  (top {a.ka} confirmed by the other top {a.kb}, IoU {a.iou})')
for d in ['roadobstacle', 'roadanomaly', 'fishyscapes']:
    A_ka, A_kb, B_ka, B_kb = top(a.run_a, d, a.ka), top(a.run_a, d, a.kb), top(a.run_b, d, a.ka), top(a.run_b, d, a.kb)
    ab, ba = confirmed(A_ka, B_kb), confirmed(B_ka, A_kb)
    print(f'{d:13s} A confirmed by B: mean {st.mean(ab):.2f}  |  B confirmed by A: mean {st.mean(ba):.2f}  |  images {len(ab)}')
