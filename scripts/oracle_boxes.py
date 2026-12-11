"""Upper limit of box refinement: replace every correctly found box (IoU >= 0.5) by the exact GT box.
Usage: $PY scripts/oracle_boxes.py"""
import collections, contextlib, io, json, os
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

D = os.environ['OVD_DATA']


def iou(x, y):
    w = max(0, min(x[0] + x[2], y[0] + y[2]) - max(x[0], y[0]))
    h = max(0, min(x[1] + x[3], y[1] + y[3]) - max(x[1], y[1]))
    return w * h / (x[2] * x[3] + y[2] * y[3] - w * h + 1e-9)


def ap(G, Dt):
    with contextlib.redirect_stdout(io.StringIO()):
        c = COCO(); c.dataset = G; c.createIndex()
        e = COCOeval(c, c.loadRes(Dt), 'bbox'); e.evaluate(); e.accumulate(); e.summarize()
    return 100 * e.stats[0], 100 * e.stats[1]


runs = [('d26ro_w0.95', 'roadobstacle'), ('d25ra_w0.95', 'roadanomaly'), ('d25_w0.95', 'fishyscapes')]
for run, d in runs:
    G = json.load(open(f'{D}/val_labels/{d}_label.json'))
    gt = collections.defaultdict(list)
    for a in G['annotations']:
        gt[a['image_id']].append(a['bbox'])
    P = [q for q in json.load(open(f'{D}/runs/{run}/{d}.json')) if q['image_id'] in gt]
    P.sort(key=lambda q: -q['score'])
    used, O = set(), []
    for q in P:
        free = [(iou(q['bbox'], b), k) for k, b in enumerate(gt[q['image_id']]) if (q['image_id'], k) not in used]
        if free and max(free)[0] >= 0.5:
            k = max(free)[1]
            used.add((q['image_id'], k))
            O.append(dict(q, bbox=gt[q['image_id']][k]))
        else:
            O.append(q)
    a0, a50 = ap(G, P)
    a1, _ = ap(G, O)
    print(f'{d:13s} AP {a0:5.1f} (AP50 {a50:5.1f}) -> perfect boxes: {a1:5.1f} (max gain {a1 - a0:+.1f})')
