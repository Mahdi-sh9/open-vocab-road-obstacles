"""Error analysis of one dataset of a run (val labels).
1) AP per subset (image id prefix sos_ / ra19_ / original)
2) per size class: share found (IoU >= 0.5) and median global rank of the found boxes
3) top-K false alarms by type: duplicate, localisation (IoU 0.1-0.5), background on road / off road
Matching is greedy in score order at IoU 0.5, as in COCO.
Usage: $PY scripts/error_analysis.py RUN DATASET [TOPK]"""
import collections, contextlib, io, json, os, sys, statistics as st, numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

DATA = os.environ['OVD_DATA']
IMAGE_DIRS = {'roadobstacle': 'smiyc/RoadObstacle21/images', 'roadanomaly': 'smiyc/RoadAnomaly21/images',
              'fishyscapes': 'fishyscapes'}
run, d = sys.argv[1], sys.argv[2]
K = int(sys.argv[3]) if len(sys.argv) > 3 else 100


def iou(x, y):
    w = max(0, min(x[0]+x[2], y[0]+y[2]) - max(x[0], y[0])); h = max(0, min(x[1]+x[3], y[1]+y[3]) - max(x[1], y[1]))
    return w * h / (x[2]*x[3] + y[2]*y[3] - w * h + 1e-9)


def subset(iid):
    return 'sos' if iid.startswith('sos_') else 'ra19' if iid.startswith('ra19_') else 'original'


gtj = json.load(open(f'{DATA}/val_labels/{d}_label.json'))
gt = collections.defaultdict(list)
for a in gtj['annotations']:
    gt[a['image_id']].append(a['bbox'])
preds = sorted(json.load(open(f'{DATA}/runs/{run}/{d}.json')), key=lambda q: -q['score'])
preds = [q for q in preds if q['image_id'] in gt or any(i['id'] == q['image_id'] for i in gtj['images'][:0])]

# 1) AP per subset
print(f'== {run} / {d}')
for sname in ['original', 'sos', 'ra19']:
    ids = {i['id'] for i in gtj['images'] if subset(i['id']) == sname}
    if not ids:
        continue
    G = dict(gtj, images=[i for i in gtj['images'] if i['id'] in ids], annotations=[a for a in gtj['annotations'] if a['image_id'] in ids])
    Dt = [q for q in preds if q['image_id'] in ids]
    with contextlib.redirect_stdout(io.StringIO()):
        c = COCO(); c.dataset = G; c.createIndex()
        e = COCOeval(c, c.loadRes(Dt), 'bbox'); e.evaluate(); e.accumulate(); e.summarize()
    print(f'AP {sname:9s}: {100 * e.stats[0]:5.1f} (AP50 {100 * e.stats[1]:5.1f}, AP75 {100 * e.stats[2]:5.1f}) | {len(ids)} images, {len(G["annotations"])} objects')

# greedy matching in score order
matched = {}
kinds, tp_rank = [], {}
size, stem = {}, {}
for e in open(f'splits/{d}_val.txt').read().split():
    n = os.path.basename(e)
    iid = n if d == 'fishyscapes' else os.path.splitext(n)[0] + '.png'
    size[iid] = Image.open(f'{DATA}/{IMAGE_DIRS[d]}/{e}').size; stem[iid] = os.path.splitext(n)[0]
road_cache = {}
for r, q in enumerate(preds, 1):
    g = gt[q['image_id']]
    ious = [iou(q['bbox'], b) for b in g]
    free = [(v, k) for k, v in enumerate(ious) if (q['image_id'], k) not in matched]
    if free and max(free)[0] >= 0.5:
        k = max(free)[1]; matched[(q['image_id'], k)] = r; kinds.append('TP'); continue
    if ious and max(ious) >= 0.5:
        kinds.append('duplicate'); continue
    if ious and max(ious) >= 0.1:
        kinds.append('localisation'); continue
    iid = q['image_id']
    if iid not in road_cache:
        road_cache[iid] = np.load(f'{DATA}/road/{d}/{stem[iid]}.npz')['road'].astype(np.float32)
    m = road_cache[iid]; h4, w4 = m.shape; W, H = size[iid]
    x, y, w, h = q['bbox']
    py, px = min(h4 - 1, int((y + h) * h4 / H)), min(w4 - 1, int((x + w / 2) * w4 / W))
    kinds.append('background on road' if m[py, px] >= 0.5 else 'background off road')

# 2) per size class
for lo, hi, nm in [(0, 32**2, 'small'), (32**2, 96**2, 'medium'), (96**2, 1e12, 'large')]:
    objs = [(i, k) for i, bs in gt.items() for k, b in enumerate(bs) if lo <= b[2] * b[3] < hi]
    if not objs:
        continue
    ranks = [matched[o] for o in objs if o in matched]
    print(f'{nm:6s} objects {len(objs):4d} | found {len(ranks) / len(objs):4.0%} | median global rank of found {st.median(ranks) if ranks else 0:6.0f}')

# 3) top-K false alarms and 4) precision
fp = [k for k in kinds if k != 'TP'][:K]
c = collections.Counter(fp)
print(f'top {K} false alarms: ' + ', '.join(f'{k} {v}' for k, v in c.most_common()))
for n in [50, 100, 200]:
    print(f'precision of top {n}: {kinds[:n].count("TP") / n:4.0%}')
