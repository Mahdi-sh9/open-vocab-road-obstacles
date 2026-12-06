"""Bootstrap over images: 95% range of the AP of one run, or of the difference between two runs.
Usage: $PY scripts/bootstrap.py RUN_A [RUN_B] [--n 200] [--dataset fishyscapes]"""
import argparse, collections, contextlib, io, json, os, random
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

DATA = os.environ['OVD_DATA']
p = argparse.ArgumentParser()
p.add_argument('runs', nargs='+')
p.add_argument('--n', type=int, default=200)
p.add_argument('--dataset', default='fishyscapes')
a = p.parse_args()

gt = json.load(open(f'{DATA}/val_labels/{a.dataset}_label.json'))
imgs = {im['id']: im for im in gt['images']}
anns = collections.defaultdict(list)
for x in gt['annotations']:
    anns[x['image_id']].append(x)


def load(run):
    g = collections.defaultdict(list)
    for q in json.load(open(f'{DATA}/runs/{run}/{a.dataset}.json')):
        if q['image_id'] in imgs:
            g[q['image_id']].append(q)
    return g


def ap(sample, preds):
    G = {'images': [], 'annotations': [], 'categories': gt['categories']}
    D = []
    for j, iid in enumerate(sample):        # the same image can be drawn twice: give each copy a new id
        G['images'].append(dict(imgs[iid], id=j))
        for x in anns[iid]:
            G['annotations'].append(dict(x, id=len(G['annotations']) + 1, image_id=j))
        for q in preds.get(iid, []):
            D.append(dict(q, image_id=j))
    if not D:
        return 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        c = COCO(); c.dataset = G; c.createIndex()
        e = COCOeval(c, c.loadRes(D), 'bbox'); e.evaluate(); e.accumulate(); e.summarize()
    return e.stats[0] * 100


runs = [load(r) for r in a.runs]
ids = list(imgs)
random.seed(0)
vals = []
for _ in range(a.n):
    s = [random.choice(ids) for _ in ids]
    v = [ap(s, r) for r in runs]
    vals.append(v[0] if len(v) == 1 else v[0] - v[1])
vals.sort()
lo, hi = vals[int(0.025 * a.n)], vals[int(0.975 * a.n) - 1]
what = a.runs[0] if len(a.runs) == 1 else f'{a.runs[0]} minus {a.runs[1]}'
print(f'{what}: 95% range {lo:.1f} to {hi:.1f} AP ({a.n} resamples of {len(ids)} images)')
