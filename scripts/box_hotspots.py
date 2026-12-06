"""Find places where boxes repeat in many images (e.g. the ego car's hood star).
Usage: $PY scripts/box_hotspots.py RUN DATASET [TOP_K]"""
import collections, json, os, sys, statistics as st
from PIL import Image

DATA = os.environ['OVD_DATA']
IMAGE_DIRS = {'roadobstacle': 'smiyc/RoadObstacle21/images',
              'roadanomaly': 'smiyc/RoadAnomaly21/images',
              'fishyscapes': 'fishyscapes'}
run, dataset = sys.argv[1], sys.argv[2]
topk = int(sys.argv[3]) if len(sys.argv) > 3 else 10


def image_id(entry):
    name = os.path.basename(entry)
    return name if dataset == 'fishyscapes' else os.path.splitext(name)[0] + '.png'


entries = open(f'splits/{dataset}_val.txt').read().split()
size = {image_id(e): Image.open(f'{DATA}/{IMAGE_DIRS[dataset]}/{e}').size for e in entries}
preds = collections.defaultdict(list)
for p in json.load(open(f'{DATA}/runs/{run}/{dataset}.json')):
    preds[p['image_id']].append(p)

cells = collections.defaultdict(list)
for iid, ps in preds.items():
    W, H = size[iid]
    for p in sorted(ps, key=lambda p: -p['score'])[:topk]:
        x, y, w, h = p['bbox']
        cx, cy = (x + w / 2) / W, (y + h / 2) / H
        cells[(int(cx * 20), int(cy * 20))].append((iid, w / W, h / H))
ranked = sorted(cells.items(), key=lambda kv: -len({v[0] for v in kv[1]}))[:8]
for (gx, gy), v in ranked:
    n = len({a[0] for a in v})
    print(f'centre x {gx/20:.2f}-{(gx+1)/20:.2f}  y {gy/20:.2f}-{(gy+1)/20:.2f}: in {n:3d}/{len(entries)} images'
          f' | median box w {st.median(a[1] for a in v):.3f} h {st.median(a[2] for a in v):.3f}')
