"""For given images: per ground-truth object, its size, the best-overlapping box, that box's rank and score.
Saves zoomed crops (green = GT, red = top-10 boxes with rank).
Usage: $PY scripts/inspect_images.py RUN DATASET IMAGE_ID [IMAGE_ID ...]"""
import collections, glob, json, os, sys
from PIL import Image, ImageDraw

DATA = os.environ['OVD_DATA']
IMAGE_DIRS = {'roadobstacle': 'smiyc/RoadObstacle21/images', 'roadanomaly': 'smiyc/RoadAnomaly21/images',
              'fishyscapes': 'fishyscapes'}
run, dataset, ids = sys.argv[1], sys.argv[2], sys.argv[3:]


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    w = max(0, min(ax2, bx2) - max(a[0], b[0])); h = max(0, min(ay2, by2) - max(a[1], b[1]))
    return w * h / (a[2] * a[3] + b[2] * b[3] - w * h + 1e-9)


entries = open(f'splits/{dataset}_val.txt').read().split()
path = {}
for e in entries:
    n = os.path.basename(e)
    path[n if dataset == 'fishyscapes' else os.path.splitext(n)[0] + '.png'] = f'{DATA}/{IMAGE_DIRS[dataset]}/{e}'
gt = collections.defaultdict(list)
for x in json.load(open(f'{DATA}/val_labels/{dataset}_label.json'))['annotations']:
    gt[x['image_id']].append(x['bbox'])
preds = collections.defaultdict(list)
for q in json.load(open(f'{DATA}/runs/{run}/{dataset}.json')):
    preds[q['image_id']].append(q)

os.makedirs('vis/inspect', exist_ok=True)
for iid in ids:
    ranked = sorted(preds[iid], key=lambda q: -q['score'])
    print(f'== {iid}: {len(ranked)} boxes')
    img = Image.open(path[iid]).convert('RGB'); d = ImageDraw.Draw(img)
    for r, q in enumerate(ranked[:10], 1):
        x, y, w, h = q['bbox']; d.rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=3)
        d.text((x + 3, y + 3), str(r), fill=(255, 0, 0))
    for k, g in enumerate(gt[iid]):
        best = max(((iou(g, q['bbox']), r, q['score']) for r, q in enumerate(ranked, 1)), default=(0, None, 0))
        state = 'FOUND' if best[0] >= 0.5 else ('partly' if best[0] >= 0.1 else 'NOT SEEN')
        print(f'  object {k}: {g[2]:.0f}x{g[3]:.0f} px | best IoU {best[0]:.2f} at rank {best[1]} (score {best[2]:.3f}) -> {state}')
        x, y, w, h = g; d.rectangle([x, y, x + w, y + h], outline=(0, 255, 0), width=2)
        m = 150
        crop = img.crop((max(0, x - m), max(0, y - m), x + w + m, y + h + m))
        crop.resize((crop.width * 2, crop.height * 2)).save(f'vis/inspect/{run}_{os.path.splitext(iid)[0]}_obj{k}.jpg')
