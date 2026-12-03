"""Draw ground truth (green) and the top predictions (red) on a few validation images.
Usage: python scripts/show_preds.py RUN DATASET [N_IMAGES] [TOP_K]
Output: vis/<run>_<dataset>.jpg"""
import json, os, random, sys
from PIL import Image, ImageDraw

DATA = os.environ['OVD_DATA']
IMAGE_DIRS = {'roadobstacle': 'smiyc/RoadObstacle21/images',
              'roadanomaly': 'smiyc/RoadAnomaly21/images',
              'fishyscapes': 'fishyscapes'}
run, dataset = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 8
topk = int(sys.argv[4]) if len(sys.argv) > 4 else 5


def image_id(entry):
    name = os.path.basename(entry)
    return name if dataset == 'fishyscapes' else os.path.splitext(name)[0] + '.png'


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    w = max(0, min(ax2, bx2) - max(a[0], b[0])); h = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = w * h
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


gt = {}
for a in json.load(open(f'{DATA}/val_labels/{dataset}_label.json'))['annotations']:
    gt.setdefault(a['image_id'], []).append(a['bbox'])
preds = {}
for p in json.load(open(f'{DATA}/runs/{run}/{dataset}.json')):
    preds.setdefault(p['image_id'], []).append(p)

entries = open(f'splits/{dataset}_val.txt').read().split()
random.seed(0)                       # same images for every run, so runs can be compared
pick = random.sample(entries, min(n, len(entries)))
cells, found_total, gt_total = [], 0, 0
for entry in pick:
    iid = image_id(entry)
    img = Image.open(f'{DATA}/{IMAGE_DIRS[dataset]}/{entry}').convert('RGB')
    d = ImageDraw.Draw(img)
    top = sorted(preds.get(iid, []), key=lambda p: -p['score'])[:topk]
    for x, y, w, h in gt.get(iid, []):
        d.rectangle([x, y, x + w, y + h], outline=(0, 255, 0), width=6)
    for p in top:
        x, y, w, h = p['bbox']
        d.rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=4)
        d.text((x + 4, y + 4), f"{p['score']:.3f}", fill=(255, 0, 0))
    found = sum(any(iou(g, p['bbox']) >= 0.5 for p in top) for g in gt.get(iid, []))
    found_total += found; gt_total += len(gt.get(iid, []))
    print(f'{iid}: {found}/{len(gt.get(iid, []))} objects found in top {topk}')
    img.thumbnail((900, 500))
    cell = Image.new('RGB', (900, 500)); cell.paste(img); cells.append(cell)

sheet = Image.new('RGB', (1800, 500 * ((len(cells) + 1) // 2)))
for i, c in enumerate(cells):
    sheet.paste(c, ((i % 2) * 900, (i // 2) * 500))
os.makedirs('vis', exist_ok=True)
sheet.save(f'vis/{run}_{dataset}.jpg', quality=85)
print(f'total: {found_total}/{gt_total} found | saved vis/{run}_{dataset}.jpg')
