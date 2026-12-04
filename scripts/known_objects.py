"""Detect known Cityscapes objects with RF-DETR (COCO) and cache the boxes.
Run with $RF_PY.  Usage: $RF_PY scripts/known_objects.py [--split val] [--threshold 0.3]
Output: $OVD_DATA/known/<dataset>_<split>.json  {image_id: [[x1, y1, x2, y2, score, class], ...]}"""
import argparse, collections, json, os
from PIL import Image

DATA = os.environ['OVD_DATA']
IMAGE_DIRS = {'roadobstacle': 'smiyc/RoadObstacle21/images',
              'roadanomaly': 'smiyc/RoadAnomaly21/images',
              'fishyscapes': 'fishyscapes'}
KNOWN = {'person', 'bicycle', 'car', 'motorcycle', 'bus', 'train', 'truck'}   # Cityscapes things; rider = person


def image_id(dataset, entry):
    name = os.path.basename(entry)
    return name if dataset == 'fishyscapes' else os.path.splitext(name)[0] + '.png'


try:
    from rfdetr.utilities.coco_classes import COCO_CLASSES
except ImportError:
    from rfdetr.assets.coco_classes import COCO_CLASSES


def name_of(cid):
    cid = int(cid)
    if isinstance(COCO_CLASSES, dict):
        return COCO_CLASSES.get(cid, '?')
    return COCO_CLASSES[cid - 1] if 0 < cid <= len(COCO_CLASSES) else '?'


p = argparse.ArgumentParser()
p.add_argument('--split', default='val', choices=['val', 'test'])
p.add_argument('--threshold', type=float, default=0.3)
a = p.parse_args()

try:
    from rfdetr import RFDETRMedium as Model
except ImportError:
    from rfdetr import RFDETRBase as Model
cwd = os.getcwd()
os.makedirs(f'{DATA}/weights', exist_ok=True)
os.chdir(f'{DATA}/weights')          # RF-DETR downloads its weights into the current folder
model = Model()
os.chdir(cwd)

os.makedirs(f'{DATA}/known', exist_ok=True)
for dataset in IMAGE_DIRS:
    entries = open(f'splits/{dataset}_{a.split}.txt').read().split()
    cache, counts = {}, collections.Counter()
    for entry in entries:
        img = Image.open(f'{DATA}/{IMAGE_DIRS[dataset]}/{entry}').convert('RGB')
        det = model.predict(img, threshold=a.threshold)
        boxes = []
        for (x1, y1, x2, y2), s, c in zip(det.xyxy.tolist(), det.confidence.tolist(), det.class_id.tolist()):
            name = name_of(c)
            counts[name] += 1
            if name in KNOWN:
                boxes.append([round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1), round(s, 4), name])
        cache[image_id(dataset, entry)] = boxes
    json.dump(cache, open(f'{DATA}/known/{dataset}_{a.split}.json', 'w'))
    print(f'{dataset}: {len(entries)} images | most common classes: {counts.most_common(6)}')
