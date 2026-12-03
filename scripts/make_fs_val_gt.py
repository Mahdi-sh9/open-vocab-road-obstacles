"""Fishyscapes L&F validation labels (OoDIS instance maps) -> COCO-style boxes.
Anomaly objects have pixel value 26*1000 + n (the benchmark reuses Cityscapes class 26 for 'anomaly')."""
import glob
import json
import os
import numpy as np
from PIL import Image

DATA = os.environ['OVD_DATA']
FS = f'{DATA}/fishyscapes'
ANOMALY_CLASS, MIN_PIXELS = 26, 10

images, anns, split = [], [], []
for lab in sorted(glob.glob(f'{FS}/gtCoarse/*/*/*_gtCoarse_instanceIds.png')):
    rel = os.path.relpath(lab, f'{FS}/gtCoarse')                       # e.g. test/<city>/<name>
    img_rel = 'leftImg8bit/' + rel.replace('_gtCoarse_instanceIds.png', '_leftImg8bit.png')
    assert os.path.exists(f'{FS}/{img_rel}'), f'missing image for {lab}'
    a = np.array(Image.open(lab))
    h, w = a.shape
    image_id = os.path.basename(img_rel)                               # full name, as the benchmark expects
    images.append({'id': image_id, 'file_name': img_rel, 'width': w, 'height': h})
    split.append(img_rel)
    for v in np.unique(a):
        if v // 1000 != ANOMALY_CLASS:
            continue
        ys, xs = np.nonzero(a == v)
        if len(xs) < MIN_PIXELS:
            continue
        x0, y0 = int(xs.min()), int(ys.min())
        anns.append({'id': len(anns) + 1, 'image_id': image_id, 'category_id': 1, 'iscrowd': 0,
                     'bbox': [x0, y0, int(xs.max()) - x0 + 1, int(ys.max()) - y0 + 1], 'area': int(len(xs))})

os.makedirs(f'{DATA}/val_labels', exist_ok=True)
with open(f'{DATA}/val_labels/fishyscapes_label.json', 'w') as fh:
    json.dump({'images': images, 'annotations': anns, 'categories': [{'id': 1, 'name': 'anomaly'}]}, fh)
with open('splits/fishyscapes_val.txt', 'w') as fh:
    fh.write('\n'.join(split) + '\n')
print(f'fishyscapes: {len(images)} images, {len(anns)} boxes')
