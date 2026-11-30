"""Turn validation masks (1 = obstacle) into COCO-style box labels: one box per connected blob.
Caveat: touching objects become one box."""
import json
import os
import numpy as np
from PIL import Image
from scipy import ndimage

DATA = os.environ.get('OVD_DATA', f"/scratch/{os.environ['USER']}/oodis")
OUT = f'{DATA}/val_labels'
SETS = {'roadobstacle': 'RoadObstacle21', 'roadanomaly': 'RoadAnomaly21'}
MIN_PIXELS = 10
os.makedirs(OUT, exist_ok=True)

for short, folder in SETS.items():
    images, anns = [], []
    for fname in open(f'splits/{short}_val.txt').read().split():
        stem = os.path.splitext(fname)[0]
        mask = np.array(Image.open(f'{DATA}/smiyc/{folder}/labels_masks/{stem}_labels_semantic.png'))
        h, w = mask.shape
        image_id = f'{stem}.png'  # the benchmark names every image .png
        images.append({'id': image_id, 'file_name': fname, 'width': w, 'height': h})
        blobs, n = ndimage.label(mask == 1, structure=np.ones((3, 3)))
        for k, sl in enumerate(ndimage.find_objects(blobs), start=1):
            area = int((blobs[sl] == k).sum())
            if area < MIN_PIXELS:
                continue
            y0, x0 = sl[0].start, sl[1].start
            anns.append({'id': len(anns) + 1, 'image_id': image_id, 'category_id': 1,
                         'bbox': [int(x0), int(y0), int(sl[1].stop - x0), int(sl[0].stop - y0)],
                         'area': area, 'iscrowd': 0})
    gt = {'images': images, 'annotations': anns, 'categories': [{'id': 1, 'name': 'anomaly'}]}
    with open(f'{OUT}/{short}_label.json', 'w') as fh:
        json.dump(gt, fh)
    print(f'{short}: {len(images)} images, {len(anns)} boxes -> {OUT}/{short}_label.json')
