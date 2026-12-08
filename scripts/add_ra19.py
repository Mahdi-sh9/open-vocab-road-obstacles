"""Add Road Anomaly 2019 images that are NOT in RoadAnomaly21 (val or test) to the RA21 validation split.
Duplicates are found with a 64-bit difference hash (Hamming distance <= 10).
Kept images are copied as ra19_<name>.jpg; boxes come from labels_semantic.png (anomaly = 2), one per connected region.
Usage: $PY scripts/add_ra19.py"""
import glob, json, os, shutil, numpy as np
from PIL import Image
from scipy import ndimage

DATA = os.environ['OVD_DATA']
RA21 = f'{DATA}/smiyc/RoadAnomaly21/images'


def dhash(path):
    g = np.asarray(Image.open(path).convert('L').resize((9, 8), Image.LANCZOS), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()


ref = {os.path.basename(p): dhash(p) for p in glob.glob(f'{RA21}/*') if not os.path.basename(p).startswith('ra19_')}
frames = sorted(glob.glob(f'{DATA}/ra19/**/frames/*.jpg', recursive=True))
print(f'RA21 images: {len(ref)} | Road Anomaly 2019 frames: {len(frames)}')

lab_path = f'{DATA}/val_labels/roadanomaly_label.json'
lab = json.load(open(lab_path))
split = open('splits/roadanomaly_val.txt').read().split()
next_ann = max(a['id'] for a in lab['annotations']) + 1
kept, dups, dists = 0, [], []
for f in frames:
    h = dhash(f)
    best, bname = min((int((h != r).sum()), n) for n, r in ref.items())
    dists.append(best)
    if best <= 10:
        dups.append((os.path.basename(f), bname, best)); continue
    name = 'ra19_' + os.path.splitext(os.path.basename(f))[0]
    iid = name + '.png'
    if f'{name}.jpg' in split:
        kept += 1; continue
    sem = np.asarray(Image.open(f[:-4] + '.labels/labels_semantic.png'))
    comp, n = ndimage.label(sem == 2, structure=np.ones((3, 3)))
    boxes = []
    for k in range(1, n + 1):
        ys, xs = np.nonzero(comp == k)
        if len(xs) >= 10:
            boxes.append([int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)])
    if not boxes:
        continue
    shutil.copy(f, f'{RA21}/{name}.jpg')
    H, W = sem.shape
    lab['images'].append(dict(lab['images'][0], id=iid, file_name=iid, width=W, height=H))
    for b in boxes:
        lab['annotations'].append(dict(lab['annotations'][0], id=next_ann, image_id=iid, bbox=b, area=b[2] * b[3]))
        next_ann += 1
    split.append(f'{name}.jpg'); kept += 1
json.dump(lab, open(lab_path, 'w'))
open('splits/roadanomaly_val.txt', 'w').write('\n'.join(split) + '\n')
print(f'duplicates of RA21 (removed): {len(dups)} | kept: {kept} | RA val now: {len(split)} images, {len(lab["annotations"])} boxes')
print('closest distances of kept images (should be well above 10):', sorted(d for d in dists if d > 10)[:8])
for a, b, d in dups[:5]:
    print(f'  duplicate example: {a} ~ {b} (distance {d})')
