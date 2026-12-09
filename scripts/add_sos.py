"""Add Street Obstacle Sequences (SOS) frames to the RoadObstacle21 validation split.
Every --step-th labeled frame per sequence; boxes from instance_ood restricted to semantic_ood == 254 (obstacle).
Images are copied as sos_<seq>_<frame>.jpg. Usage: $PY scripts/add_sos.py [--step 5]"""
import argparse, glob, json, os, shutil, numpy as np
from PIL import Image

DATA = os.environ['OVD_DATA']
SOS = f'{DATA}/sos/street_obstacle_sequences'
RO = f'{DATA}/smiyc/RoadObstacle21/images'
p = argparse.ArgumentParser(); p.add_argument('--step', type=int, default=5); a = p.parse_args()

lab_path = f'{DATA}/val_labels/roadobstacle_label.json'
lab = json.load(open(lab_path))
split = open('splits/roadobstacle_val.txt').read().split()
next_ann = max(x['id'] for x in lab['annotations']) + 1
added, boxes_total, checks = 0, 0, 0
for seq in sorted(os.listdir(f'{SOS}/semantic_ood')):
    frames = sorted(glob.glob(f'{SOS}/semantic_ood/{seq}/*_semantic_ood.png'))[::a.step]
    for f in frames:
        fr = os.path.basename(f).split('_')[0]
        sem = np.asarray(Image.open(f))
        inst = np.asarray(Image.open(f'{SOS}/instance_ood/{seq}/{fr}_instance_ood.png'))
        obst = sem == 254
        ids = [i for i in np.unique(inst[obst]) if i not in (0, 255)]
        if checks < 3:
            print(f'check {seq}/{fr}: obstacle pixels {int(obst.sum())}, instance pixels {int(sum((inst == i).sum() for i in ids))}, ids {ids}')
            checks += 1
        boxes = []
        for i in ids:
            ys, xs = np.nonzero(obst & (inst == i))
            if len(xs) >= 10:
                boxes.append([int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)])
        if not boxes:
            continue
        name = f'sos_{seq.split("_")[-1]}_{fr}'
        iid = name + '.png'
        if f'{name}.jpg' in split:
            continue
        shutil.copy(f'{SOS}/raw_data/{seq}/{fr}_raw_data.jpg', f'{RO}/{name}.jpg')
        H, W = sem.shape
        lab['images'].append(dict(lab['images'][0], id=iid, file_name=iid, width=W, height=H))
        for b in boxes:
            lab['annotations'].append(dict(lab['annotations'][0], id=next_ann, image_id=iid, bbox=b, area=b[2] * b[3]))
            next_ann += 1
        split.append(f'{name}.jpg'); added += 1; boxes_total += len(boxes)
json.dump(lab, open(lab_path, 'w'))
open('splits/roadobstacle_val.txt', 'w').write('\n'.join(split) + '\n')
print(f'added {added} SOS frames with {boxes_total} boxes | RO val now {len(split)} images, {len(lab["annotations"])} boxes')
