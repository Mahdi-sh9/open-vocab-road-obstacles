"""Geometric filters: drop boxes on the ego car and boxes that are too large.
Usage: $PY scripts/filter_geom.py IN_RUN OUT_RUN [--max-area 0.1] [--ego x1,y1,x2,y2 --ego-datasets fishyscapes]
--max-area: remove boxes larger than this fraction of the image.
--ego: region in relative image coordinates (0-1); boxes whose centre lies inside it are removed.
       Camera-specific, so it is only applied to the datasets in --ego-datasets."""
import argparse, json, os
from PIL import Image

DATA = os.environ['OVD_DATA']
IMAGE_DIRS = {'roadobstacle': 'smiyc/RoadObstacle21/images',
              'roadanomaly': 'smiyc/RoadAnomaly21/images',
              'fishyscapes': 'fishyscapes'}

p = argparse.ArgumentParser()
p.add_argument('in_run'); p.add_argument('out_run')
p.add_argument('--max-area', type=float, default=1.0)
p.add_argument('--ego', default=None)
p.add_argument('--ego-datasets', nargs='+', default=['fishyscapes'])
a = p.parse_args()
ego = [float(v) for v in a.ego.split(',')] if a.ego else None

cfg = json.load(open(f'{DATA}/runs/{a.in_run}/config.json'))
cfg.update(geom_from=a.in_run, geom_max_area=a.max_area, geom_ego=a.ego, geom_ego_datasets=a.ego_datasets)
out_dir = f'{DATA}/runs/{a.out_run}'
os.makedirs(out_dir, exist_ok=True)
json.dump(cfg, open(f'{out_dir}/config.json', 'w'), indent=1)

for d in IMAGE_DIRS:
    src = f'{DATA}/runs/{a.in_run}/{d}.json'
    if not os.path.exists(src):
        continue
    entries = open(f'splits/{d}_{cfg["split"]}.txt').read().split()
    size = {}
    for e in entries:
        name = os.path.basename(e)
        iid = name if d == 'fishyscapes' else os.path.splitext(name)[0] + '.png'
        size[iid] = Image.open(f'{DATA}/{IMAGE_DIRS[d]}/{e}').size
    preds, out = json.load(open(src)), []
    for q in preds:
        W, H = size[q['image_id']]
        x, y, w, h = q['bbox']
        if w * h / (W * H) > a.max_area:
            continue
        if ego and d in a.ego_datasets:
            cx, cy = (x + w / 2) / W, (y + h / 2) / H
            if ego[0] <= cx <= ego[2] and ego[1] <= cy <= ego[3]:
                continue
        out.append(q)
    json.dump(out, open(f'{out_dir}/{d}.json', 'w'))
    print(f'{d}: {len(preds)} -> {len(out)} boxes')
