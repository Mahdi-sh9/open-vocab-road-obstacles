"""Remove (hard) or down-weight (soft) candidate boxes that overlap known objects.
Usage: $PY scripts/filter_known.py IN_RUN OUT_RUN --mode soft --measure cover
measure cover = fraction of the candidate box covered by a known box (removes small objects in front of cars)
measure iou   = intersection over union (only boxes of similar size and place as a known object)"""
import argparse, json, os

DATA = os.environ['OVD_DATA']
DATASETS = ['roadobstacle', 'roadanomaly', 'fishyscapes']


def overlap(c, k, measure):
    x1, y1, x2, y2 = c[0], c[1], c[0] + c[2], c[1] + c[3]
    w = max(0, min(x2, k[2]) - max(x1, k[0]))
    h = max(0, min(y2, k[3]) - max(y1, k[1]))
    inter, area_c = w * h, c[2] * c[3]
    if measure == 'cover':
        return inter / (area_c + 1e-9)
    return inter / (area_c + (k[2] - k[0]) * (k[3] - k[1]) - inter + 1e-9)


p = argparse.ArgumentParser()
p.add_argument('in_run'); p.add_argument('out_run')
p.add_argument('--mode', default='soft', choices=['hard', 'soft'])
p.add_argument('--measure', default='cover', choices=['cover', 'iou'])
p.add_argument('--overlap', type=float, default=0.5, help='hard mode: remove if overlap >= this')
p.add_argument('--kconf', type=float, default=0.5, help='minimum score of a known box')
a = p.parse_args()

cfg = json.load(open(f'{DATA}/runs/{a.in_run}/config.json'))
cfg.update(filter_from=a.in_run, filter_mode=a.mode, filter_measure=a.measure,
           filter_overlap=a.overlap, filter_kconf=a.kconf)
out_dir = f'{DATA}/runs/{a.out_run}'
os.makedirs(out_dir, exist_ok=True)
json.dump(cfg, open(f'{out_dir}/config.json', 'w'), indent=1)

for d in DATASETS:
    src = f'{DATA}/runs/{a.in_run}/{d}.json'
    if not os.path.exists(src):
        continue
    known = json.load(open(f'{DATA}/known/{d}_{cfg["split"]}.json'))
    preds, out = json.load(open(src)), []
    for q in preds:
        kb = [k for k in known.get(q['image_id'], []) if k[4] >= a.kconf]
        m = max((overlap(q['bbox'], k, a.measure) for k in kb), default=0.0)
        if a.mode == 'hard':
            if m < a.overlap:
                out.append(q)
        else:
            q = dict(q, score=round(q['score'] * (1 - m), 6))
            if q['score'] > 0:
                out.append(q)
    json.dump(out, open(f'{out_dir}/{d}.json', 'w'))
    print(f'{d}: {len(preds)} -> {len(out)} boxes')
