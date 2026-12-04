"""Remove (hard) or down-weight (soft) candidate boxes covered by known objects.
Usage: $PY scripts/filter_known.py IN_RUN OUT_RUN --mode hard --overlap 0.5 --kconf 0.5
overlap = fraction of the candidate box covered by a known box."""
import argparse, json, os

DATA = os.environ['OVD_DATA']
DATASETS = ['roadobstacle', 'roadanomaly', 'fishyscapes']


def covered(c, k):
    x1, y1, x2, y2 = c[0], c[1], c[0] + c[2], c[1] + c[3]
    w = max(0, min(x2, k[2]) - max(x1, k[0]))
    h = max(0, min(y2, k[3]) - max(y1, k[1]))
    return w * h / (c[2] * c[3] + 1e-9)


p = argparse.ArgumentParser()
p.add_argument('in_run'); p.add_argument('out_run')
p.add_argument('--mode', default='hard', choices=['hard', 'soft'])
p.add_argument('--overlap', type=float, default=0.5, help='hard mode: remove if covered >= this')
p.add_argument('--kconf', type=float, default=0.5, help='minimum score of a known box')
a = p.parse_args()

cfg = json.load(open(f'{DATA}/runs/{a.in_run}/config.json'))
cfg.update(filter_from=a.in_run, filter_mode=a.mode, filter_overlap=a.overlap, filter_kconf=a.kconf)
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
        m = max((covered(q['bbox'], k) for k in kb), default=0.0)
        if a.mode == 'hard':
            if m < a.overlap:
                out.append(q)
        else:
            q = dict(q, score=round(q['score'] * (1 - m), 6))
            if q['score'] > 0:
                out.append(q)
    json.dump(out, open(f'{out_dir}/{d}.json', 'w'))
    print(f'{d}: {len(preds)} -> {len(out)} boxes')
