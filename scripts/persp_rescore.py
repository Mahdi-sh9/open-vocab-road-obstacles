"""E4 re-scoring: factor 1 if 0.03 <= r <= 1.0; r/0.03 below, 1/r above (never below fmin); above horizon: fmin.
Boxes without a horizon keep their score. Usage: $PY scripts/persp_rescore.py RUN OUT_RUN --fmin 0.1"""
import argparse, json, os
DATA = os.environ['OVD_DATA']
p = argparse.ArgumentParser()
p.add_argument('run'); p.add_argument('out_run')
p.add_argument('--fmin', type=float, default=0.1)
p.add_argument('--lo', type=float, default=0.03); p.add_argument('--hi', type=float, default=1.0)
a = p.parse_args()
cfg = json.load(open(f'{DATA}/runs/{a.run}/config.json'))
cfg.update(persp_from=a.run, persp_fmin=a.fmin, persp_lo=a.lo, persp_hi=a.hi)
out_dir = f'{DATA}/runs/{a.out_run}'; os.makedirs(out_dir, exist_ok=True)
json.dump(cfg, open(f'{out_dir}/config.json', 'w'), indent=1)
for d in ['roadobstacle', 'roadanomaly', 'fishyscapes']:
    src = f'{DATA}/runs/{a.run}/{d}.json'
    if not os.path.exists(src):
        continue
    out = []
    for q, r in zip(json.load(open(src)), json.load(open(f'{DATA}/persp/{a.run}/{d}.json'))):
        if r is None:
            f = 1.0
        elif r < 0:
            f = a.fmin
        elif r < a.lo:
            f = max(a.fmin, r / a.lo)
        elif r > a.hi:
            f = max(a.fmin, a.hi / r)
        else:
            f = 1.0
        out.append(dict(q, score=round(q['score'] * f, 6)))
    json.dump(out, open(f'{out_dir}/{d}.json', 'w'))
