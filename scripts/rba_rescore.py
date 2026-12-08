"""Re-score with the RbA box value: score * (0.05 + percentile within the dataset)^b.
Usage: $PY scripts/rba_rescore.py RUN OUT_RUN --stat frac --b 1"""
import argparse, json, os, numpy as np
DATA = os.environ['OVD_DATA']
p = argparse.ArgumentParser(); p.add_argument('run'); p.add_argument('out_run')
p.add_argument('--stat', default='frac'); p.add_argument('--b', type=float, default=1.0)
p.add_argument('--raw', action='store_true', help='use the frac value directly instead of its percentile')
a = p.parse_args()
cfg = json.load(open(f'{DATA}/runs/{a.run}/config.json')); cfg.update(rba_from=a.run, rba_stat=a.stat, rba_b=a.b)
out_dir = f'{DATA}/runs/{a.out_run}'; os.makedirs(out_dir, exist_ok=True)
json.dump(cfg, open(f'{out_dir}/config.json', 'w'), indent=1)
for d in ['roadobstacle', 'roadanomaly', 'fishyscapes']:
    if not os.path.exists(f'{DATA}/runs/{a.run}/{d}.json'):
        continue
    preds, v = json.load(open(f'{DATA}/runs/{a.run}/{d}.json')), json.load(open(f'{DATA}/rbabox/{a.run}_{a.stat}/{d}.json'))
    ref = np.sort(v)
    pct = (np.searchsorted(ref, v, 'left') + np.searchsorted(ref, v, 'right')) / (2 * len(ref))   # ties share a rank
    if a.raw:
        pct = np.array(v)
    out = [dict(q, score=round(q['score'] * (0.05 + float(t)) ** a.b, 6)) for q, t in zip(preds, pct)]
    json.dump(out, open(f'{out_dir}/{d}.json', 'w'))
