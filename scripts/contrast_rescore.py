"""Re-score with the E2 contrast: score * (0.05 + percentile(contrast))^b.
Boxes without road context get percentile 0.5. Usage: $PY scripts/contrast_rescore.py RUN OUT_RUN --b 1"""
import argparse, json, os, numpy as np
DATA = os.environ['OVD_DATA']
p = argparse.ArgumentParser()
p.add_argument('run'); p.add_argument('out_run'); p.add_argument('--b', type=float, default=1.0)
a = p.parse_args()
cfg = json.load(open(f'{DATA}/runs/{a.run}/config.json'))
cfg.update(contrast_from=a.run, contrast_b=a.b)
out_dir = f'{DATA}/runs/{a.out_run}'; os.makedirs(out_dir, exist_ok=True)
json.dump(cfg, open(f'{out_dir}/config.json', 'w'), indent=1)
for d in ['roadobstacle', 'roadanomaly', 'fishyscapes']:
    src = f'{DATA}/runs/{a.run}/{d}.json'
    if not os.path.exists(src):
        continue
    preds, c = json.load(open(src)), json.load(open(f'{DATA}/contrast/{a.run}/{d}.json'))
    ref = np.sort([v for v in c if v is not None])
    out = []
    for q, v in zip(preds, c):
        pct = 0.5 if v is None or len(ref) == 0 else np.searchsorted(ref, v) / len(ref)
        out.append(dict(q, score=round(q['score'] * (0.05 + pct) ** a.b, 6)))
    json.dump(out, open(f'{out_dir}/{d}.json', 'w'))
