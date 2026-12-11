#!/usr/bin/env bash
# SAM ViT-H box refinement on the enlarged validation sets, then the mean+0.5 px and SAM+1 px variants.
set -e
cd ~/open-vocab-road-obstacles && source scripts/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for set in "ro d26ro_w0.95 roadobstacle" "ra d25ra_w0.95 roadanomaly" "fs d25_w0.95 fishyscapes"; do
  set -- $set
  $PY scripts/refine_sam.py $2 d30_${1}_samh --hub facebook/sam-vit-huge --batch 2 --topk 30
  $PY scripts/box_adjust.py d30_${1}_samh_k1 --mode pad --run d30_${1}_samh --k 1
  $PY scripts/box_adjust.py d30_${1}_mean_k05 --mode mean --old $2 --sam d30_${1}_samh --k 0.5
  for v in samh samh_k1 mean_k05; do $PY scripts/evaluate.py $OVD_DATA/runs/d30_${1}_$v $OVD_DATA/val_labels $3 > /dev/null; done
done
$PY - << 'PYEOF'
import json, os
D = os.environ['OVD_DATA']
g = lambda r, d: json.load(open(f'{D}/runs/{r}/scores.json'))[d]['AP']
rows = [('v1', 'd26ro_w0.95', 'd25ra_w0.95', 'd25_w0.95'), ('B mean_k05', 'd29_ro_mean_k05', 'd29_ra_mean_k05', 'd29_fs_mean_k05')]
rows += [(f'H {v}', f'd30_ro_{v}', f'd30_ra_{v}', f'd30_fs_{v}') for v in ['samh', 'samh_k1', 'mean_k05']]
print(f'{"variant":12s} {"RO":>6s} {"RA":>6s} {"FS":>6s} {"weighted":>9s}')
for name, ro, ra, fs in rows:
    o, r, f = g(ro, 'roadobstacle'), g(ra, 'roadanomaly'), g(fs, 'fishyscapes')
    print(f'{name:12s} {o:6.1f} {r:6.1f} {f:6.1f} {0.52 * o + 0.35 * f + 0.13 * r:9.1f}')
PYEOF
echo "done $(date)"
