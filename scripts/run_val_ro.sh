#!/usr/bin/env bash
# Method variants on the enlarged RoadObstacle validation set (RO21 val + 233 SOS frames).
set -e
cd ~/open-vocab-road-obstacles && source scripts/env.sh
D="--datasets roadobstacle"
$PY scripts/road_maps.py --split val
$PY scripts/run_detector.py --model gdino-tiny --prompt "foreground objects." --threshold 0.02 $D --run d26_paper 2>&1 | grep -E "boxes|time"
$PY scripts/run_detector.py --model gdino-tiny --prompt "objects." --threshold 0.02 --tiles 2 2 --tile-edge-drop $D --run d26_gdino 2>&1 | grep -E "boxes|time"
$PY scripts/run_detector.py --model yoloe-26s --prompt "objects." --threshold 0.001 --imgsz 1280 --tiles 2 2 --tile-edge-drop $D --run d26_yoloe 2>&1 | grep -E "boxes|time"
$PY scripts/road_rescore.py d26_gdino d26_gdino_rb1 --mode b --beta 1 > /dev/null
$PY scripts/road_rescore.py d26_yoloe d26_yoloe_rb1 --mode b --beta 1 > /dev/null
for r in d26_paper d26_gdino_rb1; do $PY scripts/evaluate.py $OVD_DATA/runs/$r $OVD_DATA/val_labels roadobstacle > /dev/null; done
for w in 0.95 0.97 0.99 1.0; do
  $PY scripts/fuse.py d26_gdino_rb1 d26_yoloe_rb1 d26ro_w$w --w $w > /dev/null
  $PY scripts/evaluate.py $OVD_DATA/runs/d26ro_w$w $OVD_DATA/val_labels roadobstacle > /dev/null
done
$PY - << 'PYEOF'
import json, os
D = os.environ['OVD_DATA']
ro = lambda r: json.load(open(f'{D}/runs/{r}/scores.json'))['roadobstacle']['AP']
print(f'RO(263): paper setup {ro("d26_paper"):.1f} | GDINO tiles + road {ro("d26_gdino_rb1"):.1f}')
print(f'{"w":>5s} {"RO(263)":>8s} {"RA(38)":>7s} {"FS":>6s} {"0.52RO+0.35FS+0.13RA":>22s}')
for w in ['0.95', '0.97', '0.99', '1.0']:
    a = ro(f'd26ro_w{w}')
    r = json.load(open(f'{D}/runs/d25ra_w{w}/scores.json'))['roadanomaly']['AP']
    f = json.load(open(f'{D}/runs/d25_w{w}/scores.json'))['fishyscapes']['AP']
    print(f'{w:>5s} {a:8.1f} {r:7.1f} {f:6.1f} {0.52 * a + 0.35 * f + 0.13 * r:22.1f}')
PYEOF
