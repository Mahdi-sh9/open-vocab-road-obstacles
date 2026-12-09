#!/usr/bin/env bash
# 2x3 tiles vs 2x2 on the enlarged validation sets (RO 263, RA 38, FS 100), full method (road support + fusion w 0.95).
set -e
cd ~/open-vocab-road-obstacles && source scripts/env.sh
T="--tiles 2 3 --tile-edge-drop"
for ds in roadobstacle roadanomaly; do
  $PY scripts/run_detector.py --model gdino-tiny --prompt "objects." --threshold 0.02 $T --datasets $ds --run d27_gdino_$ds 2>&1 | grep -E "boxes|time"
  $PY scripts/run_detector.py --model yoloe-26s --prompt "objects." --threshold 0.001 --imgsz 1280 $T --datasets $ds --run d27_yoloe_$ds 2>&1 | grep -E "boxes|time"
  $PY scripts/road_rescore.py d27_gdino_$ds d27_gdino_${ds}_rb1 --mode b --beta 1 > /dev/null
  $PY scripts/road_rescore.py d27_yoloe_$ds d27_yoloe_${ds}_rb1 --mode b --beta 1 > /dev/null
  $PY scripts/fuse.py d27_gdino_${ds}_rb1 d27_yoloe_${ds}_rb1 d27_t23_$ds --w 0.95 > /dev/null
  $PY scripts/evaluate.py $OVD_DATA/runs/d27_t23_$ds $OVD_DATA/val_labels $ds > /dev/null
done
# Fishyscapes: reuse the Day 17 2x3 detector runs
$PY scripts/road_rescore.py d17_gdino_t23e d27_gdino_fs_rb1 --mode b --beta 1 > /dev/null
$PY scripts/road_rescore.py d17_yoloe26s_t23e d27_yoloe_fs_rb1 --mode b --beta 1 > /dev/null
$PY scripts/fuse.py d27_gdino_fs_rb1 d27_yoloe_fs_rb1 d27_t23_fs --w 0.95 > /dev/null
$PY scripts/evaluate.py $OVD_DATA/runs/d27_t23_fs $OVD_DATA/val_labels fishyscapes > /dev/null
$PY - << 'PYEOF'
import json, os
D = os.environ['OVD_DATA']
ap = lambda r, d: json.load(open(f'{D}/runs/{r}/scores.json'))[d]
rows = {'2x2 (v1)': ('d26ro_w0.95', 'd25ra_w0.95', 'd25_w0.95'), '2x3': ('d27_t23_roadobstacle', 'd27_t23_roadanomaly', 'd27_t23_fs')}
print(f'{"tiles":9s} {"RO(263)":>8s} {"RA(38)":>7s} {"FS":>6s} {"FS AP_S":>8s} {"weighted":>9s}')
for k, (ro, ra, fs) in rows.items():
    a, r, f = ap(ro, 'roadobstacle')['AP'], ap(ra, 'roadanomaly')['AP'], ap(fs, 'fishyscapes')
    print(f'{k:9s} {a:8.1f} {r:7.1f} {f["AP"]:6.1f} {f["AP_S"]:8.1f} {0.52 * a + 0.35 * f["AP"] + 0.13 * r:9.1f}')
PYEOF
