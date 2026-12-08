#!/usr/bin/env bash
# Frozen method + variants on the enlarged RoadAnomaly validation set (RA21 val + 28 Road Anomaly 2019 images).
set -e
cd ~/open-vocab-road-obstacles && source scripts/env.sh
D="--datasets roadanomaly"
$PY scripts/road_maps.py --split val
$RBA_PY scripts/rba_maps.py --split val 2>&1 | grep "maps,"
$PY scripts/run_detector.py --model gdino-tiny --prompt "foreground objects." --threshold 0.02 $D --run d24_paper 2>&1 | grep -E "boxes|time"
$PY scripts/run_detector.py --model gdino-tiny --prompt "objects." --threshold 0.02 --tiles 2 2 --tile-edge-drop $D --run d24_gdino 2>&1 | grep -E "boxes|time"
$PY scripts/run_detector.py --model yoloe-26s --prompt "objects." --threshold 0.001 --imgsz 1280 --tiles 2 2 --tile-edge-drop $D --run d24_yoloe 2>&1 | grep -E "boxes|time"
$PY scripts/road_rescore.py d24_gdino d24_gdino_rb1 --mode b --beta 1 > /dev/null
$PY scripts/road_rescore.py d24_yoloe d24_yoloe_rb1 --mode b --beta 1 > /dev/null
$PY scripts/fuse.py d24_gdino_rb1 d24_yoloe_rb1 d24_method --w 0.95 > /dev/null
for r in d24_gdino_rb1 d24_yoloe_rb1; do $PY scripts/rba_box.py $r --stat frac > /dev/null; done
$PY scripts/rba_rescore.py d24_gdino_rb1 d24_gdino_rba --stat frac --b 0.5 --raw
$PY scripts/rba_rescore.py d24_yoloe_rb1 d24_yoloe_rba --stat frac --b 0.5 --raw
$PY scripts/fuse.py d24_gdino_rba d24_yoloe_rba d24_method_rba --w 0.95 > /dev/null
for r in d24_paper d24_gdino d24_gdino_rb1 d24_method d24_gdino_rba d24_method_rba; do
  $PY scripts/evaluate.py $OVD_DATA/runs/$r $OVD_DATA/val_labels roadanomaly > /dev/null
done
$PY scripts/table.py d24_paper d24_gdino d24_gdino_rb1 d24_method d24_gdino_rba d24_method_rba
