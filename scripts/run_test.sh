#!/usr/bin/env bash
# Frozen method (tag freeze-v1) on the test split. Start in the background:
#   nohup bash scripts/run_test.sh > $OVD_DATA/test_log.txt 2>&1 &
set -e
cd ~/open-vocab-road-obstacles && source scripts/env.sh
echo "start $(date)  commit $(git rev-parse --short HEAD)"
$PY scripts/road_maps.py --split test
$PY scripts/run_detector.py --model yoloe-26s --prompt "objects." --threshold 0.001 --imgsz 1280 --tiles 2 2 --tile-edge-drop --split test --run test_yoloe26s
$PY scripts/run_detector.py --model gdino-tiny --prompt "objects." --threshold 0.02 --tiles 2 2 --tile-edge-drop --split test --run test_gdino
$PY scripts/road_rescore.py test_gdino test_gdino_rb1 --mode b --beta 1
$PY scripts/road_rescore.py test_yoloe26s test_yoloe26s_rb1 --mode b --beta 1
$PY scripts/fuse.py test_gdino_rb1 test_yoloe26s_rb1 test_final --w 0.95
echo "done $(date)"
