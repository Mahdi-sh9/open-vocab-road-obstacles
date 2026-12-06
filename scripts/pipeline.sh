#!/usr/bin/env bash
# Current method on top of two detector runs: known removal (soft) -> ego star -> fusion (w 0.9).
# Usage: bash scripts/pipeline.sh GDINO_RUN YOLOE_RUN OUT_PREFIX
set -e
G=$1; Y=$2; O=$3; EGO=0.52,0.77,0.63,0.88
$PY scripts/filter_known.py $G ${O}_g_ks --mode soft --measure cover > /dev/null
$PY scripts/filter_geom.py ${O}_g_ks ${O}_g_final --ego $EGO > /dev/null
$PY scripts/filter_geom.py $Y ${O}_y_final --ego $EGO > /dev/null
$PY scripts/fuse.py ${O}_g_final ${O}_y_final ${O}_fused --w 0.9 > /dev/null
for r in ${O}_g_final ${O}_fused; do $PY scripts/evaluate.py $OVD_DATA/runs/$r $OVD_DATA/val_labels > /dev/null; done
$PY scripts/table.py ${O}_g_final ${O}_fused
