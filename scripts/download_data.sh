#!/usr/bin/env bash
# Downloads RoadAnomaly21 + RoadObstacle21 (OoDIS) into $OVD_DATA (default: /scratch/$USER/oodis).
set -e
DATA=${OVD_DATA:-/scratch/$USER/oodis}
PY=${OVD_ENV:-/scratch/$USER/envs/ovd}/bin/python
mkdir -p "$DATA"
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('kumuji/roadanomaly21_roadobstacle21', repo_type='dataset', local_dir='$DATA/smiyc')"
echo "Data in $DATA/smiyc"
