#!/usr/bin/env bash
# Version 3 on the test set: SAM ViT-H refinement of v1 (test_final), mean with old box + 0.5 px, then submission.
set -e
cd ~/open-vocab-road-obstacles && source scripts/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "start $(date) commit $(git rev-parse --short HEAD)"
$PY scripts/refine_sam.py test_final test_samh --hub facebook/sam-vit-huge --batch 2 --topk 30
$PY scripts/box_adjust.py test_final_v3 --mode mean --old test_final --sam test_samh --k 0.5
EXPECTED=~/tools/anomaly-benchmark-suite/assets/expected_files.txt
$PY scripts/make_submission.py test_final_v3 $EXPECTED
$PY ~/tools/anomaly-benchmark-suite/verify_submission.py $OVD_DATA/runs/test_final_v3/submission.zip --task detection --expected_files $EXPECTED
cp $OVD_DATA/runs/test_final_v3/submission.zip /scratch/$USER/submission_test_v3.zip
echo "done $(date)"
