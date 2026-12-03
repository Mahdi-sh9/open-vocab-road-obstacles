#!/usr/bin/env bash
# Creates this project's Python environment (default: /scratch/$USER/envs/ovd).
set -e
ENV=${OVD_ENV:-/scratch/$USER/envs/ovd}
export MAMBA_ROOT_PREFIX=${MAMBA_ROOT_PREFIX:-/scratch/$USER/mamba}
~/bin/micromamba create -y -p "$ENV" -c conda-forge python=3.11 pip
"$ENV/bin/pip" install --no-cache-dir huggingface_hub pillow "numpy<2" scipy pycocotools==2.0.7
echo "Environment ready: $ENV"
"$ENV/bin/pip" install --no-cache-dir ultralytics "numpy<2"
