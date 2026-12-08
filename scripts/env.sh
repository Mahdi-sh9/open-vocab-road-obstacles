# Run in every new terminal:  source scripts/env.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1                          # the Tesla T4
export OVD_DATA=/scratch/$USER/oodis
export OVD_ENV=/scratch/$USER/envs/ovd
export HF_HOME=/scratch/$USER/cache/huggingface        # model downloads, not in home
export PY=$OVD_ENV/bin/python
export RF_PY=/scratch/$USER/envs/rfdetr/bin/python   # RF-DETR has its own env
export RBA_PY=/scratch/$USER/envs/rba/bin/python   # RbA has its own env
export RBA_DIR=/scratch/$USER/RbA
