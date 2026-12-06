#!/bin/bash
# clone cosmos-predict2.5, build its uv env (+ lpips, scikit-image), patch it, download checkpoints
set -e
source "$(dirname "$0")/env.sh"
cd $WM_WORK
[ -d cosmos-predict2.5 ] || GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/nvidia-cosmos/cosmos-predict2.5.git
cd cosmos-predict2.5
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
EXTRA=cu128; [ "$DRV" -ge 580 ] && EXTRA=cu130
uv sync --python 3.10 --extra $EXTRA
uv pip install --python .venv/bin/python lpips scikit-image
.venv/bin/python $SPEX_WM/patch_cosmos.py $WM_REPO
bash $SPEX_WM/ckpt.sh
