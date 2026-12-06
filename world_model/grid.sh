#!/bin/bash
# usage: grid.sh <grid.json> [gpu]   -- one wm_run.py worker on one GPU (most free memory if not given)
source "$(dirname "$0")/env.sh"
G=${2:-$(pick_gpu)}
export CUDA_VISIBLE_DEVICES=$G
echo "grid $1 on GPU $G $(date -u)"
cd $WM_REPO && .venv/bin/python $SPEX_WM/wm_run.py "$(realpath $1)"
