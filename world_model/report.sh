#!/bin/bash
# spectrum / norm report of the update theta1 - theta0 for the three candidate parents
source "$(dirname "$0")/env.sh"
AC=$COSMOS_SNAP/robot/action-cond/38c6c645-7d41-4560-8eeb-6f4ddc0e6574_ema_bf16.pt
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$(pick_gpu)}
for p in $WM_WORK/wexp/parents/308eb96c_net_ema_bf16.pt $COSMOS_SNAP/base/pre-trained/d20b7120-df3e-4911-919d-db6e08bad31c_ema_bf16.pt; do
  echo "== $p -> action-cond"
  $WM_REPO/.venv/bin/python $SPEX_WM/wm_edit.py --report --theta0 $p --theta1 $AC --report_json $WM_RES/spectrum_$(basename $p .pt).json
done
