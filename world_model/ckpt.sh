#!/bin/bash
# download theta1 (robot/action-cond), the empty-prompt embedding, the tokenizer, and the parent training checkpoint,
# then extract the parent's EMA weights as a bf16 net.* state dict ($WM_WORK/wexp/parents/308eb96c_net_ema_bf16.pt)
set -e
source "$(dirname "$0")/env.sh"
cd $WM_REPO
.venv/bin/python - <<'PY'
import os
from huggingface_hub import hf_hub_download
R = "nvidia/Cosmos-Predict2.5-2B"
for f, rev in [("robot/action-cond/cr1_empty_string_text_embeddings.pt", None), ("tokenizer.pth", None),
               ("robot/action-cond/38c6c645-7d41-4560-8eeb-6f4ddc0e6574_ema_bf16.pt", None),
               ("base/pre-trained/d20b7120-df3e-4911-919d-db6e08bad31c_ema_bf16.pt", None),
               ("base/post-trained/81edfebe-bd6a-4039-8c1d-737df1a790bf_ema_bf16.pt", None),
               ("base/pre-trained/308eb96c-c4c0-4a06-9cc1-103a43beff28/model.pt", "f176dc95b4a70f53ce01c4b302851595e7322b00")]:
    p = hf_hub_download(R, f, revision=rev)
    print("OK", f, os.path.getsize(p) // 2**20, "MB", flush=True)
PY
.venv/bin/python $SPEX_WM/wm_parent.py
