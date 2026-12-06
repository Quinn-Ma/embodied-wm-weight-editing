# source me: environment for the world-model experiments. Edit WM_WORK / WM_RES first.
export SPEX_WM="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WM_WORK=${WM_WORK:-$HOME/spex-wm}                 # scratch: cosmos repo + venv, HF cache, Bridge data, rollouts (~40 GB)
export WM_REPO=$WM_WORK/cosmos-predict2.5
export WM_RES=${WM_RES:-$SPEX_WM/../results/wm}
export WM_BRIDGE=$WM_WORK/data/opensource_robotdata/bridge
export HF_HOME=$WM_WORK/hf HF_HUB_CACHE=$WM_WORK/hf/hub
export UV_CACHE_DIR=$WM_WORK/uvcache UV_PYTHON_INSTALL_DIR=$WM_WORK/uvpython TMPDIR=$WM_WORK/tmp
mkdir -p $WM_WORK/{data,hf,uvcache,tmp,logs} $WM_RES
# HF token with the NVIDIA Open Model License accepted for nvidia/Cosmos-Predict2.5-2B: put it in a file, not in argv
[ -n "$HF_TOKEN_FILE" ] && [ -s "$HF_TOKEN_FILE" ] && export HF_TOKEN=$(cat "$HF_TOKEN_FILE")
pick_gpu() {  # GPU with the most free memory; set EXCLUDE_GPUS="2 3" to skip cards
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits |
    awk -F', ' -v ex=" ${EXCLUDE_GPUS} " 'index(ex, " "$1" ")==0' | sort -t, -k2 -nr | head -1 | cut -d, -f1
}
COSMOS_SNAP=$(ls -d $HF_HOME/hub/models--nvidia--Cosmos-Predict2.5-2B/snapshots/*/robot/action-cond 2>/dev/null | head -1 | xargs -r dirname | xargs -r dirname)
export COSMOS_SNAP
export WM_EMPTY_EMB=$COSMOS_SNAP/robot/action-cond/cr1_empty_string_text_embeddings.pt
# skip the 7B text encoder (prompts are empty) and the EMA copy (inference only)
export WM_EXP_OPTS="model.config.text_encoder_config.compute_online=False model.config.ema.enabled=False"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
