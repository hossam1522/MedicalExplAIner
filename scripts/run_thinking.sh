#!/bin/bash
# ---------------------------------------------------------------------------
# Controlled thinking-mode ablation (paired on/off, per model).
#
# For each model, serve ONCE and evaluate BOTH modes on the SAME cases:
#   --think (default)  vs  --no-think
# This isolates the effect of chain-of-thought reasoning *within* each model
# (a fair comparison the main experiment lacked). Prediction = argmax of the
# per-class logprobs; do NOT use the CSV `predicted_acuity` column for
# reasoning traces (its text parser grabs a spurious early digit).
#
# Bare vLLM (no Docker) on RTX 6000 Ada (48 GB, sm_89). Four environment
# blockers each surface as a silent "init hang"; the exports below fix them:
#   1. No system C compiler -> Triton can't JIT its CUDA kernels and hangs on
#      the first forward. Install gcc via micromamba and point CC/CXX at it:
#        micromamba create -p ~/mmroot/envs/cc -c conda-forge gcc gxx
#   2. HF Xet transfer is broken on some hosts (~2 KB/s vs ~10 MB/s plain
#      HTTPS) -> weight download stalls forever. HF_HUB_DISABLE_XET=1.
#   3. No nvcc / CUDA toolkit -> flashinfer JIT fails. Disable it and use
#      FlashAttention: VLLM_ATTENTION_BACKEND=FLASH_ATTN + no flashinfer sampler.
#   4. NCCL inits over the node TCP IP even at world_size=1 -> bind to loopback.
# Debug hangs with PYTHONFAULTHANDLER=1 then `kill -ABRT <EngineCore pid>`
# (py-spy needs ptrace, usually denied on shared clusters).
# ---------------------------------------------------------------------------
set -u
REPO="$HOME/MedicalExplAIner"; VENV="$REPO/.venv/bin"; DATA="$REPO/data_sample"
RES="$REPO/results_thinking"; mkdir -p "$RES"; LOG="$RES/run.log"
LIMIT="${LIMIT:-400}"          # cases per mode; n>=~400 for per-model QWK CIs
GPU="${GPU:-2}"; PORT="${PORT:-8000}"
CC_ENV="$HOME/mmroot/envs/cc/bin"

export CC="$CC_ENV/cc" CXX="$CC_ENV/g++" PATH="$CC_ENV:$PATH"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" VLLM_USE_V1=1
export VLLM_HOST_IP=127.0.0.1 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_CUMEM_ENABLE=0
export HF_HUB_DISABLE_XET=1 HF_XET_DISABLE=1 HF_HUB_DOWNLOAD_TIMEOUT=30
export VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONFAULTHANDLER=1

# model_id | mm-limit (none = text-only; multimodal models need their keys or
# vLLM profiling can OOM). Qwen VL: image,video ; Gemma: image,audio.
QV='{"image":0,"video":0}'; QG='{"image":0,"audio":0}'
MODELS=(
  "Qwen/Qwen3.5-4B|$QV"
  "Qwen/Qwen3.5-9B|$QV"
  "QuantTrio/Qwen3.6-27B-AWQ|$QV"
  "QuantTrio/Qwen3.6-35B-A3B-AWQ|$QV"
  "google/gemma-4-E4B-it|$QG"
  "cyankiwi/gemma-4-12B-it-qat-AWQ-INT4|$QG"
  "QuantTrio/gemma-4-31B-it-AWQ|$QG"
  "casperhansen/deepseek-r1-distill-qwen-14b-awq|none"
  "casperhansen/deepseek-r1-distill-qwen-32b-awq|none"
)
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
lim=""; [ "$LIMIT" != all ] && lim="--limit $LIMIT"

serve(){ # $1=model $2=mm
  pkill -9 -f "[V]LLM::EngineCore" 2>/dev/null; pkill -9 -f "[v]llm serve" 2>/dev/null; sleep 3
  local args=(--port "$PORT" --enforce-eager --max-model-len 16384 --gpu-memory-utilization 0.90 --max-logprobs 20)
  [ "$2" != none ] && args+=(--limit-mm-per-prompt "$2")
  HF_HUB_DISABLE_XET=1 "$VENV/hf" download "$1" >/dev/null 2>&1   # ensure cached (plain HTTPS)
  "$VENV/vllm" serve "$1" "${args[@]}" >"$RES/serve.log" 2>&1 &
  SP=$!
}
wait_ready(){ for i in $(seq 1 300); do
  curl -s "http://localhost:$PORT/v1/models" 2>/dev/null | grep -qF "$1" && return 0
  kill -0 "$SP" 2>/dev/null || return 1; sleep 4; done; return 1; }
evalmode(){ # $1=model $2=on|off
  local tf=""; [ "$2" = off ] && tf="--no-think"
  local out="$RES/$(echo "$1"|tr '/' '_')__think-$2.csv"
  VLLM_BASE_URL="http://localhost:$PORT/v1" "$VENV/python" -m medicalexplainer \
    --models "$1" --backend vllm --data-dir "$DATA" --concurrency 16 $lim $tf >>"$LOG" 2>&1
  cp "$(ls -t "$REPO"/results/*.csv|head -1)" "$out" && log "  saved $out"
}

log "=== paired thinking ablation (${#MODELS[@]} models, LIMIT=$LIMIT) ==="
for e in "${MODELS[@]}"; do
  IFS='|' read -r id mm <<< "$e"; log ">>> $id"
  serve "$id" "$mm"
  wait_ready "$id" || { log "  !! failed to start; skip"; tail -20 "$RES/serve.log"|tee -a "$LOG"; continue; }
  evalmode "$id" on; evalmode "$id" off
  kill -9 "$SP" 2>/dev/null; pkill -9 -f "[V]LLM::EngineCore" 2>/dev/null
done
log "=== done. analyse with: .venv/bin/python scripts/analyze_thinking.py ==="
