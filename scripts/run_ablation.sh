#!/bin/bash
# Variable-ablation study: re-run direct prediction on the balanced sample with
# the chief complaint REMOVED (only gender + vital signs), to quantify the
# predictive signal contributed by the free-text chief complaint. Compared
# against the full-variable direct results (results_final/).
set -u
cd "$HOME/MedicalExplAIner"
REPO="$HOME/MedicalExplAIner"; VENV="$REPO/.venv/bin/python"; DATA="$REPO/data_sample"
IMG="vllm/vllm-openai:latest"; LOG="$REPO/results_ablation/run.log"
mkdir -p "$REPO/results_ablation"
VARS="gender temperature heartrate resprate o2sat sbp dbp"  # NO chiefcomplaint

# model_id | ctx | concurrency  (representative: mid fp16 + AWQ + large AWQ)
MODELS=(
  "Qwen/Qwen3.5-9B|8192|32"
  "cyankiwi/gemma-4-12B-it-qat-AWQ-INT4|8192|24"
  "QuantTrio/Qwen3.6-27B-AWQ|8192|24"
)
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

serve() {
  docker rm -f vllm >/dev/null 2>&1
  docker run -d --name vllm --gpus all --ipc=host -e CUDA_VISIBLE_DEVICES=0 \
    -p 8000:8000 -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    "$IMG" --model "$1" --max-model-len "$2" --max-logprobs 20 \
    --gpu-memory-utilization 0.95 --limit-mm-per-prompt '{"image":0,"video":0}' \
    --enforce-eager >/dev/null 2>&1
}
wait_ready() {
  for i in $(seq 1 240); do
    curl -s http://localhost:8000/v1/models 2>/dev/null | grep -q "$1" && return 0
    docker ps --filter name=vllm --filter status=running -q | grep -q . || return 1
    sleep 5
  done; return 1
}

log "=== ablation (no chief complaint): ${#MODELS[@]} models ==="
for entry in "${MODELS[@]}"; do
  IFS='|' read -r id ctx conc <<< "$entry"
  log ">>> $id"
  serve "$id" "$ctx"
  if ! wait_ready "$id"; then
    log "!! $id failed"; docker logs vllm 2>&1 | tail -15 | tee -a "$LOG"; docker rm -f vllm >/dev/null 2>&1; continue
  fi
  log "    up; direct (vitals+demo only)"
  # shellcheck disable=SC2086
  VLLM_BASE_URL=http://localhost:8000/v1 "$VENV" -m medicalexplainer \
    --models "$id" --backend vllm --data-dir "$DATA" --concurrency "$conc" --no-think \
    --variables $VARS >>"$LOG" 2>&1
  log "    done $id"; docker rm -f vllm >/dev/null 2>&1
done
log "=== ablation complete ==="
