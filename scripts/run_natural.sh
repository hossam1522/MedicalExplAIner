#!/bin/bash
# Natural-prevalence run: the top-3 models on the realistic-distribution sample,
# both strategies. Single-GPU AWQ, vision disabled, per-model context.
set -u
cd "$HOME/MedicalExplAIner"
REPO="$HOME/MedicalExplAIner"; VENV="$REPO/.venv/bin/python"; DATA="$REPO/data_natural"
IMG="vllm/vllm-openai:latest"; LOG="$REPO/results_natural/run.log"
mkdir -p "$REPO/results_natural"

# model_id | ctx | concurrency
MODELS=(
  "QuantTrio/Qwen3.6-27B-AWQ|8192|24"
  "QuantTrio/gemma-4-31B-it-AWQ|2048|8"
  "QuantTrio/Qwen3.6-35B-A3B-AWQ|2048|8"
)
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

serve() {
  docker rm -f vllm >/dev/null 2>&1
  docker run -d --name vllm --gpus all --ipc=host -e CUDA_VISIBLE_DEVICES=0 \
    -p 8000:8000 -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    "$IMG" --model "$1" --max-model-len "$2" --max-logprobs 20 \
    --gpu-memory-utilization 0.97 --limit-mm-per-prompt '{"image":0,"video":0}' \
    --enforce-eager >/dev/null 2>&1
}
wait_ready() {
  for i in $(seq 1 240); do
    curl -s http://localhost:8000/v1/models 2>/dev/null | grep -q "$1" && return 0
    docker ps --filter name=vllm --filter status=running -q | grep -q . || return 1
    sleep 5
  done; return 1
}
run() {
  VLLM_BASE_URL=http://localhost:8000/v1 "$VENV" -m medicalexplainer \
    --models "$1" --backend vllm --data-dir "$DATA" --concurrency "$2" --no-think $3 \
    >>"$LOG" 2>&1
}

log "=== natural-prevalence run: ${#MODELS[@]} models ==="
for entry in "${MODELS[@]}"; do
  IFS='|' read -r id ctx conc <<< "$entry"
  log ">>> $id (ctx=$ctx conc=$conc)"
  serve "$id" "$ctx"
  if ! wait_ready "$id"; then
    log "!! $id failed"; docker logs vllm 2>&1 | tail -15 | tee -a "$LOG"; docker rm -f vllm >/dev/null 2>&1; continue
  fi
  log "    up; direct"; run "$id" "$conc" ""
  log "    subtasks"; run "$id" "$conc" "--subtasks"
  log "    done $id"; docker rm -f vllm >/dev/null 2>&1
done
log "=== natural run complete ==="
