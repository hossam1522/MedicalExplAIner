#!/bin/bash
# Re-run only the two TP2 models that need --ipc=host (gemma-4-12B, deepseek-14B).
# Same logic as run_all.sh but a trimmed model list. Appends to results/.
set -u
cd "$HOME/MedicalExplAIner"
REPO="$HOME/MedicalExplAIner"; VENV="$REPO/.venv/bin/python"; DATA="$REPO/data_sample"
IMG="vllm/vllm-openai:latest"; CONC=32; LOG="$REPO/results/run_tp2.log"
mkdir -p "$REPO/results"

MODELS=(
  "google/gemma-4-12B-it|2|off"
  "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B|2|on"
)
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

serve() {
  local id="$1" tp="$2"
  docker rm -f vllm >/dev/null 2>&1
  docker run -d --name vllm --gpus all --ipc=host \
    -p 8000:8000 -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    "$IMG" --model "$id" --tensor-parallel-size "$tp" \
    --max-model-len 16384 --max-logprobs 20 --gpu-memory-utilization 0.90 \
    --enforce-eager >/dev/null 2>&1
}
wait_ready() {
  for i in $(seq 1 180); do
    curl -s http://localhost:8000/v1/models 2>/dev/null | grep -q "$1" && return 0
    docker ps --filter name=vllm --filter status=running -q | grep -q . || return 1
    sleep 5
  done; return 1
}
run_strategy() {
  local id="$1" think="$2" sub="$3" tf=""
  [ "$think" = "off" ] && tf="--no-think"
  VLLM_BASE_URL=http://localhost:8000/v1 \
    "$VENV" -m medicalexplainer --models "$id" --backend vllm \
      --data-dir "$DATA" --concurrency "$CONC" $tf $sub >>"$LOG" 2>&1
}

log "=== TP2 rerun start ==="
for entry in "${MODELS[@]}"; do
  IFS='|' read -r id tp think <<< "$entry"
  log ">>> $id (tp=$tp think=$think)"
  serve "$id" "$tp"
  if ! wait_ready "$id"; then
    log "!! $id failed; log:"; docker logs vllm 2>&1 | tail -15 | tee -a "$LOG"
    docker rm -f vllm >/dev/null 2>&1; continue
  fi
  log "    up; direct"; run_strategy "$id" "$think" ""
  log "    subtasks"; run_strategy "$id" "$think" "--subtasks"
  log "    done $id"; docker rm -f vllm >/dev/null 2>&1
done
log "=== TP2 rerun complete ==="
