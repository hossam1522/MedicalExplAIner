#!/bin/bash
# Big-model tier: int4-AWQ checkpoints that fit a single 24GB A5000 (TP1),
# avoiding the multi-GPU shm issues entirely. direct + subtasks per model.
# Reasoning model (DeepSeek distill) runs with thinking ON; the rest OFF.
set -u
cd "$HOME/MedicalExplAIner"
REPO="$HOME/MedicalExplAIner"; VENV="$REPO/.venv/bin/python"; DATA="$REPO/data_sample"
IMG="vllm/vllm-openai:latest"; CONC=32; LOG="$REPO/results/run_big.log"
mkdir -p "$REPO/results"

# model_id | think(on/off) | gpu
# All int4-AWQ → fit a single 24GB A5000 (TP1), sidestepping the multi-GPU
# shared-memory hang. Mids re-done as AWQ too (fp16 12-14B don't fit 24GB solo).
MODELS=(
  "QuantTrio/Qwen3.6-27B-AWQ|off|0"
  "QuantTrio/Qwen3.6-35B-A3B-AWQ|off|0"
  "QuantTrio/gemma-4-31B-it-AWQ|off|0"
  "casperhansen/deepseek-r1-distill-qwen-32b-awq|on|0"
)
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

serve() {
  local id="$1" gpu="$2"
  docker rm -f vllm >/dev/null 2>&1
  # --limit-mm-per-prompt disables the (unused) vision encoder: these models are
  # multimodal, and its max-image profiling OOMs once ~20GB of int4 weights are
  # loaded on a 24GB card. Task is text-only, so no loss. 8192 ctx keeps the KV
  # cache within the remaining VRAM (prompts are ~500 tokens).
  docker run -d --name vllm --gpus all --ipc=host -e CUDA_VISIBLE_DEVICES="$gpu" \
    -p 8000:8000 -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    "$IMG" --model "$id" \
    --max-model-len 8192 --max-logprobs 20 --gpu-memory-utilization 0.95 \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    --enforce-eager >/dev/null 2>&1
}
wait_ready() {
  for i in $(seq 1 240); do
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

log "=== big tier start (${#MODELS[@]} models) ==="
for entry in "${MODELS[@]}"; do
  IFS='|' read -r id think gpu <<< "$entry"
  log ">>> $id (think=$think gpu=$gpu)"
  serve "$id" "$gpu"
  if ! wait_ready "$id"; then
    log "!! $id failed; log:"; docker logs vllm 2>&1 | tail -20 | tee -a "$LOG"
    docker rm -f vllm >/dev/null 2>&1; continue
  fi
  log "    up; direct"; run_strategy "$id" "$think" ""
  log "    subtasks"; run_strategy "$id" "$think" "--subtasks"
  log "    done $id"; docker rm -f vllm >/dev/null 2>&1
done
log "=== big tier complete ==="
