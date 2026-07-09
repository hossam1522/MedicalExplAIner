#!/bin/bash
# Orchestrate the full experiment on the GPU server.
# For each model: serve via the official vLLM Docker image, run direct +
# subtasks strategies (fanned out with --concurrency), then stop the container.
# Results land in ~/MedicalExplAIner/results/.  Idempotent-ish: re-running
# re-serves and re-evaluates; CSVs are timestamped so nothing is overwritten.
set -u
cd "$HOME/MedicalExplAIner"

REPO="$HOME/MedicalExplAIner"
VENV="$REPO/.venv/bin/python"
DATA="$REPO/data_sample"
IMG="vllm/vllm-openai:latest"
CONC=32
LOG="$REPO/results/run_all.log"
mkdir -p "$REPO/results"

# model_id | tensor_parallel | think(on/off)
MODELS=(
  "Qwen/Qwen3.5-4B|1|off"
  "google/gemma-4-E4B-it|1|off"
  "Qwen/Qwen3.5-9B|1|off"
  "google/gemma-4-12B-it|2|off"
  "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B|2|on"
)

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

serve() {
  local id="$1" tp="$2"
  docker rm -f vllm >/dev/null 2>&1
  local pin="" tpflag=""
  if [ "$tp" = "1" ]; then pin="-e CUDA_VISIBLE_DEVICES=0"; else tpflag="--tensor-parallel-size $tp"; fi
  # --ipc=host: TP>1 uses shared-memory IPC between workers; Docker's default
  # 64MB /dev/shm deadlocks it ("No available shared memory broadcast block").
  # shellcheck disable=SC2086
  docker run -d --name vllm --gpus all --ipc=host $pin \
    -p 8000:8000 -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    "$IMG" --model "$id" $tpflag \
    --max-model-len 16384 --max-logprobs 20 --gpu-memory-utilization 0.90 \
    --enforce-eager >/dev/null 2>&1
}

wait_ready() {
  local id="$1"
  for i in $(seq 1 180); do
    if curl -s http://localhost:8000/v1/models 2>/dev/null | grep -q "$id"; then
      return 0
    fi
    docker ps --filter name=vllm --filter status=running -q | grep -q . || return 1
    sleep 5
  done
  return 1
}

run_strategy() {
  local id="$1" think="$2" sub="$3"   # sub = "" or "--subtasks"
  local think_flag=""
  [ "$think" = "off" ] && think_flag="--no-think"
  VLLM_BASE_URL=http://localhost:8000/v1 \
    "$VENV" -m medicalexplainer --models "$id" --backend vllm \
      --data-dir "$DATA" --concurrency "$CONC" $think_flag $sub \
      >>"$LOG" 2>&1
}

log "=== experiment start: ${#MODELS[@]} models ==="
for entry in "${MODELS[@]}"; do
  IFS='|' read -r id tp think <<< "$entry"
  log ">>> $id (tp=$tp think=$think)"
  serve "$id" "$tp"
  if ! wait_ready "$id"; then
    log "!! $id failed to start; last log:"; docker logs vllm 2>&1 | tail -15 | tee -a "$LOG"
    docker rm -f vllm >/dev/null 2>&1
    continue
  fi
  log "    server up; running direct"
  run_strategy "$id" "$think" ""
  log "    running subtasks"
  run_strategy "$id" "$think" "--subtasks"
  log "    done $id; stopping"
  docker rm -f vllm >/dev/null 2>&1
done
log "=== experiment complete ==="
ls -la "$REPO/results/"*.csv | tee -a "$LOG"
