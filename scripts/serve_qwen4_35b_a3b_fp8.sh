#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VLLM_HOST_IP=127.0.0.1 VLLM_NO_USAGE_STATS=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_USE_FLASHINFER_SAMPLER=0
# Qwen4-35B-A3B-FP8 (60.2 GB) no cabe en los 49 GB de la GPU1 -> vLLM nightly
# (Qwen4MoeForConditionalGeneration solo existe en main/0.36rc) + UVA CPU offload.
# Ver MODEL_RUNTIME_NOTES.md. Puerto 8013 (8011 MedGemma, 8012 sonda NVFP4).
VLLM=/tmp/vllm-nightly/bin/vllm
if [[ ! -x "$VLLM" ]]; then
  echo "BLOQUEADO: falta venv vLLM nightly en /tmp/vllm-nightly (registro sin Qwen4MoeForConditionalGeneration)." >&2
  exit 2
fi
SNAP=$(ls -d "$HOME"/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/*/ 2>/dev/null | head -1)
if [[ -z "${SNAP:-}" || ! -f "$SNAP/config.json" ]]; then
  echo "BLOQUEADO: snapshot Qwen4-35B-A3B-FP8 no presente en cache HF." >&2
  exit 2
fi
if pgrep -f "hf download Qwen/Qwen4-35B-A3B-FP8" >/dev/null; then
  echo "BLOQUEADO: descarga Qwen4 en curso; no servir todavia." >&2
  exit 2
fi
echo "Qwen4-35B-A3B-FP8 (vLLM nightly) snapshot $SNAP, GPU fisica 1, puerto 8013, cpu-offload-gb ${CPU_OFFLOAD_GB:-24}" >&2
exec "$VLLM" serve "$SNAP" \
  --served-model-name qwen4-35b-a3b-fp8 \
  --host 127.0.0.1 --port 8013 \
  --dtype auto --language-model-only \
  --max-model-len 4096 --gpu-memory-utilization 0.85 --enforce-eager \
  --cpu-offload-gb "${CPU_OFFLOAD_GB:-24}" \
  --generation-config vllm --override-generation-config "{\"max_new_tokens\":256}" \
  --max-logprobs 20 --seed 42
