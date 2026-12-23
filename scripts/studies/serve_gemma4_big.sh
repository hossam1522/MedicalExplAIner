#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$HOME/MedicalExplAIner"
export CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 VLLM_HOST_IP=127.0.0.1
export VLLM_USE_FLASHINFER_SAMPLER=0
snap="$HOME/.cache/huggingface/hub/models--google--gemma-4-E4B-it/snapshots/fee6332c1abaafb77f6f9624236c63aa2f1d0187"
[[ -s "$snap/model.safetensors" ]]
free=$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 42000 )); then
    echo "GPU 1: ${free} MiB libres. Arranque omitido (reserva vLLM 0.85)." >&2
    exit 2
fi
if [[ -x "$HOME/mmroot/envs/cc/bin/cc" ]]; then
    export CC="$HOME/mmroot/envs/cc/bin/cc" CXX="$HOME/mmroot/envs/cc/bin/g++"
    export PATH="$HOME/mmroot/envs/cc/bin:$PATH"
fi
exec .venv/bin/python -m vllm.entrypoints.cli.main serve "$snap" \
    --host 127.0.0.1 --port 8014 --served-model-name gemma4-e4b-it \
    --tensor-parallel-size 1 --dtype bfloat16 --language-model-only \
    --max-model-len 4096 --gpu-memory-utilization 0.85 --enforce-eager \
    --generation-config vllm --max-logprobs 20 --seed 42
