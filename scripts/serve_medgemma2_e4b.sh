#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VLLM_HOST_IP=127.0.0.1 VLLM_NO_USAGE_STATS=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_ENDPOINT=https://huggingface.co
model=google/medgemma-2-E4B-it
if [[ -z "${HF_TOKEN:-}" ]]; then
    echo "BLOQUEADO: falta HF_TOKEN. Solicita acceso HAI-DEF en $HF_ENDPOINT/$model y exporta un token de lectura aprobado. Sin descarga." >&2
    exit 2
fi

# Check a gated file without following redirects or fetching any file body.
# Pin vLLM to the verified commit. Never pass the token on the command line.
revision=$(.venv/bin/python - "$model" <<'PY'
import os
import re
import sys
import requests

url = f'https://huggingface.co/{sys.argv[1]}'
try:
    response = requests.head(url + '/resolve/main/config.json', timeout=20,
                             headers={'Authorization': 'Bearer ' + os.environ['HF_TOKEN']},
                             allow_redirects=False)
except requests.RequestException:
    sys.exit('BLOQUEADO: no se pudo comprobar el acceso a Hugging Face. Sin descarga.')
if response.status_code in (401, 403, 404):
    sys.exit(f'BLOQUEADO: HTTP {response.status_code}. Comprueba HF_TOKEN, permisos y aprobación HAI-DEF en {url}. Sin descarga.')
sha = response.headers.get('X-Repo-Commit', '')
if response.status_code not in (200, 302, 307) or not re.fullmatch('[a-f0-9]{40}', sha):
    sys.exit(f'BLOQUEADO: acceso o revisión sin verificar (HTTP {response.status_code}). Sin descarga.')
print(sha)
PY
)
echo "Modelo $model, revisión $revision, GPU física 1, solo texto" >&2
if [[ -x "$HOME/mmroot/envs/cc/bin/cc" ]]; then
    export CC="$HOME/mmroot/envs/cc/bin/cc" CXX="$HOME/mmroot/envs/cc/bin/g++"
    export PATH="$HOME/mmroot/envs/cc/bin:$PATH"
fi
exec .venv/bin/python -m vllm.entrypoints.cli.main serve "$model" \
    --revision "$revision" --host 127.0.0.1 --port 8011 \
    --tensor-parallel-size 1 --dtype bfloat16 --language-model-only \
    --max-model-len 4096 --gpu-memory-utilization 0.85 --enforce-eager \
    --generation-config vllm --override-generation-config '{"max_new_tokens":256}' \
    --max-logprobs 20 --seed 42
