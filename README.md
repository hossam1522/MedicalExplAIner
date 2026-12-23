# MedicalExplAIner

Predict ESI triage acuity levels (1-5) using Large Language Models on [MIMIC-IV-ED](https://physionet.org/content/mimic-iv-ed/2.2/) emergency department data.

## Paper artifacts

- `results/final_analysis/` — aggregate tables (`FINAL_TABLES.md`, `IMPROVEMENT_TABLES.md`, `ABLATIONS_TABLE.md`), JSON aggregates and figures
- `scripts/analysis/final_analysis.py` — final CPU analysis (baselines, bootstrap, sensitivity, nested)
- `scripts/analysis/improvement_analysis.py` — extension models, hybrids and ESI-1 override sweep
- `scripts/analysis/tabular_ablations.py`, `fairness_policy.py`, `ablation_table.py` — field ablations, parity audit and review policy
- `scripts/studies/` — study runners and serving scripts

## Overview

MedicalExplAIner feeds patient data from MIMIC-IV-ED (demographics, triage vitals, ED vital signs, and diagnosis codes) to an LLM and asks it to predict the Emergency Severity Index (ESI) triage acuity level on a scale of 1 (most severe) to 5 (least severe). Predictions are compared against the ground-truth `acuity` column from the triage table.

Key features:

- **Pluggable local backend** -- run models through either [vLLM](https://docs.vllm.ai) (default) or [Ollama](https://ollama.com), selected with `--backend` (or the `LLM_BACKEND` env var). vLLM is reached via its OpenAI-compatible HTTP API; Ollama via its native `/api/chat`.
- **Google API models** -- Gemini and Gemma models are also supported, independent of the local backend.
- **Reasoning models** -- use `--no-think` to disable the thinking chain (Ollama: models with the `thinking` capability; vLLM: chat templates that honour `enable_thinking`, e.g. Qwen3).
- **Logprobs** -- for both local backends, log-probabilities for each acuity level (1-5) are collected.
- **ESI v4 algorithm** -- the full Emergency Severity Index v4 decision tree is embedded in every prompt, including physiological thresholds and resource-count logic.
- **Variable selection** -- choose which patient variables to include in the prompt.
- **Sub-question decomposition** -- optionally break the prediction into sub-questions before making a final determination.
- **Structured CSV output** -- results include model name, patient identifiers, prediction, ground truth, logprobs, and sub-question details.
- **Accuracy summary** -- a per-model accuracy table is printed to the console at the end of each evaluation run.
- **Retry logic with exponential backoff** -- handles transient API/service failures gracefully.

## Data

This project uses the **MIMIC-IV-ED v2.2** dataset. Specifically, these four tables:

| Table | Description |
|-------|-------------|
| `edstays.csv` | Patient demographics and ED stay info |
| `triage.csv` | Triage vitals, chief complaint, and **acuity** (ground truth) |
| `vitalsign.csv` | Time-series vital signs during the ED stay (aggregated to median) |
| `diagnosis.csv` | ICD diagnosis codes |

### Demo data (free)

The demo subset is publicly available and can be downloaded automatically:

```bash
make download-demo-data
```

This runs:
```bash
wget -r -np -nd -A "*.csv.gz" -P data/ https://physionet.org/files/mimic-iv-ed-demo/2.2/ed/
gunzip -f data/*.csv.gz
```

### Full dataset (credentialed access)

The complete MIMIC-IV-ED v2.2 dataset (~425,000 ED stays) requires [credentialed access on PhysioNet](https://physionet.org/content/mimic-iv-ed/2.2/). After completing the required training and signing the Data Use Agreement:

1. Download the CSV files from PhysioNet.
2. Place `edstays.csv`, `triage.csv`, `vitalsign.csv`, and `diagnosis.csv` in the `data/` directory.

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/hossam1522/MedicalExplAIner.git
   cd MedicalExplAIner
   ```

2. **Install uv** (Python package manager)
   ```bash
   make install-uv
   ```

3. **Install dependencies**
   ```bash
   make install
   ```

4. **Configure environment variables**

   Create a `.env` file in the project root:
   ```bash
   GOOGLE_API_KEY=your_api_key_here       # only needed for Google API models
   LLM_BACKEND=vllm                       # optional; "vllm" (default) or "ollama"
   VLLM_BASE_URL=http://localhost:8000/v1 # optional; defaults to this
   VLLM_API_KEY=EMPTY                     # optional; only if vLLM was started with --api-key
   OLLAMA_HOST=localhost:11434            # optional; defaults to this
   ```

5. **Start your local backend** (skip if using only Google API models)

   **vLLM** (default):
   ```bash
   vllm serve Qwen/Qwen2.5-0.5B-Instruct --port 8000
   # or: make vllm-serve MODEL=Qwen/Qwen2.5-0.5B-Instruct
   ```
   vLLM downloads the model from Hugging Face on first launch and serves an
   OpenAI-compatible API at `http://localhost:8000/v1`. The `--models` value
   you pass to the tool must match the served model name.

   **Ollama** (`--backend ollama`):
   ```bash
   ollama serve
   ```
   Models are auto-pulled on first use, so `--models llama3.1` just works.

## Usage

### Using Make

**Single vLLM model (with sub-questions):**
```bash
make run MODELS=Qwen/Qwen2.5-0.5B-Instruct
```

**Multiple models (direct prediction, no sub-questions):**
```bash
make run-nodiv MODELS='Qwen/Qwen2.5-0.5B-Instruct meta-llama/Llama-3.2-1B-Instruct'
```

**Reasoning model with thinking disabled:**
```bash
make run-nothink MODELS=Qwen/Qwen3-0.6B
```

**Reasoning model, no sub-questions, no thinking:**
```bash
make run-nodiv-nothink MODELS=Qwen/Qwen3-0.6B
```

### Direct execution

```bash
python -m medicalexplainer --models <model1> [model2 ...] [options]
```

### Parameters

| Parameter | Type | Required | Description | Default |
|-----------|------|----------|-------------|---------|
| `--models` | list | Yes | Model names (vLLM: served model; Ollama: auto-pulled) | -- |
| `--backend` | choice | No | Local backend: `vllm` or `ollama` | `vllm` |
| `--subtasks` | flag | No | Decompose into sub-questions before predicting | Off |
| `--no-think` | flag | No | Disable thinking chain on reasoning models (faster) | Off |
| `--limit` | int | No | Max number of patient records to evaluate | All |
| `--variables` | list | No | Subset of variables to include | All |
| `--data-dir` | string | No | Directory containing CSV files | `data/` |

### Available variables

Variables are grouped by source table:

**edstays:** `gender`, `race`, `arrival_transport`, `disposition`

**triage:** `temperature`, `heartrate`, `resprate`, `o2sat`, `sbp`, `dbp`, `pain`, `chiefcomplaint`

**vitalsign (aggregated):** `vs_temperature`, `vs_heartrate`, `vs_resprate`, `vs_o2sat`, `vs_sbp`, `vs_dbp`, `vs_rhythm`, `vs_pain`

**diagnosis:** `diagnoses`

### Examples

**Evaluate with all variables (default):**
```bash
python -m medicalexplainer --models Qwen/Qwen2.5-0.5B-Instruct
```

**Evaluate with only triage data:**
```bash
python -m medicalexplainer \
    --models Qwen/Qwen2.5-0.5B-Instruct \
    --variables temperature heartrate resprate o2sat sbp dbp pain chiefcomplaint
```

**Evaluate with sub-question decomposition, limited to 10 records:**
```bash
python -m medicalexplainer \
    --models Qwen/Qwen2.5-0.5B-Instruct \
    --subtasks \
    --limit 10
```

**Use a reasoning model with thinking disabled:**
```bash
python -m medicalexplainer --models Qwen/Qwen3-0.6B --no-think
```

**Use a Google API model:**
```bash
python -m medicalexplainer --models gemini-2.0-flash
```

## Backend selection

Non-API models run through **vLLM** by default. Switch per-run with `--backend`
or globally with the `LLM_BACKEND` env var:

```bash
python -m medicalexplainer --models llama3.1 --backend ollama
export LLM_BACKEND=ollama   # applies to all subsequent runs
```

Google API models (`gemini-*`, `gemma-*`) ignore this setting.

## vLLM configuration

### Custom endpoint (`VLLM_BASE_URL`)

By default the tool connects to vLLM at `http://localhost:8000/v1`.  If your
vLLM instance runs elsewhere (e.g. a remote GPU server), set `VLLM_BASE_URL`
before running:

```bash
export VLLM_BASE_URL=http://gpu-server:8000/v1
# a bare host:port also works and gets /v1 appended automatically
export VLLM_BASE_URL=gpu-server:8000
```

If you launched vLLM with `--api-key`, set `VLLM_API_KEY` to the same value.
Both can be set in `.env`.

### Reasoning models (`--no-think`)

vLLM serves a single model whose chat template decides reasoning behaviour.
For templates that honour `enable_thinking` (e.g. Qwen3):

- By default (`think=True`) the model produces a chain-of-thought before the
  visible answer.  This is slower but generally more accurate.
- With `--no-think` the tool sends `chat_template_kwargs={"enable_thinking": false}`,
  skipping the reasoning chain.  The flag is ignored by models whose template
  does not support it.

```bash
# With thinking (default)
python -m medicalexplainer --models Qwen/Qwen3-0.6B

# Without thinking (faster)
python -m medicalexplainer --models Qwen/Qwen3-0.6B --no-think
```

## Ollama configuration

Select the Ollama backend with `--backend ollama`.

### Custom host (`OLLAMA_HOST`)

Defaults to `localhost:11434`. For a remote instance:

```bash
export OLLAMA_HOST=gpu-server:11434   # scheme optional; normalised to http://
```

### Reasoning models (`--no-think`)

Reasoning models (e.g. DeepSeek-R1, QwQ) are detected automatically by querying
Ollama's `/api/show` endpoint for the `thinking` capability. `--no-think`
disables the reasoning chain for faster inference.

```bash
python -m medicalexplainer --models deepseek-r1:8b --backend ollama            # thinking
python -m medicalexplainer --models deepseek-r1:8b --backend ollama --no-think # faster
```

## Results

Results are saved as CSV files in the `results/` directory with the naming pattern:

```
results/results_{mode}_{timestamp}.csv
```

Where `{mode}` is either `direct` or `subtasks`.

At the end of each run a per-model accuracy summary table is printed to the
console, showing correct predictions, total records evaluated, and accuracy
percentage for every model in the run.

### CSV columns

| Column | Description |
|--------|-------------|
| `model` | Model name used for prediction |
| `subject_id` | Patient identifier |
| `stay_id` | ED stay identifier |
| `ground_truth_acuity` | Actual ESI acuity level (1-5) from triage |
| `predicted_acuity` | LLM's predicted acuity level |
| `correct` | Whether prediction matches ground truth |
| `use_subtasks` | Whether sub-question decomposition was used |
| `subquestions` | JSON array of sub-questions (if subtasks enabled) |
| `subanswers` | JSON array of sub-answers (if subtasks enabled) |
| `logprobs_1` .. `logprobs_5` | Log-probability for each acuity level |
| `prob_1` .. `prob_5` | Probability (exp of logprob) for each acuity level |

## Adding models

### vLLM models

No code changes needed. Launch the model with vLLM, then pass the same name:

```bash
vllm serve <hf-model-id> --port 8000
python -m medicalexplainer --models <hf-model-id>
```

### Ollama models

No code changes needed. With `ollama serve` running, pass the model name; it is
auto-pulled if not present locally:

```bash
python -m medicalexplainer --models any-ollama-model --backend ollama
```

### Google API models

Google API models are defined in `medicalexplainer/llm.py` in the `API_MODELS` dictionary. To add a new one:

```python
API_MODELS["your-model-name"] = {
    "backend": "google",
    "model_id": "the-google-model-id",
    "temperature": 0,
}
```

## Project structure

```
MedicalExplAIner/
├── data/                     # MIMIC-IV-ED CSV files (not committed)
│   ├── edstays.csv
│   ├── triage.csv
│   ├── vitalsign.csv
│   └── diagnosis.csv
├── results/                  # Evaluation output (not committed)
├── medicalexplainer/
│   ├── __init__.py           # Package exports
│   ├── __main__.py           # CLI entry point
│   ├── dataset.py            # CSV loading, merging, aggregation
│   ├── evaluator.py          # Evaluation pipeline, CSV output
│   ├── llm.py                # LLM wrapper (vLLM / Ollama + Google API)
│   ├── logger.py             # Logging configuration
│   └── paths.py              # Centralised path constants
├── tests/
│   ├── test_dataset.py
│   ├── test_llm.py
│   └── test_logger.py
├── Makefile
├── pyproject.toml
└── README.md
```

## Running tests

```bash
make test
```

## Reproducing the TFM experiments

The `scripts/` directory contains the full experimental pipeline used in the
Master's thesis (all inference is local; the server orchestration scripts serve
each model via the official vLLM Docker image and drive the evaluation).

| Script | Purpose |
|--------|---------|
| `make_sample.py <full_ed_dir> <out> [n_per_class]` | Build the **stratified-by-ESI** evaluation sample (balanced across the 5 acuity levels). |
| `make_natural.py <full_ed_dir> <out> [n]` | Build a **natural-prevalence** (unstratified) sample. |
| `run_all.sh` | Serve each model and run both strategies (direct + subtasks) on the balanced sample. |
| `run_big.sh` | Same for the large int4-AWQ models (single-GPU, vision disabled). |
| `run_natural.sh` | Top models on the natural-prevalence sample. |
| `run_ablation.sh` | Direct prediction **without the chief complaint** (variable ablation). |
| `analyze.py <results_dir> <sample_meta.csv> <out>` | Per-class / macro P-R-F1, quadratic weighted kappa (QWK), softmax confidence, DPR/EOR fairness, confusion-matrix and comparison figures. |
| `threshold_sweep.py <results_dir> <sample_meta.csv> <out>` | Asymmetric-cost ESI-1 safety override: sweep `tau` over P(ESI=1) and record its effect on ESI-1 recall, QWK and macro-F1. |

Typical flow:

```bash
# 1. Build the balanced evaluation sample from the full MIMIC-IV-ED tables
python scripts/make_sample.py /path/to/mimic-iv-ed-2.2 data_sample 300

# 2. (On the GPU server) serve models + evaluate — see scripts/run_all.sh / run_big.sh
bash scripts/run_all.sh

# 3. Analyse the collected result CSVs
python scripts/analyze.py results data_sample/sample_meta.csv results/analysis
python scripts/threshold_sweep.py results data_sample/sample_meta.csv results/mitigation
```

Prediction is taken as the **argmax of the per-class log-probabilities**
(methodology-aligned and robust to reasoning models' verbose output), and
P(ESI=v) is the softmax over the acuity tokens {1,…,5}.

## Citation

When using MIMIC-IV-ED data, please cite:

> Johnson, A., Bulgarelli, L., Pollard, T., Celi, L. A., Mark, R., & Horng, S. (2023). MIMIC-IV-ED (version 2.2). *PhysioNet*. https://doi.org/10.13026/5ntk-km72

## License

See `LICENSE` file for details.
