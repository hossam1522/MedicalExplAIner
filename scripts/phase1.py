"""Audit PILOT_ONLY or run one allowlisted, already cached vLLM model on GPU 1."""

import argparse
from contextlib import contextmanager, suppress
import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

import pandas as pd

from medicalexplainer.dataset import pilot_split
from scripts.score_conformal import KEY, evaluate, load_cohort

COHORTS = {"data_natural": [143, 684, 1027, 142, 4], "data_sample": [300] * 5}
MODELS = {
    "meta-models/Muse-Glimmer-30B": ["--quantization", "fp8"],
    "meta-models/Muse-Glimmer-1.5-30B": ["--quantization", "fp8"],
    "Qwen/Qwen4-35B-A3B-FP8": ["--quantization", "fp8"],
    "google/medgemma-2-E4B-it": ["--dtype", "bfloat16"],
    "google/medgemma-2-26B-A4B-it": ["--quantization", "fp8"],
    "google/gemma-4-E4B-it": ["--dtype", "bfloat16"],
}
FIELDS = ["gender", "arrival_transport", "heartrate", "resprate", "o2sat",
          "sbp", "dbp", "pain", "chiefcomplaint"]
URL = "http://127.0.0.1:8011/v1"


def describe(rows):
    counts = rows.acuity.value_counts().reindex(range(1, 6), fill_value=0)
    return dict(stays=len(rows), patients=rows.subject_id.nunique(), esi=counts.tolist())


def split(rows, directory):
    expected = COHORTS[directory]
    if len(rows) != sum(expected) or describe(rows)["esi"] != expected:
        raise ValueError(f"Unexpected PILOT_ONLY cohort in {directory}")
    cal, test = pilot_split(rows, seed=42)
    if not set(cal.subject_id).isdisjoint(test.subject_id):
        raise ValueError("Patient overlap")
    return cal, test


def audit():
    summary = {"protocol": "PILOT_ONLY", "seed": 42}
    cohorts = []
    for directory in COHORTS:
        ed = pd.read_csv(Path(directory) / "edstays.csv", usecols=KEY)
        tri = pd.read_csv(Path(directory) / "triage.csv", usecols=KEY + ["acuity"])
        rows = ed.merge(tri, on=KEY, how="outer", validate="1:1", indicator=True)
        if not rows._merge.eq("both").all():
            raise ValueError("Unmatched stay")
        cal, test = split(rows, directory)
        summary[directory] = dict(total=describe(rows), calibration=describe(cal),
                                  test=describe(test), shared_patients=0)
        cohorts.append(rows)
    a, b = cohorts
    summary["between_cohorts"] = {k: len(set(a[k]) & set(b[k])) for k in KEY}
    return summary


def score(directory, csv, model):
    rows = load_cohort(Path(directory), csv)
    if not rows.model.eq(model).all() or not rows.use_subtasks.eq(False).all():
        raise ValueError("Expected direct predictions from the requested model")
    cal, test = split(rows, directory)
    # A single admissible width keeps the phase 1 rule fixed on every split.
    report = evaluate(cal, test, widths=(1,))
    return dict(protocol="PILOT_ONLY", model=model, cohort=directory, seed=42,
                calibration=describe(cal), **report)


def cached_model(model):
    from huggingface_hub import get_token, snapshot_download

    gated = model.startswith("google/medgemma-")
    token = get_token() if gated else None
    if gated and not token:
        raise RuntimeError(f"BLOQUEADO: falta HF_TOKEN para {model}. Sin descarga.")
    snapshot = Path(snapshot_download(model, local_files_only=True))
    if gated:
        import requests

        url = f"https://huggingface.co/{model}/resolve/{snapshot.name}/config.json"
        response = requests.head(url,
                                 headers={"Authorization": f"Bearer {token}"},
                                 allow_redirects=False, timeout=20)
        if (response.status_code not in (200, 302, 307)
                or response.headers.get("X-Repo-Commit") != snapshot.name):
            raise RuntimeError(f"HF gate HTTP {response.status_code}")
    index = snapshot / "model.safetensors.index.json"
    weights = (set(json.loads(index.read_text())["weight_map"].values())
               if index.exists() else {"model.safetensors"})
    if not weights or not all((snapshot / f).is_file() for f in weights):
        raise RuntimeError(f"Incomplete cached weights for {model}")
    return snapshot


@contextmanager
def serve(model, snapshot, out):
    from openai import OpenAI, APIConnectionError

    cmd = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(snapshot),
           "--served-model-name", model, *MODELS[model], "--host", "127.0.0.1",
           "--port", "8011", "--max-model-len", "8192", "--max-num-seqs", "16",
           "--gpu-memory-utilization", "0.90", "--tensor-parallel-size", "1",
           "--language-model-only", "--enforce-eager", "--seed", "42",
           "--generation-config", "vllm", "--override-generation-config",
           '{"max_new_tokens":256}', "--max-logprobs", "20"]
    with (out / "server.log").open("x") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            with OpenAI(base_url=URL, api_key=os.environ["VLLM_API_KEY"],
                        max_retries=0, timeout=60) as client:
                deadline = time.monotonic() + 900
                while proc.poll() is None and time.monotonic() < deadline:
                    try:
                        names = [m.id for m in client.models.list().data]
                        break
                    except APIConnectionError:
                        time.sleep(2)
                else:
                    raise RuntimeError(f"vLLM startup failed, see {log.name}")
                if names != [model]:
                    raise RuntimeError("Unexpected local server")
                c = client.chat.completions.create(
                    model=model, temperature=0, logprobs=True, top_logprobs=20,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                    messages=[{"role": "user", "content": "Reply with only the digit 3."}]
                ).choices[0]
                if (c.finish_reason != "stop" or (c.message.content or "").strip() != "3"
                        or not c.logprobs or not c.logprobs.content
                        or getattr(c.message, "reasoning", None)):
                    raise RuntimeError("Synthetic digit check failed")
            yield
        finally:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def run(model):
    import secrets

    os.environ.update(CUDA_VISIBLE_DEVICES="1", CUDA_DEVICE_ORDER="PCI_BUS_ID",
                      HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      VLLM_HOST_IP="127.0.0.1", VLLM_NO_USAGE_STATS="1",
                      VLLM_BASE_URL=URL, VLLM_API_KEY=secrets.token_hex(24),
                      NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost",
                      LANGCHAIN_TRACING_V2="false", LANGSMITH_TRACING="false",
                      PYTHON_DOTENV_DISABLED="1")
    snapshot = cached_model(model)
    smi = ["nvidia-smi", "-i", "1", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    subprocess.run(smi, check=True, stdout=subprocess.DEVNULL)
    from medicalexplainer import Dataset, Evaluator

    logging.disable(logging.CRITICAL)
    Path("results").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="phase1_", dir="results"))
    print(out, flush=True)
    samples = out / "memory_mib.txt"
    with samples.open("x") as stream:
        monitor = subprocess.Popen(smi + ["-lms", "200"], stdout=stream)
        try:
            with serve(model, snapshot, out):
                for directory in COHORTS:
                    dataset = Dataset(data_dir=directory, variables=FIELDS)
                    split(pd.DataFrame(dataset.records), directory)
                    start = time.perf_counter()
                    csv = Evaluator().evaluate([model], dataset, backend="vllm",
                                               think=False, concurrency=16)
                    elapsed = time.perf_counter() - start
                    csv = csv.rename(out / f"{directory}.csv")
                    report = score(directory, csv, model)
                    report.update(revision=snapshot.name, seconds=elapsed,
                                  cases_per_second=len(dataset.records) / elapsed)
                    (out / f"{directory}.json").write_text(json.dumps(report, allow_nan=False))
        finally:
            monitor.terminate()
            monitor.wait()
    peak = max(int(line) for line in samples.read_text().splitlines() if line.isdigit())
    (out / "peak_mib.txt").write_text(f"{peak}\n")
    print(f"GPU 1 peak (MiB) {peak}")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-cached", choices=MODELS)
    args = parser.parse_args()
    print(json.dumps(audit(), indent=2))
    if args.run_cached:
        run(args.run_cached)
