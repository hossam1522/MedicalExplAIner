import json, os, sys, time
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES="1", CUDA_DEVICE_ORDER="PCI_BUS_ID",
                  HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                  VLLM_HOST_IP="127.0.0.1", VLLM_NO_USAGE_STATS="1",
                  VLLM_BASE_URL="http://127.0.0.1:8012/v1", VLLM_API_KEY="EMPTY",
                  NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost",
                  LANGCHAIN_TRACING_V2="false", LANGSMITH_TRACING="false", PYTHON_DOTENV_DISABLED="1")
sys.path.insert(0, str(Path.home() / "MedicalExplAIner"))
os.chdir(Path.home() / "MedicalExplAIner")
snap = list((Path.home()/".cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B-NVFP4/snapshots").glob("*"))[0]
os.environ["VLLM_TOKENIZER_DIR"] = str(snap)
os.environ["VLLM_PREFILL_SUFFIX"] = "<|start|>assistant to=user<|message|>"
from medicalexplainer import Dataset, Evaluator
import logging; logging.disable(logging.WARNING)
SERVED="muse-glimmer-nvfp4-nightly"; OFFICIAL="meta-models/Muse-Glimmer-1.5-30B-NVFP4"
FIELDS=["gender","arrival_transport","heartrate","resprate","o2sat","sbp","dbp","pain","chiefcomplaint"]
limit=int(sys.argv[1]) if len(sys.argv)>1 else None
concurrency=int(sys.argv[2]) if len(sys.argv)>2 else 8
out=Path("results/study_nvfp4_direct"); out.mkdir(parents=True, exist_ok=True)
import pandas as pd
ds_full=Dataset(data_dir="data", variables=FIELDS)
recs=ds_full.records
print(f"records_raw={len(recs)} limit={limit} concurrency={concurrency}", flush=True)
ed=pd.read_csv("data/edstays.csv", usecols=["stay_id","intime"])
m=dict(zip(ed.stay_id.astype(int), ed.intime))
def key(r):
    v=m.get(int(r["stay_id"]), "")
    return str(v) if v==v else ""
recs_sorted=sorted(recs, key=key)
N=5000
tail=recs_sorted[-N:]
cut=int(0.7*N)
cal_recs, test_recs = tail[:cut], tail[cut:]
meta={
  "model_served": SERVED, "model_official": OFFICIAL, "runtime": "vllm-nightly 0.36.0rc1.dev592+g3b8085b64 :8012",
  "prefill_suffix": "<|start|>assistant to=user<|message|>",
  "N": N, "cal_n": len(cal_recs), "test_n": len(test_recs),
  "cal_max": str(m.get(int(cal_recs[-1]["stay_id"]))),
  "test_min": str(m.get(int(test_recs[0]["stay_id"]))),
  "fields": FIELDS, "limit": limit, "concurrency": concurrency, "use_subtasks": False,
  "note": "Direct control arm, same temporal split as the subtasks arm. Last 5000 stays with acuity by intime, cal 3500/test 1500, data_dir=\"data\", same FIELDS.",
}
(out/"meta.json").write_text(json.dumps(meta, indent=1, default=str))
print(meta, flush=True)
def run(records, name):
    ds2=Dataset(data_dir="data", variables=FIELDS)
    ds2.records=records
    t0=time.perf_counter()
    csv=Evaluator().evaluate([SERVED], ds2, backend="vllm", use_subtasks=False, think=False, concurrency=concurrency, limit=None)
    el=time.perf_counter()-t0
    dest=out/f"{name}.csv"
    csv=csv.rename(dest)
    print(f"{name} CSV {dest} seconds={el:.1f} rows={sum(1 for _ in open(dest))-1}", flush=True)
    return dest
if limit:
    # Smoke sobre test (primeros `limit`) para validar harness completo y ritmo
    run(test_recs[:limit], "smoke_test")
else:
    c=run(cal_recs, "cal")
    t=run(test_recs, "test")
    for p in [c, t]:
        df=pd.read_csv(p); df["model"]=OFFICIAL
        df.to_csv(str(p).replace(".csv","_scored.csv"), index=False)
