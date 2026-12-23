"""Gemma 4 direct, same ordered cohort as run_study_nvfp4_direct_big.py.
--check renders a single held-out prompt locally. 0 16 gates the full run
on one real generation, then evaluates both partitions from the beginning.
"""
import argparse, json, os, sys, logging
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--check", action="store_true")
p.add_argument("limit", type=int, nargs="?", default=0)
p.add_argument("concurrency", type=int, nargs="?", default=16)
a=p.parse_args()
if not 0<=a.limit<=6000 or a.concurrency<1: p.error("invalid limit or concurrency")
os.umask(0o077)
os.environ.update(CUDA_VISIBLE_DEVICES="" if a.check else "1", CUDA_DEVICE_ORDER="PCI_BUS_ID",
    HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", VLLM_NO_USAGE_STATS="1",
    VLLM_BASE_URL="http://127.0.0.1:8014/v1", VLLM_API_KEY="EMPTY",
    VLLM_PREFILL_SUFFIX="", NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost",
    LANGCHAIN_TRACING_V2="false", LANGSMITH_TRACING="false", PYTHON_DOTENV_DISABLED="1")
root=Path.home()/"MedicalExplAIner"
os.chdir(root)
sys.path.insert(0,str(root))
logging.disable(logging.WARNING)
from medicalexplainer import Dataset, Evaluator, Llm
from medicalexplainer.conformal import probabilities_from_logprobs
import pandas as pd
import numpy as np
from transformers import AutoTokenizer
snap=Path.home()/".cache/huggingface/hub/models--google--gemma-4-E4B-it/snapshots/fee6332c1abaafb77f6f9624236c63aa2f1d0187"
SERVED="gemma4-e4b-it"
OFFICIAL="google/gemma-4-E4B-it"
FIELDS=["gender","arrival_transport","heartrate","resprate","o2sat","sbp","dbp","pain","chiefcomplaint"]
N=20000
cut=int(0.7*N)
ref=Path("results/study_nvfp4_direct_big")
out=Path("results/study_gemma4_direct_big")
keys=["subject_id","stay_id","ground_truth_acuity"]
base=json.loads((ref/"meta.json").read_text())
assert base["fields"]==FIELDS and base["N"]==N and not base["use_subtasks"]
ed=pd.read_csv("data/edstays.csv")
if a.check:
    # Only the two input tables that contribute FIELDS, no inference.
    tri=pd.read_csv("data/triage.csv").dropna(subset=["acuity"])
    joined=ed.merge(tri,on=["subject_id","stay_id"],how="inner",validate="one_to_one")
    subset=joined.sort_values("intime",kind="stable").tail(N)
    recs=subset[["subject_id","stay_id","acuity"]+FIELDS].astype(object)
    recs=recs.where(recs.notna(),None).to_dict("records")
    ds=Dataset.__new__(Dataset)
    ds.variables=FIELDS
else:
    if out.exists() and not a.limit: sys.exit(f"Refusing overwrite of {out}")
    llm=Llm(SERVED,backend="vllm",think=False)
    ds=Dataset(data_dir="data",variables=FIELDS)
    recs=ds.records
m=dict(zip(ed.stay_id.astype(int),ed.intime))
def key(r):
    v=m.get(int(r["stay_id"]),"")
    return str(v) if v==v else ""
tail=sorted(recs,key=key)[-N:]
cal_recs,test_recs=tail[:cut],tail[cut:]
def labels(records):
    return pd.DataFrame([(int(r["subject_id"]),int(r["stay_id"]),int(r["acuity"])) for r in records],columns=keys)
for name,records in [("cal",cal_recs),("test",test_recs)]:
    pd.testing.assert_frame_equal(labels(records),pd.read_csv(ref/f"{name}.csv",usecols=keys)[keys])
assert key(cal_recs[-1])==base["cal_max"] and key(test_recs[0])==base["test_min"]
print("NVFP4 ordered keys and labels match:",len(cal_recs),len(test_recs))
context=ds.build_context(test_recs[0])
class RenderOnly(Llm):
    def __init__(self): self.think=False
    def call_llm_with_logprobs(self,messages):
        tok=AutoTokenizer.from_pretrained(str(snap),local_files_only=True)
        args=self._extra_body()["chat_template_kwargs"]
        prompt=tok.apply_chat_template(self._to_openai_messages(messages),tokenize=False,
                                       add_generation_prompt=True,**args)
        assert prompt.endswith("<|turn>model\n") and "<|channel>thought" not in prompt
        ids=tok.encode(prompt,add_special_tokens=False)
        for digit in "12345":
            assert tok.encode(prompt+digit,add_special_tokens=False)==ids+tok.encode(digit,add_special_tokens=False)
            assert len(tok.encode(digit,add_special_tokens=False))==1
        print("1 case template OK, enable_thinking=False, suffix",repr(prompt[-13:]),"single-token digits, no manual prefill")
        return "",{}
RenderOnly().predict_acuity(context)
if a.check: sys.exit(0)
# Require a generated digit and usable probabilities before proceeding.
generate=llm.call_llm_with_logprobs
def checked(messages):
    text,lp=generate(messages)
    mass=sum(np.exp(v) for v in lp.values())
    if text.strip() not in list("12345") or not 0<mass<=1.0001 or not np.isfinite(lp[text.strip()]):
        sys.exit("One-case generation failed: invalid digit or logprobs. Stop before cohort.")
    print(f"One-case generation OK, digit mass={mass:.6f}")
    return text,lp
llm.call_llm_with_logprobs=checked
llm.predict_acuity(context)
if a.limit: out=out.with_name(out.name+"_smoke")
out.mkdir(parents=True,exist_ok=False)
meta=dict(base,model_official=OFFICIAL,model_served=SERVED,runtime="vLLM 0.24.0 :8014",
          snapshot=snap.name,prefill_suffix="",limit=a.limit,concurrency=a.concurrency,
          note="direct, same ordered stays and labels as NVFP4 big, thinking off")
(out/"meta.json").write_text(json.dumps(meta,indent=2)+"\n")
import medicalexplainer.evaluator as evaluator
evaluator.RESULTS_DIR=out
def run(records,name):
    ds.records=records
    csv=Evaluator().evaluate([SERVED],ds,backend="vllm",use_subtasks=False,think=False,concurrency=a.concurrency,limit=None)
    d=pd.read_csv(csv)
    pd.testing.assert_frame_equal(d[keys],labels(records))
    probs=probabilities_from_logprobs(d[[f"logprobs_{k}" for k in range(1,6)]].to_numpy())
    assert (probs.argmax(axis=1)+1==d.predicted_acuity).all()
    csv.rename(out/f"{name}.csv")
    d["model"]=OFFICIAL
    d.to_csv(out/f"{name}_scored.csv",index=False)
    print(name,len(d),"verified")
if a.limit: run(test_recs[:a.limit],"smoke_test")
else:
    run(cal_recs,"cal")
    run(test_recs,"test")
