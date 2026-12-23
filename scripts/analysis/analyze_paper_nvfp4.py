"""Offline evaluation of the pilot and expanded temporal arms."""
import json, os, sys
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path.home() / "MedicalExplAIner"
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from medicalexplainer.conformal import OrdinalConformal, probabilities_from_logprobs, metrics, defer

GRID = [1,2,3,5,8,12,20]
LP = [f"logprobs_{k}" for k in range(1,6)]
KEYS = ["subject_id","stay_id","ground_truth_acuity"]
ADMIT = ["ADMITTED","TRANSFER","EXPIRED"]
OUT = Path("/tmp/paper_nvfp4.json")
ed = pd.read_csv(ROOT/"data/edstays.csv", usecols=["subject_id","stay_id","intime","gender","disposition","hadm_id"])
result = dict(nominal=0.90, grid=GRID, ece_bins=10, admitted_dispositions=ADMIT, arms={})
reference = {}

def load_split(arm, part):
    base = ROOT/"results"/f"study_nvfp4_{arm}"
    cols = KEYS+["predicted_acuity"]+LP
    raw = pd.read_csv(base/f"{part}.csv",usecols=cols)
    d = pd.read_csv(base/f"{part}_scored.csv",usecols=cols)
    pd.testing.assert_frame_equal(raw,d,check_exact=False,rtol=1e-12,atol=1e-14)
    merged = d.merge(ed,on="stay_id",how="left",validate="one_to_one",indicator=True,suffixes=("","_ed"))
    m = merged.loc[merged._merge=="both"].reset_index(drop=True)
    lost = len(d)-len(m)
    if lost:
        print(f"{arm} {part}: join perdió {lost} filas",file=sys.stderr)
    assert (m.subject_id==m.subject_id_ed).all()
    assert m.gender.isin(["F","M"]).all() and m.intime.notna().all()
    assert m.ground_truth_acuity.isin(range(1,6)).all()
    assert (m[LP].to_numpy().argmax(axis=1)+1==m.predicted_acuity).all()
    key = m[KEYS].reset_index(drop=True)
    pd.testing.assert_frame_equal(reference[part],key)
    audit = dict(input_n=len(d),matched_n=len(m),lost=lost,by_gender=m.gender.value_counts().to_dict(),
                 missing_disposition=int(m.disposition.isna().sum()))
    return m, audit

def outcome(d):
    a = d.disposition.isin(ADMIT)
    h = d.hadm_id.notna()
    return dict(n=len(d),admitted_n=int(a.sum()),admitted=float(a.mean()),
                hadm_present_n=int(h.sum()),hadm_present=float(h.mean()))

def summary(d):
    return f"n={d['n']} adm={d['admitted']:.2%} hadm={d['hadm_present']:.2%}"

tri=pd.read_csv(ROOT/"data/triage.csv",usecols=["subject_id","stay_id","acuity"]).dropna(subset=["acuity"])
eligible=ed.merge(tri,on=["subject_id","stay_id"],validate="one_to_one").sort_values("intime",kind="stable")
for arm in ("direct","subtasks","direct_big"):
    N=20000 if arm=="direct_big" else 5000
    reference.clear()
    cut=int(N*0.7)
    for name,d in [("cal",eligible.tail(N).iloc[:cut]),("test",eligible.tail(N).iloc[cut:])]:
        reference[name]=d.rename(columns={"acuity":"ground_truth_acuity"})[KEYS].astype(int).reset_index(drop=True)
    cal, ca = load_split(arm,"cal")
    test, ta = load_split(arm,"test")
    assert cal.intime.max()<=test.intime.min() and set(cal.stay_id).isdisjoint(test.stay_id)
    yc = cal.ground_truth_acuity.to_numpy(int)
    yt = test.ground_truth_acuity.to_numpy(int)
    pred = test.predicted_acuity.to_numpy(int)
    lp = cal[LP].to_numpy(float)
    probs = {t:probabilities_from_logprobs(lp/t) for t in GRID}
    nll = {t:float(-np.log(p[np.arange(len(yc)),yc-1]).mean()) for t,p in probs.items()}
    T = min(nll,key=nll.get)
    pc, pt = probs[T], probabilities_from_logprobs(test[LP].to_numpy(float)/T)
    res = result["arms"][arm] = dict(join=dict(cal=ca,test=ta),cal_nll=nll,T_star=T,methods={})
    assert ca["lost"]==ta["lost"]==ca["missing_disposition"]==ta["missing_disposition"]==0
    shared=set(cal.subject_id)&set(test.subject_id)
    res.update(shared_subjects=len(shared),return_visits=int(test.subject_id.isin(shared).sum()),
        class1_hits=int(((yt==1)&(pred==1)).sum()),cal_exact=float((cal.predicted_acuity==yc).mean()))
    if arm=="direct": pilot=pd.concat([cal,test],ignore_index=True)
    if arm=="direct_big":
        pd.testing.assert_frame_equal(test.tail(len(pilot))[KEYS].reset_index(drop=True),pilot[KEYS])
        res["pilot_in_big_test"]=len(pilot)
    print(f"{arm} cal/test={len(cal)}/{len(test)} pérdidas={ca['lost']}/{ta['lost']} T*={T} NLL={nll[T]:.6f}")
    for method in ("pooled","mondrian"):
        grouped = method=="mondrian"
        fit = OrdinalConformal.fit(pc,yc,coverage=result["nominal"],groups=cal.gender if grouped else None)
        sets = fit.predict(pt,groups=test.gender if grouped else None)
        def evaluate(mask):
            stats = metrics(pt[mask],yt[mask],sets[mask],prediction=pred[mask],bins=result["ece_bins"])
            return {k:stats[k] for k in ("n","coverage","mean_width","exact","ece","undertriage","within_one","qwk","overtriage")}
        s = evaluate(np.ones(len(test),dtype=bool))
        s["covered_n"]=int(((sets[:,0]<=yt)&(yt<=sets[:,1])).sum())
        s["threshold"] = fit.by_group if grouped else fit.threshold
        s["by_gender"] = {g:evaluate(test.gender.to_numpy()==g) for g in ("F","M")}
        b = s["deferral"] = {f"urg{u}_maxw1":float(defer(sets,max_width=1,urgent=u).mean()) for u in (0,2)}
        res["methods"][method]=s
        print(f" {method} cov={s['coverage']:.2%} ancho={s['mean_width']:.4f} exact={s['exact']:.2%} ECE={s['ece']:.5f} under={s['undertriage']:.2%} def(0/1,2/1)={b['urg0_maxw1']:.2%}/{b['urg2_maxw1']:.2%}")
        print("  cov/ancho/under "+" ".join(f"{g} {v['coverage']:.2%}/{v['mean_width']:.4f}/{v['undertriage']:.2%}" for g,v in s["by_gender"].items()))
    discord = {k:outcome(test[m]) for k,m in (("under",pred>yt),("over",pred<yt),("agree",pred==yt))}
    esi = {int(k):outcome(d) for k,d in test.groupby("ground_truth_acuity")}
    res["outcomes"] = dict(overall=outcome(test),by_discordance=discord,by_acuity=esi)
    print(" total "+summary(res["outcomes"]["overall"]))
    for k,v in discord.items():
        print(f" {k} "+summary(v))
    print(" admisión por ESI "+" ".join(f"{k}={v['admitted_n']}/{v['n']} ({v['admitted']:.2%})" for k,v in esi.items()))
OUT.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
print(OUT)
