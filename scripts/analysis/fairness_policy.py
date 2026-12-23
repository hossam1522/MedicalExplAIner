"""Audit group metrics, pooled coverage and confidence-based review on the main split.

Reproduce the archived results from the project root (BLAS threading affects LogisticRegression).

    OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 .venv/bin/python scripts/analysis/fairness_policy.py
"""
import sys, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import cohen_kappa_score
from scripts.analysis.final_analysis import (LOGP, SEED, build_features, point_metrics,
                                             conformal_block, fit_T, temper, deferral_stats)

OUT = ROOT / "results" / "final_analysis"
cal = pd.read_csv(ROOT / "results/study_nvfp4_direct_big/cal.csv")[["subject_id","stay_id","ground_truth_acuity"]]
test = pd.read_csv(ROOT / "results/study_nvfp4_direct_big/test.csv")[["subject_id","stay_id","ground_truth_acuity"]]
yc = cal.ground_truth_acuity.to_numpy(int); yt = test.ground_truth_acuity.to_numpy(int)
ed = pd.read_csv(ROOT / "data/edstays.csv", usecols=["stay_id","gender","race"])
ed = ed.set_index("stay_id")
sex_t = ed.reindex(test.stay_id.to_numpy())["gender"].fillna("UNK").to_numpy()
race_t = ed.reindex(test.stay_id.to_numpy())["race"].fillna("UNKNOWN").astype(str).str.upper().to_numpy()
race_t = np.where(race_t == "WHITE", "WHITE", "NONWHITE")
print("race counts", pd.Series(race_t).value_counts().to_dict(), "sex", pd.Series(sex_t).value_counts().to_dict(), flush=True)
edc = pd.read_csv(ROOT / "data/edstays.csv", usecols=["stay_id","gender","race"]).set_index("stay_id")
sex_c = edc.reindex(cal.stay_id.to_numpy())["gender"].fillna("UNK").to_numpy()
race_c = edc.reindex(cal.stay_id.to_numpy())["race"].fillna("UNKNOWN").astype(str).str.upper().to_numpy()
race_c = np.where(race_c == "WHITE", "WHITE", "NONWHITE")

# ---- tabular + hybrid features (match final_analysis / improvement_analysis) ----
stay_ids = list(cal.stay_id) + list(test.stay_id)
X = build_features(stay_ids)
n_cal = len(cal)
Xc = X.iloc[:n_cal].drop(columns=["stay_id"]).reset_index(drop=True)
Xt = X.iloc[n_cal:].drop(columns=["stay_id"]).reset_index(drop=True)
NUM = ["heartrate","resprate","o2sat","sbp","dbp","pain"]; CAT = ["gender","arrival_transport","chiefcomplaint"]

def prep(extra_c=None, extra_t=None):
    Xc2 = Xc.copy(); Xt2 = Xt.copy(); num = list(NUM)
    if extra_c is not None:
        Xc2 = pd.concat([Xc2, extra_c.reset_index(drop=True)], axis=1)
        Xt2 = pd.concat([Xt2, extra_t.reset_index(drop=True)], axis=1)
        num += list(extra_c.columns)
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False))]), CAT)])
    return Xc2, Xt2, pre

def full_probs(clf, pre, Xtr, ytr, Xte):
    pipe = Pipeline([("pre", pre), ("clf", clf)]).fit(Xtr, ytr)
    pr = pipe.predict_proba(Xte); classes = list(pipe.named_steps["clf"].classes_)
    full = np.zeros((len(Xte), 5))
    for j, c in enumerate(classes): full[:, int(c)-1] = pr[:, j]
    return full

# logistic + histgb tabular
Xc2, Xt2, pre = prep()
p_log_c = full_probs(LogisticRegression(max_iter=3000, C=1.0), pre, Xc2, yc, Xc2)
p_log_t = full_probs(LogisticRegression(max_iter=3000, C=1.0), pre, Xc2, yc, Xt2)
p_hgb_c = full_probs(HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0, random_state=SEED), pre, Xc2, yc, Xc2)
p_hgb_t = full_probs(HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0, random_state=SEED), pre, Xc2, yc, Xt2)

# hybrid histgb + all 3 LLM logprobs
nv_c = pd.read_csv(ROOT / "results/study_nvfp4_direct_big/cal.csv"); nv_t = pd.read_csv(ROOT / "results/study_nvfp4_direct_big/test.csv")
qw_c = pd.read_csv(ROOT / "results/study_qwen36_direct_big/cal.csv"); qw_t = pd.read_csv(ROOT / "results/study_qwen36_direct_big/test.csv")
gm_c = pd.read_csv(ROOT / "results/study_gemma4_direct_big/cal.csv"); gm_t = pd.read_csv(ROOT / "results/study_gemma4_direct_big/test.csv")
def lp(df, pref):
    a = df[LOGP].to_numpy(float); a = np.where(np.isfinite(a), a, -30.0)
    return pd.DataFrame(a, columns=[f"{pref}{i}" for i in range(5)])
ec = pd.concat([lp(nv_c,"nv"), lp(qw_c,"qw"), lp(gm_c,"gm")], axis=1)
et = pd.concat([lp(nv_t,"nv"), lp(qw_t,"qw"), lp(gm_t,"gm")], axis=1)
Xhc, Xht, preh = prep(ec, et)
hgb = lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0, random_state=SEED)
p_hyb_t = full_probs(hgb(), preh, Xhc, yc, Xht)
# OOF cal probs for conformal / threshold selection
oof = np.zeros((len(Xc2), 5))
for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(Xhc, yc):
    pipe = Pipeline([("pre", preh), ("clf", hgb())]).fit(Xhc.iloc[tr], yc[tr])
    pr = pipe.predict_proba(Xhc.iloc[te]); cl = list(pipe.named_steps["clf"].classes_)
    for j, c in enumerate(cl): oof[te, int(c)-1] = pr[:, j]

# LLM arms probabilities at T*
def arm_lp(dfc, dft, label):
    lc = dfc[LOGP].to_numpy(float); lt = dft[LOGP].to_numpy(float)
    T, _ = fit_T(lc, yc); pc = temper(lc, T); pt = temper(lt, T)
    return pc, pt, T

arms = {}
for lbl, f in [("nvfp4","study_nvfp4_direct_big"),("qwen36","study_qwen36_direct_big")]:
    dc = pd.read_csv(ROOT/f"results/{f}/cal.csv"); dt = pd.read_csv(ROOT/f"results/{f}/test.csv")
    pc, pt, T = arm_lp(dc, dt, lbl)
    arms[lbl] = {"cal": pc, "test": pt, "pred": pt.argmax(1)+1, "T": T}
laya_c = pd.read_csv(ROOT/"results/study_laya_sft_big/cal.csv"); laya_t = pd.read_csv(ROOT/"results/study_laya_sft_big/test.csv")
pcols = [f"prob_{i}" for i in range(1,6)]
arms["laya"] = {"cal": laya_c[pcols].to_numpy(float), "test": laya_t[pcols].to_numpy(float), "pred": laya_t.predicted_acuity.to_numpy(int), "T": 1.0, "ycal": laya_c.ground_truth_acuity.to_numpy(int)}
arms["logreg"] = {"cal": p_log_c, "test": p_log_t, "pred": p_log_t.argmax(1)+1, "T": 1.0}
arms["histgb"] = {"cal": p_hgb_c, "test": p_hgb_t, "pred": p_hgb_t.argmax(1)+1, "T": 1.0}
arms["hybrid"] = {"cal": oof, "test": p_hyb_t, "pred": p_hyb_t.argmax(1)+1, "T": 1.0}

def ratio(a, b):
    if b == 0: return None
    return float(a / b)

def fairness(y, pred, g, g1, g0):
    pos = np.isin(y, [1,2]); ppos = np.isin(pred, [1,2])
    m1, m0 = g==g1, g==g0
    dpr = ratio(ppos[m1].mean(), ppos[m0].mean())
    def tpr(m): return ppos[m & pos].mean() if (m & pos).sum() else np.nan
    def fpr(m): return ppos[m & ~pos].mean() if (m & ~pos).sum() else np.nan
    rs = []
    for num, den in [(tpr(m1), tpr(m0)), (tpr(m0), tpr(m1)), (fpr(m1), fpr(m0)), (fpr(m0), fpr(m1))]:
        if np.isfinite(num) and np.isfinite(den) and den > 0: rs.append(num/den)
    eor = float(np.clip(min(rs), 0, 1)) if rs else None
    return {"DPR": dpr, "EOR": eor}

res = {"groups": {"sex": {k:int(v) for k,v in pd.Series(sex_t).value_counts().items()},
                  "race": {k:int(v) for k,v in pd.Series(race_t).value_counts().items()}},
       "fairness": {}, "group_coverage": {}, "policy": {}, "bootstrap": {}}
metric_rows = []
for name, a in arms.items():
    pred = a["pred"]
    pm = point_metrics(pred, yt)
    fsex = fairness(yt, pred, sex_t, "F", "M")
    frace = fairness(yt, pred, race_t, "NONWHITE", "WHITE")
    res["fairness"][name] = {"sex": fsex, "race": frace, "point": pm}
    metric_rows.append({"model": name, **{k: round(v,4) for k,v in pm.items()},
                        "DPR_sex": None if fsex["DPR"] is None else round(fsex["DPR"],3),
                        "EOR_sex": None if fsex["EOR"] is None else round(fsex["EOR"],3),
                        "DPR_race": None if frace["DPR"] is None else round(frace["DPR"],3),
                        "EOR_race": None if frace["EOR"] is None else round(frace["EOR"],3)})
    print("FAIR", name, metric_rows[-1], flush=True)
    # conformal sets & group coverage
    ycal = a.get("ycal", yc)
    cb = conformal_block(a["cal"], ycal, a["test"], yt)
    sets = cb["sets"]
    cov = (sets[:,0] <= yt) & (yt <= sets[:,1])
    gc = {"overall": float(cov.mean())}
    for gname, garr in [("sex", sex_t), ("race", race_t)]:
        for gv in sorted(set(garr)):
            gc[f"{gname}={gv}"] = float(cov[garr == gv].mean())
    res["group_coverage"][name] = gc
    a["sets"] = sets
    # policy: confidence threshold chosen on cal to reach retained undertriage target
    pol = {}
    for target in [0.02, 0.05, 0.10]:
        cm = a["cal"].max(1); tm = a["test"].max(1)
        cp = a["cal"].argmax(1)+1; tp = a["test"].argmax(1)+1
        cu = (cp > ycal); tu = (tp > yt)
        best = None
        for t in np.unique(cm):
            ret = cm >= t
            if ret.sum() < 50: continue
            ru = cu[ret].mean()
            if ru <= target:
                cand = (ret.mean(), t)
                if best is None or cand[0] > best[0]: best = cand
        if best is not None:
            t = best[1]; ret = tm >= t
            pol[str(target)] = {"threshold": float(t), "cal_retention": float(best[0]),
                                "test_retention": float(ret.mean()),
                                "test_retained_undertriage": float(tu[ret].mean()) if ret.sum() else None,
                                "test_retained_exact": float((tp[ret]==yt[ret]).mean()) if ret.sum() else None,
                                "retained_n": int(ret.sum())}
        else:
            pol[str(target)] = None
    res["policy"][name] = pol
    print("POLICY", name, {k: (None if v is None else {kk: (round(vv,4) if isinstance(vv,float) else vv) for kk,vv in v.items()}) for k,v in pol.items()}, flush=True)

    # bootstrap clustered by subject
    subj = test.subject_id.to_numpy()
    rng = np.random.default_rng(SEED)
    us = np.unique(subj); idx_by_subj = {s: np.where(subj == s)[0] for s in us}
    ex, qk, un = [], [], []
    for _ in range(600):
        pick = rng.choice(us, size=len(us), replace=True)
        idx = np.concatenate([idx_by_subj[s] for s in pick])
        ex.append((pred[idx]==yt[idx]).mean()); qk.append(cohen_kappa_score(yt[idx], pred[idx], weights="quadratic")); un.append((pred[idx]>yt[idx]).mean())
    def ci(v): return [float(np.percentile(v,2.5)), float(np.percentile(v,97.5))]
    res["bootstrap"][name] = {"exact": ci(ex), "qwk": ci(qk), "undertriage": ci(un)}
    print("BOOT", name, {k: [round(x,3) for x in v] for k,v in res["bootstrap"][name].items()}, flush=True)

(OUT / "fairness_policy.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o,"item") else str(o)))
pd.DataFrame(metric_rows).to_csv(OUT / "fairness_table.csv", index=False)
print("FAIRNESS_POLICY_DONE", flush=True)
