"""Refit tabular models on the Laya training split, omitting one field at a time.

Reproduce the archived results from the project root (BLAS threading affects LogisticRegression).

    OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 .venv/bin/python scripts/analysis/tabular_ablations.py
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
from sklearn.metrics import cohen_kappa_score

BASE = Path.home() / "snapdatasets" / "triage_esi_laya"
SEED = 20261223
FIELDS = ["gender","arrival_transport","heartrate","resprate","o2sat","sbp","dbp","pain","chiefcomplaint"]
NUM = ["heartrate","resprate","o2sat","sbp","dbp","pain"]
CAT = ["gender","arrival_transport","chiefcomplaint"]

tr_ids = pd.read_csv(BASE / "train_ids.csv")
te_ids = pd.read_csv(BASE / "test_ids.csv")
ed = pd.read_csv(ROOT / "data" / "edstays.csv", usecols=["stay_id", "gender", "arrival_transport"])
tri = pd.read_csv(ROOT / "data" / "triage.csv", usecols=["stay_id", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain", "chiefcomplaint"])
tri["pain"] = pd.to_numeric(tri["pain"], errors="coerce")
feat = ed.merge(tri, on="stay_id", how="inner").set_index("stay_id")

def get_xy(ids):
    X = feat.reindex(ids.stay_id.to_numpy()).reset_index(drop=True)
    y = ids.ground_truth_acuity.to_numpy(int)
    return X, y

Xtr_full, ytr = get_xy(tr_ids)
Xte_full, yte = get_xy(te_ids)

def make_pipe(kind, drop_var):
    num = [c for c in NUM if c != drop_var]
    cat = [c for c in CAT if c != drop_var]
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False))]), cat),
    ])
    est = (LogisticRegression(max_iter=3000, C=1.0) if kind == "logreg"
           else HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
                                               l2_regularization=1.0, random_state=SEED))
    return Pipeline([("pre", pre), ("clf", est)])

def metrics(y, p):
    return {"exact": float((p == y).mean()), "within_one": float((np.abs(p - y) <= 1).mean()),
            "qwk": float(cohen_kappa_score(y, p, weights="quadratic")),
            "undertriage": float((p > y).mean()), "overtriage": float((p < y).mean())}

variants = [("full", None), ("no_cc", "chiefcomplaint")] + [(f"drop_{v}", v) for v in FIELDS if v != "chiefcomplaint"]
out = {"variants": variants, "logreg": {}, "histgb": {}}
cols_out = []
for name, drop in variants:
    cols_tr = [c for c in FIELDS if c != drop]
    cols_te = cols_tr
    row = {"variant": name, "dropped": drop or "none"}
    for kind in ["logreg", "histgb"]:
        pipe = make_pipe(kind, drop)
        pipe.fit(Xtr_full[cols_tr], ytr)
        pred = pipe.predict(Xte_full[cols_te])
        m = metrics(yte, pred)
        out[kind][name] = m
        row[f"{kind}_exact"] = round(m["exact"], 4); row[f"{kind}_qwk"] = round(m["qwk"], 4); row[f"{kind}_under"] = round(m["undertriage"], 4)
        print(name, kind, {k: round(v, 4) for k, v in m.items()}, flush=True)
    cols_out.append(row)
outdir = ROOT / "results" / "final_analysis"
(outdir / "tabular_ablations.json").write_text(json.dumps(out, indent=1))
pd.DataFrame(cols_out).to_csv(outdir / "tabular_ablations.csv", index=False)
print("TABULAR_ABL_DONE", flush=True)
