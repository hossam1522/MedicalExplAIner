#!/usr/bin/env python3
"""Improvement experiments for the ESI triage paper (CPU only).

Adds: (a) stronger local models on the same big temporal split (Qwen3.6-35B-A3B,
Nemotron 3.5 Decision 8B); (b) hybrid stacking of tabular features with LLM
log-probability features, with out-of-fold conformal calibration; (c) the
TFM-style ESI-1 asymmetric-cost safeguard.

Run from the repository root:  .venv/bin/python scripts/analysis/improvement_analysis.py
Outputs: results/final_analysis/improvement_analysis.json + IMPROVEMENT_TABLES.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, cohen_kappa_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.analysis.final_analysis import (  # noqa: E402
    LOGP, SEED, conformal_block, deferral_stats, ece, fit_T, point_metrics, temper,
)

OUT = ROOT / "results" / "final_analysis"
NOMINAL = 0.90
ARMS = {
    "nvfp4": ("study_nvfp4_direct_big", "NVFP4"),
    "gemma": ("study_gemma4_direct_big", "Gemma 4 E4B"),
    "qwen36": ("study_qwen36_direct_big", "Qwen3.6-35B-A3B"),
}


def load(arm):
    base = ROOT / "results" / arm
    return pd.read_csv(base / "cal.csv"), pd.read_csv(base / "test.csv")


def arm_logprob(arm_key, label):
    cal, test = load(ARMS[arm_key][0])
    yc = cal.ground_truth_acuity.to_numpy(int)
    yt = test.ground_truth_acuity.to_numpy(int)
    lc = cal[LOGP].to_numpy(float); lt = test[LOGP].to_numpy(float)
    T, _ = fit_T(lc, yc)
    pc, pt = temper(lc, T), temper(lt, T)
    pred = pt.argmax(1) + 1
    cb = conformal_block(pc, yc, pt, yt)
    res = {
        "label": label, "T_star": T, "point": point_metrics(pred, yt),
        "conformal": {k: v for k, v in cb.items() if k != "sets"},
        "deferral": {f"urg{u}_w{mw}": deferral_stats(cb["sets"], yt, pred, mw, u)
                     for u, mw in [(0, 1), (2, 1)]},
        "recall_by_true": {int(a): float((pred[yt == a] == a).mean()) for a in sorted(set(yt))},
    }
    return res, pc, pt, pred, yt


DECISIONS = {
    "nemotron_decision": ("study_nemo_decision_big", "Nemotron 3.5 Decision 8B"),
    "intern_decision": ("study_intern_decision_big", "Intern-Decision-4B"),
    "tdecision": ("study_tdecision_big", "T-Decision-1-9B"),
    "laya_sft": ("study_laya_sft_big", "Laya-SFT (Snapcall, 12.6k)"),
}


def arm_decision(study_dir, label):
    """Decision-model arm: probabilities in prob_1..prob_5 on the shared big split."""
    base = ROOT / "results" / study_dir
    cal = pd.read_csv(base / "cal.csv"); test = pd.read_csv(base / "test.csv")
    yc = cal.ground_truth_acuity.to_numpy(int); yt = test.ground_truth_acuity.to_numpy(int)
    pc = cal[[f"prob_{i}" for i in range(1, 6)]].to_numpy(float)
    pt = test[[f"prob_{i}" for i in range(1, 6)]].to_numpy(float)
    pc = pc / np.clip(pc.sum(1, keepdims=True), 1e-12, None)
    pt = pt / np.clip(pt.sum(1, keepdims=True), 1e-12, None)
    lc = np.log(np.clip(pc, 1e-12, 1)); lt = np.log(np.clip(pt, 1e-12, 1))
    T, _ = fit_T(lc, yc)
    pc_t, pt_t = temper(lc, T), temper(lt, T)
    pred = pt_t.argmax(1) + 1
    cb = conformal_block(pc_t, yc, pt_t, yt)
    res = {
        "label": label, "study_dir": study_dir, "supervised": study_dir == "study_laya_sft_big",
        "T_star": T,
        "point": point_metrics(pred, yt),
        "point_raw": point_metrics(pt.argmax(1) + 1, yt),
        "conformal": {k: v for k, v in cb.items() if k != "sets"},
        "deferral": {f"urg{u}_w{mw}": deferral_stats(cb["sets"], yt, pred, mw, u)
                     for u, mw in [(0, 1), (2, 1)]},
        "recall_by_true": {int(a): float((pred[yt == a] == a).mean()) for a in sorted(set(yt))},
    }
    return res, pc, pt, pred, yt


def build_tabular(stay_ids):
    ed = pd.read_csv(ROOT / "data" / "edstays.csv", usecols=["stay_id", "gender", "arrival_transport"])
    tri = pd.read_csv(ROOT / "data" / "triage.csv",
                      usecols=["stay_id", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain", "chiefcomplaint"])
    tri["pain"] = pd.to_numeric(tri["pain"], errors="coerce")
    f = ed.merge(tri, on="stay_id", how="inner").set_index("stay_id")
    return f.reindex(stay_ids).reset_index(drop=True)


NUM = ["heartrate", "resprate", "o2sat", "sbp", "dbp", "pain"]
CAT = ["gender", "arrival_transport", "chiefcomplaint"]


def make_features(dfs):
    """dfs: list of either tabular dataframe or LLM-prob dataframe."""
    tab = build_tabular(dfs[0]["stay_id"].to_numpy())
    parts = [tab]
    names = []
    for name, df in dfs[1]:
        parts.append(df.reset_index(drop=True)); names += list(df.columns)
    return pd.concat(parts, axis=1), names


def classifier_probabilities(cal, test, llm_parts_cal, llm_parts_test, clf, *, oof=True):
    """Return calibration and final test scores. The standalone audit uses in-sample calibration."""
    Xc = pd.concat([build_tabular(cal["stay_id"].to_numpy())] + [d.reset_index(drop=True) for d in llm_parts_cal], axis=1)
    Xt = pd.concat([build_tabular(test["stay_id"].to_numpy())] + [d.reset_index(drop=True) for d in llm_parts_test], axis=1)
    extra = sum([list(d.columns) for d in llm_parts_cal], [])
    num_cols = NUM + extra
    yc = cal.ground_truth_acuity.to_numpy(int)

    def pipe():
        pre = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                                                   sparse_output=False))]), CAT),
        ])
        est = (LogisticRegression(max_iter=3000, C=1.0) if clf == "logreg"
               else HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
                                                   l2_regularization=1.0, random_state=SEED))
        return Pipeline([("pre", pre), ("clf", est)])

    def predict(model, frame):
        probs = np.zeros((len(frame), 5))
        probs[:, model.classes_.astype(int) - 1] = model.predict_proba(frame)
        return probs

    if oof:
        pc = np.zeros((len(Xc), 5))
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        for tr, te in skf.split(Xc, yc):
            m = pipe().fit(Xc.iloc[tr], yc[tr])
            pc[te] = predict(m, Xc.iloc[te])
    final = pipe().fit(Xc, yc)
    return pc if oof else predict(final, Xc), predict(final, Xt)


def hybrid(name, cal, test, llm_parts_cal, llm_parts_test, clf="logreg"):
    yc = cal.ground_truth_acuity.to_numpy(int); yt = test.ground_truth_acuity.to_numpy(int)
    oof, pt = classifier_probabilities(cal, test, llm_parts_cal, llm_parts_test, clf)
    pred = pt.argmax(1) + 1
    cb = conformal_block(oof, yc, pt, yt)
    return {
        "label": name, "point": point_metrics(pred, yt),
        "conformal": {k: v for k, v in cb.items() if k != "sets"},
        "deferral": {f"urg{u}_w{mw}": deferral_stats(cb["sets"], yt, pred, mw, u)
                     for u, mw in [(0, 1), (2, 1)]},
    }


def safeguard(df_cal, df_test, T):
    """TFM asymmetric-cost rule: if P(ESI=1) > tau, force ESI 1."""
    yc = df_cal.ground_truth_acuity.to_numpy(int); yt = df_test.ground_truth_acuity.to_numpy(int)
    pt = temper(df_test[LOGP].to_numpy(float), T)
    base = pt.argmax(1) + 1
    rows = []
    for tau in [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30]:
        force = pt[:, 0] > tau
        if force.mean() >= 0.99:
            rows.append({"tau": tau, "forced_frac": float(force.mean()), "sensitivity_esi1": 1.0,
                         "exact": float((np.ones(len(yt)) == yt).mean()), "qwk": 0.0,
                         "macro_f1": float(f1_score(yt, np.ones(len(yt)), average="macro"))})
            continue
        pred = np.where(force, 1, base)
        rows.append({
            "tau": tau, "forced_frac": float(force.mean()),
            "sensitivity_esi1": float((pred[yt == 1] == 1).mean()),
            "exact": float((pred == yt).mean()),
            "qwk": float(cohen_kappa_score(yt, pred, weights="quadratic")),
            "macro_f1": float(f1_score(yt, pred, average="macro")),
        })
    return {
        "base": {"sensitivity_esi1": float((base[yt == 1] == 1).mean()),
                 "exact": float((base == yt).mean()),
                 "qwk": float(cohen_kappa_score(yt, base, weights="quadratic")),
                 "macro_f1": float(f1_score(yt, base, average="macro"))},
        "grid": rows,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"arms": {}, "hybrid": {}, "safeguard": {}, "safeguard_T1": {}}

    probs = {}
    for key in ARMS:
        res, pc, pt, pred, yt = arm_logprob(key, ARMS[key][1])
        out["arms"][key] = res
        probs[key] = pt

    for key, (study_dir, label) in DECISIONS.items():
        if (ROOT / "results" / study_dir / "test.csv").exists():
            res, pc, pt, pred, yt = arm_decision(study_dir, label)
            out["arms"][key] = res
            probs[key] = pt

    # ---- hybrid stacking -----------------------------------------------------
    nv_c, nv_t = load(ARMS["nvfp4"][0])
    qw_c, qw_t = load(ARMS["qwen36"][0])
    gm_c, gm_t = load(ARMS["gemma"][0])
    nc_c, nc_t = load("study_nemo_decision_big") if "nemotron_decision" in out["arms"] else (None, None)

    def lp(df, pref):
        a = df[LOGP].to_numpy(float); a = np.where(np.isfinite(a), a, -30.0)
        return pd.DataFrame(a, columns=[f"{pref}{i}" for i in range(5)])

    def pr(df, pref):
        return pd.DataFrame(df[[f"prob_{i}" for i in range(1, 6)]].to_numpy(float),
                            columns=[f"{pref}{i}" for i in range(5)])

    specs = [
        ("logreg tabular", nv_c, nv_t, [], []),
        ("logreg +NVFP4", nv_c, nv_t, [lp(nv_c, "nv")], [lp(nv_t, "nv")]),
        ("logreg +Qwen36", nv_c, nv_t, [lp(qw_c, "qw")], [lp(qw_t, "qw")]),
        ("logreg +NVFP4+Qwen36", nv_c, nv_t,
         [lp(nv_c, "nv"), lp(qw_c, "qw")], [lp(nv_t, "nv"), lp(qw_t, "qw")]),
        ("logreg +all LLM", nv_c, nv_t,
         [lp(nv_c, "nv"), lp(qw_c, "qw"), lp(gm_c, "gm")],
         [lp(nv_t, "nv"), lp(qw_t, "qw"), lp(gm_t, "gm")]),
    ]
    if nc_c is not None:
        specs.append(("logreg +all LLM +decision", nv_c, nv_t,
                      [lp(nv_c, "nv"), lp(qw_c, "qw"), lp(gm_c, "gm"), pr(nc_c, "nd")],
                      [lp(nv_t, "nv"), lp(qw_t, "qw"), lp(gm_t, "gm"), pr(nc_t, "nd")]))
    for name, xc, xt, a, b in specs:
        out["hybrid"][name] = hybrid(name, xc, xt, a, b, "logreg")
    # HistGB hybrids for the two strongest variants
    out["hybrid"]["histgb tabular"] = hybrid("histgb tabular", nv_c, nv_t, [], [], "histgb")
    out["hybrid"]["histgb +all LLM"] = hybrid(
        "histgb +all LLM", nv_c, nv_t, [lp(nv_c, "nv"), lp(qw_c, "qw"), lp(gm_c, "gm")],
        [lp(nv_t, "nv"), lp(qw_t, "qw"), lp(gm_t, "gm")], "histgb")

    # ---- ESI-1 safeguard on NVFP4 (T=1, as in the TFM) -----------------------
    nv_res = out["arms"]["nvfp4"]
    out["safeguard"] = safeguard(nv_c, nv_t, nv_res["T_star"])
    out["safeguard_T1"] = safeguard(nv_c, nv_t, 1.0)

    def dflt(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    (OUT / "improvement_analysis.json").write_text(json.dumps(out, indent=1, default=dflt))

    def pct(x):
        return "—" if x is None else f"{100 * x:.2f} %"

    lines = ["# Improvement experiments (generated)", "",
             "## Arms on the big temporal split (test n=6,000)", "",
             "| Model | Exact | Within-1 | QWK | Undertriage | T* | ECE | Coverage | Width | Ret. urg=2 | Und. ret. urg=2 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, a in out["arms"].items():
        d = a["deferral"]["urg2_w1"]
        lines.append(f"| {a['label']} | {pct(a['point']['exact'])} | {pct(a['point']['within_one'])} | "
                     f"{a['point']['qwk']:.4f} | {pct(a['point']['undertriage'])} | {a['T_star']:.0f} | "
                     f"{a['conformal']['ece']:.4f} | {pct(a['conformal']['coverage'])} | "
                     f"{a['conformal']['mean_width']:.3f} | {pct(d['retention'])} | {pct(d['undertriage_retained'])} |")
    lines += ["", "## Hybrid stacking (logistic regression on tabular + LLM features; out-of-fold conformal)", "",
              "| Model | Exact | Within-1 | QWK | Undertriage | ECE | Coverage | Width |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, a in out["hybrid"].items():
        lines.append(f"| {a['label']} | {pct(a['point']['exact'])} | {pct(a['point']['within_one'])} | "
                     f"{a['point']['qwk']:.4f} | {pct(a['point']['undertriage'])} | "
                     f"{a['conformal']['ece']:.4f} | {pct(a['conformal']['coverage'])} | {a['conformal']['mean_width']:.3f} |")
    lines += ["", "## ESI-1 safeguard on NVFP4 (P(ESI=1)>tau -> force ESI 1), T=1", "",
              "| tau | forced | sens ESI1 | exact | QWK | macro-F1 |", "|---:|---:|---:|---:|---:|---:|"]
    for r in out["safeguard_T1"]["grid"]:
        lines.append(f"| {r['tau']:.2f} | {pct(r['forced_frac'])} | {r['sensitivity_esi1']:.3f} | {r['exact']:.4f} | {r['qwk']:.4f} | {r['macro_f1']:.4f} |")
    (OUT / "IMPROVEMENT_TABLES.md").write_text("\n".join(lines))
    print("IMPROVEMENT_DONE")
    print(json.dumps({"arms": {k: {"exact": round(v["point"]["exact"], 4), "qwk": round(v["point"]["qwk"], 4)} for k, v in out["arms"].items()},
                      "hybrid": {k: {"exact": round(v["point"]["exact"], 4), "qwk": round(v["point"]["qwk"], 4),
                                     "cov": round(v["conformal"]["coverage"], 4), "width": round(v["conformal"]["mean_width"], 3)}
                                 for k, v in out["hybrid"].items()}}, indent=1))


if __name__ == "__main__":
    main()
