"""Reproduce the hybrid analysis with saved, cross-fitted Laya features (CPU only).

From the project root run .venv/bin/python scripts/analysis/laya_oof_hybrid.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.analysis.improvement_analysis import (  # noqa: E402
    ARMS, LOGP, NOMINAL, OUT, SEED, hybrid, point_metrics,
)

RESULTS = ROOT / "results"
PROBS = [f"prob_{i}" for i in range(1, 6)]
LABELS = ["subject_id", "ground_truth_acuity"]
FOLDS = 5


def read(path):
    frame = pd.read_csv(RESULTS / path).set_index("stay_id")
    if not frame.index.is_unique:
        raise ValueError(f"Duplicate stay in {path}")
    if frame.index.hasnans or frame[LABELS].isna().any().any():
        raise ValueError(f"Missing identifier or label in {path}")
    return frame


def align(frame, ref, name):
    """Preserve reference order, including for the seeded hybrid splits."""
    if not frame.index.is_unique or len(frame) != len(ref):
        raise ValueError(f"Unexpected stay count or duplicates in {name}")
    frame = frame.reindex(ref.index)
    if not frame[LABELS].equals(ref[LABELS]):
        raise ValueError(f"Stay, subject or label mismatch in {name}")
    return frame


def probabilities(frame):
    p = frame[PROBS].to_numpy(float)
    if not (np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1)):
        raise ValueError("Invalid Laya probabilities")
    return p


def laya_features(cal, test):
    parts, predictions = [], []
    for k in range(FOLDS):
        part = read(f"laya_oof/fold{k}.csv")
        if len(part) != len(cal) // FOLDS:
            raise ValueError(f"Wrong size for fold {k}")
        parts.append(part)
        path = f"laya_oof/test_fold{k}.csv"
        predictions.append(probabilities(align(read(path), test, path)))
    oof = align(pd.concat(parts, verify_integrity=True), cal, "Laya OOF")
    avg = np.mean(predictions, axis=0)
    avg /= avg.sum(axis=1, keepdims=True)
    return [pd.DataFrame(p, columns=PROBS) for p in (probabilities(oof), avg)]


def llm_features(ref, split):
    parts = []
    for key in ("nvfp4", "qwen36", "gemma"):
        path = f"{ARMS[key][0]}/{split}.csv"
        lp = align(read(path), ref, path)[LOGP].to_numpy(float)
        parts.append(pd.DataFrame(np.where(np.isfinite(lp), lp, -30.0),
                                  columns=[f"{key}_{col}" for col in LOGP]))
    return parts


def score(path, ref):
    pred = align(read(path), ref, path).predicted_acuity
    if not pred.isin(range(1, 6)).all():
        raise ValueError(f"Invalid prediction in {path}")
    return point_metrics(pred.to_numpy(int), ref.ground_truth_acuity.to_numpy(int))


def robustness(cal, test):
    meta = json.loads((RESULTS / "study_laya_sft_big/meta.json").read_text())
    seeds = {str(s): score(f"laya_seeds/test_seed{s}.csv", test) for s in (101, 202)}
    seeds[str(meta["train"]["seed"])] = score("study_laya_sft_big/test.csv", test)
    values = pd.DataFrame.from_dict(seeds, orient="index").drop(columns="n")
    shared = set(cal.subject_id) & set(test.subject_id)
    subset = test[~test.subject_id.isin(shared)]
    sd = {"laya_sft": score("laya_subjdisjoint_test.csv", subset)}
    saved = json.loads((OUT / "final_analysis.json").read_text()).get("subject_disjoint", {})
    for key in ("nvfp4", "gemma"):
        if key not in saved:
            continue
        # Both full partitions must coincide before comparing the exclusions.
        base = ARMS[key][0]
        align(read(f"{base}/cal.csv"), cal, key)
        full = align(read(f"{base}/test.csv"), test, key)
        check = full.loc[subset.index]
        actual = point_metrics(check.predicted_acuity.to_numpy(int),
                               subset.ground_truth_acuity.to_numpy(int))
        if (saved[key]["overlap_subjects"] != len(shared) or
                actual != saved[key]["point"]):
            raise ValueError(f"Subject-disjoint results changed for {key}")
        sd[key] = saved[key]["point"]
    return {
        "train_n": meta["train"]["n"], "validation_n": meta["cal_n"],
        "seeds": seeds, "mean": values.mean().to_dict(),
        "sample_sd": values.std(ddof=1).to_dict(), "ddof": 1,
        "subject_disjoint": {"overlap_subjects": len(shared),
                             "cal_n_after": int((~cal.subject_id.isin(shared)).sum()),
                             "test_n_after": len(subset), "same_test_stays_verified": True,
                             "point": sd},
        "no_cc": {key: {"full": score(f"{ARMS[key][0]}/test.csv", test),
                        "no_cc": score(f"abl_llm_no_cc/{key}_no_cc_test.csv", test)}
                  for key in ("nvfp4", "qwen36")},
    }


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def write_table(output):
    lines = [
        "# Hybrid models with out-of-fold calibration", "",
        f"All models use the nine tabular fields on {output['cal_n']:,} development "
        f"and {output['test_n']:,} test stays. The LLMs are NVFP4, Qwen3.6 and Gemma 4 E4B. "
        "Laya features use one held-out prediction per development stay and the normalized "
        "mean of the fold models on test. Each hybrid uses its own out-of-fold threshold.", "",
        "| Model | Exact | Within-one | QWK | Undertriage | Overtriage | ECE | Coverage | Mean width |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    review = [
        "The width rule sends intervals spanning multiple levels for review. Urgency adds review of intervals "
        "containing ESI 1 or 2. Retention uses all test stays. Undertriage uses retained stays only.", "",
        "| Model | Width only, retained n | Retention | Undertriage | Width or urgency, retained n | Retention | Undertriage |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model in ("logreg", "histgb"):
        for key, features in [("all LLM", "LLMs"), ("Laya", "Laya"), ("all LLM +Laya", "LLMs + Laya")]:
            name = ("LogReg" if model == "logreg" else "HistGB") + " + " + features
            row = output["hybrid"][f"{model} +{key}"]
            p, c = row["point"], row["conformal"]
            lines.append(
                f"| {name} | {p['exact']:.2%} | {p['within_one']:.2%} | {p['qwk']:.4f} | "
                f"{p['undertriage']:.2%} | {p['overtriage']:.2%} | {c['ece']:.4f} | "
                f"{c['coverage']:.2%} | {c['mean_width']:.3f} |"
            )
            cells = [name]
            for rule in ("urg0_w1", "urg2_w1"):
                d = row["deferral"][rule]
                rate = d["undertriage_retained"]
                cells.extend([str(d["retained"]), f"{d['retention']:.2%}",
                              "—" if rate is None else f"{rate:.2%}"])
            review.append("| " + " | ".join(cells) + " |")
    (OUT / "LAYA_OOF_HYBRID.md").write_text("\n".join(lines + [""] + review) + "\n")


def main():
    cal, test = [read(f"{ARMS['nvfp4'][0]}/{s}.csv") for s in ("cal", "test")]
    if (len(cal), len(test)) != (14000, 6000) or not cal.index.intersection(test.index).empty:
        raise ValueError("Unexpected temporal split")
    robust = robustness(cal, test)
    lc, lt = laya_features(cal, test)
    ac, at = llm_features(cal, "cal"), llm_features(test, "test")
    output = {"cal_n": len(cal), "test_n": len(test), "laya_folds": FOLDS,
              "laya_fold_train_n": len(cal) - len(cal) // FOLDS,
              "laya_fold_holdout_n": len(cal) // FOLDS,
              "laya_test": "mean of fold probabilities, then row normalization",
              "hybrid_folds": 5, "seed": SEED, "nominal": NOMINAL, "hybrid": {}}
    baseline = json.loads((OUT / "improvement_analysis.json").read_text())["hybrid"]
    # Reuse the original preprocessing, OOF conformal scores and full refit.
    for features, xc, xt in [("all LLM", ac, at), ("Laya", [lc], [lt]),
                             ("all LLM +Laya", ac + [lc], at + [lt])]:
        for clf in ("histgb", "logreg"):
            name = f"{clf} +{features}"
            result = hybrid(name, cal.reset_index(), test.reset_index(), xc, xt, clf)
            if features == "all LLM":
                for metric in ("exact", "qwk"):
                    if round(result["point"][metric], 4) != round(baseline[name]["point"][metric], 4):
                        raise ValueError(f"Failed reproduction for {name} {metric}")
            output["hybrid"][name] = result
            print(name, result["point"], flush=True)
    save("laya_robustness.json", robust)
    save("laya_oof_hybrid.json", output)
    write_table(output)


if __name__ == "__main__":
    # Fix CPU thread counts because small BLAS differences can affect logistic convergence.
    with threadpool_limits(limits=4):
        main()
