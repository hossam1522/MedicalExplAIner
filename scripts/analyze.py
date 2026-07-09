"""Analyse MedicalExplAIner result CSVs → metrics, fairness, figures for the TFM.

Computes, per (model, strategy):
  - accuracy, per-class & macro precision/recall/F1
  - Quadratic Weighted Kappa (ordinal agreement)
  - confusion matrix (PNG)
  - mean confidence from softmax-normalised P(ESI=v) over {1..5}
  - fairness: Demographic Parity Ratio (DPR) & Equalized Odds Ratio (EOR)
    for gender (F vs M) and race (white vs non-white), positive class = high
    severity {ESI 1,2}.

Inputs: a directory of results_*.csv files + sample_meta.csv (stay_id→acuity,
gender,race). Outputs: <out>/metrics_summary.csv, fairness_summary.csv,
per_class_f1.csv, and figures/*.png.

Usage: python analyze.py <results_dir> <sample_meta.csv> <out_dir>
"""
import glob
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

CLASSES = [1, 2, 3, 4, 5]
HIGH = {1, 2}  # high-severity positive class for fairness


def _softmax_probs(row) -> dict:
    """Softmax-normalised P(ESI=v) over the acuity vocabulary {1..5}."""
    lps = {}
    for v in CLASSES:
        val = row.get(f"logprobs_{v}", "")
        try:
            lps[v] = float(val)
        except (ValueError, TypeError):
            lps[v] = float("-inf")
    exps = {v: (math.exp(lp) if lp != float("-inf") else 0.0) for v, lp in lps.items()}
    z = sum(exps.values())
    if z <= 0:
        return {v: float("nan") for v in CLASSES}
    return {v: exps[v] / z for v in CLASSES}


def _clean_pred(x):
    """Coerce predicted_acuity to int 1..5, else NaN."""
    try:
        v = int(float(x))
        return v if v in CLASSES else np.nan
    except (ValueError, TypeError):
        return np.nan


def _pred_from_logprobs(row):
    """Prediction = argmax of the per-class logprobs (the model's actual
    highest-probability ESI token). This is the principled, methodology-aligned
    prediction and is robust for reasoning models, whose free-text answer parse
    is unreliable (digits appear inside the <think> chain). Falls back to the
    parsed text prediction only when no logprobs are present."""
    best_v, best_lp = np.nan, float("-inf")
    have = False
    for v in CLASSES:
        try:
            lp = float(row.get(f"logprobs_{v}", ""))
        except (ValueError, TypeError):
            continue
        have = True
        if lp > best_lp:
            best_lp, best_v = lp, v
    if have:
        return float(best_v)
    return _clean_pred(row.get("predicted_acuity"))


def _ratio(a: float, b: float) -> float:
    if b == 0 or np.isnan(a) or np.isnan(b):
        return float("nan")
    return a / b


def _dpr(df, group_col, g1, g0) -> float:
    """Demographic Parity Ratio: P(pred high | g1) / P(pred high | g0)."""
    p1 = df[df[group_col] == g1]["pred_high"].mean()
    p0 = df[df[group_col] == g0]["pred_high"].mean()
    return _ratio(p1, p0)


def _rate(df, truth_pos: bool):
    """Return TPR (among true-high) or FPR (among true-low)."""
    sub = df[df["true_high"] == truth_pos]
    if len(sub) == 0:
        return float("nan")
    return sub["pred_high"].mean()


def _eor(df, group_col, g1, g0) -> float:
    """Equalized Odds Ratio: min(TPR ratio, FPR ratio) across groups (Fairlearn convention)."""
    d1, d0 = df[df[group_col] == g1], df[df[group_col] == g0]
    tpr1, tpr0 = _rate(d1, True), _rate(d0, True)
    fpr1, fpr0 = _rate(d1, False), _rate(d0, False)
    tpr_r = min(_ratio(tpr1, tpr0), _ratio(tpr0, tpr1)) if tpr0 and tpr1 else float("nan")
    fpr_r = min(_ratio(fpr1, fpr0), _ratio(fpr0, fpr1)) if fpr0 and fpr1 else float("nan")
    return min(tpr_r, fpr_r)


def main() -> None:
    results_dir, meta_path, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    meta = pd.read_csv(meta_path)[["stay_id", "gender", "race"]].copy()
    meta["race_group"] = np.where(
        meta["race"].str.upper().str.startswith("WHITE"), "white", "non-white"
    )

    files = sorted(glob.glob(os.path.join(results_dir, "results_*.csv")))
    if not files:
        print("No results_*.csv found in", results_dir)
        sys.exit(1)

    rows = []
    for f in files:
        df = pd.read_csv(f)
        rows.append(df)
    data = pd.concat(rows, ignore_index=True)
    data["strategy"] = np.where(data["use_subtasks"].astype(str) == "True", "subtasks", "direct")
    data["pred"] = data.apply(_pred_from_logprobs, axis=1)
    data["gt"] = data["ground_truth_acuity"].astype(int)
    data = data.merge(meta, on="stay_id", how="left")

    metric_rows, fairness_rows, perclass_rows = [], [], []

    for (model, strat), g in data.groupby(["model", "strategy"]):
        n_total = len(g)
        valid = g.dropna(subset=["pred"]).copy()
        n_valid = len(valid)
        parse_fail = n_total - n_valid
        if n_valid == 0:
            print(f"skip {model}/{strat}: no valid predictions")
            continue
        y_true = valid["gt"].astype(int).to_numpy()
        y_pred = valid["pred"].astype(int).to_numpy()

        acc = float((y_true == y_pred).mean())
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=CLASSES, average=None, zero_division=0
        )
        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=CLASSES, average="macro", zero_division=0
        )
        qwk = cohen_kappa_score(y_true, y_pred, labels=CLASSES, weights="quadratic")

        # Mean confidence (softmax P of the chosen class)
        probs = valid.apply(_softmax_probs, axis=1)
        mean_conf = float(np.nanmean([pr.get(int(pv), np.nan) for pr, pv in zip(probs, y_pred)]))

        metric_rows.append({
            "model": model, "strategy": strat, "n": n_valid, "parse_fail": parse_fail,
            "accuracy": round(acc, 4), "macro_precision": round(macro_p, 4),
            "macro_recall": round(macro_r, 4), "macro_f1": round(macro_f1, 4),
            "qwk": round(float(qwk), 4), "mean_confidence": round(mean_conf, 4),
        })
        for i, c in enumerate(CLASSES):
            perclass_rows.append({
                "model": model, "strategy": strat, "esi": c,
                "precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                "f1": round(float(f1[i]), 4),
            })

        # Confusion matrix figure
        cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
        fig, ax = plt.subplots(figsize=(4.5, 4))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(5)); ax.set_xticklabels(CLASSES)
        ax.set_yticks(range(5)); ax.set_yticklabels(CLASSES)
        ax.set_xlabel("Predicho"); ax.set_ylabel("Real")
        ax.set_title(f"{model}\n{strat} (QWK={qwk:.3f})", fontsize=9)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
        fig.colorbar(im, fraction=0.046)
        fig.tight_layout()
        safe = model.replace("/", "_")
        fig.savefig(os.path.join(fig_dir, f"cm_{safe}_{strat}.png"), dpi=130)
        plt.close(fig)

        # Fairness
        fair = valid.copy()
        fair["pred_high"] = fair["pred"].isin(HIGH).astype(int)
        fair["true_high"] = fair["gt"].isin(HIGH).astype(int)
        row = {"model": model, "strategy": strat}
        row["DPR_gender_F_M"] = round(_dpr(fair, "gender", "F", "M"), 4)
        row["EOR_gender_F_M"] = round(_eor(fair, "gender", "F", "M"), 4)
        row["DPR_race_nonwhite_white"] = round(_dpr(fair, "race_group", "non-white", "white"), 4)
        row["EOR_race_nonwhite_white"] = round(_eor(fair, "race_group", "non-white", "white"), 4)
        fairness_rows.append(row)

    metrics_df = pd.DataFrame(metric_rows).sort_values(["strategy", "macro_f1"], ascending=[True, False])
    fairness_df = pd.DataFrame(fairness_rows)
    perclass_df = pd.DataFrame(perclass_rows)
    metrics_df.to_csv(os.path.join(out_dir, "metrics_summary.csv"), index=False)
    fairness_df.to_csv(os.path.join(out_dir, "fairness_summary.csv"), index=False)
    perclass_df.to_csv(os.path.join(out_dir, "per_class_f1.csv"), index=False)

    # Comparison bar chart: macro-F1 & QWK by model, grouped by strategy
    for metric in ("macro_f1", "qwk"):
        piv = metrics_df.pivot(index="model", columns="strategy", values=metric)
        ax = piv.plot(kind="barh", figsize=(7, 0.6 * len(piv) + 2))
        ax.set_xlabel(metric); ax.set_title(f"{metric} por modelo y estrategia")
        ax.figure.tight_layout()
        ax.figure.savefig(os.path.join(fig_dir, f"compare_{metric}.png"), dpi=130)
        plt.close(ax.figure)

    print("=== metrics_summary ===")
    print(metrics_df.to_string(index=False))
    print("\n=== fairness_summary ===")
    print(fairness_df.to_string(index=False))
    print("\nWrote tables + figures to", out_dir)


if __name__ == "__main__":
    main()
