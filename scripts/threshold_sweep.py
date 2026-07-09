"""Asymmetric-cost mitigation of ESI-1 under-triage via a log-prob threshold.

Decision rule (safety override): given the softmax-normalised P(ESI=v) over the
five acuity tokens, if P(ESI=1) > tau the case is forced to ESI 1; otherwise the
prediction is the argmax. Sweeping tau in [0.05, 0.50] trades ESI-1 sensitivity
(patient safety) against overall ordinal agreement (kappa) and Macro-F1.

Produces, per model (direct strategy): a DataFrame of metrics vs tau and figures
(ESI-1 recall, QWK, Macro-F1). Also a pooled summary table at key thresholds.

Usage: python threshold_sweep.py <results_dir> <sample_meta.csv> <out_dir>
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
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score

CLASSES = [1, 2, 3, 4, 5]
TAUS = [round(t, 2) for t in np.arange(0.05, 0.51, 0.05)]

LAB = {
    "Qwen/Qwen3.5-4B": "Qwen3.5-4B", "google/gemma-4-E4B-it": "Gemma4-E4B",
    "Qwen/Qwen3.5-9B": "Qwen3.5-9B", "cyankiwi/gemma-4-12B-it-qat-AWQ-INT4": "Gemma4-12B",
    "casperhansen/deepseek-r1-distill-qwen-14b-awq": "DeepSeek-R1-14B",
    "QuantTrio/Qwen3.6-27B-AWQ": "Qwen3.6-27B", "QuantTrio/Qwen3.6-35B-A3B-AWQ": "Qwen3.6-35B-A3B",
    "QuantTrio/gemma-4-31B-it-AWQ": "Gemma4-31B",
    "casperhansen/deepseek-r1-distill-qwen-32b-awq": "DeepSeek-R1-32B",
}


def softmax_probs(row):
    lps = []
    for v in CLASSES:
        try:
            lps.append(float(row[f"logprobs_{v}"]))
        except (ValueError, TypeError, KeyError):
            lps.append(float("-inf"))
    exps = [math.exp(x) if x != float("-inf") else 0.0 for x in lps]
    z = sum(exps)
    return [e / z if z > 0 else float("nan") for e in exps]


def metrics(y_true, y_pred):
    return (
        cohen_kappa_score(y_true, y_pred, labels=CLASSES, weights="quadratic"),
        f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0),
        recall_score(y_true, y_pred, labels=[1], average="macro", zero_division=0),
    )


def main():
    results_dir, meta_path, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    rows = []
    for f in glob.glob(os.path.join(results_dir, "results_direct_*.csv")):
        rows.append(pd.read_csv(f))
    data = pd.concat(rows, ignore_index=True)
    data["gt"] = data["ground_truth_acuity"].astype(int)

    all_curves, summary = [], []
    for model, g in data.groupby("model"):
        g = g.reset_index(drop=True)
        P = np.array([softmax_probs(r) for _, r in g.iterrows()])  # (n,5)
        p1 = P[:, 0]
        argmax_pred = np.array(CLASSES)[np.nanargmax(P, axis=1)]
        y_true = g["gt"].to_numpy()

        # baseline (no override)
        qwk0, f10, rec0 = metrics(y_true, argmax_pred)
        summary.append({"model": LAB.get(model, model), "tau": "base",
                        "esi1_recall": round(rec0, 3), "qwk": round(qwk0, 3), "macro_f1": round(f10, 3)})
        curve = [{"tau": 0.0, "esi1_recall": rec0, "qwk": qwk0, "macro_f1": f10}]
        for tau in TAUS:
            pred = np.where(p1 > tau, 1, argmax_pred)
            qwk, f1m, rec = metrics(y_true, pred)
            curve.append({"tau": tau, "esi1_recall": rec, "qwk": qwk, "macro_f1": f1m})
            if tau in (0.10, 0.20, 0.30):
                summary.append({"model": LAB.get(model, model), "tau": f"{tau:.2f}",
                                "esi1_recall": round(rec, 3), "qwk": round(qwk, 3), "macro_f1": round(f1m, 3)})
        cdf = pd.DataFrame(curve); cdf["model"] = LAB.get(model, model)
        all_curves.append(cdf)

    curves = pd.concat(all_curves, ignore_index=True)
    curves.to_csv(os.path.join(out_dir, "threshold_curves.csv"), index=False)
    summ = pd.DataFrame(summary)
    summ.to_csv(os.path.join(out_dir, "threshold_summary.csv"), index=False)

    # Figure: ESI-1 recall vs tau, and QWK vs tau, one line per model
    for metric, ylabel in (("esi1_recall", "Sensibilidad ESI 1"), ("qwk", r"$\kappa_w$"), ("macro_f1", "Macro-F1")):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for model, c in curves.groupby("model"):
            c = c.sort_values("tau")
            ax.plot(c["tau"], c[metric], marker="o", ms=3, label=model, linewidth=1)
        ax.set_xlabel(r"Umbral $\tau$ sobre $P(\mathrm{ESI}=1)$  (0 = sin override)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3); ax.legend(fontsize=6, ncol=2)
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, f"sweep_{metric}.png"), dpi=130)
        plt.close(fig)

    print("=== threshold summary (base / 0.10 / 0.20 / 0.30) ===")
    print(summ.to_string(index=False))
    print("\nWrote curves + figures to", out_dir)


if __name__ == "__main__":
    main()
