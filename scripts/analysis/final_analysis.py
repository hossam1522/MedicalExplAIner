#!/usr/bin/env python3
"""Final analysis for the ESI triage paper (CPU only, no inference).

Inputs (local, not in git): MIMIC-IV-ED tables under ``data/`` and the
per-stay prediction CSVs under ``results/study_*``.  Outputs aggregated
numbers only (JSON + markdown tables) and figures; no row-level data is
written.

Run on the work box from the repository root:

    .venv/bin/python scripts/analysis/final_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import cohen_kappa_score  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from medicalexplainer.conformal import OrdinalConformal, defer  # noqa: E402

LOGP = [f"logprobs_{i}" for i in range(1, 6)]
ADMITTED = {"ADMITTED", "TRANSFER", "EXPIRED"}
GRID_T = [1, 2, 3, 5, 8, 12, 20]
OUT = ROOT / "results" / "final_analysis"
FIGS = OUT / "figs"
NOMINAL = 0.90
B_BOOT = 1000
SEED = 20261223


def temper(lp: np.ndarray, T: float) -> np.ndarray:
    z = np.where(np.isfinite(lp), lp / T, -np.inf)
    m = np.max(z, axis=1, keepdims=True)
    peak = np.where(np.isfinite(m), m, 0.0)
    e = np.where(np.isfinite(lp), np.exp(z - peak), 0.0)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-300)


def nll(lp: np.ndarray, y: np.ndarray, T: float) -> float:
    p = temper(lp, T)
    return float(-np.log(np.clip(p[np.arange(len(y)), y - 1], 1e-300, None)).mean())


def fit_T(lp: np.ndarray, y: np.ndarray) -> tuple[float, dict]:
    scores = {T: round(nll(lp, y, T), 6) for T in GRID_T}
    best = min(scores, key=scores.get)
    return float(best), scores


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    conf = np.asarray(conf, float)
    correct = np.asarray(correct, float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(conf)
    out = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf > lo) & (conf <= hi) if i else (conf >= lo) & (conf <= hi)
        if mask.sum():
            out += mask.sum() / total * abs(correct[mask].mean() - conf[mask].mean())
    return float(out)


def point_metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    return {
        "n": int(len(y)),
        "exact": float((pred == y).mean()),
        "within_one": float((np.abs(pred - y) <= 1).mean()),
        "qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
        "undertriage": float((pred > y).mean()),
        "overtriage": float((pred < y).mean()),
    }


def conformal_block(p_cal, y_cal, p_test, y_test, coverage=NOMINAL):
    model = OrdinalConformal.fit(p_cal, y_cal, coverage=coverage)
    sets = model.predict(p_test)
    covered = (sets[:, 0] <= y_test) & (y_test <= sets[:, 1])
    widths = sets[:, 1] - sets[:, 0] + 1
    pred = p_test.argmax(axis=1) + 1
    conf = p_test.max(axis=1)
    return {
        "threshold": float(model.threshold),
        "coverage": float(covered.mean()),
        "mean_width": float(widths.mean()),
        "ece": float(ece(conf, pred == y_test)),
        "sets": sets,
    }


def deferral_stats(sets, y_test, pred, max_width=1, urgent=0):
    mask = defer(sets, max_width=max_width, urgent=urgent)
    ret = ~mask
    nret = int(ret.sum())
    if nret == 0:
        return {"retained": 0, "retention": 0.0, "undertriage_retained": None}
    return {
        "retained": nret,
        "retention": float(nret / len(y_test)),
        "undertriage_retained": float(((pred > y_test) & ret).sum() / nret),
    }


def bootstrap_cluster(subjects, values: dict, reps=B_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    uniq = np.unique(subjects)
    index = {s: np.where(subjects == s)[0] for s in uniq}
    out = {k: [] for k in values}
    for _ in range(reps):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([index[s] for s in pick])
        for k, arr in values.items():
            out[k].append(float(np.mean(arr[idx])))
    return {k: {"lo": float(np.percentile(v, 2.5)),
                "hi": float(np.percentile(v, 97.5)),
                "mean": float(np.mean(v))} for k, v in out.items()}


def load_arm(rel: str):
    base = ROOT / "results" / rel
    return pd.read_csv(base / "cal.csv"), pd.read_csv(base / "test.csv")


def attach_stays(df: pd.DataFrame, ed: pd.DataFrame) -> pd.DataFrame:
    cols = ["stay_id", "subject_id", "intime", "gender", "disposition", "hadm_id"]
    ed2 = ed[cols].copy()
    merged = df.merge(ed2, on=["stay_id", "subject_id"], how="left")
    assert merged["gender"].notna().all(), "stay join lost rows"
    return merged


def arm_from_logprobs(cal, test, label):
    lpc = cal[LOGP].to_numpy(float)
    lpt = test[LOGP].to_numpy(float)
    yc = cal["ground_truth_acuity"].to_numpy(int)
    yt = test["ground_truth_acuity"].to_numpy(int)
    T, nlls = fit_T(lpc, yc)
    pc, pt = temper(lpc, T), temper(lpt, T)
    pred = pt.argmax(axis=1) + 1
    stored = test["predicted_acuity"].to_numpy(int)
    align = float((pred == stored).mean())
    pm = point_metrics(pred, yt)
    cb = conformal_block(pc, yc, pt, yt)
    sets = cb["sets"]
    res = {
        "label": label,
        "T_star": T,
        "nll_grid": nlls,
        "align_pred_argmax": align,
        "point": pm,
        "conformal": {k: v for k, v in cb.items() if k != "sets"},
        "deferral": {
            "urg0_w1": deferral_stats(sets, yt, pred, 1, 0),
            "urg2_w1": deferral_stats(sets, yt, pred, 1, 2),
        },
        "pred_dist": {int(k): int(v) for k, v in test["predicted_acuity"].value_counts().sort_index().items()},
        "true_dist": {int(k): int(v) for k, v in test["ground_truth_acuity"].value_counts().sort_index().items()},
        "recall_by_true": {int(a): float((pred[yt == a] == a).mean()) for a in sorted(set(yt))},
    }
    return res, pc, pt, sets, pred, yt


def build_features(stay_ids: list[int]) -> pd.DataFrame:
    ed = pd.read_csv(ROOT / "data" / "edstays.csv",
                     usecols=["stay_id", "gender", "arrival_transport"])
    tri = pd.read_csv(ROOT / "data" / "triage.csv",
                      usecols=["stay_id", "heartrate", "resprate", "o2sat",
                               "sbp", "dbp", "pain", "chiefcomplaint"])
    tri["pain"] = pd.to_numeric(tri["pain"], errors="coerce")
    feats = ed.merge(tri, on="stay_id", how="inner")
    assert len(feats) == len(ed), "edstays/triage not 1:1 on stay_id"
    feats = feats.set_index("stay_id").reindex(stay_ids).reset_index()
    return feats


def baseline_models(cal_df: pd.DataFrame, test_df: pd.DataFrame):
    stay_ids = list(cal_df["stay_id"]) + list(test_df["stay_id"])
    X = build_features(stay_ids)
    n_cal = len(cal_df)
    Xc, Xt = X.iloc[:n_cal].drop(columns=["stay_id"]), X.iloc[n_cal:].drop(columns=["stay_id"])
    yc = cal_df["ground_truth_acuity"].to_numpy(int)
    yt = test_df["ground_truth_acuity"].to_numpy(int)

    num_cols = ["heartrate", "resprate", "o2sat", "sbp", "dbp", "pain"]
    cat_cols = ["gender", "arrival_transport", "chiefcomplaint"]
    results = {}

    for name, clf in [
        ("logreg", LogisticRegression(max_iter=3000, C=1.0)),
        ("histgb", HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=SEED)),
    ]:
        num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                             ("sc", StandardScaler())])
        cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                             ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                  min_frequency=20, sparse_output=False))])
        pre = ColumnTransformer([("num", num_pipe, num_cols),
                                 ("cat", cat_pipe, cat_cols)])
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        pipe.fit(Xc, yc)
        classes = list(pipe.named_steps["clf"].classes_)

        def probs_full(df):
            prob = pipe.predict_proba(df)
            full = np.zeros((len(df), 5))
            for j, c in enumerate(classes):
                full[:, int(c) - 1] = prob[:, j]
            return full

        cal_full = probs_full(Xc)
        test_full = probs_full(Xt)
        pred = test_full.argmax(axis=1) + 1
        pm = point_metrics(pred, yt)
        cb = conformal_block(cal_full, yc, test_full, yt)
        sets = cb["sets"]
        results[name] = {
            "label": name,
            "point": pm,
            "conformal": {k: v for k, v in cb.items() if k != "sets"},
            "deferral": {
                "urg0_w1": deferral_stats(sets, yt, pred, 1, 0),
                "urg2_w1": deferral_stats(sets, yt, pred, 1, 2),
            },
            "pred_dist": {int(k): int(v) for k, v in pd.Series(pred).value_counts().sort_index().items()},
            "recall_by_true": {int(a): float((pred[yt == a] == a).mean()) for a in sorted(set(yt))},
        }
    return results, X


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    ed = pd.read_csv(ROOT / "data" / "edstays.csv",
                     usecols=["stay_id", "subject_id", "intime", "gender",
                              "disposition", "hadm_id"])

    arms, sets_store = {}, {}
    for key, rel, label in [
        ("nvfp4", "study_nvfp4_direct_big", "NVFP4 big (direct)"),
        ("gemma", "study_gemma4_direct_big", "Gemma 4 E4B big (direct)"),
        ("nvfp4_pilot", "study_nvfp4_direct", "NVFP4 pilot (direct)"),
        ("subtasks_pilot", "study_nvfp4_subtasks", "NVFP4 pilot (subtasks)"),
    ]:
        cal, test = load_arm(rel)
        cal = attach_stays(cal, ed)
        test = attach_stays(test, ed)
        res, pc, pt, sets, pred, yt = arm_from_logprobs(cal, test, label)
        test = test.assign(admitted=test["disposition"].isin(ADMITTED))
        test["discord"] = "agree"
        test.loc[pred > yt, "discord"] = "under"
        test.loc[pred < yt, "discord"] = "over"
        outcomes = {}
        for g, sub in test.groupby("discord"):
            outcomes[g] = {
                "n": int(len(sub)),
                "admitted": int(sub["admitted"].sum()),
                "admitted_rate": float(sub["admitted"].mean()),
                "hadm_rate": float(sub["hadm_id"].notna().mean()),
            }
        res["outcomes"] = outcomes
        arms[key] = res
        sets_store[key] = {"sets": sets, "pred": pred, "y": yt,
                           "subj": test["subject_id"].to_numpy(),
                           "probs": pt, "cal": cal, "test": test}

    boot = {}
    for key in ("nvfp4", "gemma"):
        s = sets_store[key]
        sets, pred, y = s["sets"], s["pred"], s["y"]
        covered = ((sets[:, 0] <= y) & (y <= sets[:, 1])).astype(float)
        width = (sets[:, 1] - sets[:, 0] + 1).astype(float)
        boot[key] = bootstrap_cluster(s["subj"], {
            "exact": (pred == y).astype(float),
            "within_one": (np.abs(pred - y) <= 1).astype(float),
            "undertriage": (pred > y).astype(float),
            "coverage": covered,
            "mean_width": width,
        })
    sn, sg = sets_store["nvfp4"], sets_store["gemma"]
    assert np.array_equal(sn["y"], sg["y"]) and np.array_equal(sn["subj"], sg["subj"])
    diffs = {
        "exact": (sn["pred"] == sn["y"]).astype(float) - (sg["pred"] == sg["y"]).astype(float),
        "within_one": (np.abs(sn["pred"] - sn["y"]) <= 1).astype(float)
                      - (np.abs(sg["pred"] - sg["y"]) <= 1).astype(float),
        "undertriage": (sn["pred"] > sn["y"]).astype(float) - (sg["pred"] > sg["y"]).astype(float),
    }
    boot["nvfp4_minus_gemma"] = bootstrap_cluster(sn["subj"], diffs)

    sd = {}
    for key in ("nvfp4", "gemma"):
        s = sets_store[key]
        cal, test = s["cal"], s["test"]
        overlap = set(cal["subject_id"]) & set(test["subject_id"])
        cal_sd = cal[~cal["subject_id"].isin(overlap)].reset_index(drop=True)
        test_sd = test[~test["subject_id"].isin(overlap)].reset_index(drop=True)
        res, pc, pt, sets, pred, yt = arm_from_logprobs(
            cal_sd, test_sd, arms[key]["label"] + " subject-disjoint")
        res["overlap_subjects"] = int(len(overlap))
        res["cal_n_after"] = int(len(cal_sd))
        res["test_n_after"] = int(len(test_sd))
        sd[key] = res

    nested = {}
    for key in ("nvfp4", "gemma"):
        cal = sets_store[key]["cal"]
        n_inner = 10000
        inner_cal, inner_test = cal.iloc[:n_inner], cal.iloc[n_inner:]
        lp_ic = inner_cal[LOGP].to_numpy(float)
        lp_it = inner_test[LOGP].to_numpy(float)
        y_ic = inner_cal["ground_truth_acuity"].to_numpy(int)
        y_it = inner_test["ground_truth_acuity"].to_numpy(int)
        T, _ = fit_T(lp_ic, y_ic)
        pc, pt = temper(lp_ic, T), temper(lp_it, T)
        cb = conformal_block(pc, y_ic, pt, y_it)
        nested[key] = {
            "T_star_inner": T,
            "inner_cal_n": int(n_inner),
            "inner_test_n": int(len(inner_test)),
            "coverage": cb["coverage"],
            "mean_width": cb["mean_width"],
            "ece": cb["ece"],
        }

    cal_big, test_big = load_arm("study_nvfp4_direct_big")
    baselines, _ = baseline_models(cal_big, test_big)

    out = {
        "meta": {
            "seed": SEED, "bootstrap_reps": B_BOOT, "nominal": NOMINAL,
            "temperature_grid": GRID_T,
            "cohort": "last 20000 stays with acuity ordered by intime; cal 14000 / test 6000",
            "baselines": "logistic regression and HistGradientBoosting on the same 9 fields",
        },
        "arms": arms,
        "bootstrap": boot,
        "subject_disjoint": sd,
        "nested": nested,
        "baselines": baselines,
    }

    def _json_default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    (OUT / "final_analysis.json").write_text(json.dumps(out, indent=1, default=_json_default))

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 150})

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for ax, key, title in [(axes[0], "nvfp4", "NVFP4 (Glimmer 30B NVFP4)"),
                           (axes[1], "gemma", "Gemma 4 E4B")]:
        y = sets_store[key]["y"]
        pred = sets_store[key]["pred"]
        mat = np.zeros((5, 5))
        for i in range(5):
            for j in range(5):
                m = y == (i + 1)
                mat[i, j] = ((pred == j + 1) & m).sum() / max(m.sum(), 1)
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(5)); ax.set_yticks(range(5))
        ax.set_xticklabels(range(1, 6)); ax.set_yticklabels(range(1, 6))
        ax.set_xlabel("Predicted ESI"); ax.set_ylabel("Registered ESI")
        ax.set_title(title)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                        color="white" if mat[i, j] > 0.5 else "black", fontsize=8)
    fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02, label="Row proportion")
    fig.suptitle("Prediction distribution by registered ESI (test, n=6,000)")
    fig.savefig(FIGS / "fig1_predicted_vs_true.png", bbox_inches="tight")
    plt.close(fig)

    labels = ["NVFP4", "Gemma 4 E4B", "logreg", "histgb"]
    covs = [arms["nvfp4"]["conformal"]["coverage"], arms["gemma"]["conformal"]["coverage"],
            baselines["logreg"]["conformal"]["coverage"], baselines["histgb"]["conformal"]["coverage"]]
    widths = [arms["nvfp4"]["conformal"]["mean_width"], arms["gemma"]["conformal"]["mean_width"],
              baselines["logreg"]["conformal"]["mean_width"], baselines["histgb"]["conformal"]["mean_width"]]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(labels))
    ax.bar(x - 0.18, covs, width=0.36, label="Coverage")
    ax.axhline(NOMINAL, ls="--", lw=1, color="gray", label="Nominal 0.90")
    ax.set_ylim(0.5, 1.0)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Coverage")
    ax2 = ax.twinx()
    ax2.plot(x + 0.18, widths, "o", color="tab:red", label="Mean width")
    ax2.set_ylabel("Mean interval width (levels)"); ax2.set_ylim(0, 5)
    ax2.spines["top"].set_visible(False)
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title("Conformal coverage and mean width (big test)")
    fig.savefig(FIGS / "fig2_coverage_width.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for key, name, color in [("nvfp4", "NVFP4", "tab:blue"), ("gemma", "Gemma 4 E4B", "tab:orange")]:
        p = sets_store[key]["probs"]
        conf = p.max(axis=1)
        y = sets_store[key]["y"]
        pred = sets_store[key]["pred"]
        order = np.argsort(-conf)
        fracs = np.linspace(0.02, 1.0, 40)
        xs, ys = [], []
        for f in fracs:
            k = max(1, int(f * len(y)))
            idx = order[:k]
            xs.append(k / len(y)); ys.append((pred[idx] > y[idx]).mean())
        ax.plot(xs, ys, color=color, label=name)
    ax.axhline(0.25, ls=":", color="gray")
    ax.set_xlabel("Fraction retained (most confident)")
    ax.set_ylabel("Undertriage among retained")
    ax.set_title("Risk-coverage by confidence (big test)")
    ax.legend()
    fig.savefig(FIGS / "fig3_risk_coverage.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    for key, name, color in [("nvfp4", "NVFP4", "tab:blue"), ("gemma", "Gemma 4 E4B", "tab:orange")]:
        p = sets_store[key]["probs"]
        conf = p.max(axis=1)
        correct = (sets_store[key]["pred"] == sets_store[key]["y"]).astype(float)
        edges = np.linspace(0.0, 1.0, 11)
        xs, ys = [], []
        for i in range(10):
            m = (conf > edges[i]) & (conf <= edges[i + 1]) if i else (conf >= edges[i]) & (conf <= edges[i + 1])
            if m.sum() >= 20:
                xs.append(conf[m].mean()); ys.append(correct[m].mean())
        ax.plot(xs, ys, "o-", color=color, label=name, ms=4)
    ax.plot([0, 1], [0, 1], ls="--", color="gray")
    ax.set_xlabel("Model confidence (max probability)")
    ax.set_ylabel("Observed accuracy")
    ax.set_title("Reliability, T* (big test)")
    ax.legend(fontsize=8)
    fig.savefig(FIGS / "fig4_reliability.png", bbox_inches="tight")
    plt.close(fig)

    def pct(x):
        return "—" if x is None else f"{100 * x:.2f} %"

    lines = ["# Final analysis tables (generated)", "",
             "## Headline, big test (n=6,000)", "",
             "| Model | Exact | Within-1 | QWK | Undertriage | Overtriage | ECE | T* | Coverage | Width | Ret. urg=0 | Und. ret. urg=0 | Ret. urg=2 | Und. ret. urg=2 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in ("nvfp4", "gemma"):
        a = arms[key]
        d0, d2 = a["deferral"]["urg0_w1"], a["deferral"]["urg2_w1"]
        lines.append(
            f"| {a['label']} | {pct(a['point']['exact'])} | {pct(a['point']['within_one'])} | {a['point']['qwk']:.4f} | "
            f"{pct(a['point']['undertriage'])} | {pct(a['point']['overtriage'])} | {a['conformal']['ece']:.4f} | {a['T_star']:.0f} | "
            f"{pct(a['conformal']['coverage'])} | {a['conformal']['mean_width']:.3f} | {pct(d0['retention'])} | {pct(d0['undertriage_retained'])} | "
            f"{pct(d2['retention'])} | {pct(d2['undertriage_retained'])} |")
    for name, a in baselines.items():
        d0, d2 = a["deferral"]["urg0_w1"], a["deferral"]["urg2_w1"]
        lines.append(
            f"| {name} (tabular) | {pct(a['point']['exact'])} | {pct(a['point']['within_one'])} | {a['point']['qwk']:.4f} | "
            f"{pct(a['point']['undertriage'])} | {pct(a['point']['overtriage'])} | {a['conformal']['ece']:.4f} | 1 | "
            f"{pct(a['conformal']['coverage'])} | {a['conformal']['mean_width']:.3f} | {pct(d0['retention'])} | {pct(d0['undertriage_retained'])} | "
            f"{pct(d2['retention'])} | {pct(d2['undertriage_retained'])} |")
    lines += ["", "## Bootstrap 95% CI (cluster by subject, B=1000), big test", "",
              "| Model | Metric | Estimate | 95% CI |", "|---|---|---:|---:|"]
    for key in ("nvfp4", "gemma"):
        for m, ci in boot[key].items():
            lines.append(f"| {key} | {m} | {ci['mean']:.4f} | [{ci['lo']:.4f}, {ci['hi']:.4f}] |")
    for m, ci in boot["nvfp4_minus_gemma"].items():
        lines.append(f"| NVFP4-Gemma | {m} | {ci['mean']:+.4f} | [{ci['lo']:+.4f}, {ci['hi']:+.4f}] |")
    lines += ["", "## Subject-disjoint sensitivity (exclude subjects seen in both partitions)", "",
              "| Model | Overlap subjects | Cal n | Test n | Exact | Within-1 | Undertriage | T* | Coverage | Width |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in ("nvfp4", "gemma"):
        a = sd[key]
        lines.append(
            f"| {key} | {a['overlap_subjects']} | {a['cal_n_after']} | {a['test_n_after']} | {pct(a['point']['exact'])} | "
            f"{pct(a['point']['within_one'])} | {pct(a['point']['undertriage'])} | {a['T_star']:.0f} | "
            f"{pct(a['conformal']['coverage'])} | {a['conformal']['mean_width']:.3f} |")
    lines += ["", "## Nested calibration (T and threshold on first 10,000 of cal, evaluated on last 4,000)", "",
              "| Model | T* inner | Coverage | Width | ECE |", "|---|---:|---:|---:|---:|"]
    for key, a in nested.items():
        lines.append(f"| {key} | {a['T_star_inner']:.0f} | {pct(a['coverage'])} | {a['mean_width']:.3f} | {a['ece']:.4f} |")
    lines.append("")
    (OUT / "FINAL_TABLES.md").write_text("\n".join(lines))

    print("FINAL_ANALYSIS_DONE")
    print(json.dumps({"arms": {k: {"exact": v["point"]["exact"], "cov": v["conformal"]["coverage"],
                                   "width": v["conformal"]["mean_width"], "T": v["T_star"]}
                               for k, v in arms.items()},
                      "baselines": {k: {"exact": v["point"]["exact"], "qwk": v["point"]["qwk"],
                                        "cov": v["conformal"]["coverage"],
                                        "width": v["conformal"]["mean_width"]}
                                    for k, v in baselines.items()},
                      "sd": {k: {"exact": v["point"]["exact"], "n": v["test_n_after"],
                                 "cov": v["conformal"]["coverage"]} for k, v in sd.items()},
                      "boot_nvfp4": boot["nvfp4"], "boot_gemma": boot["gemma"]},
                     indent=1, default=_json_default))


if __name__ == "__main__":
    main()
