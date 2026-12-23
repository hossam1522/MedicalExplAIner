"""CPU reproduction of Figures 5–7 and Tables 22–23 from saved predictions.

From the project root run .venv/bin/python scripts/analysis/extension_figures.py
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["MPLCONFIGDIR"] = str(ROOT / ".mplconfig")
# Match the BLAS settings of the archived fairness audit.
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "4"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from medicalexplainer.conformal import OrdinalConformal
from scripts.analysis.ablation_table import load_results
from scripts.analysis.final_analysis import FIGS, NOMINAL, OUT, fit_T, temper, point_metrics
from scripts.analysis.improvement_analysis import classifier_probabilities
from scripts.analysis.laya_oof_hybrid import (
    ARMS, LOGP, align, llm_features, probabilities, read, save,
)

NAMES = {"nvfp4": "NVFP4", "qwen36": "Qwen3.6", "laya": "Laya-SFT",
         "logreg": "LogReg", "histgb": "HistGB", "hybrid": "HistGB + 3 LLMs"}
POLICY = ["laya", "nvfp4", "qwen36", "histgb", "hybrid"]
TARGETS = (0.02, 0.05, 0.10)
MIN_N = 50
COSTS = (1, 3, 10)
REVIEW = (0.1, 0.5, 1.0)
GROUPS = {"sex": ("F", "M"), "race": ("NONWHITE", "WHITE")}


def arms():
    cal, test = [read(f"{ARMS['nvfp4'][0]}/{s}.csv") for s in ("cal", "test")]
    if not cal.index.intersection(test.index).empty:
        raise ValueError("Calibration and test stays overlap")
    for key in ("nvfp4", "qwen36"):
        lc, lt = [align(read(f"{ARMS[key][0]}/{s}.csv"), ref, key)[LOGP].to_numpy(float)
                  for s, ref in (("cal", cal), ("test", test))]
        temp, _ = fit_T(lc, cal.ground_truth_acuity.to_numpy(int))
        yield key, cal, test, temper(lc, temp), temper(lt, temp)
    lc = read("study_laya_sft_big/cal.csv")
    align(lc, cal.loc[lc.index], "Laya validation")
    lt = align(read("study_laya_sft_big/test.csv"), test, "Laya test")
    yield "laya", lc, test, probabilities(lc), probabilities(lt)
    for key in ("logreg", "histgb", "hybrid"):
        stack = key == "hybrid"
        ec, et = (llm_features(cal, "cal"), llm_features(test, "test")) if stack else ([], [])
        pc, pt = classifier_probabilities(cal.reset_index(), test.reset_index(), ec, et,
                                          "histgb" if stack else key, oof=stack)
        yield key, cal, test, pc, pt


def demographics():
    ed = pd.read_csv(ROOT / "data/edstays.csv", usecols=["stay_id", "gender", "race"])
    ed = ed.set_index("stay_id").rename(columns={"gender": "sex"})
    ed["race"] = np.where(ed.race.fillna("UNKNOWN").str.upper() == "WHITE", "WHITE", "NONWHITE")
    return ed


def intervals(ed, cal, test, pc, pt, reference):
    yc, yt = [frame.ground_truth_acuity.to_numpy(int) for frame in (cal, test)]
    pooled = OrdinalConformal.fit(pc, yc, NOMINAL)
    base = pooled.predict(pt)

    def stats(bounds, mask=slice(None)):
        lo, hi = bounds[mask].T
        hits = (lo <= yt[mask]) & (yt[mask] <= hi)
        return dict(n=len(hits), covered_n=int(hits.sum()), coverage=float(hits.mean()),
                    mean_width=float((hi - lo + 1).mean()))

    result = {"cal_n": len(cal), "pooled": {"threshold": pooled.threshold, "overall": stats(base)}}
    reproduced = {"overall": result["pooled"]["overall"]["coverage"]}
    for axis, labels in GROUPS.items():
        gc, gt = [ed.loc[frame.index, axis].to_numpy() for frame in (cal, test)]
        if set(gc) != set(labels) or set(gt) != set(labels):
            raise ValueError(f"Unexpected {axis} groups")
        fitted = OrdinalConformal.fit(pc, yc, NOMINAL, groups=gc)
        sets = fitted.predict(pt, groups=gt)
        result[axis] = {"overall": stats(sets), "groups": {}}
        for label in labels:
            mask = gt == label
            group = dict(cal_n=int((gc == label).sum()), threshold=fitted.by_group[label],
                         pooled=stats(base, mask), mondrian=stats(sets, mask))
            result[axis]["groups"][label] = group
            reproduced[f"{axis}={label}"] = group["pooled"]["coverage"]
    if reproduced != reference:
        raise ValueError(f"Pooled coverage differs from archived audit: {reproduced} vs {reference}")
    return result


def sweep(p, y):
    """Cumulative counts at each distinct maximum probability, descending."""
    confidence = p.max(axis=1)
    order = np.argsort(-confidence)
    conf = confidence[order]
    ends = np.flatnonzero(np.r_[conf[:-1] != conf[1:], True])
    delta = (p.argmax(axis=1) + 1 - y)[order]
    return dict(threshold=conf[ends], retained_n=ends + 1,
                under_n=(delta > 0).cumsum()[ends], over_n=(delta < 0).cumsum()[ends])


def evaluate(p, y, threshold):
    keep = p.max(axis=1) >= (np.inf if threshold is None else threshold)
    delta = (p.argmax(axis=1) + 1 - y)[keep]
    return dict(retained_n=len(delta), retention=float(keep.mean()),
                reviewed_fraction=float((~keep).mean()), under_n=int((delta > 0).sum()),
                over_n=int((delta < 0).sum()),
                retained_undertriage=float((delta > 0).mean()) if len(delta) else None,
                retained_exact=float((delta == 0).mean()) if len(delta) else None)


def policy_curve(cal, pt, yt, reference):
    test = sweep(pt, yt)
    n = test["retained_n"]
    curve = {k: v.tolist() for k, v in test.items()}
    curve.update(retention=(n / len(yt)).tolist(), retained_undertriage=(test["under_n"] / n).tolist())
    points = {}
    nc = cal["retained_n"]
    for target in TARGETS:
        eligible = np.flatnonzero((nc >= MIN_N) & (cal["under_n"] / nc <= target))
        point = None
        if eligible.size:
            i = eligible[-1]
            threshold = float(cal["threshold"][i])
            test_stats = evaluate(pt, yt, threshold)
            point = dict(threshold=threshold, cal_retention=float(nc[i] / nc[-1]),
                         retained_n=test_stats["retained_n"])
            for field in ("retention", "retained_undertriage", "retained_exact"):
                point["test_" + field] = test_stats[field]
        if point != reference[str(target)]:
            raise ValueError(f"Operating point changed at {target}: {point} vs {reference[str(target)]}")
        points[str(target)] = point
    return dict(cal_n=int(nc[-1]), test_n=len(yt), curve=curve, operating_points=points)


def utility(cal, pt, yt):
    # Include review-all and use zero for the retain-all boundary.
    n = np.r_[0, cal["retained_n"]]
    under, over = [np.r_[0, cal[k]] for k in ("under_n", "over_n")]
    thresholds = [None, *cal["threshold"][:-1].tolist(), 0.0]
    rows = []
    for cu in COSTS:
        for cr in REVIEW:
            # Integer tenths keep cost ties exact. Last minimum retains most.
            r = round(cr * 10)
            loss = 10 * (cu * under + over) + r * (n[-1] - n)
            i = np.flatnonzero(loss == loss.min())[-1]
            chosen = thresholds[i]
            stats = evaluate(pt, yt, chosen)
            excess = 10 * (cu * stats["under_n"] + stats["over_n"]) - r * stats["retained_n"]
            stats.update(mean_cost=(excess + r * len(yt)) / (10 * len(yt)),
                         regret_vs_review_all=excess / (10 * len(yt)))
            rows.append(dict(c_u=cu, c_o=1, c_r=cr, threshold=chosen,
                             cal_mean_cost=float(loss[i] / (10 * n[-1])),
                             cal_retained_n=int(n[i]), review_all_cost=cr, test=stats))
    return dict(cal_n=int(n[-1]), test_n=len(yt), scenarios=rows)


def compute():
    audit = json.loads((OUT / "fairness_policy.json").read_text())
    ed = demographics()
    sources = {"nvfp4": "temperature scaled", "qwen36": "temperature scaled",
               "laya": "validation", "logreg": "in-sample", "histgb": "in-sample",
               "hybrid": "HistGB + NVFP4, Qwen3.6 and Gemma, five-fold OOF calibration"}
    mondrian = dict(nominal=NOMINAL, calibration=sources, width="inclusive ESI cardinality",
                    race="WHITE is exact uppercased WHITE, NONWHITE includes all other codes",
                    models={})
    policy_sources = {k: sources[k] for k in POLICY}
    curves = dict(calibration=policy_sources, models={}, min_retained_cal=MIN_N, targets=TARGETS,
                  rule="Retain maximum probability >= threshold. Curve arrays share indices in descending threshold order.")
    costs = dict(calibration=policy_sources, models={}, c_u=COSTS, c_o=1, c_r=REVIEW,
                 illustrated=dict(c_u=COSTS[1], c_o=1, c_r=REVIEW[1]),
                 rule="Hypothetical directional cost per retained error, c_r per review. "
                      "Minimize calibration mean cost, ties favor higher retention. "
                      "Null threshold reviews all, zero retains all. Null rates have no retained stays.")
    for key, cal, test, pc, pt in arms():
        yc, yt = [frame.ground_truth_acuity.to_numpy(int) for frame in (cal, test)]
        if point_metrics(pt.argmax(1) + 1, yt) != audit["fairness"][key]["point"]:
            raise ValueError(f"Point estimates changed for {key}")
        mondrian["models"][key] = intervals(ed, cal, test, pc, pt, audit["group_coverage"][key])
        if key in POLICY:
            grid = sweep(pc, yc)
            curves["models"][key] = policy_curve(grid, pt, yt, audit["policy"][key])
            costs["models"][key] = utility(grid, pt, yt)
        print(f"{NAMES[key]} verified against fairness_policy.json", flush=True)
    save("mondrian_group.json", mondrian)
    save("utility_policy.json", costs)
    (OUT / "policy_curves.json").write_text(json.dumps(curves, allow_nan=False, separators=(",", ":")) + "\n")


BLUE, ORANGE, GREEN, PURPLE, BLACK = "#0072B2", "#C44E00", "#008363", "#934B91", "#243746"
COLORS = dict(zip(POLICY, (BLUE, ORANGE, BLACK, PURPLE, GREEN)))


def finish(fig, name):
    fig.savefig(FIGS / name, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def row_axis(ax, labels, left, reference):
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_yticks(range(len(labels)), labels if left else [""] * len(labels))
    ax.tick_params(axis="y", length=0, pad=8)
    ax.grid(axis="x", color="#dce3e8", lw=0.65)
    ax.axvline(reference, color=BLACK, lw=1.1, ls="--")
    ax.set_axisbelow(True)


def ablations():
    data, _ = load_results()
    labels = {"full": "Full model", "no_cc": "Chief complaint", "drop_gender": "Gender",
              "drop_arrival_transport": "Arrival transport", "drop_pain": "Pain",
              "drop_heartrate": "Heart rate", "drop_resprate": "Respiratory rate",
              "drop_sbp": "Systolic pressure", "drop_dbp": "Diastolic pressure",
              "drop_o2sat": "Oxygen saturation"}
    order = sorted(labels, key=lambda v: data["Laya-SFT"][v]["exact"])
    fig, axes = plt.subplots(3, 2, figsize=(8.6, 8.6), height_ratios=[10, 10, 2.4])
    fig.subplots_adjust(hspace=0.45, wspace=0.14)
    titles = ["A   Laya-SFT", "B   Tabular refits", "     Zero-shot · chief complaint omitted"]
    for row, models in enumerate([["Laya-SFT"], ["HistGB", "LogReg"], ["NVFP4", "Qwen3.6"]]):
        llm = row == 2
        names = models if llm else [labels[v] for v in order]
        for col, metric in enumerate(("exact", "qwk")):
            ax = axes[row, col]
            row_axis(ax, names, col == 0, 0)
            ax.axhspan(-0.49, len(names)-0.51 if llm else 0.49, color="#FCE6BE", zorder=-1)
            if not col:
                ax.set_title(titles[row], loc="left", pad=10, weight="bold")
                ax.get_yticklabels()[0].set_weight("bold")
                if llm:
                    ax.get_yticklabels()[1].set_weight("bold")
            ax.set_xlabel("Change in exact agreement (pp)" if not col else "Change in QWK")
            ax.set_xlim(((-24, 1) if llm else (-9, 2)) if not col else
                        ((-0.30, 0.015) if llm else (-0.155, 0.035)))
            if col and not llm:
                ax.set_xticks([-0.15, -0.10, -0.05, 0])
            for j, model in enumerate(models):
                d = data[model]
                color, marker = ((BLACK, "D") if llm else
                                 [(BLUE, "o"), (ORANGE, "s")][j])
                for i, variant in enumerate(["no_cc"] if llm else order):
                    y = j if llm else i + (j - 0.5) * 0.41 * row
                    delta = (d[variant][metric] - d["full"][metric]) * (1 if col else 100)
                    strong = variant == "no_cc"
                    ax.hlines(y, 0, delta, color=color, lw=1.8 if strong else 1, alpha=0.6)
                    ax.plot(delta, y, marker, color=color, ms=7 if strong else 5,
                            label=model if i == 0 else None)
                    if strong and row != 1:
                        ax.annotate(f"{delta:+.4f}" if col else f"{delta:+.2f}", (delta, y),
                                    xytext=(8, 0), textcoords="offset points", va="center",
                                    fontsize=9, bbox=dict(fc="#FCE6BE", ec="none", pad=0.7))
            if row == 1 and col:
                ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncol=2, handlelength=1)
    finish(fig, "fig5_ablations.png")


def fairness(audit):
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.3))
    fig.subplots_adjust(hspace=0.49, wspace=0.14)
    y = np.arange(len(NAMES))
    for col, (axis, labels) in enumerate(GROUPS.items()):
        title = "Sex" if not col else "Race"
        for row in (0, 1):
            ax = axes[row, col]
            row_axis(ax, list(NAMES.values()), col == 0, 90 if row else 1)
            ax.set_title(("B   " if row else "A   ") + title, weight="bold", loc="left", pad=9)
            if row:
                ax.set_xlim(83.5, 93.5)
                ax.set_xlabel("Pooled interval coverage (%)")
                keys = labels
                legend = labels if not col else ["Non-White", "White"]
            else:
                ax.axvspan(0.8, 1.25, color="#dfefe9", zorder=-1)
                ax.set_xlim(0.49, 1.31)
                ax.set_xticks(np.arange(0.5, 1.31, 0.1))
                ax.set_xlabel("Parity ratio")
                keys = legend = ("DPR", "EOR")
            for j, key in enumerate(keys):
                values = [100 * audit["group_coverage"][m][f"{axis}={key}"] if row
                          else audit["fairness"][m][axis][key] for m in NAMES]
                ax.plot(values, y + (j - 0.5) * 0.30, ["o", "s"][j], ms=6.5,
                        color=[BLUE, ORANGE][j], label=legend[j])
            ax.legend(loc="lower right", bbox_to_anchor=(1.03, 1.005), frameon=False,
                      handletextpad=0.2, columnspacing=0.6, ncol=2, fontsize=9)
    finish(fig, "fig6_fairness.png")


def policy_plot(curves):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.9), width_ratios=(2.35, 1))
    fig.subplots_adjust(wspace=0.18, top=0.80, bottom=0.23)
    markers = dict(zip(TARGETS, ("D", "o", "^")))
    for j, ax in enumerate(axes):
        ax.grid(color="#dce3e8", lw=0.65)
        ax.set_axisbelow(True)
        ax.set_xlabel("Test stays retained (%)")
        if j:
            ax.set_title("Full range · log retention axis", weight="bold", loc="left")
            ax.set_xscale("log")
            ax.set_xticks([0.02, 0.1, 1, 10, 100], ["0.02", "0.1", "1", "10", "100"])
            ax.set_ylim(-1, 80)
            ax.set_xlim(0.015, 110)
        else:
            ax.set_title("Operating points selected on calibration", weight="bold", loc="left")
            ax.set_xlim(-0.2, 100)
            ax.set_ylim(0, 32)
            ax.set_ylabel("Undertriage among retained stays (%)")
        for model in POLICY:
            series = curves[model]
            c = series["curve"]
            ax.plot(100*np.array(c["retention"]), 100*np.array(c["retained_undertriage"]),
                    color=COLORS[model], lw=1 if j else 1.7, label=NAMES[model])
            for t, marker in markers.items():
                p = series["operating_points"][str(t)]
                if p and p["retained_n"]:
                    ax.plot(100*p["test_retention"], 100*p["test_retained_undertriage"],
                            marker, ms=5 if j else 7, color=COLORS[model],
                            markeredgecolor="white", markeredgewidth=0.9, zorder=5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False)
    handles = [Line2D([], [], lw=0, marker=m, color=BLACK, label=f"{t:.0%} target", ms=7)
               for t, m in markers.items()]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    finish(fig, "fig7_policy.png")


def figures():
    FIGS.mkdir(exist_ok=True)
    with plt.rc_context({"font.size": 10, "axes.titlesize": 11, "axes.spines.top": False,
                         "axes.spines.left": False, "axes.spines.right": False,
                         "axes.edgecolor": "#adbac3", "text.color": BLACK,
                         "axes.labelcolor": BLACK, "xtick.color": BLACK, "ytick.color": BLACK,
                         "xtick.labelsize": 9, "ytick.labelsize": 9}):
        ablations()
        fairness(json.loads((OUT / "fairness_policy.json").read_text()))
        policy_plot(json.loads((OUT / "policy_curves.json").read_text())["models"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures-only", action="store_true", help="Reuse saved policy curves")
    if not parser.parse_args().figures_only:
        compute()
    figures()
