#!/usr/bin/env python3
"""Analyse the paired thinking-mode ablation (results_thinking/*__think-{on,off}.csv).

Prediction = argmax of the per-class logprobs (prob_1..5), i.e. the model's
actual answer distribution at the final answer token. This is the correct
signal for reasoning traces; the CSV `predicted_acuity` column is parsed from
the free text and grabs a spurious early digit for <think> traces, so it is
NOT used here.

Reports QWK (primary), Macro-F1 and accuracy per model x mode, plus a paired
bootstrap 95% CI for delta-QWK (on - off) per model and pooled across models.
"""
import csv, glob, os, random, sys
from collections import defaultdict
from sklearn.metrics import cohen_kappa_score, f1_score

random.seed(0)
RES = os.environ.get("RES_DIR", os.path.expanduser("~/MedicalExplAIner/results_thinking"))
LABELS = [1, 2, 3, 4, 5]


def load(path):
    """-> dict stay_id -> (ground_truth, argmax_logprob_prediction)."""
    rows = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            try:
                gt = int(r["ground_truth_acuity"])
                sid = r["stay_id"]
            except (ValueError, KeyError):
                continue
            probs = {}
            for i in LABELS:
                v = r.get(f"prob_{i}", "")
                probs[i] = float(v) if v not in ("", "nan", None) else 0.0
            if sum(probs.values()) == 0:
                continue
            rows[sid] = (gt, max(probs, key=probs.get))
    return rows


def qwk(pairs):
    return cohen_kappa_score([a for a, _ in pairs], [b for _, b in pairs],
                             weights="quadratic", labels=LABELS)


def boot_ci(triples, B=3000):
    n = len(triples)
    ds = []
    for _ in range(B):
        s = [triples[random.randrange(n)] for _ in range(n)]
        ds.append(qwk([(y, po) for y, po, _ in s]) - qwk([(y, pf) for y, _, pf in s]))
    ds.sort()
    return ds[int(0.025 * B)], ds[int(0.975 * B)]


def short(m):
    for p in ("casperhansen_", "QuantTrio_", "cyankiwi_", "google_", "Qwen_"):
        m = m.replace(p, "")
    return m


def main():
    models = {}
    for f in sorted(glob.glob(RES + "/*__think-on.csv")):
        m = os.path.basename(f)[: -len("__think-on.csv")]
        off = f.replace("__think-on.csv", "__think-off.csv")
        if not (os.path.exists(off) and os.path.getsize(f) and os.path.getsize(off)):
            continue
        on, of = load(f), load(off)
        sids = [s for s in on if s in of]
        if len(sids) < 20:
            continue
        models[m] = [(on[s][0], on[s][1], of[s][1]) for s in sids]
    if not models:
        print("no paired results in", RES); sys.exit(1)

    print(f"{'model':<32} {'n':>4} {'QWK_on':>7} {'QWK_off':>8} {'dQWK':>7}  95%CI            sig")
    pooled = []
    for m in sorted(models):
        d = models[m]; pooled += d
        qon = qwk([(y, po) for y, po, _ in d]); qof = qwk([(y, pf) for y, _, pf in d])
        lo, hi = boot_ci(d); sig = "*" if (lo > 0 or hi < 0) else "ns"
        print(f"{short(m):<32} {len(d):>4} {qon:>7.3f} {qof:>8.3f} {qon-qof:>+7.3f}  [{lo:+.3f},{hi:+.3f}] {sig}")
    qon = qwk([(y, po) for y, po, _ in pooled]); qof = qwk([(y, pf) for y, _, pf in pooled])
    lo, hi = boot_ci(pooled)
    print(f"\n{'POOLED':<32} {len(pooled):>4} {qon:>7.3f} {qof:>8.3f} {qon-qof:>+7.3f}  "
          f"[{lo:+.3f},{hi:+.3f}] {'*' if (lo>0 or hi<0) else 'ns'}")


if __name__ == "__main__":
    main()
