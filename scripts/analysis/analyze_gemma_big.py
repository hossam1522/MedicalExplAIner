"""From ~/MedicalExplAIner run .venv/bin/python /tmp/analyze_gemma_big.py.
Read-only CPU audit. Prints aggregate JSON only. Rates are fractions.
Pass --pilot to also check the two smaller NVFP4 arms.
"""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
ROOT = Path.cwd() if Path("medicalexplainer/conformal.py").exists() else Path.home() / "MedicalExplAIner"
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from medicalexplainer.conformal import OrdinalConformal, probabilities_from_logprobs, metrics, defer

GRID = (1, 2, 3, 5, 8, 12, 20)
KEY = ["subject_id", "stay_id", "ground_truth_acuity"]
LP = [f"logprobs_{k}" for k in range(1, 6)]
ADMIT = ["ADMITTED", "TRANSFER", "EXPIRED"]
ARMS = {"G": "study_gemma4_direct_big", "B": "study_nvfp4_direct_big",
        "D": "study_nvfp4_direct", "S": "study_nvfp4_subtasks"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_split(base, split, ed, reference):
    cols = KEY + ["predicted_acuity"] + LP
    raw, scored = [pd.read_csv(base / f"{split}{suffix}.csv", usecols=cols)[cols]
                   for suffix in ("", "_scored")]
    pd.testing.assert_frame_equal(raw[KEY + ["predicted_acuity"]], scored[KEY + ["predicted_acuity"]], check_exact=True)
    np.testing.assert_allclose(raw[LP], scored[LP], rtol=1e-12, atol=1e-14)
    pd.testing.assert_frame_equal(raw[KEY], reference[KEY].reset_index(drop=True), check_exact=True)
    d = raw.merge(ed, on=KEY[:2], how="left", validate="one_to_one", indicator=True)
    matched = int(d["_merge"].eq("both").sum())
    require(matched == len(raw) and d.stay_id.is_unique, f"{base.name}/{split}: {matched}/{len(raw)} matched")
    require(d.gender.isin(["F", "M"]).all() and d.disposition.notna().all(), "Missing gender or disposition")
    require(d.ground_truth_acuity.isin(range(1, 6)).all(), "Invalid label")
    np.testing.assert_array_equal(raw[LP].to_numpy().argmax(axis=1) + 1, d.predicted_acuity)
    return d, dict(n=len(raw), matched=matched, lost=len(raw)-matched,
                   gender=d.gender.value_counts().to_dict(), missing_disposition=int(d.disposition.isna().sum()))


def outcomes(d):
    admit = d.disposition.isin(ADMIT)
    hadm = d.hadm_id.notna()
    return dict(n=len(d), admitted_n=int(admit.sum()), admitted=admit.mean(),
                hadm_n=int(hadm.sum()), hadm=hadm.mean())


def intervals(cal, test, pc, pt, grouped):
    yc, y = (d.ground_truth_acuity.to_numpy() for d in (cal, test))
    pred = test.predicted_acuity.to_numpy()
    np.testing.assert_array_equal(pt.argmax(1) + 1, pred)
    fit = OrdinalConformal.fit(pc, yc, coverage=0.90, groups=cal.gender if grouped else None)
    sets = fit.predict(pt, groups=test.gender if grouped else None)
    lo, hi = sets.T
    covered = (lo <= y) & (y <= hi)
    def summary(mask):
        return dict(n=int(mask.sum()), covered=int(covered[mask].sum()), coverage=covered[mask].mean(),
                    width=(hi-lo+1)[mask].mean(), under=(pred[mask] > y[mask]).mean())
    res = summary(np.ones(len(test), bool))
    res["threshold"] = fit.by_group if grouped else fit.threshold
    res["gender"] = {g: summary(test.gender.to_numpy() == g) for g in ("F", "M")}
    res["retention"] = {}
    for u in (0, 2):
        review = defer(sets, max_width=1, urgent=u)
        keep = ~review
        np.testing.assert_array_equal(keep, (lo == hi) & (lo > u))
        stats = metrics(pt, y, sets, prediction=pred, bins=10, deferred=review)
        res["ece"] = stats["ece"]
        res["retention"][u] = dict(n=int(keep.sum()), rate=keep.mean(), review=review.mean(),
                                   under_n=int(((pred > y) & keep).sum()), under=stats["retained_undertriage"],
                                   predictions=test.loc[keep, "predicted_acuity"].value_counts().sort_index().to_dict())
    res["point"] = {k: stats[k] for k in ("exact", "within_one", "qwk", "undertriage", "overtriage")}
    return res


def analyze(cal, test):
    require(set(cal.stay_id).isdisjoint(test.stay_id) and cal.intime.max() <= test.intime.min(), "Split error")
    shared = set(cal.subject_id) & set(test.subject_id)
    yc = cal.ground_truth_acuity.to_numpy()
    lp = cal[LP].to_numpy()
    probs = {t: probabilities_from_logprobs(lp / t) for t in GRID}
    nll = {t: -np.log(p[np.arange(len(yc)), yc-1]).mean() for t, p in probs.items()}
    require(np.isfinite(list(nll.values())).all(), "Nonfinite calibration NLL")
    best = min(nll, key=nll.get)
    runs = {}
    for t in sorted({1, best}):
        pt = probabilities_from_logprobs(test[LP].to_numpy() / t)
        runs[t] = {"pooled": intervals(cal, test, probs[t], pt, False)}
        if t == best:
            runs[t]["mondrian"] = intervals(cal, test, probs[t], pt, True)
    delta = test.predicted_acuity - test.ground_truth_acuity
    by_error = {name: outcomes(test[mask]) for name, mask in
                (("under", delta > 0), ("agree", delta == 0), ("over", delta < 0))}
    by_esi = {}
    for k, d in test.groupby("ground_truth_acuity"):
        hits = d.predicted_acuity.eq(k)
        by_esi[int(k)] = dict(**outcomes(d), hits=int(hits.sum()), exact=hits.mean(),
                              predicted_n=int(test.predicted_acuity.eq(k).sum()))
    two_or_five = test.predicted_acuity.isin([2, 5])
    return dict(pred_2_or_5_n=int(two_or_five.sum()), pred_2_or_5_rate=two_or_five.mean(),
                shared_subjects=len(shared), return_visits=int(test.subject_id.isin(shared).sum()),
                first_test_digit_mass=np.exp(test[LP].to_numpy()[0]).sum(),
                cal_nll=nll, T_star=best, runs=runs, by_esi=by_esi, by_error=by_error, total=outcomes(test))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    ed = pd.read_csv(ROOT / "data/edstays.csv", usecols=KEY[:2]+["intime", "gender", "disposition", "hadm_id"])
    tri = pd.read_csv(ROOT / "data/triage.csv", usecols=KEY[:2]+["acuity"]).dropna(subset=["acuity"])
    require(ed.stay_id.is_unique and tri.stay_id.is_unique, "Duplicate stay_id")
    ref = ed.merge(tri, on=KEY[:2], validate="one_to_one").sort_values("intime", kind="stable").tail(20000)
    ref = ref.rename(columns={"acuity": KEY[2]})
    require(ref[KEY[2]].isin(range(1, 6)).all() and ref.intime.notna().all(), "Invalid cohort")
    ref = ref[KEY].astype(int)
    out = dict(nominal=0.90, ece_bins=10, max_width=1, admission=ADMIT)
    keys = {}
    for code in ("GBDS" if args.pilot else "GB"):
        base = ROOT / "results" / ARMS[code]
        n, cut = (20000, 14000) if code in "GB" else (5000, 3500)
        window = ref.tail(n)
        cal, ca = load_split(base, "cal", ed, window.iloc[:cut])
        test, te = load_split(base, "test", ed, window.iloc[cut:])
        require((len(cal), len(test)) == (cut, n-cut), "Unexpected partition sizes")
        keys[code] = pd.concat([cal[KEY], test[KEY]], ignore_index=True)
        out[code] = dict(source=str(base.relative_to(ROOT)), joins=dict(cal=ca, test=te), **analyze(cal, test))
    pd.testing.assert_frame_equal(keys["G"], keys["B"], check_exact=True)
    out["identical_order_and_labels_big"] = True
    if args.pilot:
        pd.testing.assert_frame_equal(keys["D"], keys["S"], check_exact=True)
        pd.testing.assert_frame_equal(keys["D"], keys["B"].tail(len(keys["D"])).reset_index(drop=True), check_exact=True)
        out["pilot_in_big_test"] = len(keys["D"])
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
