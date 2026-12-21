"""Offline evaluation of one complete Evaluator CSV, one model and mode per run."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from medicalexplainer.conformal import (
    OrdinalConformal, defer, metrics, probabilities_from_logprobs,
    risk_coverage_curve, select_operating_point,
)
from medicalexplainer.dataset import anchored_split, pilot_split, temporal_split

KEY = ["subject_id", "stay_id"]
LOGP = [f"logprobs_{i}" for i in range(1, 6)]
COSTS = dict(under_cost=10, over_cost=1, defer_cost=0.5)


def load_cohort(data_dir, csv):
    ed = pd.read_csv(data_dir / "edstays.csv", usecols=KEY + ["gender", "intime"])
    triage = pd.read_csv(data_dir / "triage.csv", usecols=KEY + ["acuity"])
    cohort = ed.merge(triage.dropna(subset=["acuity"]), on=KEY, validate="1:1")
    rows = pd.read_csv(csv, usecols=KEY + LOGP + [
        "model", "use_subtasks", "ground_truth_acuity", "predicted_acuity"
    ])
    if rows[["model", "use_subtasks"]].isna().any().any() or len(
        rows[["model", "use_subtasks"]].drop_duplicates()
    ) != 1:
        raise ValueError("Expected one model and one mode")
    data = cohort.merge(rows, on=KEY, how="outer", validate="1:1", indicator=True)
    if not data._merge.eq("both").all() or not data.acuity.eq(data.ground_truth_acuity).all():
        raise ValueError("Incomplete cohort or mismatched ground truth")
    data["predicted_acuity"] = pd.to_numeric(data.predicted_acuity, errors="coerce")
    if not data.predicted_acuity.isin(range(1, 6)).all():
        raise ValueError("Invalid prediction. Audit failed requests before scoring")
    probabilities_from_logprobs(data[LOGP])
    return data


def evaluate(cal, test, mondrian=False, *, widths=range(6)):
    p_cal = probabilities_from_logprobs(cal[LOGP])
    p = probabilities_from_logprobs(test[LOGP])
    groups_cal = cal.gender if mondrian else None
    groups = test.gender if mondrian else None
    model = OrdinalConformal.fit(p_cal, cal.acuity, coverage=0.90, groups=groups_cal)
    policy = select_operating_point(model.predict(p_cal, groups_cal), cal.acuity,
                                    cal.predicted_acuity, urgent=2, widths=widths, **COSTS)
    intervals = model.predict(p, groups)
    mask = defer(intervals, policy["max_width"], policy["urgent"])
    pred = test.predicted_acuity.to_numpy(dtype=int)
    y = test.acuity.to_numpy()

    def report(idx):
        result = metrics(p[idx], y[idx], intervals[idx], prediction=pred[idx],
                         deferred=mask[idx], nominal=model.coverage)
        delta = pred[idx] - y[idx]
        loss = COSTS["under_cost"] * delta.clip(min=0) + COSTS["over_cost"] * (-delta).clip(min=0)
        urgent = y[idx] <= 2
        result.update(
            cost_without_review=loss.mean(),
            cost_with_review=np.where(mask[idx], COSTS["defer_cost"], loss).mean(),
            urgent_n=int(urgent.sum()),
            urgent_retained_n=int((urgent & ~mask[idx]).sum()),
            urgent_undertriaged_retained_n=int((urgent & ~mask[idx] & (delta > 0)).sum()),
        )
        return result

    confidence = p[np.arange(len(p)), pred - 1]
    retained, risk, _ = risk_coverage_curve(y, pred, confidence)
    return dict(
        thresholds=model.by_group if mondrian else model.threshold,
        costs=COSTS, policy=policy, test=report(slice(None)),
        by_gender={name: report(idx) for name, idx in test.groupby("gender").indices.items()},
        risk_coverage=dict(retained=retained.tolist(), risk=risk.tolist()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data_sample"))
    parser.add_argument("--test-year", type=int)
    parser.add_argument("--patients", type=Path)
    args = parser.parse_args()
    data = load_cohort(args.data_dir, args.csv)
    if args.test_year is None:
        if args.patients or len(data) != 1500 or not data.acuity.value_counts().reindex(
            range(1, 6)).eq(300).all():
            parser.error("PILOT_ONLY requires 300 stays per class and no anchors")
        cal, test = pilot_split(data)
        protocol = "PILOT_ONLY"
    else:
        if args.data_dir.resolve() == Path("data_sample").resolve():
            parser.error("Use PILOT_ONLY for data_sample")
        if args.patients:
            anchors = pd.read_csv(args.patients, usecols=[
                "subject_id", "anchor_year", "anchor_year_group"
            ])
            data = data.merge(anchors, on="subject_id", how="left", validate="m:1")
            cal, test = anchored_split(data, args.test_year)
            protocol = "APPROXIMATE_ANCHORED_TIME"
        else:
            cal, test = temporal_split(data, args.test_year)
            protocol = "RECORDED_INTIME_ONLY"
    summary = dict(
        protocol=protocol, test_year=args.test_year, model=data.model.iloc[0],
        use_subtasks=bool(data.use_subtasks.iloc[0]), calibration_n=len(cal),
        test_n=len(test), excluded_n=len(data) - len(cal) - len(test),
        missing_digits_histogram=np.bincount(np.isneginf(data[LOGP].to_numpy()).sum(axis=1)).tolist(),
        pooled=evaluate(cal, test), mondrian=evaluate(cal, test, mondrian=True),
    )
    print(json.dumps(summary, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
