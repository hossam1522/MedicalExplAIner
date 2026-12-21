"""Small deterministic examples, independent of weights, GPUs and patient data."""

import json
import sys

import numpy as np
import pandas as pd
import pytest

from medicalexplainer.conformal import (
    OrdinalConformal, defer, metrics, probabilities_from_logprobs,
    risk_coverage_curve, select_operating_point,
)
from medicalexplainer.dataset import anchored_split, pilot_split, temporal_split
from scripts.score_conformal import LOGP, main


def test_known_coverage_finite_sample_and_contiguity():
    p = np.tile([0.1, 0.4, 0.05, 0.3, 0.15], (9, 1))
    # k=ceil(10*.8)=8. The 8th true score is .1, admitting 2,4 and the hole 3.
    y = [2] * 7 + [4, 1]
    model = OrdinalConformal.fit(p, y, coverage=0.8)
    assert model.threshold == pytest.approx(0.1)
    test = np.tile(p[0], (10, 1))
    sets = model.predict(test)
    np.testing.assert_array_equal(sets, [[2, 4]] * 10)
    result = metrics(test, [2] * 6 + [3, 4, 1, 5], sets, nominal=0.8)
    assert result["coverage"] == 0.8
    assert result["coverage_gap"] == 0
    assert OrdinalConformal.fit(p, y).predict(p[:1]).tolist() == [[1, 5]]


def test_exhaustive_leave_one_out_marginal_bound():
    rng = np.random.default_rng(42)
    p = rng.dirichlet(np.ones(5), 100)
    y = rng.integers(1, 6, len(p))
    hits = 0
    for i in range(len(p)):
        cal = np.arange(len(p)) != i
        lo, hi = OrdinalConformal.fit(p[cal], y[cal]).predict(p[~cal])[0]
        hits += lo <= y[i] <= hi
    assert hits >= 90


def test_mondrian_and_unseen_group():
    p = np.tile([0.05, 0.05, 0.1, 0.7, 0.1], (18, 1))
    m = OrdinalConformal.fit(p, [4]*9 + [3]*9, groups=["A"]*9 + ["B"]*9)
    assert m.predict(p[:3], ["B", "A", "C"]).tolist() == [[3, 5], [4, 4], [1, 5]]
    with pytest.raises(ValueError):
        m.predict(p)
    assert OrdinalConformal.fit(p[:8], [4]*8).predict(p[:1]).tolist() == [[1, 5]]


def test_deferral_strict_width_or_urgent():
    sets = [[1, 1], [2, 3], [3, 4], [3, 5], [5, 5]]
    assert defer(sets, 2).tolist() == [True, True, False, True, False]
    assert defer(sets, 2, 0).tolist() == [False, False, False, True, False]


def test_calibration_asymmetric_cost_and_deferral_price():
    sets = [[3, 3], [3, 4], [3, 5]]
    y, pred = [3, 4, 3], [3, 3, 5]
    best = select_operating_point(sets, y, pred, defer_cost=2)
    assert best["max_width"] == 2
    assert best["calibration_cost"] == 1
    assert select_operating_point(sets, y, pred, defer_cost=2, under_cost=0.5)["max_width"] == 3
    assert select_operating_point(sets, y, pred, defer_cost=0.1)["max_width"] == 1


def test_metrics_direction_qwk_ece_and_all_deferred():
    p = [[1, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 1, 0, 0, 0]]
    r = metrics(p, [1, 2, 4], [[1, 1], [3, 3], [2, 4]], deferred=[False, True, True])
    for key in ["undertriage", "overtriage", "exact"]:
        assert r[key] == pytest.approx(1/3)
    assert r["within_one"] == r["coverage"] == r["ece"] == r["deferral_rate"] == 2/3
    assert r["qwk"] == pytest.approx(1 - 15/21)
    assert r["retained_risk"] == 0
    r = metrics(p[:1], [1], [[1, 1]], deferred=[True])
    assert r["retained_risk"] is None and r["qwk"] is None


def test_risk_coverage_ties():
    coverage, risk, area = risk_coverage_curve([3, 4, 5], [3, 5, 5], [.9, .8, .8])
    np.testing.assert_allclose(coverage, [1/3, 1])
    np.testing.assert_allclose(risk, [0, 1/3])
    assert area == pytest.approx(2/9)


def test_logprob_normalization_and_missing_digits():
    lp = [[-1000, -1000] + [-np.inf]*3]
    assert probabilities_from_logprobs(lp).tolist() == [[.5, .5, 0, 0, 0]]
    for value in [-np.inf, np.inf, np.nan, 0.1]:
        with pytest.raises(ValueError):
            probabilities_from_logprobs([[value]*5])


@pytest.mark.parametrize("p,y", [([[0]*5], [1]), ([[1]*4], [2]), ([[1]*5], [0]),
                                 ([[1]*5], [1.5]), ([[-1]*5], [1])])
def test_bad_inputs(p, y):
    with pytest.raises(ValueError):
        OrdinalConformal.fit(p, y)


def test_temporal_subject_exclusion_and_ambiguous_year():
    data = pd.DataFrame(dict(
        subject_id=[1, 1, 2, 3], intime=["2120-12-31", "2123-01-01", "2123-01-01", "2122-02-01"],
        anchor_year=2120, anchor_year_group="2011 - 2013",
    ))
    cal, test = temporal_split(data, 2123)
    assert cal.subject_id.tolist() == [1, 3] and test.subject_id.tolist() == [2]
    cal, test = anchored_split(data, 2014)
    assert cal.subject_id.tolist() == [1] and test.subject_id.tolist() == [2]
    with pytest.raises(ValueError):
        temporal_split(data.assign(intime=None), 2014)


def test_pilot_and_csv_round_trip(tmp_path, monkeypatch, capsys):
    rows = pd.DataFrame(dict(subject_id=np.arange(1500), stay_id=np.arange(1500),
                             acuity=[1, 2, 3, 4, 5]*300, gender=["A", "B"]*750))
    rows.loc[1, "subject_id"] = 0
    cal, test = pilot_split(rows)
    assert set(cal.subject_id).isdisjoint(test.subject_id)
    assert cal.acuity.value_counts().eq(150).all()
    assert set(cal.stay_id) == set(pilot_split(rows.iloc[::-1])[0].stay_id)
    rows.drop(columns="acuity").assign(intime="2120-01-01").to_csv(tmp_path/"edstays.csv", index=False)
    rows.drop(columns="gender").to_csv(tmp_path/"triage.csv", index=False)
    csv = tmp_path / "fake.csv"
    results = rows.rename(columns={"acuity": "ground_truth_acuity"}).assign(
        model="synthetic", use_subtasks=False, predicted_acuity=3, subquestions="", subanswers="")
    results[LOGP] = [-3, -3, -1, -3, -3]
    results.to_csv(csv, index=False)
    monkeypatch.setattr(sys, "argv", ["score", str(csv), "--data-dir", str(tmp_path)])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["protocol"] == "PILOT_ONLY"
    assert report["pooled"]["test"]["exact"] == 0.2
    assert report["mondrian"]["test"]["n"] == 750
    results.iloc[1:].to_csv(csv, index=False)
    with pytest.raises(ValueError, match="Incomplete"):
        main()


def test_server_gate_before_vllm(tmp_path):
    import os
    from pathlib import Path
    import subprocess

    # No HTTP or model loading, even if a real token is in the caller's environment.
    (tmp_path / "requests.py").write_text(
        "def head(*args, **kwargs):\n"
        "    assert kwargs['allow_redirects'] is False\n"
        "    return type('Denied', (), {'status_code': 403})()\n"
    )
    env = dict(os.environ, PYTHONPATH=str(tmp_path), CUDA_VISIBLE_DEVICES="1",
               CUDA_DEVICE_ORDER="PCI_BUS_ID")
    script = Path(__file__).resolve().parents[1] / "scripts" / "serve_medgemma2_e4b.sh"
    for token, message in [("", "falta HF_TOKEN"), ("fake", "HTTP 403")]:
        result = subprocess.run([script], env=dict(env, HF_TOKEN=token),
                                capture_output=True, text=True, timeout=10)
        assert result.returncode != 0 and message in result.stderr
