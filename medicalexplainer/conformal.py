"""Offline split conformal inference for ESI. Columns are ordered 1 (sickest) to 5."""

from dataclasses import dataclass
from math import ceil

import numpy as np
import pandas as pd


def _matrix(values):
    a = np.asarray(values, dtype=float)
    if a.ndim != 2 or a.shape[1] != 5 or not len(a):
        raise ValueError("Expected a non-empty (n, 5) matrix")
    return a


def probabilities_from_logprobs(values):
    """Condition on observed ESI digits. -inf means absent from top-k."""
    lp = _matrix(values)
    peak = lp.max(axis=1, keepdims=True)
    if not np.isfinite(peak).all() or (peak > 0).any():
        raise ValueError("Invalid logprob or no observed ESI digit")
    weights = np.exp(lp - peak)
    return weights / weights.sum(axis=1, keepdims=True)


def _normalize(values):
    p = _matrix(values)
    totals = p.sum(axis=1, keepdims=True)
    if (p < 0).any() or not np.isfinite(totals).all() or (totals <= 0).any():
        raise ValueError("Expected finite nonnegative weights with positive mass")
    return p / totals


def _levels(values, n):
    a = np.asarray(values)
    if a.shape != (n,) or not np.isin(a, np.arange(1, 6)).all():
        raise ValueError("Expected one integer ESI level 1-5 per row")
    return a.astype(int)


def _scores(probs):
    # At any threshold, take the interval hull of all qualifying digits.
    # A digit qualifies iff both sides (inclusive) have enough probability.
    p = _normalize(probs)
    left = np.maximum.accumulate(p, axis=1)
    right = np.maximum.accumulate(p[:, ::-1], axis=1)[:, ::-1]
    return p.max(axis=1, keepdims=True) - np.minimum(left, right)


def _quantile(scores, coverage):
    k = ceil((len(scores) + 1) * coverage)
    if k > len(scores):
        return 1.0  # upper bound on the score, return all five levels
    return float(np.partition(scores, k - 1)[k - 1])


def _groups(groups, n):
    if groups is None or np.shape(groups) != (n,) or pd.isna(groups).any():
        raise ValueError("Expected a nonmissing group per row")
    return pd.Series(groups).reset_index(drop=True)


@dataclass(frozen=True)
class OrdinalConformal:
    """Fixed calibration. Exchangeability is required within each stratum."""

    coverage: float
    threshold: float
    by_group: dict | None = None

    @classmethod
    def fit(cls, probs, y, coverage=0.90, groups=None):
        """Supply groups for Mondrian calibration, otherwise use pooled scores."""
        if not 0 < coverage < 1:
            raise ValueError("Coverage must be between zero and one")
        scores = _scores(probs)
        n = len(scores)
        true_scores = scores[np.arange(n), _levels(y, n) - 1]
        thresholds = None
        if groups is not None:
            g = _groups(groups, n)
            thresholds = {
                name: _quantile(true_scores[idx], coverage)
                for name, idx in g.groupby(g, observed=True, sort=False).indices.items()
            }
        return cls(coverage, _quantile(true_scores, coverage), thresholds)

    def predict(self, probs, groups=None):
        """Return inclusive [lower, upper] pairs. Unseen groups get [1, 5]."""
        scores = _scores(probs)
        q = self.threshold
        if self.by_group is not None:
            g = _groups(groups, len(scores))
            q = g.map(self.by_group).astype(float).fillna(1.0).to_numpy()[:, None]
        elif groups is not None:
            raise ValueError("Pooled calibration does not use prediction groups")
        included = scores <= q
        return np.column_stack((
            1 + included.argmax(axis=1), 5 - included[:, ::-1].argmax(axis=1)
        ))


def _bounds(sets):
    a = np.asarray(sets)
    if a.ndim != 2 or a.shape[1] != 2 or not len(a):
        raise ValueError("Expected nonempty (n, 2) inclusive intervals")
    lo, hi = (_levels(x, len(a)) for x in a.T)
    if (lo > hi).any():
        raise ValueError("Reversed interval")
    return lo, hi


def defer(sets, max_width=1, urgent=2):
    """Width is cardinality. Use urgent=0 to disable the urgency trigger."""
    if max_width not in range(6) or urgent not in range(6):
        raise ValueError("Width and urgency thresholds must be integers 0-5")
    lo, hi = _bounds(sets)
    return (hi - lo + 1 > max_width) | (lo <= urgent)


def select_operating_point(sets, y, prediction, *, under_cost=10, over_cost=1,
                           defer_cost=0.5, urgent=2, widths=range(6)):
    """Minimize calibration cost per stay. Ties favor retaining more cases."""
    lo, _ = _bounds(sets)
    delta = _levels(prediction, len(lo)) - _levels(y, len(lo))
    costs = np.asarray([under_cost, over_cost, defer_cost], dtype=float)
    if not np.isfinite(costs).all() or (costs < 0).any():
        raise ValueError("Costs must be finite and nonnegative")
    loss = under_cost * delta.clip(min=0) + over_cost * (-delta).clip(min=0)
    candidates = []
    for width in widths:
        mask = defer(sets, width, urgent)
        cost = np.where(mask, defer_cost, loss).mean()
        candidates.append((float(cost), float(mask.mean()), int(width)))
    cost, rate, width = min(candidates)
    return dict(max_width=width, urgent=urgent, calibration_cost=cost,
                calibration_deferral=rate)


def risk_coverage_curve(y, prediction, confidence):
    """Selective 0/1 risk, accepting equal-confidence blocks together."""
    c = np.asarray(confidence, dtype=float)
    if c.ndim != 1 or not c.size or not np.isfinite(c).all():
        raise ValueError("Expected finite confidence vector")
    error = _levels(y, len(c)) != _levels(prediction, len(c))
    order = np.argsort(-c)
    ends = np.flatnonzero(np.r_[np.diff(c[order]) != 0, True])
    risk = error[order].cumsum()[ends] / (ends + 1)
    retained = (ends + 1) / len(c)
    aurc = np.dot(risk, np.diff(np.r_[0, retained]))
    return retained, risk, float(aurc)


def metrics(probs, y, sets, *, prediction=None, deferred=None, nominal=0.90, bins=10):
    """Point metrics on all stays and selective errors on retained stays."""
    p = _normalize(probs)
    n = len(p)
    y = _levels(y, n)
    pred = p.argmax(axis=1) + 1 if prediction is None else _levels(prediction, n)
    lo, hi = _bounds(sets)
    mask = np.zeros(n, bool) if deferred is None else np.asarray(deferred)
    if len(lo) != n or mask.shape != (n,) or mask.dtype != bool:
        raise ValueError("Expected one interval and boolean deferral per stay")
    if not 0 < nominal < 1 or not isinstance(bins, int) or bins < 1:
        raise ValueError("Invalid nominal coverage or bin count")

    delta = pred - y
    covered = ((lo <= y) & (y <= hi)).mean()
    # Expected squared disagreement under independent empirical marginals.
    expected = pred.var() + y.var() + (pred.mean() - y.mean()) ** 2
    qwk = 1 - np.mean(delta**2) / expected if expected else None
    confidence = p[np.arange(n), pred - 1]
    bin_id = np.minimum((confidence * bins).astype(int), bins - 1)
    residual = np.bincount(bin_id, weights=confidence - (delta == 0))
    _, _, aurc = risk_coverage_curve(y, pred, confidence)
    kept = delta[~mask]
    return dict(
        n=n, nominal=nominal, coverage=covered, coverage_gap=covered - nominal,
        mean_width=(hi - lo + 1).mean(), undertriage=(delta > 0).mean(),
        overtriage=(delta < 0).mean(), exact=(delta == 0).mean(),
        within_one=(np.abs(delta) <= 1).mean(), qwk=qwk,
        ece=np.abs(residual).sum() / n, aurc=aurc, deferral_rate=mask.mean(),
        retained_n=len(kept), retained_risk=(kept != 0).mean() if kept.size else None,
        retained_undertriage=(kept > 0).mean() if kept.size else None,
        retained_overtriage=(kept < 0).mean() if kept.size else None,
    )
