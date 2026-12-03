"""Acquisition scores on a fixed committee.

Integrated variance reduction is the Gaussian rank-one posterior update of
Cohn, Ghahramani, and Jordan (JAIR, 1996), evaluated at a Monte Carlo
reference set. It is not the expected excess risk of a refit regression tree.

Let F be a random committee member and

    mu(x) = E[F(x)],
    K(x, z) = Cov(F(x), F(z)).

Under a Gaussian prior with covariance K and additive observation noise of
variance sigma^2, conditioning on a noisy observation at x reduces the
variance at z by K(z, x)^2 / (K(x, x) + sigma^2). Averaging over reference
points z gives

    A(x) = E_z[K(x, z)^2] / (K(x, x) + sigma^2).

The reference set is the unlabeled pool. Test labels and test features are
not arguments of these functions.

When the committee has only two distinct prediction vectors, K is rank one
and A(x) is a strictly increasing function of K(x, x) whenever sigma^2 > 0.
The two scores then select the same point up to ties. A higher-rank
committee can rank a locally variable point below a point that covaries
with more of the reference set.

sigma^2 is the mean squared residual of the current optimal tree on the
labeled sample. If it is below SIGMA_FLOOR, A is not used: the caller is
told the score is degenerate.
"""

from __future__ import annotations

import numpy as np

from experiments.study3_regression.stage6.breal import (
    gibbs_weights,
    normalized_objectives,
    weighted_prediction_variance,
)
from experiments.study3_regression.stage8.protocol import SIGMA_FLOOR


def committee_variance(predictions, weights) -> np.ndarray:
    """Weighted predictive variance at each row. Shape (n_points,)."""
    return weighted_prediction_variance(predictions, weights)


def signature_weights(predictions, round_decimals=8) -> np.ndarray:
    """Uniform mass on unique prediction columns, spread inside each column.

    Two trees that make the same predictions on this matrix share one
    signature. This is a committee reweighting, not a change of the
    Rashomon set.
    """
    values = np.asarray(predictions, dtype=float)
    if values.ndim != 2 or values.shape[1] == 0:
        return np.zeros(0, dtype=float)
    rounded = np.round(values, round_decimals)
    _, inverse = np.unique(rounded.T, axis=0, return_inverse=True)
    counts = np.bincount(inverse)
    return (1.0 / counts[inverse]) / float(counts.size)


def plugin_sigma2(y, train_prediction) -> float:
    """SSE/n of one fitted tree. Uses labeled responses only."""
    values = np.asarray(y, dtype=float).reshape(-1)
    pred = np.asarray(train_prediction, dtype=float).reshape(-1)
    if values.size == 0 or pred.size != values.size:
        raise ValueError("plugin variance needs aligned labeled predictions")
    return float(np.mean((values - pred) ** 2))


def integrated_variance_reduction(predictions, weights, sigma2) -> np.ndarray:
    """A(x) on the rows of predictions, which are both candidates and the reference.

    Returns zeros when the committee is empty. Does not substitute another
    score when sigma^2 is tiny; call ``ivr_is_degenerate`` first.
    """
    values = np.asarray(predictions, dtype=float)
    mass = np.asarray(weights, dtype=float).reshape(-1)
    if values.ndim != 2 or values.shape[1] == 0 or mass.size != values.shape[1]:
        return np.zeros(values.shape[0] if values.ndim == 2 else 0, dtype=float)
    total = float(mass.sum())
    if total <= 0 or not np.isfinite(total):
        return np.zeros(values.shape[0], dtype=float)
    mass = mass / total
    mean = values @ mass
    scaled = (values - mean.reshape(-1, 1)) * np.sqrt(mass).reshape(1, -1)
    gram = scaled.T @ scaled
    numer = np.sum((scaled @ gram) * scaled, axis=1) / float(values.shape[0])
    local = np.sum(scaled * scaled, axis=1)
    denom = local + float(sigma2)
    scores = np.zeros(values.shape[0], dtype=float)
    usable = denom > 0
    scores[usable] = numer[usable] / denom[usable]
    return scores


def ivr_is_degenerate(sigma2) -> bool:
    return (not np.isfinite(sigma2)) or float(sigma2) <= float(SIGMA_FLOOR)


def argmax_score(scores) -> int:
    values = np.asarray(scores, dtype=float).reshape(-1)
    if values.size == 0 or not np.any(np.isfinite(values)):
        return 0
    cleaned = np.where(np.isfinite(values), values, -np.inf)
    return int(np.argmax(cleaned))


def rashomon_weights(objectives, sst, beta):
    normalized, degenerate = normalized_objectives(objectives, sst)
    return gibbs_weights(normalized, beta, degenerate), degenerate
