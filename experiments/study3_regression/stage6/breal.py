"""Normalized regression BREAL weights on the verified PySORTD objective.

J(T) = SSE(T) + λ * SST * (number of leaves),
SST = Σ y^2 - (Σ y)^2 / n.

When SST > 0 the normalized objective is J(T) / SST. Gibbs weights inside an
ε-Rashomon set are proportional to exp(-β * normalized objective). β = 0 is
the uniform committee, which is regression UNREAL on that same set.

When SST = 0 every label is equal, every leaf has SSE = 0, and the penalty
term is zero, so J(T) = 0 for every tree. The ratio is undefined. Weights are
uniform and the degeneracy is reported rather than filled in with another scale.

Dividing by the sample size, which is what the existing regression QBC loss
does, is a different scale. It ranks trees the same way only when β = 0.
"""

from __future__ import annotations

import numpy as np

# Numerical tie band for "this tree has the optimal objective".
# It is not an epsilon. Distinct objectives on the designs used here sit well
# above this band; the band only absorbs floating-point reconstruction of J.
TIE_ATOL = 1e-8
TIE_RTOL = 1e-8


def total_sum_of_squares(y) -> float:
    values = np.asarray(y, dtype=float).reshape(-1)
    if values.size == 0:
        raise ValueError("SST is undefined for an empty sample")
    total = float(values.sum())
    return float(np.dot(values, values) - (total * total) / values.size)


def objectives_from_predictions(train_predictions, y, n_leaves, lam):
    """Reconstruct J for each column of train_predictions.

    train_predictions has shape (n_samples, n_trees). Leaf predictions are the
    training means, so the column SSE is the leaf SSE of that tree.
    """
    predictions = np.asarray(train_predictions, dtype=float)
    values = np.asarray(y, dtype=float).reshape(-1)
    if predictions.ndim != 2 or predictions.shape[0] != values.size:
        raise ValueError("train predictions must be (n_samples, n_trees)")
    if float(lam) < 0:
        raise ValueError("regularization must be nonnegative")
    sse = ((predictions - values.reshape(-1, 1)) ** 2).sum(axis=0)
    sst = total_sum_of_squares(values)
    leaves = np.asarray(n_leaves, dtype=float).reshape(-1)
    if leaves.size != predictions.shape[1]:
        raise ValueError("leaf counts do not match the trees")
    objectives = sse + float(lam) * sst * leaves
    return objectives, sse, sst


def normalized_objectives(objectives, sst):
    """Return (J / SST, degenerate).

    degenerate is True when SST is not strictly positive. The returned
    objectives are then zeros and must not be used as a Gibbs scale.
    """
    values = np.asarray(objectives, dtype=float).reshape(-1)
    if not np.isfinite(sst) or sst <= 0:
        return np.zeros(values.size, dtype=float), True
    return values / float(sst), False


def gibbs_weights(normalized, beta, degenerate=False) -> np.ndarray:
    """Stable weights proportional to exp(-β * normalized objective).

    β = 0, or a degenerate SST, returns the uniform distribution. The shift
    by the minimum keeps the largest weight at 1 before renormalization.
    Non-finite input falls back to uniform instead of producing a NaN query.
    """
    values = np.asarray(normalized, dtype=float).reshape(-1)
    size = values.size
    if size == 0:
        return values
    uniform = np.full(size, 1.0 / size)
    beta = float(beta)
    if degenerate or beta == 0.0 or not np.isfinite(beta) or not np.isfinite(values).all():
        return uniform
    shifted = values - np.min(values)
    logits = np.maximum(-beta * shifted, -700.0)
    weights = np.exp(logits)
    total = float(weights.sum())
    if not np.isfinite(total) or total <= 0.0:
        return uniform
    return weights / total


def weighted_prediction_variance(predictions, weights) -> np.ndarray:
    """Variance of a weighted committee at each row.

    predictions has shape (n_rows, n_models). The variance uses the same
    weights at every row and is the second moment around the weighted mean,
    not a sample variance with a degrees-of-freedom correction.
    """
    matrix = np.asarray(predictions, dtype=float)
    w = np.asarray(weights, dtype=float).reshape(-1)
    if matrix.ndim != 2 or matrix.shape[1] != w.size:
        raise ValueError("weights do not match the committee")
    mean = matrix @ w
    centered = matrix - mean.reshape(-1, 1)
    return (centered ** 2) @ w


def acquire(scores) -> int:
    """Largest score, then the smallest index. np.argmax already does this."""
    values = np.asarray(scores, dtype=float).reshape(-1)
    if values.size == 0 or not np.isfinite(values).any():
        raise ValueError("acquisition scores are empty")
    filled = np.where(np.isfinite(values), values, -np.inf)
    return int(np.argmax(filled))


def effective_committee_size(weights) -> float:
    """exp(Shannon entropy). Zero-weight members do not contribute."""
    w = np.asarray(weights, dtype=float).reshape(-1)
    w = w[w > 0.0]
    if w.size == 0:
        return 0.0
    entropy = float(-np.sum(w * np.log(w)))
    return float(np.exp(entropy))


def signature_count(predictions, decimals=8) -> int:
    """Unique prediction vectors, after rounding off solver print noise."""
    matrix = np.asarray(predictions, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] == 0:
        return 0
    rounded = np.round(matrix, decimals)
    return int(np.unique(rounded, axis=1).shape[1])


def optimal_indices(objectives, atol=TIE_ATOL, rtol=TIE_RTOL) -> np.ndarray:
    values = np.asarray(objectives, dtype=float).reshape(-1)
    best = float(np.min(values))
    band = float(atol) + float(rtol) * abs(best)
    return np.flatnonzero(values <= best + band)


def choose_optimal(objectives, n_leaves, structures, mode, rng) -> int:
    """Pick one optimal tree.

    deterministic: lowest objective, then fewer leaves, then structure text,
    then the original index. This is the Stage 4 final-tree rule.
    uniform: one draw from the tied structures, with equal probability.
    """
    tied = [int(index) for index in optimal_indices(objectives)]
    if not tied:
        raise ValueError("the optimal set is empty")
    if mode == "deterministic":
        leaves = np.asarray(n_leaves)
        ordered = sorted(tied, key=lambda index: (int(leaves[index]), structures[index], index))
        return ordered[0]
    if mode == "uniform":
        drawn = rng.choice(np.asarray(tied, dtype=int))
        return int(drawn)
    raise ValueError(f"unknown optimal-tree mode: {mode}")
