"""Geometry for the expanded REALPIC acquisition rules.

These functions are the prespecified samplers and diagnostics. They do not
read a test label and they do not choose a hyperparameter from accuracy.

Coordinates are whitened. If ``S`` is the matrix of the ellipsoid
``δᵀ S δ ≤ 2``, then ``z = S^{1/2} δ`` lies in the Euclidean ball
``||z||² ≤ 2``. Uniform Quadratic-UNREAL is uniform on that ball. The
covariance-matched Gaussian has the same mean and the same second-moment
matrix, ``Cov(z) = 2/(d+2) I``, and is not truncated. Continuous BREAL is the
Gibbs reweighting of Lebesgue measure on the same ball. Its density in ``z``
is proportional to ``exp(-α ||z||² / 2)`` inside the ball. The primary
temperature puts the radial mode at ``||z||² = 1``.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln
from scipy.stats import chi2


def uniform_squared_radius(dimension: int, count: int, rng: np.random.Generator) -> np.ndarray:
    """Squared radius of the uniform law on ``||z||² ≤ 2``. Mean ``2d/(d+2)``."""
    if dimension <= 0 or count <= 0:
        raise ValueError("dimension and count must be positive")
    return 2.0 * rng.random(count) ** (2.0 / dimension)


def gaussian_matched_coordinates(dimension: int, count: int, rng: np.random.Generator) -> np.ndarray:
    """Draws with mean zero and covariance ``2/(d+2) I``. Shape ``(count, d)``."""
    if dimension <= 0 or count <= 0:
        raise ValueError("dimension and count must be positive")
    scale = np.sqrt(2.0 / (dimension + 2.0))
    return rng.normal(size=(count, dimension)) * scale


def breal_alpha(dimension: int, mode_squared_radius: float = 1.0) -> float:
    """Inverse-temperature in whitened coordinates.

    The untruncated radial mode of ``r^{d-1} exp(-α r²/2)`` solves
    ``r² = (d-1)/α``. Setting that mode at ``mode_squared_radius`` gives
    ``α = (d-1) / mode_squared_radius``. The primary value is 1, halfway
    from the origin to the boundary value 2. An ``α`` of order one leaves
    the draw indistinguishable from the uniform shell when ``d`` is in the
    hundreds, so that value is not the primary setting.
    """
    if dimension <= 1:
        raise ValueError("BREAL needs dimension at least 2")
    if not 0.0 < mode_squared_radius < 2.0:
        raise ValueError("the radial mode must lie strictly inside the ball")
    return float(dimension - 1) / float(mode_squared_radius)


def breal_squared_radius(
    dimension: int,
    count: int,
    rng: np.random.Generator,
    alpha: float | None = None,
) -> np.ndarray:
    """Exact squared radius of the Gibbs measure, truncated at ``||z||² = 2``.

    An untruncated ``N(0, α^{-1} I)`` draw has ``α ||z||² ~ χ²_d``. The ball
    keeps only ``α ||z||² ≤ 2α``. The inverse chi-square CDF at a uniform
    scaled by that probability is the truncated law. There is no rejection
    loop and no Markov chain. Every draw uses one uniform.
    """
    if dimension <= 1 or count <= 0:
        raise ValueError("dimension and count must be positive")
    rate = breal_alpha(dimension) if alpha is None else float(alpha)
    if rate <= 0.0:
        raise ValueError("alpha must be positive")
    upper = 2.0 * rate
    cdf_upper = float(chi2.cdf(upper, dimension))
    if not 0.0 < cdf_upper <= 1.0:
        raise RuntimeError(f"truncated chi-square CDF is not usable: {cdf_upper}")
    uniforms = rng.random(count) * cdf_upper
    return chi2.ppf(uniforms, dimension) / rate


def log_unit_ball_volume(dimension: int) -> float:
    """Logarithm of the volume of ``||x|| ≤ 1`` in ``d`` dimensions."""
    if dimension <= 0:
        raise ValueError("dimension must be positive")
    return 0.5 * dimension * np.log(np.pi) - float(gammaln(0.5 * dimension + 1.0))


def log_rashomon_volume(log_det_S: float, dimension: int) -> float:
    """Log-volume of ``δᵀ S δ ≤ 2``.

    The set is the unit ball of ``S/2``, so the volume is
    ``V_d * 2^{d/2} / sqrt(det S)``.
    """
    return log_unit_ball_volume(dimension) + 0.5 * dimension * np.log(2.0) - 0.5 * float(log_det_S)


def softmax_probabilities(scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Stable softmax over the last axis. Temperature is a positive scale."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    shifted = scores / temperature
    shifted = shifted - np.max(shifted, axis=-1, keepdims=True)
    weights = np.exp(shifted)
    return weights / weights.sum(axis=-1, keepdims=True)


def categorical_entropy(probabilities: np.ndarray) -> np.ndarray:
    """Shannon entropy in nats. Zero-probability classes add nothing."""
    safe = np.clip(probabilities, 1e-300, 1.0)
    return -np.sum(probabilities * np.log(safe), axis=-1)


def bald_scores(member_probabilities: np.ndarray) -> np.ndarray:
    """Conventional BALD: predictive entropy minus mean member entropy.

    ``member_probabilities`` has shape ``(candidates, members, classes)``.
    The expectation is the uniform average over the supplied members, so the
    caller passes draws from the posterior it claims to use.
    """
    if member_probabilities.ndim != 3:
        raise ValueError("BALD expects candidates by members by classes")
    predictive = member_probabilities.mean(axis=1)
    return categorical_entropy(predictive) - categorical_entropy(member_probabilities).mean(axis=1)


def kcenter_scores(features: np.ndarray, labeled: np.ndarray) -> np.ndarray:
    """Distance from each row to the nearest labeled row.

    The core-set rule queries a maximum. Labeled rows are returned as zero
    so they are not chosen. Distance is Euclidean.
    """
    points = np.asarray(features, dtype=float)
    chosen = np.asarray(labeled, dtype=int)
    if chosen.size == 0:
        raise ValueError("core-set acquisition starts from a nonempty labeled set")
    distances = np.full(points.shape[0], np.inf)
    block = 256
    for start in range(0, chosen.size, block):
        centers = points[chosen[start : start + block]]
        gap = points[:, None, :] - centers[None, :, :]
        nearest = np.sqrt(np.sum(gap * gap, axis=-1)).min(axis=1)
        distances = np.minimum(distances, nearest)
    distances[chosen] = 0.0
    return distances


def update_kcenter(distances: np.ndarray, features: np.ndarray, new_index: int) -> np.ndarray:
    """Fold one new center into a running vector of nearest-center distances.

    The launched core-set keeps this vector. Recomputing the minimum against
    every labeled row at every query is the same rule and a slower implementation.
    """
    points = np.asarray(features, dtype=float)
    running = np.asarray(distances, dtype=float).copy()
    center = points[int(new_index)]
    gap = points - center
    running = np.minimum(running, np.sqrt(np.sum(gap * gap, axis=1)))
    running[int(new_index)] = 0.0
    return running


def prediction_signature_counts(hard_labels: np.ndarray) -> np.ndarray:
    """Counts of identical hard-label rows.

    ``hard_labels`` has shape ``(members, candidates)``.
    """
    labels = np.asarray(hard_labels)
    if labels.ndim != 2:
        raise ValueError("signatures expect a member by candidate array")
    view = np.ascontiguousarray(labels).view(np.dtype((np.void, labels.dtype.itemsize * labels.shape[1])))
    _unique, counts = np.unique(view, return_counts=True)
    return counts.astype(float)


def pairwise_hamming(hard_labels: np.ndarray, member_indices: np.ndarray) -> float:
    """Mean fraction of pool rows on which two members disagree.

    ``hard_labels`` has shape ``(members, candidates)``. The index vector
    selects the members that enter the average. The full pair count at a
    dense committee of 8,192 is not formed.
    """
    labels = np.asarray(hard_labels)
    indices = np.asarray(member_indices, dtype=int)
    if labels.ndim != 2 or indices.size < 2:
        raise ValueError("Hamming needs at least two member rows")
    subset = labels[indices]
    total = 0.0
    pairs = 0
    for row in range(subset.shape[0] - 1):
        disagree = np.mean(subset[row + 1 :] != subset[row], axis=1)
        total += float(disagree.sum())
        pairs += int(disagree.size)
    return total / pairs


def effective_committee_size(weights: np.ndarray) -> float:
    """Exponential of the Shannon entropy of a weight vector. Uniform weights give the count."""
    mass = np.asarray(weights, dtype=float)
    total = float(mass.sum())
    if total <= 0.0:
        raise ValueError("weights must have positive mass")
    probability = mass / total
    safe = np.clip(probability, 1e-300, 1.0)
    return float(np.exp(-np.sum(probability * np.log(safe))))
