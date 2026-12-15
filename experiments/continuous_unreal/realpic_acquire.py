"""Acquisition steps for the added REALPIC rules.

The quadratic head that evaluates a trajectory is unchanged. These functions
only choose the next pool row. Gaussian QBC and Gaussian-head BALD draw the
covariance-matched Gaussian and are not projected back onto the ellipsoid.
Gaussian-head BALD is a softmax of those quadratic scores. It is not a
calibrated Bayesian neural-network posterior. Rashomon-BALD uses the same
softmax and the uniform law on the ellipsoid. Continuous BREAL draws the
Gibbs measure by an inverse chi-square CDF. Core-set uses Euclidean distance
on the same prototype similarities.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from experiments.continuous_unreal.realpic_expansion_plan import (
    BALD_TEMPERATURE,
    BREAL_MODE_SQUARED_RADIUS,
    PRIMARY_EPSILON,
)
from experiments.continuous_unreal.run_quadratic_trajectories import committee_scores, predict_scores
from src.utils.acquisition import choose_maximum
from src.utils.continuous_samplers import whitener
from src.utils.quadratic_dense import dense_volume_points
from src.utils.quadratic_head import volume_points
from src.utils.realpic_geometry import (
    breal_alpha,
    breal_squared_radius,
    categorical_entropy,
    gaussian_matched_coordinates,
    kcenter_scores,
    log_rashomon_volume,
    softmax_probabilities,
)


def _masked_from_whitened(center: torch.Tensor, stretch: torch.Tensor, coordinates: np.ndarray) -> torch.Tensor:
    inverse = whitener(stretch)
    delta = torch.tensor(coordinates, dtype=center.dtype) @ inverse.T
    return center + delta


def _dense_from_whitened(center: torch.Tensor, stretch_block: torch.Tensor, coordinates: np.ndarray) -> torch.Tensor:
    inverse = whitener(stretch_block)
    count = coordinates.shape[0]
    prototypes, classes = center.shape
    blocks = torch.tensor(coordinates, dtype=center.dtype).reshape(count, classes, prototypes)
    delta = torch.einsum("mcq,qp->mcp", blocks, inverse.T)
    return center[None, :, :] + delta.transpose(1, 2)


def _sphere_coordinates(squared_radius: np.ndarray, dimension: int, rng: np.random.Generator) -> np.ndarray:
    gaussian = rng.normal(size=(squared_radius.shape[0], dimension))
    norms = np.linalg.norm(gaussian, axis=1, keepdims=True)
    return gaussian / norms * np.sqrt(squared_radius)[:, None]


def sample_weights(kind: str, fit, epsilon: float, count: int, rng: np.random.Generator, law: str) -> torch.Tensor:
    """Draw committee weights. ``law`` is ``uniform``, ``gaussian``, or ``breal``."""
    if kind == "masked":
        stretch = fit.stretch(epsilon)
        dimension = int(fit.weights.numel())
        if law == "uniform":
            return volume_points(fit.weights, stretch, count, rng)
        if law == "gaussian":
            coordinates = gaussian_matched_coordinates(dimension, count, rng)
            return _masked_from_whitened(fit.weights, stretch, coordinates)
        if law == "breal":
            alpha = breal_alpha(dimension, BREAL_MODE_SQUARED_RADIUS)
            radius = breal_squared_radius(dimension, count, rng, alpha)
            coordinates = _sphere_coordinates(radius, dimension, rng)
            return _masked_from_whitened(fit.weights, stretch, coordinates)
    elif kind == "dense":
        stretch = fit.hessian_block / (epsilon * fit.objective)
        dimension = int(fit.dimension)
        if law == "uniform":
            return dense_volume_points(fit.weights, stretch, count, rng)
        if law == "gaussian":
            coordinates = gaussian_matched_coordinates(dimension, count, rng)
            return _dense_from_whitened(fit.weights, stretch, coordinates)
        if law == "breal":
            alpha = breal_alpha(dimension, BREAL_MODE_SQUARED_RADIUS)
            radius = breal_squared_radius(dimension, count, rng, alpha)
            coordinates = _sphere_coordinates(radius, dimension, rng)
            return _dense_from_whitened(fit.weights, stretch, coordinates)
    raise ValueError(f"unknown head {kind} or law {law}")


def quad_forms(kind: str, fit, weights: torch.Tensor, epsilon: float = PRIMARY_EPSILON) -> torch.Tensor:
    """``δᵀ S δ`` for each committee member. The ellipsoid is the set where this is at most 2."""
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    if kind == "masked":
        delta = weights - fit.weights
        stretch = fit.stretch(epsilon)
        return torch.einsum("md,df,mf->m", delta, stretch, delta)
    if kind == "dense":
        excess = fit.excess(weights)
        return 2.0 * excess / (epsilon * fit.objective)
    raise ValueError(f"unknown head {kind}")


def outside_fraction(kind: str, fit, weights: torch.Tensor, epsilon: float = PRIMARY_EPSILON) -> float:
    """Share of committee members with ``δᵀ S δ > 2``.

    Gaussian draws are not rejected, so this fraction is part of the record.
    Uniform and BREAL draws are constructed inside the ellipsoid.
    """
    forms = quad_forms(kind, fit, weights, epsilon)
    return float((forms > 2.0).to(dtype=torch.float64).mean())


def bald_acquisition_scores(
    kind: str,
    weights: torch.Tensor,
    identity: torch.Tensor,
    features: torch.Tensor,
    temperature: float = BALD_TEMPERATURE,
    chunk: int = 32,
) -> np.ndarray:
    """BALD from softmax probabilities of the quadratic scores.

    The expectation is the average over ``weights``. Conventional BALD passes
    covariance-matched Gaussian weights. Rashomon-BALD passes uniform
    ellipsoid weights. The temperature is the prespecified value 1.
    """
    candidates = int(features.shape[0])
    members = int(weights.shape[0])
    classes = int(identity.shape[1])
    probability_sum = np.zeros((candidates, classes), dtype=np.float64)
    entropy_sum = np.zeros(candidates, dtype=np.float64)
    for start in range(0, members, chunk):
        part = weights[start : start + chunk]
        scores = predict_scores(kind, part, identity, features).detach().cpu().numpy()
        probabilities = softmax_probabilities(scores, temperature)
        probability_sum += probabilities.sum(axis=0)
        entropy_sum += categorical_entropy(probabilities).sum(axis=0)
    predictive = probability_sum / members
    return categorical_entropy(predictive) - entropy_sum / members


def log_volume(kind: str, fit, epsilon: float = PRIMARY_EPSILON) -> float:
    """Exact log-volume of the Rashomon ellipsoid at this fit."""
    if epsilon <= 0 or fit.objective <= 0:
        raise ValueError("log-volume needs a positive tolerance and objective")
    if kind == "masked":
        hessian = fit.hessian.detach().to(dtype=torch.float64)
        dimension = int(hessian.shape[0])
        log_det_h = float(torch.logdet(hessian))
        log_det_s = log_det_h - dimension * np.log(epsilon * fit.objective)
        return log_rashomon_volume(log_det_s, dimension)
    if kind == "dense":
        block = fit.hessian_block.detach().to(dtype=torch.float64)
        prototypes = int(block.shape[0])
        classes = int(fit.classes)
        log_det_block = float(torch.logdet(block))
        log_det_s = classes * (log_det_block - prototypes * np.log(epsilon * fit.objective))
        return log_rashomon_volume(log_det_s, prototypes * classes)
    raise ValueError(f"unknown head {kind}")


def time_acquisition(
    kind: str,
    method: str,
    fit,
    identity: torch.Tensor,
    labeled_features: torch.Tensor,
    unlabeled_features: torch.Tensor,
    labeled_positions: np.ndarray,
    pool_features: torch.Tensor,
    rng: np.random.Generator,
    committee_size: int,
) -> dict:
    """Time one query. The returned scores are acquisition scores, not accuracy."""
    started = time.perf_counter()
    if method == "coreset":
        distances = kcenter_scores(pool_features.detach().cpu().numpy(), labeled_positions)
        unlabeled = np.ones(pool_features.shape[0], dtype=bool)
        unlabeled[labeled_positions] = False
        scores = distances[unlabeled]
        draw_seconds = 0.0
    elif method == "gaussian_qbc":
        weights = sample_weights(kind, fit, PRIMARY_EPSILON, committee_size, rng, "gaussian")
        draw_seconds = time.perf_counter() - started
        scores, _disagreement = committee_scores(kind, weights, identity, unlabeled_features)
    elif method == "gaussian_head_bald":
        weights = sample_weights(kind, fit, PRIMARY_EPSILON, committee_size, rng, "gaussian")
        draw_seconds = time.perf_counter() - started
        scores = bald_acquisition_scores(kind, weights, identity, unlabeled_features)
    elif method == "rashomon_bald":
        weights = sample_weights(kind, fit, PRIMARY_EPSILON, committee_size, rng, "uniform")
        draw_seconds = time.perf_counter() - started
        scores = bald_acquisition_scores(kind, weights, identity, unlabeled_features)
    elif method == "breal":
        weights = sample_weights(kind, fit, PRIMARY_EPSILON, committee_size, rng, "breal")
        draw_seconds = time.perf_counter() - started
        scores, _disagreement = committee_scores(kind, weights, identity, unlabeled_features)
    elif method == "quadratic_unreal":
        weights = sample_weights(kind, fit, PRIMARY_EPSILON, committee_size, rng, "uniform")
        draw_seconds = time.perf_counter() - started
        scores, _disagreement = committee_scores(kind, weights, identity, unlabeled_features)
    else:
        raise ValueError(f"unknown method {method}")
    score_seconds = time.perf_counter() - started - draw_seconds
    choice, ties, margin = choose_maximum(np.asarray(scores, dtype=float), rng)
    return {
        "method": method,
        "head": kind,
        "draw_seconds": draw_seconds,
        "score_seconds": score_seconds,
        "select_seconds": time.perf_counter() - started - draw_seconds - score_seconds,
        "ties": int(ties),
        "selection_margin": float(margin),
        "choice": int(choice),
        "scores": np.asarray(scores, dtype=float),
        "score_std": float(np.std(scores)),
        "labeled_rows": int(labeled_features.shape[0]),
        "unlabeled_rows": int(unlabeled_features.shape[0]),
    }
