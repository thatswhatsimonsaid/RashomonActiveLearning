"""Acquisition scores and geometry for the quadratic heads.

Margin and leverage use the fitted ridge solution. They do not draw a
committee. Bootstrap counts are vectorized. The predictive-score variance is
the exact second moment of a uniform draw on the Rashomon ellipsoid.
"""

from __future__ import annotations

import numpy as np
import torch


def first_crossing(values: np.ndarray, threshold: float, origin: int = 40):
    """First label count at which ``values`` reaches ``threshold``.

    The series is ordered from ``origin``. A curve that never reaches the
    threshold returns ``None``. Later dips below the threshold do not move
    the crossing.
    """
    series = np.asarray(values, dtype=float)
    hits = np.flatnonzero(series >= threshold)
    if hits.size == 0:
        return None
    return int(origin + int(hits[0]))


def horizon_label(hit, horizon: int = 200) -> int:
    """Map a missing crossing to one label past the last recorded budget.

    Reaching the threshold at the horizon stays strictly better than missing
    it. The returned value is a horizon score, not a latent hitting time
    beyond the experiment.
    """
    if hit is None:
        return int(horizon) + 1
    return int(hit)


def normalized_auc(values: np.ndarray, start: int, end: int, origin: int = 40) -> float:
    """Trapezoid over the integer label axis, divided by ``end - start``."""
    left = start - origin
    right = end - origin
    series = np.asarray(values[left : right + 1], dtype=float)
    if series.size != end - start + 1:
        raise ValueError("the learning curve does not cover the requested label range")
    area = float(np.sum(0.5 * (series[:-1] + series[1:])))
    return area / (end - start)


def vectorized_bootstrap_counts(
    labels: np.ndarray,
    count: int,
    rng: np.random.Generator,
    anchored: bool,
) -> np.ndarray:
    """Multiplicities for ``count`` bootstrap samples, shape ``(count, n)``.

    Anchored samples add one uniform row from each observed class and then an
    ordinary sample of length ``n``, so each row sums to ``n + C``. Ordinary
    samples have length ``n`` and can omit a class. The generator calls are
    vectorized, so this stream is not the per-member loop in
    ``bootstrap_index_matrix``.
    """
    labels = np.asarray(labels)
    population = int(labels.shape[0])
    counts = np.zeros((count, population), dtype=np.float64)
    if anchored:
        for class_index in np.unique(labels):
            members = np.flatnonzero(labels == class_index)
            picks = rng.choice(members, size=count, replace=True)
            np.add.at(counts, (np.arange(count), picks), 1.0)
    draws = rng.choice(population, size=(count, population), replace=True)
    rows = np.repeat(np.arange(count), population)
    np.add.at(counts, (rows, draws.reshape(-1)), 1.0)
    return counts


def score_margins(scores: torch.Tensor) -> torch.Tensor:
    """Gap between the largest and second-largest class scores.

    ``scores`` has shape ``(candidates, classes)``. The acquisition rule
    selects the smallest margin. Ties are broken by the caller.
    """
    if scores.ndim != 2 or scores.shape[1] < 2:
        raise ValueError("margin needs a score matrix with at least two classes")
    top_two = torch.topk(scores, k=2, dim=-1).values
    return top_two[:, 0] - top_two[:, 1]


def ridge_leverage(features: torch.Tensor, system_inverse: torch.Tensor) -> torch.Tensor:
    """``xᵀ (G + λ I)⁻¹ x`` for each row of ``features``.

    ``system_inverse`` is the inverse of the regularized Gram used in the
    normal equation. For the dense head this is one matrix. For the masked
    head the acquisition score is the sum of this value over class blocks.
    The largest leverage is the selected query.
    """
    solved = features @ system_inverse
    return torch.einsum("np,np->n", solved, features)


def predictive_score_variance(
    features: torch.Tensor,
    system_inverse: torch.Tensor,
    epsilon: float,
    objective: float,
    dimension: int,
) -> torch.Tensor:
    """Variance of one class score under the uniform Rashomon measure.

    A uniform draw on ``δᵀ S δ ≤ 2`` in ``dimension`` coordinates has

        Var(xᵀ δ_c) = ε f* / (d + 2) * xᵀ (G + λ I)⁻¹ x.

    The same identity holds for a masked class block when ``dimension`` is the
    full masked dimension and ``system_inverse`` is that block's inverse.
    """
    if epsilon <= 0 or dimension <= 0:
        raise ValueError("epsilon and dimension must be positive")
    leverage = ridge_leverage(features, system_inverse)
    return epsilon * objective / (dimension + 2) * leverage


def perturbation_energy(
    eigenvalues: torch.Tensor,
    eigenvectors: torch.Tensor,
    pool_features: torch.Tensor,
    lam: float,
    threshold: float = 1e-8,
) -> dict:
    """Split Rashomon energy between the labeled null space and the pool.

    Eigenpairs are those of the labeled Gram. A direction is in the labeled
    null space when its Gram eigenvalue is at most ``threshold``. It is
    invisible to the pool when the pool features have mean squared projection
    at most ``threshold`` on that eigenvector.

    Quadratic-form energy is shared equally by eigen-directions, because the
    uniform ellipsoid is isotropic after whitening. Euclidean energy weights
    each direction by ``1 / (μ + λ)``, the stretch of ``(G + λ I)⁻¹``.
    """
    values = eigenvalues.detach().to(dtype=torch.float64)
    vectors = eigenvectors.detach().to(dtype=torch.float64)
    pool = pool_features.detach().to(dtype=torch.float64)
    labeled_null = values <= threshold
    projected = pool @ vectors
    pool_mean_square = (projected * projected).mean(dim=0)
    pool_invisible = pool_mean_square <= threshold
    quadratic_weight = torch.ones_like(values)
    euclidean_weight = 1.0 / (values + lam)
    groups = {
        "labeled_null": labeled_null,
        "pool_invisible": pool_invisible,
        "labeled_null_and_pool_invisible": labeled_null & pool_invisible,
        "labeled_null_and_pool_visible": labeled_null & ~pool_invisible,
        "labeled_identified": ~labeled_null,
    }
    report = {
        "directions": int(values.numel()),
        "labeled_null_directions": int(labeled_null.sum()),
        "pool_invisible_directions": int(pool_invisible.sum()),
        "labeled_null_and_pool_visible_directions": int((labeled_null & ~pool_invisible).sum()),
    }
    for name, mask in groups.items():
        report[f"quadratic_fraction_{name}"] = _fraction(quadratic_weight, mask)
        report[f"euclidean_fraction_{name}"] = _fraction(euclidean_weight, mask)
    return report


def _fraction(weight: torch.Tensor, mask: torch.Tensor) -> float:
    total = float(weight.sum())
    if total <= 0:
        return float("nan")
    return float(weight[mask].sum() / total)
