"""Dense quadratic head on a frozen prototype representation.

This is not the masked quadratic head and not cross-entropy Continuous-UNREAL.
Every prototype similarity contributes to every class score. With 160
prototypes and 10 classes the parameter matrix ``W`` has shape ``(160, 10)``.

The objective is the same squared-error family as the masked head:

    f(W) = (1/N) ||X W - Z||_F^2 + lam * ||W||_F^2

``Z`` holds the one-hot labels. The normal equation is one shared Gram,

    (X^T X / N + lam I) W = X^T Z / N

so the ten class columns are ten right-hand sides of a single 160×160 system.
The Hessian is block diagonal, with the same block

    H = 2 X^T X / N + 2 lam I

on every class. Uniform Rashomon draws whiten that 160×160 block and then
draw a Euclidean ball in dimension ``160 * 10``. The 1,600×1,600 matrix is
never formed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from src.utils.continuous_samplers import whitener
from src.utils.masked_head import LAM
from src.utils.quadratic_head import bootstrap_index_matrix


@dataclass
class DenseQuadraticFit:
    """Exact minimizer of the dense quadratic objective."""

    weights: torch.Tensor
    objective: float
    mse: float
    penalty: float
    gradient_norm: float
    gram: torch.Tensor
    hessian_block: torch.Tensor
    eigenvalues: torch.Tensor
    features: torch.Tensor
    labels: torch.Tensor
    lam: float

    @property
    def classes(self) -> int:
        return int(self.weights.shape[1])

    @property
    def dimension(self) -> int:
        return int(self.weights.shape[0] * self.weights.shape[1])

    @property
    def condition_number(self) -> float:
        smallest = float(self.eigenvalues.min())
        largest = float(self.eigenvalues.max())
        if smallest <= 0:
            return float("inf")
        return largest / smallest

    @property
    def minimum_eigenvalue(self) -> float:
        return float(self.eigenvalues.min())

    def system(self) -> torch.Tensor:
        """``G + lam I``, the matrix in the normal equation and in the excess."""
        return self.gram + self.lam * torch.eye(self.gram.shape[0], dtype=self.gram.dtype)

    def excess(self, weights: torch.Tensor) -> torch.Tensor:
        """``(1/2) δᵀ H δ`` from the shared block, without building ``H``."""
        delta = weights - self.weights
        system = self.system()
        if delta.ndim == 2:
            return torch.einsum("pc,pq,qc->", delta, system, delta)
        return torch.einsum("mpc,pq,mqc->m", delta, system, delta)

    def value(self, weights: torch.Tensor) -> torch.Tensor:
        return dense_objective(self.features, self.labels, weights, self.lam)


def dense_objective(
    features: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    lam: float = LAM,
) -> torch.Tensor:
    """Mean squared score error plus ``lam * ||W||_F^2``."""
    scores = dense_logits(features, weights)
    classes = weights.shape[-1]
    one_hot = torch.nn.functional.one_hot(labels, num_classes=classes).to(dtype=scores.dtype)
    if weights.ndim == 2:
        residual = scores - one_hot
        mse = (residual * residual).sum(dim=-1).mean()
        return mse + lam * (weights * weights).sum()
    residual = scores - one_hot[None, :, :]
    mse = (residual * residual).sum(dim=-1).mean(dim=-1)
    return mse + lam * (weights * weights).sum(dim=(-2, -1))


def dense_logits(features: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Class scores. ``weights`` has shape ``(p, C)`` or ``(m, p, C)``."""
    if weights.ndim == 2:
        return features @ weights
    return torch.einsum("np,mpc->mnc", features, weights)


def dense_weights(
    features: torch.Tensor,
    labels: torch.Tensor,
    classes: int,
    lam: float = LAM,
) -> torch.Tensor:
    """Closed-form dense ridge minimizer, shape ``(p, C)``."""
    features = features.detach().to(dtype=torch.float64)
    labels = labels.detach().to(dtype=torch.long)
    count = features.shape[0]
    one_hot = torch.nn.functional.one_hot(labels, num_classes=classes).to(dtype=torch.float64)
    gram = (features.T @ features) / count
    moment = (features.T @ one_hot) / count
    eye = torch.eye(features.shape[1], dtype=torch.float64)
    solved = torch.linalg.solve(gram + lam * eye, moment)
    return solved


def fit_dense_quadratic(
    features: torch.Tensor,
    labels: torch.Tensor,
    classes: int,
    lam: float = LAM,
) -> DenseQuadraticFit:
    """Solve the shared  ``p×p``  system and factor its Hessian block."""
    features = features.detach().to(dtype=torch.float64)
    labels = labels.detach().to(dtype=torch.long)
    count = features.shape[0]
    one_hot = torch.nn.functional.one_hot(labels, num_classes=classes).to(dtype=torch.float64)
    gram = (features.T @ features) / count
    moment = (features.T @ one_hot) / count
    eye = torch.eye(features.shape[1], dtype=torch.float64)
    weights = torch.linalg.solve(gram + lam * eye, moment)
    hessian_block = 2.0 * gram + 2.0 * lam * eye
    eigenvalues = torch.linalg.eigvalsh(hessian_block)
    value = float(dense_objective(features, labels, weights, lam))
    penalty = float(lam * (weights * weights).sum())
    residual = features @ weights - one_hot
    gradient = (2.0 / count) * (features.T @ residual) + 2.0 * lam * weights
    return DenseQuadraticFit(
        weights=weights,
        objective=value,
        mse=value - penalty,
        penalty=penalty,
        gradient_norm=float(torch.linalg.vector_norm(gradient, ord=2)),
        gram=gram,
        hessian_block=hessian_block,
        eigenvalues=eigenvalues,
        features=features,
        labels=labels,
        lam=lam,
    )


def dense_volume_points(
    center: torch.Tensor,
    stretch_block: torch.Tensor,
    count: int,
    rng: np.random.Generator,
) -> torch.Tensor:
    """Uniform draws in the product ellipsoid, shape ``(count, p, C)``.

    ``stretch_block`` is the shared ``S = H / (epsilon f*)``. A point stacked
    class-major satisfies ``Σ_c δ_cᵀ S δ_c <= 2``. The radius factor is
    ``U^{1/d}`` with ``d = p C``, the same law as ``volume_points``. Gaussians
    for the whole committee are drawn together, so the random stream is not
    the per-draw loop used by ``volume_points``.
    """
    whitened = whitener(stretch_block)
    prototypes, classes = center.shape
    dimension = prototypes * classes
    gaussian = rng.normal(size=(count, dimension))
    norms = np.linalg.norm(gaussian, axis=1, keepdims=True)
    direction = gaussian / norms
    radius = np.sqrt(2.0) * rng.random(count) ** (1.0 / dimension)
    scaled = torch.tensor(direction * radius[:, None], dtype=center.dtype)
    blocks = scaled.reshape(count, classes, prototypes)
    delta = torch.einsum("mcq,qp->mcp", blocks, whitened.T)
    return center[None, :, :] + delta.transpose(1, 2)


def dense_committee(
    fit: DenseQuadraticFit,
    epsilon: float,
    count: int,
    rng: np.random.Generator,
    identity_members: int = 32,
) -> dict:
    """Uniform draws on the exact dense Rashomon ellipsoid."""
    if epsilon <= 0:
        raise ValueError("epsilon must be a positive excess tolerance")
    started = time.perf_counter()
    stretch = fit.hessian_block / (epsilon * fit.objective)
    weights = dense_volume_points(fit.weights, stretch, count, rng)
    excess = fit.excess(weights)
    bound = epsilon * fit.objective
    quad = 2.0 * excess / bound
    check = min(count, identity_members)
    checked = fit.value(weights[:check])
    identity_error = torch.max(torch.abs(checked - (fit.objective + excess[:check]))).item()
    return {
        "weights": weights,
        "excess": excess,
        "quad_form": quad,
        "inside_sublevel": excess <= bound + 1e-6,
        "seconds": time.perf_counter() - started,
        "identity_error": float(identity_error),
        "identity_members": int(check),
    }


def dense_weights_from_multiplicities(
    features: torch.Tensor,
    labels: torch.Tensor,
    multiplicities: torch.Tensor,
    classes: int,
    lam: float = LAM,
    chunk: int = 256,
) -> torch.Tensor:
    """Ridge minimizers for many reweightings of the same rows.

    The Gram is shared across class columns. ``multiplicities`` has shape
    ``(n,)`` or ``(batch, n)``.
    """
    features = features.detach().to(dtype=torch.float64)
    labels = labels.detach().to(dtype=torch.long)
    single = multiplicities.ndim == 1
    if single:
        multiplicities = multiplicities[None, :]
    multiplicities = multiplicities.to(dtype=torch.float64)
    total = multiplicities.sum(dim=1)
    if torch.any(total <= 0):
        raise ValueError("every bootstrap row needs a positive total count")
    one_hot = torch.nn.functional.one_hot(labels, num_classes=classes).to(dtype=torch.float64)
    eye = torch.eye(features.shape[1], dtype=torch.float64)
    solved = []
    for start in range(0, multiplicities.shape[0], chunk):
        weights = multiplicities[start : start + chunk]
        scale = total[start : start + chunk]
        weighted = weights[:, :, None] * features[None, :, :]
        gram = torch.einsum("bnp,nq->bpq", weighted, features)
        moment = torch.einsum("bnp,nc->bpc", weighted, one_hot)
        system = gram / scale[:, None, None] + lam * eye
        rhs = moment / scale[:, None, None]
        solved.append(torch.linalg.solve(system, rhs))
    stacked = torch.cat(solved, dim=0)
    return stacked[0] if single else stacked


def batched_dense_bootstrap(
    features: torch.Tensor,
    labels: torch.Tensor,
    classes: int,
    count: int,
    rng: np.random.Generator,
    lam: float = LAM,
    anchored: bool = True,
) -> tuple[torch.Tensor, float]:
    """Bootstrap committee by batched solves of the shared Gram."""
    started = time.perf_counter()
    labels_np = labels.detach().cpu().numpy()
    indices = bootstrap_index_matrix(labels_np, count, rng, anchored)
    population = labels_np.shape[0]
    counts = np.zeros((count, population), dtype=np.float64)
    for row, sample in enumerate(indices):
        counts[row] = np.bincount(sample, minlength=population)
    weights = dense_weights_from_multiplicities(
        features, labels, torch.tensor(counts), classes, lam
    )
    return weights, time.perf_counter() - started


def one_step_dense_weights(
    labeled_features: torch.Tensor,
    labeled_labels: torch.Tensor,
    candidate_features: torch.Tensor,
    candidate_labels: torch.Tensor,
    classes: int,
    lam: float = LAM,
    chunk: int = 64,
) -> torch.Tensor:
    """Exact dense ridge minimizer after appending one candidate.

    The labeled Gram is formed once. Each candidate adds its own outer
    product. The candidate label is used only here.
    """
    labeled_features = labeled_features.detach().to(dtype=torch.float64)
    labeled_labels = labeled_labels.detach().to(dtype=torch.long)
    candidate_features = candidate_features.detach().to(dtype=torch.float64)
    candidate_labels = candidate_labels.detach().to(dtype=torch.long)
    count = labeled_features.shape[0]
    total = float(count + 1)
    base = labeled_features.T @ labeled_features
    one_hot = torch.nn.functional.one_hot(labeled_labels, num_classes=classes).to(dtype=torch.float64)
    moment = labeled_features.T @ one_hot
    candidate_one_hot = torch.nn.functional.one_hot(candidate_labels, num_classes=classes).to(
        dtype=torch.float64
    )
    eye = torch.eye(labeled_features.shape[1], dtype=torch.float64)
    solved = []
    for start in range(0, candidate_features.shape[0], chunk):
        added = candidate_features[start : start + chunk]
        added_one_hot = candidate_one_hot[start : start + chunk]
        gram = base[None, :, :] + added[:, :, None] * added[:, None, :]
        rhs = moment[None, :, :] + added[:, :, None] * added_one_hot[:, None, :]
        system = gram / total + lam * eye
        solved.append(torch.linalg.solve(system, rhs / total))
    return torch.cat(solved, dim=0)
