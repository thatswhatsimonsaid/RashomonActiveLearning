"""Quadratic-UNREAL on the masked head. This is not cross-entropy Continuous-UNREAL.

The representation and the class mask are the same. The objective is different:

    f(w) = (1/N) sum_n ||s(x_n) - e_{y_n}||_2^2 + lam * ||w||_2^2

``s(x)`` is the vector of masked class scores and ``e_y`` is the one-hot label.
The penalty is the squared Euclidean norm. The cross-entropy objective instead
uses ``lam * ||w||_2``. The shared numeric value of ``lam`` does not make those
two regularizers the same function.

The class mask partitions the coordinates, so the objective is a sum of
independent ridge problems, one per class. Each block has the normal equation

    (Phi_c^T Phi_c / N + lam I) w_c = Phi_c^T z_c / N

and the Hessian block is ``2 Phi_c^T Phi_c / N + 2 lam I``. The gradient vanishes
at this solution, and the Hessian is constant, so

    f(w) = f(w*) + (1/2) (w - w*)^T H (w - w*)

everywhere. The Rashomon set ``f(w) <= (1 + epsilon) f(w*)`` is exactly the
ellipsoid ``(1/2) δ^T H δ <= epsilon f(w*)``. Uniform draws use a whitened
Gaussian direction and the radial factor ``U^{1/d}``. No membership rejection
is part of the sampler. Evaluating the objective on the draws is a check.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from src.utils.continuous_samplers import volume_points
from src.utils.masked_head import LAM, logits


def quadratic_objective(
    features: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    identity: torch.Tensor,
    lam: float = LAM,
) -> torch.Tensor:
    """Mean squared score error plus ``lam * ||w||_2^2``. Broadcasts over weights."""
    scores = logits(features, weights, identity)
    classes = identity.shape[1]
    one_hot = torch.nn.functional.one_hot(labels, num_classes=classes).to(dtype=scores.dtype)
    if weights.ndim == 1:
        residual = scores - one_hot
        mse = (residual * residual).sum(dim=-1).mean()
        return mse + lam * torch.dot(weights, weights)
    residual = scores - one_hot[None, :, :]
    mse = (residual * residual).sum(dim=-1).mean(dim=-1)
    return mse + lam * (weights * weights).sum(dim=-1)


@dataclass
class QuadraticFit:
    """Exact minimizer of the quadratic masked objective."""

    weights: torch.Tensor
    objective: float
    mse: float
    penalty: float
    gradient_norm: float
    hessian: torch.Tensor
    eigenvalues: torch.Tensor
    features: torch.Tensor
    labels: torch.Tensor
    identity: torch.Tensor
    lam: float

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

    def stretch(self, epsilon: float) -> torch.Tensor:
        """``S = H / (epsilon f*)`` for the exact set ``δᵀ S δ <= 2``."""
        if epsilon <= 0:
            raise ValueError("epsilon must be a positive excess tolerance")
        return self.hessian / (epsilon * self.objective)

    def value(self, weights: torch.Tensor) -> torch.Tensor:
        return quadratic_objective(self.features, self.labels, weights, self.identity, self.lam)

    def excess(self, weights: torch.Tensor) -> torch.Tensor:
        """``(1/2) δᵀ H δ``, the exact amount by which ``f`` exceeds ``f*``."""
        delta = weights - self.weights
        if delta.ndim == 1:
            return 0.5 * torch.dot(delta, self.hessian @ delta)
        moved = delta @ self.hessian
        return 0.5 * (delta * moved).sum(dim=-1)


def quadratic_weights(
    features: torch.Tensor,
    labels: torch.Tensor,
    identity: torch.Tensor,
    lam: float = LAM,
) -> torch.Tensor:
    """Closed-form minimizer of the masked ridge objective.

    This is the same weight vector ``fit_quadratic`` returns. It does not form
    the Hessian, so committee refits can skip that factorization.
    """
    features = features.detach().to(dtype=torch.float64)
    labels = labels.detach().to(dtype=torch.long)
    identity = identity.detach().to(dtype=torch.float64)
    count = features.shape[0]
    classes = identity.shape[1]
    weights = torch.zeros(identity.shape[0], dtype=torch.float64)
    one_hot = torch.nn.functional.one_hot(labels, num_classes=classes).to(dtype=torch.float64)
    for class_index in range(classes):
        support = torch.nonzero(identity[:, class_index] > 0.5, as_tuple=False).flatten()
        phi = features[:, support]
        gram = (phi.T @ phi) / count
        moment = (phi.T @ one_hot[:, class_index]) / count
        eye = torch.eye(support.numel(), dtype=torch.float64)
        weights[support] = torch.linalg.solve(gram + lam * eye, moment)
    return weights


def class_preserving_resample(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Indices for a class-preserving bootstrap, not an ordinary one.

    An ordinary nonparametric bootstrap draws ``n`` rows with replacement and
    can omit a class. This draw first keeps one row chosen uniformly from each
    class that is present, then appends an ordinary with-replacement sample of
    length ``n``. The result has length ``n + C`` and contains every observed
    class. The quadratic objective separates by class, so a missing class would
    leave that block at the ridge solution ``w_c = 0``.
    """
    labels = np.asarray(labels)
    anchors = [int(rng.choice(np.flatnonzero(labels == label))) for label in np.unique(labels)]
    resampled = rng.choice(labels.shape[0], size=labels.shape[0], replace=True)
    return np.concatenate([np.asarray(anchors, dtype=int), resampled])


def fit_quadratic(
    features: torch.Tensor,
    labels: torch.Tensor,
    identity: torch.Tensor,
    lam: float = LAM,
) -> QuadraticFit:
    """Solve the masked ridge problem one class block at a time."""
    features = features.detach().to(dtype=torch.float64)
    labels = labels.detach().to(dtype=torch.long)
    identity = identity.detach().to(dtype=torch.float64)
    weights = quadratic_weights(features, labels, identity, lam)
    count = features.shape[0]
    dimension = identity.shape[0]
    classes = identity.shape[1]
    hessian = torch.zeros(dimension, dimension, dtype=torch.float64)
    one_hot = torch.nn.functional.one_hot(labels, num_classes=classes).to(dtype=torch.float64)
    for class_index in range(classes):
        support = torch.nonzero(identity[:, class_index] > 0.5, as_tuple=False).flatten()
        phi = features[:, support]
        gram = (phi.T @ phi) / count
        eye = torch.eye(support.numel(), dtype=torch.float64)
        block = 2.0 * gram + 2.0 * lam * eye
        rows, cols = torch.meshgrid(support, support, indexing="ij")
        hessian[rows, cols] = block
    value = float(quadratic_objective(features, labels, weights, identity, lam))
    penalty = float(lam * torch.dot(weights, weights))
    gradient = _gradient(features, labels, weights, identity, lam)
    eigenvalues = torch.linalg.eigvalsh(hessian)
    return QuadraticFit(
        weights=weights,
        objective=value,
        mse=value - penalty,
        penalty=penalty,
        gradient_norm=float(torch.linalg.vector_norm(gradient, ord=2)),
        hessian=hessian,
        eigenvalues=eigenvalues,
        features=features,
        labels=labels,
        identity=identity,
        lam=lam,
    )


def _gradient(
    features: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    identity: torch.Tensor,
    lam: float,
) -> torch.Tensor:
    scores = logits(features, weights, identity)
    classes = identity.shape[1]
    one_hot = torch.nn.functional.one_hot(labels, num_classes=classes).to(dtype=scores.dtype)
    residual = scores - one_hot
    gradient = torch.zeros_like(weights)
    count = features.shape[0]
    for class_index in range(classes):
        support = torch.nonzero(identity[:, class_index] > 0.5, as_tuple=False).flatten()
        gradient[support] = (2.0 / count) * (features[:, support].T @ residual[:, class_index])
    gradient = gradient + 2.0 * lam * weights
    return gradient


def quadratic_committee(
    fit: QuadraticFit,
    epsilon: float,
    count: int,
    rng: np.random.Generator,
) -> dict:
    """Uniform draws on the exact quadratic Rashomon ellipsoid."""
    started = time.perf_counter()
    weights = volume_points(fit.weights, fit.stretch(epsilon), count, rng)
    values = fit.value(weights)
    excess = fit.excess(weights)
    bound = (1.0 + epsilon) * fit.objective
    stretch = fit.stretch(epsilon)
    delta = weights - fit.weights
    quad = torch.einsum("md,df,mf->m", delta, stretch, delta)
    return {
        "weights": weights,
        "objective": values,
        "excess": excess,
        "quad_form": quad,
        "inside_sublevel": values <= bound + 1e-6,
        "seconds": time.perf_counter() - started,
        "identity_error": torch.max(torch.abs(values - (fit.objective + excess))).item(),
    }


def quadratic_bootstrap(
    features: torch.Tensor,
    labels: torch.Tensor,
    identity: torch.Tensor,
    count: int,
    rng: np.random.Generator,
    lam: float = LAM,
) -> tuple[torch.Tensor, float]:
    """Refit the quadratic objective on class-preserving bootstrap samples.

    See ``class_preserving_resample``. This is not an ordinary nonparametric
    bootstrap. Each member is the exact ridge minimizer on its resample, and
    the committee is scored with the same vote entropy as Quadratic-UNREAL.
    """
    started = time.perf_counter()
    labels_np = labels.detach().cpu().numpy()
    members = []
    for _ in range(count):
        sample = class_preserving_resample(labels_np, rng)
        members.append(quadratic_weights(features[sample], labels[sample], identity, lam))
    return torch.stack(members), time.perf_counter() - started
