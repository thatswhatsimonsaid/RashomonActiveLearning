"""Masked last-layer objective shared by every acquisition method.

The free parameters are one weight per prototype. A prototype connects only
to its own class because the class-identity mask is multiplied into the
logits. That mask is structural. It is not a nonnegativity constraint, and
the weights are otherwise free in R^d.

The objective is mean cross-entropy plus ``lam * ||w||_2``. Cross-entropy of
an affine logit map is convex, and the Euclidean norm is convex, so the sum
is convex. Convexity is not the same claim as strict convexity. ``||w||_2``
is linear along rays from the origin, so the regularizer alone is not
strictly convex. Whether the sum is strictly convex on all of R^d depends on
the features. A Hessian eigenvalue computed at one weight vector does not
settle that question.

At a computed weight vector the Hessian eigenvalues describe local curvature.
The smallest eigenvalue is the curvature of the local quadratic model along
its flattest direction. The condition number is the ratio of the largest
eigenvalue to the smallest. A small positive eigenvalue means the local
quadratic model is ill-conditioned. It does not prove that the objective
fails to be strictly convex, and a positive eigenvalue does not prove global
strict convexity.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

LAM = 1e-4


def logits(features: torch.Tensor, weights: torch.Tensor, identity: torch.Tensor) -> torch.Tensor:
    """Class logits. ``weights`` has shape (d,) or (m, d)."""
    if weights.ndim == 1:
        return features @ (weights[:, None] * identity)
    overall = weights[:, :, None] * identity[None, :, :]
    return torch.einsum("np,mpc->mnc", features, overall)


def objective_value(
    features: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    identity: torch.Tensor,
    lam: float = LAM,
) -> torch.Tensor:
    """Mean cross-entropy plus ``lam * ||w||_2``. Broadcasts over a batch of weights."""
    scores = logits(features, weights, identity)
    if weights.ndim == 1:
        loss = F.cross_entropy(scores, labels)
        return loss + lam * torch.linalg.vector_norm(weights, ord=2)
    log_probabilities = scores - torch.logsumexp(scores, dim=-1, keepdim=True)
    chosen = log_probabilities[:, torch.arange(labels.shape[0]), labels]
    loss = -chosen.mean(dim=1)
    return loss + lam * torch.linalg.vector_norm(weights, ord=2, dim=-1)


def regularizer_hessian(weights: torch.Tensor, lam: float = LAM) -> torch.Tensor:
    """Hessian of ``lam * ||w||_2`` away from the origin.

    With ``r = ||w||_2`` and ``u = w / r``, the Hessian is
    ``lam * (I - uu^T) / r``. The kernel of that matrix is the span of ``w``.
    """
    radius = torch.linalg.vector_norm(weights, ord=2)
    eye = torch.eye(weights.numel(), dtype=weights.dtype, device=weights.device)
    return lam * (eye / radius - torch.outer(weights, weights) / radius**3)


def cross_entropy_hessian(
    features: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    identity: torch.Tensor,
) -> torch.Tensor:
    def scalar(vector: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits(features, vector, identity), labels)

    return torch.autograd.functional.hessian(scalar, weights.detach())


def full_hessian(
    features: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    identity: torch.Tensor,
    lam: float = LAM,
) -> torch.Tensor:
    return cross_entropy_hessian(features, labels, weights, identity) + regularizer_hessian(weights, lam)


@dataclass
class CenterFit:
    """A fitted center and the local curvature used by the ellipsoid samplers."""

    weights: torch.Tensor
    objective: float
    gradient: torch.Tensor
    gradient_norm: float
    hessian: torch.Tensor
    eigenvalues: torch.Tensor
    newton_decrement: float
    line_search_decrease: float
    features: torch.Tensor
    labels: torch.Tensor
    identity: torch.Tensor
    lam: float
    gap_upper_bound: float = float("nan")

    def containing_radius(self, epsilon: float) -> float:
        """Euclidean radius that contains the sublevel set.

        Mean cross-entropy is nonnegative, so ``f(w) >= lam * ||w||_2``.
        Every weight with ``f(w) <= (1 + epsilon) f(w_hat)`` therefore lies
        in the ball of this radius centered at the origin.
        """
        if epsilon < 0:
            raise ValueError("epsilon must be nonnegative")
        if self.lam <= 0:
            raise ValueError("the norm bound needs a positive regularizer")
        return (1.0 + epsilon) * self.objective / self.lam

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

    @property
    def maximum_eigenvalue(self) -> float:
        return float(self.eigenvalues.max())

    def stretch(self, epsilon: float) -> torch.Tensor:
        """Matrix S of the quadratic model ``δᵀ S δ <= 2``.

        Excess tolerance ``epsilon`` means the target level is
        ``(1 + epsilon) f(w*)``. At a stationary point the second-order
        model of that sublevel set is ``½ δᵀ H δ <= epsilon f(w*)``, which
        is ``δᵀ S δ <= 2`` for ``S = H / (epsilon f(w*))``.
        """
        if epsilon <= 0:
            raise ValueError("epsilon must be a positive excess tolerance")
        return self.hessian / (epsilon * self.objective)

    def objective_gap_upper_bound(self) -> float:
        """Upper bound on ``f(w_hat) - f*`` from convexity and coercivity.

        The minimizer satisfies ``||w*|| <= f(w_hat) / lam`` because
        ``f(w*) <= f(w_hat)`` and ``f >= lam * ||w||_2``. Convexity gives
        ``f(w*) >= f(w_hat) + g · (w* - w_hat)``, so the gap is at most
        ``g · w_hat + ||g|| f(w_hat) / lam``. The Newton decrement remains
        the gap of the local quadratic model only.
        """
        radius = self.objective / self.lam
        gradient_norm = float(torch.linalg.vector_norm(self.gradient, ord=2))
        return float(self.gradient @ self.weights) + gradient_norm * radius

    def curvature_note(self) -> str:
        return (
            "minimum_eigenvalue is the local curvature of the quadratic model "
            "along its flattest direction; condition_number is the conditioning "
            "of that model. Neither is a global strict-convexity certificate. "
            "The Euclidean-norm regularizer is not strictly convex, and a small "
            "positive eigenvalue does not show that the sum fails to be strictly convex."
        )


def _line_search_decrease(
    features: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    gradient: torch.Tensor,
    identity: torch.Tensor,
    lam: float,
    base: float,
) -> float:
    """Largest decrease found along ``-gradient``.

    For a convex objective this decrease is a lower bound on the gap
    ``f(w) - f*`` at the starting point. A decrease of zero does not upper-bound the gap.
    """
    direction = -gradient
    best = 0.0
    step = 1.0
    for _ in range(20):
        candidate = weights + step * direction
        value = float(objective_value(features, labels, candidate, identity, lam))
        best = max(best, base - value)
        step *= 0.5
    return best


def newton_polish(
    features: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    identity: torch.Tensor,
    lam: float = LAM,
    gradient_tolerance: float = 1e-8,
    max_steps: int = 12,
) -> tuple[torch.Tensor, float]:
    """Descend along Newton directions until the gradient is small.

    Each accepted step is feasible, so its decrease is a lower bound on the
    gap at the point where the step started. The returned decrease is the
    decrease of the last accepted step. A later step that does not decrease
    the objective stops the loop; that zero is not an upper bound on the gap.
    """
    current = weights.detach().clone()
    last_decrease = 0.0
    for _ in range(max_steps):
        vector = current.detach().requires_grad_(True)
        value = objective_value(features, labels, vector, identity, lam)
        value.backward()
        gradient = vector.grad.detach().clone()
        gradient_norm = float(torch.linalg.vector_norm(gradient, ord=2))
        hessian = full_hessian(features, labels, vector.detach(), identity, lam)
        try:
            direction = torch.linalg.solve(hessian, gradient)
        except torch.linalg.LinAlgError:
            break
        base = float(value.detach())
        best = current
        best_value = base
        scale = 1.0
        for _ in range(25):
            candidate = current - scale * direction
            candidate_value = float(objective_value(features, labels, candidate, identity, lam))
            if candidate_value < best_value:
                best = candidate
                best_value = candidate_value
            scale *= 0.5
        last_decrease = base - best_value
        current = best.detach()
        if gradient_norm < gradient_tolerance or last_decrease <= 1e-14:
            break
    return current, last_decrease


def fit_center(
    features: torch.Tensor,
    labels: torch.Tensor,
    identity: torch.Tensor,
    lam: float = LAM,
    max_iter: int = 80,
) -> CenterFit:
    """Minimize the shared objective from the all-ones initialization.

    L-BFGS with a strong Wolfe line search is deterministic given the data.
    The returned gradient norm is the first-order stationarity residual.
    ``newton_decrement`` is ``½ gᵀ H⁻¹ g``, the gap of the local quadratic
    model. ``line_search_decrease`` is a feasible lower bound on the gap.
    ``gap_upper_bound`` is a global upper bound: nonnegativity of
    cross-entropy limits ``||w*||``, and convexity turns that limit into a
    finite gap certificate. The linear underestimator alone, without that
    norm bound, would not.
    """
    features = features.detach().to(dtype=torch.float64)
    labels = labels.detach().to(dtype=torch.long)
    identity = identity.detach().to(dtype=torch.float64)
    weights = torch.ones(identity.shape[0], dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [weights],
        lr=1.0,
        max_iter=max_iter,
        history_size=20,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-10,
        tolerance_change=1e-12,
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        value = objective_value(features, labels, weights, identity, lam)
        value.backward()
        return value

    optimizer.step(closure)
    vector, _polished_decrease = newton_polish(features, labels, weights.detach(), identity, lam)
    vector = vector.detach().requires_grad_(True)
    value = objective_value(features, labels, vector, identity, lam)
    value.backward()
    gradient = vector.grad.detach().clone()
    vector = vector.detach()
    hessian = full_hessian(features, labels, vector, identity, lam)
    eigenvalues = torch.linalg.eigvalsh(hessian)
    try:
        solved = torch.linalg.solve(hessian, gradient)
        newton = 0.5 * float(gradient @ solved)
    except torch.linalg.LinAlgError:
        newton = float("nan")
    decrease = _line_search_decrease(features, labels, vector, gradient, identity, lam, float(value))
    fitted = CenterFit(
        weights=vector,
        objective=float(value),
        gradient=gradient,
        gradient_norm=float(torch.linalg.vector_norm(gradient, ord=2)),
        hessian=hessian,
        eigenvalues=eigenvalues,
        newton_decrement=newton,
        line_search_decrease=decrease,
        features=features,
        labels=labels,
        identity=identity,
        lam=lam,
    )
    fitted.gap_upper_bound = fitted.objective_gap_upper_bound()
    return fitted
