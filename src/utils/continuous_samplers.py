"""Three committee distributions. They are not interchangeable.

Ray-UNREAL draws the original radial distribution on the corrected quadratic
model: a direction with independent Uniform[-1/2, 1/2] coordinates, scaled to
the ellipsoid boundary, then multiplied by an independent Uniform[0, 1]
radius fraction. It does not check the true objective.

Ellipsoid-UNREAL draws uniformly from the volume of that ellipsoid and keeps
a draw only when the true objective is at most ``(1 + epsilon)`` times the
optimized value. The retained distribution is uniform on the intersection of
the ellipsoid and the exact sublevel set. It is not uniform on the sublevel
set. Points in the sublevel set that lie outside the ellipsoid are never
proposed. If too many draws fall outside the sublevel set, this sampler
raises. It does not switch to hit-and-run.

Continuous-UNREAL runs preconditioned hit-and-run on the exact convex
sublevel set ``{w : f(w) <= (1 + epsilon) f(w*)}``. Proposals are uniform on
chords of that set. Ellipsoid membership is recorded as a diagnostic and is
not a constraint.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from src.utils.masked_head import CenterFit, objective_value


class EllipsoidRejectionError(RuntimeError):
    """The ellipsoid sampler could not fill a committee without changing distribution."""


@dataclass
class CommitteeDraw:
    sampler: str
    epsilon: float
    weights: torch.Tensor
    objective: torch.Tensor
    quad_form: torch.Tensor
    attempts: int
    seconds: float
    inside_ellipsoid: torch.Tensor
    inside_sublevel: torch.Tensor
    steps: int = 0

    @property
    def rejection_rate(self) -> float:
        """Share of proposed points rejected by the true objective.

        Hit-and-run has no membership rejection. Its chain length is ``steps``.
        """
        if self.sampler == "hit-and-run" or self.attempts == 0:
            return 0.0
        return 1.0 - float(self.weights.shape[0]) / float(self.attempts)


def _quad_form(center: torch.Tensor, stretch: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    delta = weights - center
    if delta.ndim == 1:
        return delta @ stretch @ delta
    return torch.einsum("md,df,mf->m", delta, stretch, delta)


def _as_rows(weights: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack([vector.detach() for vector in weights])


def _summarize(
    name: str,
    epsilon: float,
    fit: CenterFit,
    weights: torch.Tensor,
    attempts: int,
    seconds: float,
    steps: int = 0,
) -> CommitteeDraw:
    stretch = fit.stretch(epsilon)
    bound = (1.0 + epsilon) * fit.objective
    values = objective_value(fit.features, fit.labels, weights, fit.identity, fit.lam)
    quad = _quad_form(fit.weights, stretch, weights)
    return CommitteeDraw(
        sampler=name,
        epsilon=float(epsilon),
        weights=weights.detach(),
        objective=values.detach(),
        quad_form=quad.detach(),
        attempts=int(attempts),
        seconds=float(seconds),
        steps=int(steps),
        inside_ellipsoid=quad <= 2.0 + 1e-4,
        inside_sublevel=values <= bound + 1e-5,
    )


def whitener(hessian: torch.Tensor) -> torch.Tensor:
    """Return H^{-1/2}. Requires every eigenvalue to be positive."""
    eigenvalues, eigenvectors = torch.linalg.eigh(hessian)
    if float(eigenvalues.min()) <= 0:
        raise ValueError(f"Hessian is not positive definite; minimum eigenvalue {float(eigenvalues.min())}")
    scale = eigenvalues.rsqrt()
    return (eigenvectors * scale) @ eigenvectors.T


def ray_points(center: torch.Tensor, stretch: torch.Tensor, count: int, rng: np.random.Generator) -> torch.Tensor:
    """Original radial law. The radius fraction is uniform, so the mean quadratic form is 2/3."""
    dimension = center.numel()
    draws = []
    for _ in range(count):
        direction = torch.tensor(rng.random(dimension) - 0.5, dtype=center.dtype)
        curvature = direction @ stretch @ direction
        length = torch.sqrt(torch.tensor(2.0, dtype=center.dtype) / curvature)
        radius = float(rng.random())
        draws.append(center + direction * length * radius)
    return torch.stack(draws)


def volume_points(
    center: torch.Tensor,
    stretch: torch.Tensor,
    count: int,
    rng: np.random.Generator,
) -> torch.Tensor:
    """Uniform points in the ellipsoid ``δᵀ S δ <= 2``.

    The direction is a whitened Gaussian, and the radius factor is ``U^{1/d}``.
    In d dimensions the mean quadratic form is ``2 d / (d + 2)``.
    """
    inverse_sqrt = whitener(stretch)
    dimension = center.numel()
    draws = []
    for _ in range(count):
        gaussian = torch.tensor(rng.normal(size=dimension), dtype=center.dtype)
        direction = gaussian / torch.linalg.vector_norm(gaussian, ord=2)
        radius = (2.0 ** 0.5) * float(rng.random()) ** (1.0 / dimension)
        draws.append(center + inverse_sqrt @ (radius * direction))
    return torch.stack(draws)


class RaySampler:
    """Original radial distribution on the corrected ellipsoid. No objective rejection."""

    name = "ray"

    def draw(self, fit: CenterFit, epsilon: float, count: int, rng: np.random.Generator) -> CommitteeDraw:
        started = time.perf_counter()
        weights = ray_points(fit.weights, fit.stretch(epsilon), count, rng)
        return _summarize(self.name, epsilon, fit, weights, count, time.perf_counter() - started)


class EllipsoidSampler:
    """Uniform ellipsoid volume, restricted to the exact sublevel set by rejection."""

    name = "ellipsoid"

    def __init__(self, max_attempts_per_draw: int = 1000):
        self.max_attempts_per_draw = int(max_attempts_per_draw)

    def draw(self, fit: CenterFit, epsilon: float, count: int, rng: np.random.Generator) -> CommitteeDraw:
        started = time.perf_counter()
        stretch = fit.stretch(epsilon)
        bound = (1.0 + epsilon) * fit.objective
        accepted = []
        kept = 0
        attempts = 0
        limit = count * self.max_attempts_per_draw
        while kept < count:
            need = count - kept
            batch = volume_points(fit.weights, stretch, need, rng)
            attempts += need
            values = objective_value(fit.features, fit.labels, batch, fit.identity, fit.lam)
            keep = batch[values <= bound + 1e-5]
            if keep.shape[0]:
                accepted.append(keep)
                kept += int(keep.shape[0])
            if attempts > limit and kept < count:
                raise EllipsoidRejectionError(
                    f"Ellipsoid-UNREAL accepted {kept} of {attempts} draws "
                    f"at epsilon={epsilon}. Rejection stays inside this sampler; "
                    "hit-and-run is not used as a replacement."
                )
        weights = torch.cat(accepted, dim=0)[:count]
        return _summarize(self.name, epsilon, fit, weights, attempts, time.perf_counter() - started)


class HitAndRunSampler:
    """Preconditioned hit-and-run on the exact convex sublevel set."""

    name = "hit-and-run"

    def __init__(self, burn: int = 200, thin: int = 5, max_chord: float = 500.0):
        self.burn = int(burn)
        self.thin = int(thin)
        self.max_chord = float(max_chord)

    def _values(self, fit: CenterFit, points: torch.Tensor) -> torch.Tensor:
        return objective_value(fit.features, fit.labels, points, fit.identity, fit.lam)

    def _edge(self, fit: CenterFit, point: torch.Tensor, direction: torch.Tensor, bound: float, sign: float) -> float:
        reached = 0.0
        step = 0.05
        while reached + step <= self.max_chord:
            trial = point + (sign * (reached + step)) * direction
            if float(self._values(fit, trial)) > bound:
                break
            reached += step
            step *= 1.7
        else:
            return sign * reached
        low, high = reached, min(reached + step, self.max_chord)
        for _ in range(30):
            mid = 0.5 * (low + high)
            trial = point + (sign * mid) * direction
            if float(self._values(fit, trial)) <= bound:
                low = mid
            else:
                high = mid
        return sign * low

    def _step(
        self,
        fit: CenterFit,
        point: torch.Tensor,
        inverse_sqrt: torch.Tensor,
        bound: float,
        rng: np.random.Generator,
    ) -> torch.Tensor:
        gaussian = torch.tensor(rng.normal(size=point.numel()), dtype=torch.float64)
        direction = inverse_sqrt @ gaussian
        direction = direction / torch.linalg.vector_norm(direction, ord=2)
        low = self._edge(fit, point, direction, bound, -1.0)
        high = self._edge(fit, point, direction, bound, 1.0)
        position = low + float(rng.random()) * (high - low)
        return point + position * direction

    def chain(
        self,
        fit: CenterFit,
        epsilon: float,
        count: int,
        rng: np.random.Generator,
        start: torch.Tensor | None = None,
        burn: int | None = None,
        thin: int | None = None,
    ) -> tuple[CommitteeDraw, torch.Tensor]:
        """Return ``count`` thinned states and the post-burn objective trace."""
        started = time.perf_counter()
        burn = self.burn if burn is None else int(burn)
        thin = self.thin if thin is None else int(thin)
        inverse_sqrt = whitener(fit.hessian)
        bound = (1.0 + epsilon) * fit.objective
        point = fit.weights.clone() if start is None else start.detach().clone()
        kept = []
        trace = []
        steps = burn + count * thin
        for step in range(steps):
            point = self._step(fit, point, inverse_sqrt, bound, rng)
            if step >= burn and (step - burn) % thin == 0:
                kept.append(point.clone())
                trace.append(float(self._values(fit, point)))
        weights = _as_rows(kept)
        draw = _summarize(
            self.name,
            epsilon,
            fit,
            weights,
            count,
            time.perf_counter() - started,
            steps=steps,
        )
        return draw, torch.tensor(trace, dtype=torch.float64)

    def draw(self, fit: CenterFit, epsilon: float, count: int, rng: np.random.Generator) -> CommitteeDraw:
        draw, _trace = self.chain(fit, epsilon, count, rng)
        return draw


def effective_sample_size(trace: np.ndarray) -> float:
    """Initial positive-autocorrelation estimate of the effective sample size."""
    values = np.asarray(trace, dtype=float)
    count = values.size
    if count < 3:
        return float(count)
    centered = values - values.mean()
    variance = float(np.dot(centered, centered) / count)
    if variance <= 1e-18:
        return float(count)
    rho_sum = 0.0
    for lag in range(1, count // 2):
        correlation = float(np.dot(centered[:-lag], centered[lag:]) / (count * variance))
        if correlation <= 0:
            break
        rho_sum += correlation
    return float(count / (1.0 + 2.0 * rho_sum))


def gelman_rubin(chains: list[np.ndarray]) -> float:
    """Potential scale reduction factor for equal-length scalar chains."""
    arrays = [np.asarray(chain, dtype=float) for chain in chains]
    width = min(array.size for array in arrays)
    arrays = [array[:width] for array in arrays]
    stacked = np.vstack(arrays)
    chain_count, length = stacked.shape
    if chain_count < 2 or length < 2:
        return float("nan")
    chain_means = stacked.mean(axis=1)
    chain_vars = stacked.var(axis=1, ddof=1)
    between = length * float(np.var(chain_means, ddof=1))
    within = float(chain_vars.mean())
    if within <= 0:
        return 1.0
    pooled = (length - 1) / length * within + between / length
    return float(np.sqrt(pooled / within))
