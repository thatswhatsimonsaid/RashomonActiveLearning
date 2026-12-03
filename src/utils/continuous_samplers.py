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
sublevel set ``{w : f(w) <= (1 + epsilon) f(w*)}``. Hessian directions,
a covariance frozen after a separate adaptation run, and a Student-t
hybrid all use that same set. Ellipsoid membership is recorded as a
diagnostic and is not a constraint.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from src.utils.masked_head import CenterFit, logits, objective_value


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
        if "hit-and-run" in self.sampler or self.attempts == 0:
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


def quadratic_ellipsoid_axis(fit: CenterFit, epsilon: float, degrees: float | None = 5.0) -> torch.Tensor:
    """Scale factor whose draws have the uniform covariance of the quadratic ellipsoid.

    The ellipsoid ``{δ : ½ δᵀ H δ ≤ ε f(ŵ)}`` is ``{δ : δᵀ A δ ≤ 1}`` with
    ``A = H / (2 ε f(ŵ))``. A uniform point is ``A^{-1/2}`` times a uniform
    unit-ball point, so its covariance is

        ``2 ε f(ŵ) / (d + 2) * H^{-1}``.

    A Student-t with ``degrees`` of freedom and scale matrix ``S`` has
    covariance ``degrees / (degrees - 2) * S``. The returned factor ``L``
    satisfies ``L Lᵀ = (degrees - 2) / degrees`` times that covariance, and a
    draw ``L z / sqrt(χ²_ν / ν)`` therefore has the uniform-ellipsoid covariance.
    ``degrees is None`` returns the Gaussian factor of the same covariance.
    ``H^{-1}`` itself is the hit-and-run preconditioner, not this covariance.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be a positive excess tolerance")
    eigenvalues, eigenvectors = torch.linalg.eigh(fit.hessian)
    if float(eigenvalues.min()) <= 0:
        raise ValueError(f"Hessian is not positive definite; minimum eigenvalue {float(eigenvalues.min())}")
    dimension = fit.weights.numel()
    covariance_axis = (2.0 * epsilon * fit.objective) / (dimension + 2.0) / eigenvalues
    if degrees is None:
        axis = covariance_axis.sqrt()
    else:
        if degrees <= 2.0:
            raise ValueError("Student-t degrees of freedom must exceed 2")
        axis = (covariance_axis * (degrees - 2.0) / degrees).sqrt()
    return (eigenvectors * axis) @ eigenvectors.T


def inverse_hessian_student_axis(fit: CenterFit, degrees: float = 5.0) -> torch.Tensor:
    """Student-t factor for the unscaled covariance ``H^{-1}``.

    This is the ablation that treats the preconditioner as a proposal covariance.
    """
    eigenvalues, eigenvectors = torch.linalg.eigh(fit.hessian)
    covariance_axis = 1.0 / eigenvalues
    axis = (covariance_axis * (degrees - 2.0) / degrees).sqrt()
    return (eigenvectors * axis) @ eigenvectors.T


def location_scale_draws(
    location: torch.Tensor,
    factor: torch.Tensor,
    count: int,
    rng: np.random.Generator,
    degrees: float | None = 5.0,
) -> torch.Tensor:
    """Draw ``location + L z`` or a Student-t with the same factor."""
    gaussian = torch.tensor(rng.normal(size=(count, location.numel())), dtype=torch.float64)
    if degrees is None:
        return location + gaussian @ factor.T
    chi = torch.tensor(rng.chisquare(degrees, size=count), dtype=torch.float64)
    return location + gaussian @ factor.T / torch.sqrt(chi / degrees)[:, None]


def proposal_containment(
    fit: CenterFit,
    epsilon: float,
    draws: torch.Tensor,
) -> dict:
    """How many iid proposals land in the true sublevel set and in the ellipsoid."""
    values = objective_value(fit.features, fit.labels, draws, fit.identity, fit.lam)
    stretch = fit.stretch(epsilon)
    delta = draws - fit.weights
    quad = torch.einsum("md,df,mf->m", delta, stretch, delta)
    bound = (1.0 + epsilon) * fit.objective
    inside = values <= bound + 1e-5
    return {
        "count": int(draws.shape[0]),
        "inside_sublevel_fraction": float(inside.double().mean()),
        "inside_ellipsoid_fraction": float((quad <= 2.0 + 1e-4).double().mean()),
        "quad_form_mean": float(quad.mean()),
        "objective_mean": float(values.mean()),
    }


def independence_metropolis(
    fit: CenterFit,
    epsilon: float,
    steps: int,
    rng: np.random.Generator,
    factor: torch.Tensor,
    degrees: float = 5.0,
    start: torch.Tensor | None = None,
) -> dict:
    """Independence Metropolis–Hastings with a fixed Student-t proposal.

    The target is uniform on the true cross-entropy sublevel set. A proposal
    outside that set is rejected. An interior proposal ``y`` is accepted from
    ``x`` when ``log U < log q(x) - log q(y)``.
    """
    eigenvalues, eigenvectors = torch.linalg.eigh(factor @ factor.T)
    axis = eigenvalues.clamp_min(1e-30).sqrt()
    location = fit.weights
    bound = (1.0 + epsilon) * fit.objective
    point = location.clone() if start is None else start.detach().clone()
    inside = 0
    accepts = 0
    ratio_rejects = 0
    kept_quad = []
    kept_slack = []
    stretch = fit.stretch(epsilon)

    def log_density(vector: torch.Tensor) -> float:
        coordinates = eigenvectors.T @ (vector - location)
        quad = float(torch.sum((coordinates / axis) ** 2))
        dimension = vector.numel()
        return -0.5 * (degrees + dimension) * math.log1p(quad / degrees)

    for step in range(steps):
        proposal = location_scale_draws(location, factor, 1, rng, degrees)[0]
        value = _objective_at(fit, proposal)
        if value <= bound + 1e-5:
            inside += 1
            log_ratio = log_density(point) - log_density(proposal)
            if math.log(max(float(rng.random()), 1e-300)) < min(0.0, log_ratio):
                point = proposal
                accepts += 1
            else:
                ratio_rejects += 1
        if step >= steps // 5:
            delta = point - location
            kept_quad.append(float(delta @ stretch @ delta))
            kept_slack.append(normalized_slack(float(_objective_at(fit, point)), fit.objective, epsilon))
    return {
        "steps": int(steps),
        "proposals_inside": inside,
        "accepts": accepts,
        "ratio_rejects": ratio_rejects,
        "inside_fraction": inside / steps,
        "acceptance_rate": accepts / steps,
        "ratio_reject_rate": ratio_rejects / steps,
        "retained_quad_mean": float(np.mean(kept_quad)) if kept_quad else None,
        "retained_slack_mean": float(np.mean(kept_slack)) if kept_slack else None,
    }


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


LEGACY_MAX_CHORD = 500.0
HAR_MODES = ("hessian", "covariance", "hybrid")


def _unit(direction: torch.Tensor) -> torch.Tensor:
    return direction / torch.linalg.vector_norm(direction, ord=2)


def ball_chord_limits(point: torch.Tensor, direction: torch.Tensor, radius: float) -> tuple[float, float] | None:
    """Endpoints of the chord through ``point`` in the ball of this radius.

    The direction is normalized. ``None`` means ``point`` lies outside the ball
    by more than a numerical tolerance.
    """
    direction = _unit(direction)
    slope = float(point @ direction)
    residual = slope * slope - float(point @ point) + radius * radius
    if residual < 0:
        if residual > -1e-8 * radius * radius:
            residual = 0.0
        else:
            return None
    root = math.sqrt(residual)
    return -slope - root, -slope + root


@dataclass
class _Line:
    """Objective along ``point + t * direction``. Logits are affine in ``t``."""

    point: torch.Tensor
    direction: torch.Tensor
    base: torch.Tensor
    slope: torch.Tensor
    labels: torch.Tensor
    lam: float

    def value(self, position: float) -> float:
        scores = self.base + position * self.slope
        log_probabilities = scores - torch.logsumexp(scores, dim=-1, keepdim=True)
        chosen = log_probabilities[torch.arange(self.labels.shape[0]), self.labels]
        location = self.point + position * self.direction
        penalty = self.lam * torch.linalg.vector_norm(location, ord=2)
        return float(-chosen.mean() + penalty)


def _line(fit: CenterFit, point: torch.Tensor, direction: torch.Tensor) -> _Line:
    direction = _unit(direction)
    with torch.no_grad():
        base = logits(fit.features, point, fit.identity)
        slope = logits(fit.features, direction, fit.identity)
    return _Line(point, direction, base, slope, fit.labels, fit.lam)


def _objective_at(fit: CenterFit, point: torch.Tensor) -> float:
    with torch.no_grad():
        return float(objective_value(fit.features, fit.labels, point, fit.identity, fit.lam))


def bisect_sublevel_end(line: _Line, bound: float, outward: float) -> dict:
    """Feasible end of the segment from 0 to ``outward``.

    ``outward`` is a ball-chord endpoint and therefore an outer bound. The
    returned position is feasible. ``bracket_width`` is the distance to the
    nearest tested infeasible point, or zero when the ball endpoint itself
    is feasible.
    """
    if outward == 0.0:
        return {"position": 0.0, "bracket_width": 0.0, "slack": bound - line.value(0.0), "ball_limited": False}
    if line.value(outward) <= bound:
        return {
            "position": float(outward),
            "bracket_width": 0.0,
            "slack": bound - line.value(outward),
            "ball_limited": True,
        }
    feasible_end = 0.0
    infeasible_end = float(outward)
    tolerance = max(1e-8, 1e-12 * abs(outward))
    for _ in range(48):
        if abs(infeasible_end - feasible_end) <= tolerance:
            break
        mid = 0.5 * (feasible_end + infeasible_end)
        if line.value(mid) <= bound:
            feasible_end = mid
        else:
            infeasible_end = mid
    return {
        "position": feasible_end,
        "bracket_width": abs(infeasible_end - feasible_end),
        "slack": bound - line.value(feasible_end),
        "ball_limited": False,
    }


def corrected_chord(fit: CenterFit, point: torch.Tensor, direction: torch.Tensor, epsilon: float) -> dict:
    """Both ends of the exact sublevel chord, bracketed by the coercivity ball."""
    line = _line(fit, point, direction)
    radius = fit.containing_radius(epsilon)
    bound = (1.0 + epsilon) * fit.objective
    limits = ball_chord_limits(line.point, line.direction, radius)
    if limits is None:
        return {"low": 0.0, "high": 0.0, "outside_ball": True, "low_detail": None, "high_detail": None}
    low, high = limits
    low_detail = bisect_sublevel_end(line, bound, low)
    high_detail = bisect_sublevel_end(line, bound, high)
    return {
        "low": low_detail["position"],
        "high": high_detail["position"],
        "outside_ball": False,
        "radius": radius,
        "low_detail": low_detail,
        "high_detail": high_detail,
    }


def legacy_capped_edge(
    fit: CenterFit,
    point: torch.Tensor,
    direction: torch.Tensor,
    bound: float,
    sign: float,
    max_chord: float = LEGACY_MAX_CHORD,
) -> tuple[float, bool]:
    """The previous expansion search. The flag is true when the cap stops it.

    The search returns its last feasible grid point once the next expansion
    would pass ``max_chord``, without locating the boundary beyond that grid
    point. A probe that is infeasible inside the cap is bisected, and that
    path is not counted as truncation.
    """
    line = _line(fit, point, direction)
    reached = 0.0
    step = 0.05
    while reached + step <= max_chord:
        if line.value(sign * (reached + step)) > bound:
            low, high = reached, min(reached + step, max_chord)
            for _ in range(30):
                mid = 0.5 * (low + high)
                if line.value(sign * mid) <= bound:
                    low = mid
                else:
                    high = mid
            return sign * low, False
        reached += step
        step *= 1.7
    return sign * reached, True


class HitAndRunSampler:
    """Uniform hit-and-run on the exact sublevel set.

    ``mode="hessian"`` proposes directions from the local Hessian metric.
    ``mode="covariance"`` estimates that metric from a separate adaptation
    run, freezes it, and only then records samples.
    ``mode="hybrid"`` mixes those frozen hit-and-run steps with independence
    Metropolis–Hastings proposals from a multivariate Student-t. The acceptance
    probability is ``min(1, q(x) / q(y))`` when the proposal lies in the
    sublevel set. All three modes target the uniform distribution on that set.
    """

    def __init__(
        self,
        burn: int = 200,
        thin: int = 5,
        mode: str = "hessian",
        adapt_steps: int = 400,
        student_df: float = 5.0,
        hybrid_probability: float = 0.5,
    ):
        if mode not in HAR_MODES:
            raise ValueError(f"unknown hit-and-run mode {mode}")
        self.burn = int(burn)
        self.thin = int(thin)
        self.mode = mode
        self.adapt_steps = int(adapt_steps)
        self.student_df = float(student_df)
        self.hybrid_probability = float(hybrid_probability)
        self.name = {
            "hessian": "hessian-hit-and-run",
            "covariance": "covariance-hit-and-run",
            "hybrid": "hybrid-student-hit-and-run",
        }[mode]

    def _har_step(
        self,
        fit: CenterFit,
        point: torch.Tensor,
        scale: torch.Tensor,
        epsilon: float,
        rng: np.random.Generator,
    ) -> tuple[torch.Tensor, dict]:
        gaussian = torch.tensor(rng.normal(size=point.numel()), dtype=torch.float64)
        direction = _unit(scale @ gaussian)
        chord = corrected_chord(fit, point, direction, epsilon)
        if chord["outside_ball"] or chord["high"] == chord["low"]:
            return point, chord
        position = chord["low"] + float(rng.random()) * (chord["high"] - chord["low"])
        return point + position * direction, chord

    def adapt_scale(self, fit: CenterFit, epsilon: float, rng: np.random.Generator) -> tuple[torch.Tensor, dict]:
        """Hessian hit-and-run used only to estimate a covariance, then discarded."""
        hessian_scale = whitener(fit.hessian)
        point = fit.weights.clone()
        kept = []
        for step in range(self.adapt_steps):
            point, _chord = self._har_step(fit, point, hessian_scale, epsilon, rng)
            if step >= self.adapt_steps // 2:
                kept.append(point.clone())
        matrix = torch.stack(kept)
        centered = matrix - matrix.mean(dim=0)
        sample = centered.T @ centered / max(matrix.shape[0] - 1, 1)
        shrinkage = 0.05
        prior = hessian_scale @ hessian_scale.T
        covariance = (1.0 - shrinkage) * sample + shrinkage * prior
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        floor = 1e-8 * max(float(eigenvalues.max()), 1e-18)
        floored = eigenvalues.clamp_min(floor)
        scale = (eigenvectors * floored.sqrt()) @ eigenvectors.T
        info = {
            "adapt_steps": self.adapt_steps,
            "kept": int(matrix.shape[0]),
            "shrinkage_toward_inverse_hessian": shrinkage,
            "eigenvalue_floor": floor,
            "condition_number": float(floored.max() / floored.min()),
        }
        return scale, info

    def _prepare_student(self, fit: CenterFit, scale: torch.Tensor) -> None:
        eigenvalues, eigenvectors = torch.linalg.eigh(scale @ scale.T)
        floor = max(float(eigenvalues.max()) * 1e-12, 1e-18)
        self._student_eigenvectors = eigenvectors
        self._student_axis_scale = eigenvalues.clamp_min(floor).sqrt()
        self._student_location = fit.weights

    def _student_draw(self, fit: CenterFit, scale: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        gaussian = torch.tensor(rng.normal(size=fit.weights.numel()), dtype=torch.float64)
        chi = float(rng.chisquare(self.student_df))
        return fit.weights + (scale @ gaussian) / math.sqrt(chi / self.student_df)

    def _student_log_density(self, point: torch.Tensor) -> float:
        coordinates = self._student_eigenvectors.T @ (point - self._student_location)
        quad = float(torch.sum((coordinates / self._student_axis_scale) ** 2))
        dimension = point.numel()
        return -0.5 * (self.student_df + dimension) * math.log1p(quad / self.student_df)

    def sample(
        self,
        fit: CenterFit,
        epsilon: float,
        count: int,
        rng: np.random.Generator,
        start: torch.Tensor | None = None,
        burn: int | None = None,
        thin: int | None = None,
        scale: torch.Tensor | None = None,
        coordinate: torch.Tensor | None = None,
    ) -> tuple[CommitteeDraw, torch.Tensor, dict]:
        """Thinned states, their objective trace, and sampling diagnostics."""
        started = time.perf_counter()
        burn = self.burn if burn is None else int(burn)
        thin = self.thin if thin is None else int(thin)
        adapt_info = None
        if self.mode == "hessian":
            scale = whitener(fit.hessian) if scale is None else scale
        elif scale is None:
            scale, adapt_info = self.adapt_scale(fit, epsilon, rng)
        if self.mode == "hybrid":
            self._prepare_student(fit, scale)
        bound = (1.0 + epsilon) * fit.objective
        point = fit.weights.clone() if start is None else start.detach().clone()
        kept = []
        objectives = []
        slacks = []
        coordinates = []
        widths = []
        endpoint_slacks = []
        ball_limited = 0
        edge_count = 0
        mh_proposals = 0
        mh_accepts = 0
        steps = burn + count * thin
        if coordinate is None:
            coordinate = torch.zeros_like(fit.weights)
            coordinate[0] = 1.0
        axis = coordinate
        for step in range(steps):
            use_hit_and_run = self.mode != "hybrid" or float(rng.random()) < self.hybrid_probability
            if use_hit_and_run:
                point, chord = self._har_step(fit, point, scale, epsilon, rng)
                if chord.get("low_detail") is not None:
                    for detail in (chord["low_detail"], chord["high_detail"]):
                        widths.append(detail["bracket_width"])
                        endpoint_slacks.append(detail["slack"])
                        edge_count += 1
                        ball_limited += int(detail["ball_limited"])
            else:
                mh_proposals += 1
                proposal = self._student_draw(fit, scale, rng)
                if _objective_at(fit, proposal) <= bound:
                    log_ratio = self._student_log_density(point) - self._student_log_density(proposal)
                    if math.log(max(float(rng.random()), 1e-300)) < min(0.0, log_ratio):
                        point = proposal
                        mh_accepts += 1
            if step >= burn:
                value = _objective_at(fit, point)
                slacks.append(normalized_slack(value, fit.objective, epsilon))
                coordinates.append(float((point - fit.weights) @ axis))
                if (step - burn) % thin == 0:
                    kept.append(point.clone())
                    objectives.append(value)
        weights = _as_rows(kept)
        draw = _summarize(self.name, epsilon, fit, weights, count, time.perf_counter() - started, steps=steps)
        info = {
            "mode": self.mode,
            "seconds": draw.seconds,
            "adapt": adapt_info,
            "slack": slacks,
            "coordinate": coordinates,
            "bracket_width_max": max(widths) if widths else 0.0,
            "bracket_width_mean": float(np.mean(widths)) if widths else 0.0,
            "endpoint_slack_max": max(endpoint_slacks) if endpoint_slacks else 0.0,
            "endpoint_slack_min": min(endpoint_slacks) if endpoint_slacks else 0.0,
            "ball_limited_fraction": ball_limited / edge_count if edge_count else 0.0,
            "mh_proposals": mh_proposals,
            "mh_accepts": mh_accepts,
            "mh_acceptance_rate": mh_accepts / mh_proposals if mh_proposals else None,
        }
        return draw, torch.tensor(objectives, dtype=torch.float64), info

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
        draw, trace, _info = self.sample(fit, epsilon, count, rng, start=start, burn=burn, thin=thin)
        return draw, trace

    def draw(self, fit: CenterFit, epsilon: float, count: int, rng: np.random.Generator) -> CommitteeDraw:
        draw, _trace, _info = self.sample(fit, epsilon, count, rng)
        return draw

    def _step(
        self,
        fit: CenterFit,
        point: torch.Tensor,
        inverse_sqrt: torch.Tensor,
        bound: float,
        rng: np.random.Generator,
    ) -> torch.Tensor:
        """One Hessian-scaled step. ``bound`` is ``(1 + epsilon)`` times the optimized value."""
        epsilon = float(bound) / fit.objective - 1.0
        updated, _chord = self._har_step(fit, point, inverse_sqrt, epsilon=epsilon, rng=rng)
        return updated


def normalized_slack(value: float, optimum: float, epsilon: float) -> float:
    """One at the optimized value and zero on the sublevel boundary."""
    width = epsilon * optimum
    if width <= 0:
        return float("nan")
    return ((1.0 + epsilon) * optimum - value) / width


def ess_diagnostic(trace: np.ndarray) -> dict:
    """Initial positive-sequence ESS. A constant trace is uninformative."""
    values = np.asarray(trace, dtype=float)
    count = int(values.size)
    if count < 3:
        return {"status": "uninformative", "reason": "fewer than 3 draws", "ess": None, "n": count}
    centered = values - values.mean()
    variance = float(np.dot(centered, centered) / count)
    if variance <= 1e-18 or float(np.ptp(values)) <= 1e-12:
        return {"status": "uninformative", "reason": "constant trace", "ess": None, "n": count}
    rho_sum = 0.0
    lag1 = float(np.dot(centered[:-1], centered[1:]) / (count * variance))
    for lag in range(1, count // 2):
        correlation = float(np.dot(centered[:-lag], centered[lag:]) / (count * variance))
        if correlation <= 0:
            break
        rho_sum += correlation
    return {
        "status": "ok",
        "reason": "",
        "ess": float(count / (1.0 + 2.0 * rho_sum)),
        "n": count,
        "lag1_autocorrelation": lag1,
    }


def effective_sample_size(trace: np.ndarray) -> float:
    report = ess_diagnostic(trace)
    if report["ess"] is None:
        return float("nan")
    return float(report["ess"])


def gelman_rubin(chains: list[np.ndarray]) -> float:
    """Potential scale reduction factor. A constant trace is uninformative."""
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
    if within <= 0 and between <= 0:
        return float("nan")
    if within <= 0:
        return float("inf")
    pooled = (length - 1) / length * within + between / length
    return float(np.sqrt(pooled / within))


def _rank_normal(values: np.ndarray) -> np.ndarray:
    from scipy.stats import norm, rankdata

    ranks = rankdata(values, method="average")
    probabilities = (ranks - 0.375) / (values.size + 0.25)
    probabilities = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
    return norm.ppf(probabilities)


def split_rank_rhat(chains: list[np.ndarray]) -> dict:
    """Rank-normalized split R-hat, plus the folded version for scale."""
    arrays = [np.asarray(chain, dtype=float) for chain in chains]
    width = min(array.size for array in arrays)
    if len(arrays) < 2 or width < 4:
        return {"status": "uninformative", "reason": "chain too short to split", "rhat": None, "folded_rhat": None}
    halves = []
    for array in arrays:
        usable = array[: width - (width % 2)]
        mid = usable.size // 2
        halves.append(usable[:mid])
        halves.append(usable[mid:])
    combined = np.concatenate(halves)
    if np.unique(combined).size < 2:
        return {"status": "uninformative", "reason": "constant trace", "rhat": None, "folded_rhat": None}
    transformed = _rank_normal(combined).reshape(len(halves), -1)
    rhat = gelman_rubin([row for row in transformed])
    folded = np.abs(combined - np.median(combined))
    if np.unique(np.round(folded, decimals=12)).size < 2:
        folded_rhat = None
        folded_status = "uninformative"
    else:
        folded_transformed = _rank_normal(folded).reshape(len(halves), -1)
        folded_rhat = gelman_rubin([row for row in folded_transformed])
        folded_status = "ok" if np.isfinite(folded_rhat) else "uninformative"
        if not np.isfinite(folded_rhat):
            folded_rhat = None
    return {
        "status": "ok" if np.isfinite(rhat) else "uninformative",
        "reason": "" if np.isfinite(rhat) else "rank-normalized trace has no within-chain spread",
        "rhat": None if not np.isfinite(rhat) else float(rhat),
        "folded_rhat": None if folded_rhat is None else float(folded_rhat),
        "folded_status": folded_status,
    }


def ball_coordinate_autocorrelation(dimension: int, lag: int) -> float:
    """Stationary random-direction hit-and-run autocorrelation on the unit ball."""
    return (1.0 - 1.0 / dimension) ** lag


def sample_uniform_ball(dimension: int, count: int, rng: np.random.Generator) -> np.ndarray:
    gaussian = rng.normal(size=(count, dimension))
    gaussian /= np.linalg.norm(gaussian, axis=1, keepdims=True)
    radius = rng.random(count) ** (1.0 / dimension)
    return gaussian * radius[:, None]


def _ball_step(point: np.ndarray, direction: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    direction = direction / np.linalg.norm(direction)
    slope = float(point @ direction)
    residual = slope * slope - float(point @ point) + 1.0
    root = math.sqrt(max(residual, 0.0))
    low = -slope - root
    high = -slope + root
    return point + (low + float(rng.random()) * (high - low)) * direction


def hit_and_run_ball(dimension: int, steps: int, rng: np.random.Generator, start: np.ndarray | None = None) -> np.ndarray:
    """Stationary random-direction hit-and-run on the Euclidean unit ball."""
    point = sample_uniform_ball(dimension, 1, rng)[0] if start is None else np.asarray(start, dtype=float).copy()
    draws = np.empty((steps, dimension))
    for index in range(steps):
        point = _ball_step(point, rng.normal(size=dimension), rng)
        draws[index] = point
    return draws


def covariance_ball_chain(dimension: int, steps: int, rng: np.random.Generator, adapt_steps: int = 400) -> np.ndarray:
    """Adapt a covariance on the unit ball, freeze it, then sample a new chain."""
    adapted = hit_and_run_ball(dimension, adapt_steps, rng)
    kept = adapted[adapt_steps // 2 :]
    centered = kept - kept.mean(axis=0)
    covariance = centered.T @ centered / max(kept.shape[0] - 1, 1)
    covariance = 0.95 * covariance + 0.05 * np.eye(dimension) / (dimension + 2.0)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    scale = (eigenvectors * np.sqrt(np.maximum(eigenvalues, 1e-12))) @ eigenvectors.T
    point = sample_uniform_ball(dimension, 1, rng)[0]
    draws = np.empty((steps, dimension))
    for index in range(steps):
        point = _ball_step(point, scale @ rng.normal(size=dimension), rng)
        draws[index] = point
    return draws


def hybrid_ball_chain(
    dimension: int,
    steps: int,
    rng: np.random.Generator,
    student_df: float = 5.0,
    hybrid_probability: float = 0.5,
) -> tuple[np.ndarray, float]:
    """Hit-and-run mixed with Student-t independence Metropolis–Hastings on the unit ball."""
    point = sample_uniform_ball(dimension, 1, rng)[0]
    draws = np.empty((steps, dimension))
    proposals = 0
    accepts = 0

    def log_density(vector: np.ndarray) -> float:
        quad = float(vector @ vector)
        return -0.5 * (student_df + dimension) * math.log1p(quad / student_df)

    for index in range(steps):
        if float(rng.random()) < hybrid_probability:
            point = _ball_step(point, rng.normal(size=dimension), rng)
        else:
            proposals += 1
            proposal = rng.normal(size=dimension) / math.sqrt(float(rng.chisquare(student_df)) / student_df)
            if float(proposal @ proposal) <= 1.0:
                log_ratio = log_density(point) - log_density(proposal)
                if math.log(float(rng.random())) < min(0.0, log_ratio):
                    point = proposal
                    accepts += 1
        draws[index] = point
    return draws, (accepts / proposals if proposals else float("nan"))


def mean_coordinate_autocorrelation(draws: np.ndarray, lag: int) -> float:
    centered = draws - draws.mean(axis=0)
    denominator = np.sum(centered * centered, axis=0)
    numerator = np.sum(centered[:-lag] * centered[lag:], axis=0)
    return float(np.mean(numerator / denominator))


def _quadratic_roots(curvature: float, slope: float, level: float) -> tuple[float, float] | None:
    if curvature <= 0:
        return None
    discriminant = slope * slope - curvature * level
    if discriminant < 0:
        return None
    root = math.sqrt(discriminant)
    return (-slope - root) / curvature, (-slope + root) / curvature


def ellipsoid_chord_limits(point: np.ndarray, direction: np.ndarray, precision: np.ndarray) -> tuple[float, float]:
    """Exact chord of ``{x : x^T A x <= 1}`` for symmetric positive definite ``A``."""
    direction = direction / np.linalg.norm(direction)
    curvature = float(direction @ precision @ direction)
    slope = float(point @ precision @ direction)
    level = float(point @ precision @ point) - 1.0
    limits = _quadratic_roots(curvature, slope, level)
    if limits is None:
        raise ValueError("the point is outside the ellipsoid")
    return limits


def hit_and_run_ellipsoid(
    precision: np.ndarray,
    steps: int,
    rng: np.random.Generator,
    start: np.ndarray | None = None,
    scale: np.ndarray | None = None,
) -> np.ndarray:
    """Preconditioned hit-and-run, uniform on a known ellipsoid.

    ``scale`` maps standard normal vectors to directions. The default is
    ``A^{-1/2}``, which whitens the ellipsoid to the unit ball.
    """
    dimension = precision.shape[0]
    eigenvalues, eigenvectors = np.linalg.eigh(precision)
    if scale is None:
        scale = (eigenvectors * (1.0 / np.sqrt(eigenvalues))) @ eigenvectors.T
    if start is None:
        ball = sample_uniform_ball(dimension, 1, rng)[0]
        start = scale @ ball
    point = np.asarray(start, dtype=float).copy()
    draws = np.empty((steps, dimension))
    for index in range(steps):
        direction = scale @ rng.normal(size=dimension)
        low, high = ellipsoid_chord_limits(point, direction, precision)
        point = point + (low + float(rng.random()) * (high - low)) * (direction / np.linalg.norm(direction))
        draws[index] = point
    return draws


def bisect_predicate(feasible, outward: float, tolerance: float = 1e-8) -> tuple[float, float]:
    """Same bisection the sublevel chord uses, for a scalar feasible predicate."""
    if feasible(outward):
        return float(outward), 0.0
    feasible_end = 0.0
    infeasible_end = float(outward)
    for _ in range(48):
        if abs(infeasible_end - feasible_end) <= tolerance:
            break
        mid = 0.5 * (feasible_end + infeasible_end)
        if feasible(mid):
            feasible_end = mid
        else:
            infeasible_end = mid
    return feasible_end, abs(infeasible_end - feasible_end)


def ball_bracket_ellipsoid_end(
    point: np.ndarray,
    direction: np.ndarray,
    precision: np.ndarray,
) -> tuple[float, float]:
    """Locate one ellipsoid boundary with the coercivity-ball bracket.

    The containing radius is the longest principal axis. The returned width
    is the bisection bracket.
    """
    eigenvalues = np.linalg.eigvalsh(precision)
    radius = 1.0 / math.sqrt(float(eigenvalues.min()))
    direction = direction / np.linalg.norm(direction)
    low, high = ball_chord_limits(
        torch.tensor(point, dtype=torch.float64),
        torch.tensor(direction, dtype=torch.float64),
        radius,
    )
    outward = high

    def feasible(position: float) -> bool:
        candidate = point + position * direction
        return float(candidate @ precision @ candidate) <= 1.0 + 1e-10

    return bisect_predicate(feasible, outward)


def audit_chord(
    fit: CenterFit,
    point: torch.Tensor,
    direction: torch.Tensor,
    epsilon: float,
    max_chord: float = LEGACY_MAX_CHORD,
) -> dict:
    """Compare one legacy capped chord with the ball-bracketed chord."""
    bound = (1.0 + epsilon) * fit.objective
    legacy_low, capped_low = legacy_capped_edge(fit, point, direction, bound, -1.0, max_chord)
    legacy_high, capped_high = legacy_capped_edge(fit, point, direction, bound, 1.0, max_chord)
    corrected = corrected_chord(fit, point, direction, epsilon)
    if corrected["outside_ball"]:
        return {"outside_ball": True, "capped_low": capped_low, "capped_high": capped_high}
    return {
        "capped_low": capped_low,
        "capped_high": capped_high,
        "legacy_low": legacy_low,
        "legacy_high": legacy_high,
        "corrected_low": corrected["low"],
        "corrected_high": corrected["high"],
        "width_low": corrected["low_detail"]["bracket_width"],
        "width_high": corrected["high_detail"]["bracket_width"],
        "slack_low": corrected["low_detail"]["slack"],
        "slack_high": corrected["high_detail"]["slack"],
        "ball_limited_low": corrected["low_detail"]["ball_limited"],
        "ball_limited_high": corrected["high_detail"]["ball_limited"],
        "error_low": corrected["low"] - legacy_low,
        "error_high": corrected["high"] - legacy_high,
        "outside_ball": corrected["outside_ball"],
    }
