"""Analytical leaf-parameter moments for one regression tree and for a mixture.

The identity

    SSE(T, θ) = SSE(T, θ̂) + Σ_l n_l (θ_l − θ̂_l)²

is algebra. It holds for any leaf values, with or without Gaussian noise.
θ̂_l is the mean of the training rows in leaf l. An empty leaf is unidentified:
the identity has no term for it, and a variance is not returned.

The Rashomon slack of a fitted structure is

    Δ_T = (1 + ε) J* − J(T, θ̂),

using J = SSE + λ SST (number of leaves). The set of leaf values with
J(T, θ) ≤ (1 + ε) J* is the ellipsoid Σ_l n_l (θ_l − θ̂_l)² ≤ Δ_T when
Δ_T ≥ 0, and is empty when Δ_T < 0. The optimal fitted tree has
Δ = ε J*, because J(T, θ̂) = J* and the tolerance is multiplicative.
That slack is zero when ε = 0 or J* = 0. A perfect fit with a positive
penalty still has slack ε λ SST |leaves|: the objective will accept some
extra SSE. That budget is not a sampling variance. A worse structure in
the same set has less slack, because part of the tolerance was already
spent on its fitted objective.

Uniform on that ellipsoid, written in coordinates u_l = √n_l (θ_l − θ̂_l),
is uniform on the Euclidean ball of squared radius Δ_T in d = |leaves|
dimensions. Symmetry gives mean zero and

    Var(θ_l) = Δ_T / (n_l (d + 2)),    Cov(θ_l, θ_m) = 0 for l ≠ m.

This is a second-moment calculation. It is not a posterior and not a
confidence set. A chi-square cutoff would be a different radius.

The calibrated conditional variance is the ordinary sampling variance of a
leaf mean under homoskedastic noise of variance σ² and a correct partition:

    Var(θ̂_l | T) = σ² / n_l.

Chipman, George, and McCulloch (JASA, 1998) obtain the same 1/n_l rate from
a normal prior on the leaf mean in the flat-prior limit. σ² here is an input.
The experiments pass the mean squared residual of the fitted tree, which
equals the noise variance only under that homoskedastic, correct-partition
model.

Uniform weights on structures are not uniform on the union of ellipsoids.
The d-dimensional volume of the ellipsoid is proportional to

    Δ_T^{d/2} / √(Π_l n_l).

Structures with different numbers of leaves are ellipsoids of different
dimension, so there is no single Lebesgue measure that makes "uniform on
the whole continuous Rashomon set" well-defined. Volume weights are
reported only among structures that share d. They are not an acquisition
rule.

Law of total variance, for either conditional distribution, because both
are centered at θ̂:

    Var(f(x)) = Var_T(θ̂_{leaf(T,x)}) + E_T[Var(θ_{leaf(T,x)} | T)].

The first term is the structural score used by regression UNREAL. The
second term is within-structure leaf uncertainty. Their sum is the
acquisition score. The deployed predictor remains the tie-broken optimal tree evaluated at θ̂.
Its ellipsoid describes other leaf values the objective would have accepted,
not the distribution of the refit.

Fixed partition, one new label in leaf l, structure held fixed, homoskedastic
noise, population mass p_l on that leaf:

    E[excess risk reduction] = p_l σ² / (n_l (n_l + 1)).

The maximizer is not the leaf with the largest σ²/n_l unless the masses
and the sizes line up. This reduction is the wrong target once the optimal
structure is allowed to change after the query.
"""

from __future__ import annotations

import math

import numpy as np


def sse_at_leaf_values(sse_hat, counts, theta, theta_hat) -> float:
    """SSE at arbitrary leaf values. Empty leaves are rejected."""
    counts = np.asarray(counts, dtype=float).reshape(-1)
    theta = np.asarray(theta, dtype=float).reshape(-1)
    theta_hat = np.asarray(theta_hat, dtype=float).reshape(-1)
    if counts.shape != theta.shape or counts.shape != theta_hat.shape:
        raise ValueError("leaf counts and leaf values must share a shape")
    if np.any(counts <= 0):
        raise ValueError("an empty leaf has no SSE identity")
    extra = float(np.sum(counts * (theta - theta_hat) ** 2))
    return float(sse_hat) + extra


def parameter_slack(fitted_objective, optimal_objective, epsilon) -> float:
    """Δ_T. Negative means the structure is outside the Rashomon set."""
    if epsilon < 0:
        raise ValueError("epsilon must be nonnegative")
    return (1.0 + float(epsilon)) * float(optimal_objective) - float(fitted_objective)


def ellipsoid_leaf_variance(slack, counts) -> np.ndarray:
    """Var(θ_l) under the uniform distribution on the objective ellipsoid.

    A nonpositive slack returns zeros: the fitted leaf means are the only
    point. A nonpositive count returns NaN for that leaf.
    """
    counts = np.asarray(counts, dtype=float).reshape(-1)
    variance = np.full(counts.shape, np.nan, dtype=float)
    positive = counts > 0
    variance[positive] = 0.0
    if not np.any(positive) or float(slack) <= 0.0:
        return variance
    dimension = int(np.sum(positive))
    scale = float(slack) / (dimension + 2.0)
    variance[positive] = scale / counts[positive]
    return variance


def calibrated_leaf_variance(sigma2, counts) -> np.ndarray:
    """σ² / n_l. This is not read off the Rashomon tolerance."""
    counts = np.asarray(counts, dtype=float).reshape(-1)
    variance = np.full(counts.shape, np.nan, dtype=float)
    positive = counts > 0
    if float(sigma2) < 0:
        raise ValueError("a variance cannot be negative")
    variance[positive] = float(sigma2) / counts[positive]
    return variance


def ellipsoid_volume_factor(slack, counts) -> float:
    """Lebesgue volume in that structure's own leaf-parameter dimension.

    Comparable only with other structures that have the same dimension.
    """
    counts = np.asarray(counts, dtype=float).reshape(-1)
    positive = counts[counts > 0]
    if positive.size == 0 or float(slack) <= 0.0:
        return 0.0
    dimension = int(positive.size)
    radius = math.sqrt(float(slack))
    unit_ball = math.pi ** (dimension / 2.0) / math.gamma(dimension / 2.0 + 1.0)
    jacobian = 1.0 / math.sqrt(float(np.prod(positive)))
    return float(unit_ball * (radius ** dimension) * jacobian)


def mixture_moments(fitted_means, weights, conditional_variances):
    """Return total, between-structure, and expected within-structure variance.

    fitted_means and conditional_variances have shape (n_points, n_models).
    Weights sum to 1. Conditional variances that are non-finite abort.
    """
    means = np.asarray(fitted_means, dtype=float)
    variances = np.asarray(conditional_variances, dtype=float)
    mass = np.asarray(weights, dtype=float).reshape(-1)
    if means.shape != variances.shape or means.ndim != 2 or mass.size != means.shape[1]:
        raise ValueError("moments need aligned committee arrays")
    if not np.isfinite(variances).all():
        raise ValueError("conditional variances must be finite")
    total = float(mass.sum())
    if total <= 0:
        raise ValueError("committee weights must sum to a positive number")
    mass = mass / total
    center = means @ mass
    between = ((means - center.reshape(-1, 1)) ** 2) @ mass
    within = variances @ mass
    return between + within, between, within


def fixed_partition_reduction(mass, sigma2, count) -> float:
    """Expected integrated-risk reduction from one more label in a leaf.

    The partition stays fixed. mass is the population weight of that leaf.
    """
    if count <= 0:
        raise ValueError("the leaf has no fitted mean to update")
    if sigma2 < 0 or mass < 0:
        raise ValueError("mass and variance must be nonnegative")
    return float(mass) * float(sigma2) / (float(count) * (float(count) + 1.0))
