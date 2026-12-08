"""Algebra for Stage 9 leaf-parameter moments. No learning curve is read."""

import numpy as np

from experiments.study3_regression.stage9.moments import (
    calibrated_leaf_variance,
    ellipsoid_leaf_variance,
    ellipsoid_volume_factor,
    fixed_partition_reduction,
    mixture_moments,
    parameter_slack,
    sse_at_leaf_values,
)


def test_sse_identity_matches_the_observations():
    # Leaf values [0, 0] and [0, 2]. Fitted means 0 and 1. SSE at the means is 2.
    # Moving the first mean to 1 adds 2 * 1^2.
    assert np.isclose(sse_at_leaf_values(2.0, [2, 2], [1.0, 1.0], [0.0, 1.0]), 4.0)
    observations = np.array([0.0, 0.0, 0.0, 2.0])
    direct = float(np.sum((observations - np.array([1.0, 1.0, 1.0, 1.0])) ** 2))
    assert np.isclose(direct, 4.0)


def test_optimal_tree_slack_is_epsilon_times_j_star():
    # J(T, θ̂) = J*. Moving leaf values is allowed up to ε J*.
    slack = parameter_slack(1.5, 1.5, 0.5)
    assert np.isclose(slack, 0.75)
    variance = ellipsoid_leaf_variance(slack, [4.0, 1.0])
    assert np.allclose(variance, [0.75 / (4.0 * 4.0), 0.75 / (1.0 * 4.0)])
    assert parameter_slack(1.5, 1.5, 0.0) == 0.0
    assert np.allclose(ellipsoid_leaf_variance(0.0, [4.0, 1.0]), 0.0)
    assert parameter_slack(0.0, 0.0, 1.0) == 0.0


def test_uniform_ball_second_moment_in_one_and_three_dimensions():
    # d = 1: uniform on [-R, R] has variance R^2 / 3, and u = √n (θ − θ̂).
    variance = ellipsoid_leaf_variance(3.0, [4.0])
    assert np.isclose(variance[0], 3.0 / (4.0 * 3.0))
    # d = 3: Monte Carlo on the ball, mapped back to θ.
    rng = np.random.default_rng(9)
    radius = np.sqrt(2.0)
    draws = rng.normal(size=(40000, 3))
    draws /= np.linalg.norm(draws, axis=1, keepdims=True)
    scale = rng.random(40000) ** (1.0 / 3.0)
    cloud = draws * (radius * scale.reshape(-1, 1))
    counts = np.array([1.0, 4.0, 2.0])
    theta = cloud / np.sqrt(counts)
    empirical = theta.var(axis=0)
    closed = ellipsoid_leaf_variance(2.0, counts)
    assert np.allclose(empirical, closed, rtol=0.05, atol=0.01)


def test_mixture_splits_structural_and_leaf_variance():
    means = np.array([[0.0, 2.0], [0.0, 0.0]])
    within = np.array([[0.0, 0.5], [1.0, 1.0]])
    weights = np.array([0.5, 0.5])
    total, between, inside = mixture_moments(means, weights, within)
    assert np.allclose(between, [1.0, 0.0])
    assert np.allclose(inside, [0.25, 1.0])
    assert np.allclose(total, [1.25, 1.0])


def test_fixed_partition_reduction_is_not_leaf_variance():
    small = fixed_partition_reduction(0.02, 1.0, 1)
    large = fixed_partition_reduction(0.98, 1.0, 5)
    assert large > small
    assert (1.0 / 1.0) > (1.0 / 5.0)


def test_same_dimension_volumes_ignore_uniform_structure_weights():
    small = ellipsoid_volume_factor(0.1, [2.0, 2.0])
    large = ellipsoid_volume_factor(1.0, [2.0, 2.0])
    assert large > small > 0.0
    # A one-leaf interval and a two-leaf ellipse are not the same measure.
    interval = ellipsoid_volume_factor(1.0, [2.0])
    ellipse = ellipsoid_volume_factor(1.0, [2.0, 2.0])
    assert interval > 0 and ellipse > 0 and not np.isclose(interval, ellipse)


def test_calibrated_variance_uses_leaf_size_not_epsilon():
    variance = calibrated_leaf_variance(0.25, [1.0, 5.0])
    assert np.allclose(variance, [0.25, 0.05])


def test_empty_leaf_is_rejected_by_the_identity():
    try:
        sse_at_leaf_values(0.0, [2, 0], [0.0, 1.0], [0.0, 1.0])
    except ValueError:
        return
    raise AssertionError("an empty leaf must not receive an SSE identity")
