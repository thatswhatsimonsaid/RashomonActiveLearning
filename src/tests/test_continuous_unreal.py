"""Geometry and split checks that do not need the cluster datasets."""

import numpy as np
import torch

from src.utils.acquisition import choose_maximum
from src.utils.continuous_samplers import (
    EllipsoidRejectionError,
    EllipsoidSampler,
    HitAndRunSampler,
    ray_points,
    volume_points,
)
from src.utils.masked_head import fit_center, regularizer_hessian
from src.vision.disjoint_split import label_budget, split_official_test, split_official_train


def _quadratic_fit(dimension: int = 24):
    generator = torch.Generator().manual_seed(0)
    features = torch.randn(80, dimension, generator=generator, dtype=torch.float64)
    identity = torch.zeros(dimension, 4, dtype=torch.float64)
    block = dimension // 4
    for class_index in range(4):
        identity[class_index * block : (class_index + 1) * block, class_index] = 1
    labels = torch.randint(0, 4, (80,), generator=generator)
    return fit_center(features, labels, identity, max_iter=40)


def test_splits_are_disjoint_and_budget_is_explicit():
    targets = np.repeat(np.arange(10), 500)
    parts = split_official_train(targets, pool_per_class=100, val_per_class=50, seed=0)
    test = split_official_test(np.repeat(np.arange(10), 80), per_class=50, seed=1)
    assert len(parts["acquisition_pool"]) == 1000
    assert len(parts["representation_validation"]) == 500
    assert len(parts["representation_train"]) == 3500
    assert set(parts["acquisition_pool"]) & set(parts["representation_train"]) == set()
    assert set(parts["representation_validation"]) & set(parts["representation_train"]) == set()
    budget = label_budget(parts, len(test))
    assert budget["representation_train_labels"] == 3500
    assert budget["pilot_label_cap"] == 200
    assert len(test) == 500


def test_regularizer_hessian_matches_finite_differences():
    weights = torch.tensor([0.4, -0.2, 0.7, 0.1], dtype=torch.float64)
    hessian = regularizer_hessian(weights, lam=1e-4)
    direction = torch.tensor([0.2, -0.5, 0.1, 0.3], dtype=torch.float64)
    step = 1e-4

    def value(vector):
        return 1e-4 * torch.linalg.vector_norm(vector, ord=2)

    second = (
        value(weights + step * direction)
        - 2 * value(weights)
        + value(weights - step * direction)
    ) / step**2
    directional = direction @ hessian @ direction
    assert abs(float(second - directional)) < 1e-6


def test_center_reports_gradient_and_local_gap():
    fit = _quadratic_fit()
    assert fit.gradient_norm < 1e-4
    assert fit.line_search_decrease < 1e-4
    assert fit.newton_decrement < 1e-4
    assert fit.minimum_eigenvalue > 0
    assert "Neither is a global strict-convexity certificate" in fit.curvature_note()


def test_ray_and_volume_quadratic_forms():
    dimension = 30
    center = torch.zeros(dimension, dtype=torch.float64)
    stretch = torch.eye(dimension, dtype=torch.float64)
    rng = np.random.default_rng(0)
    ray = ray_points(center, stretch, 1500, rng)
    ray_quad = torch.sum(ray**2, dim=1)
    assert abs(float(ray_quad.mean()) - 2.0 / 3.0) < 0.05
    volume = volume_points(center, stretch, 1500, rng)
    volume_quad = torch.sum(volume**2, dim=1)
    expected = 2.0 * dimension / (dimension + 2.0)
    assert abs(float(volume_quad.mean()) - expected) < 0.05
    assert float(volume_quad.max()) <= 2.0 + 1e-4


def test_ties_are_not_awarded_to_the_first_row():
    scores = np.array([1.0, 1.0, 1.0, 0.2])
    choices = [choose_maximum(scores, np.random.default_rng(seed))[0] for seed in range(200)]
    assert set(choices) == {0, 1, 2}
    assert min(choices.count(index) for index in range(3)) > 30


def test_ellipsoid_rejection_does_not_call_hit_and_run():
    fit = _quadratic_fit()
    fit.objective = 1e-8
    sampler = EllipsoidSampler(max_attempts_per_draw=2)
    try:
        sampler.draw(fit, epsilon=0.1, count=2, rng=np.random.default_rng(0))
    except EllipsoidRejectionError as error:
        assert "hit-and-run is not used" in str(error)
    else:
        raise AssertionError("expected rejection when the recorded optimum is tiny")


def test_hit_and_run_stays_inside_the_sublevel_set():
    fit = _quadratic_fit(dimension=8)
    sampler = HitAndRunSampler(burn=5, thin=1, max_chord=50.0)
    draw = sampler.draw(fit, epsilon=0.2, count=4, rng=np.random.default_rng(1))
    assert bool(torch.all(draw.inside_sublevel))
    assert draw.sampler == "hit-and-run"
