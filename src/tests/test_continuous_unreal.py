"""Geometry and split checks that do not need the cluster datasets."""

import math

import numpy as np
import torch

from src.utils.acquisition import choose_maximum
from src.utils.continuous_samplers import (
    _line,
    EllipsoidRejectionError,
    EllipsoidSampler,
    HitAndRunSampler,
    ball_bracket_ellipsoid_end,
    ball_chord_limits,
    ball_coordinate_autocorrelation,
    covariance_ball_chain,
    ellipsoid_chord_limits,
    ess_diagnostic,
    effective_sample_size,
    gelman_rubin,
    hit_and_run_ball,
    hit_and_run_ellipsoid,
    hybrid_ball_chain,
    mean_coordinate_autocorrelation,
    corrected_chord,
    ray_points,
    sample_uniform_ball,
    split_rank_rhat,
    volume_points,
)
from src.utils.continuous_samplers import quadratic_ellipsoid_axis
from src.utils.masked_head import fit_center, objective_value, regularizer_hessian
from src.utils.quadratic_acquire import (
    perturbation_energy,
    normalized_auc,
    predictive_score_variance,
    ridge_leverage,
    score_margins,
    vectorized_bootstrap_counts,
)
from src.utils.quadratic_dense import (
    batched_dense_bootstrap,
    dense_committee,
    dense_objective,
    dense_weights,
    dense_weights_from_multiplicities,
    fit_dense_quadratic,
    one_step_dense_weights,
)
from src.utils.quadratic_head import (
    batched_quadratic_bootstrap,
    class_preserving_resample,
    fit_quadratic,
    one_step_weights,
    ordinary_resample,
    quadratic_committee,
    quadratic_objective,
    quadratic_weights,
)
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
    sampler = HitAndRunSampler(burn=5, thin=1)
    draw = sampler.draw(fit, epsilon=0.2, count=4, rng=np.random.default_rng(1))
    assert bool(torch.all(draw.inside_sublevel))
    assert draw.sampler == "hessian-hit-and-run"


def test_gap_upper_bound_uses_the_norm_ball():
    fit = _quadratic_fit()
    assert math.isfinite(fit.gap_upper_bound)
    assert fit.gap_upper_bound >= -1e-8
    assert abs(fit.containing_radius(0.10) - 1.10 * fit.objective / fit.lam) < 1e-8


def test_legacy_cap_truncates_and_the_ball_bracket_does_not():
    point = torch.zeros(2, dtype=torch.float64)
    direction = torch.tensor([1.0, 0.0], dtype=torch.float64)
    low, high = ball_chord_limits(point, direction, 1000.0)
    assert abs(high - 1000.0) < 1e-8
    assert abs(low + 1000.0) < 1e-8

    def feasible(candidate: torch.Tensor) -> bool:
        return float(candidate @ candidate) <= 1000.0**2

    reached = 0.0
    step = 0.05
    hit_cap = False
    while reached + step <= 500.0:
        trial = point + (reached + step) * direction
        if not feasible(trial):
            break
        reached += step
        step *= 1.7
    else:
        hit_cap = True
    assert hit_cap
    assert reached < 500.0
    assert high > 500.0


def test_constant_trace_diagnostics_are_uninformative():
    report = ess_diagnostic(np.ones(30))
    assert report["status"] == "uninformative"
    assert report["ess"] is None
    assert math.isnan(effective_sample_size(np.ones(30)))
    ranked = split_rank_rhat([np.full(12, 0.2), np.full(12, 0.2)])
    assert ranked["status"] == "uninformative"
    assert math.isnan(gelman_rubin([np.ones(8), np.ones(8)]))


def test_ball_hit_and_run_matches_the_autocorrelation_law():
    rng = np.random.default_rng(0)
    for dimension, steps in ((2, 8000), (10, 8000)):
        draws = hit_and_run_ball(dimension, steps, rng)
        for lag in (1, 5):
            measured = mean_coordinate_autocorrelation(draws, lag)
            expected = ball_coordinate_autocorrelation(dimension, lag)
            assert abs(measured - expected) < 0.05
        second_moment = float(np.mean(draws**2))
        assert abs(second_moment - 1.0 / (dimension + 2.0)) < 0.02
        volume = sample_uniform_ball(dimension, steps, rng)
        assert abs(float(np.mean(volume**2)) - 1.0 / (dimension + 2.0)) < 0.02
    high_dimension = hit_and_run_ball(160, 4000, rng)
    measured = mean_coordinate_autocorrelation(high_dimension, 20)
    expected = ball_coordinate_autocorrelation(160, 20)
    assert abs(expected - 0.882) < 0.005
    assert abs(measured - expected) < 0.05


def test_ellipsoid_bracket_matches_the_closed_form():
    rng = np.random.default_rng(1)
    for dimension, condition in ((2, 25.0), (10, 100.0), (160, 1.0e4)):
        raw = rng.normal(size=(dimension, dimension))
        orthogonal, _ = np.linalg.qr(raw)
        eigenvalues = np.logspace(0.0, math.log10(condition), dimension)
        precision = (orthogonal * eigenvalues) @ orthogonal.T
        draws = hit_and_run_ellipsoid(precision, 2000 if dimension < 160 else 800, rng)
        whitened = draws @ ((orthogonal * np.sqrt(eigenvalues)) @ orthogonal.T).T
        moment = float(np.mean(whitened**2))
        assert abs(moment - 1.0 / (dimension + 2.0)) < 0.03
        point = draws[0]
        direction = rng.normal(size=dimension)
        closed_low, closed_high = ellipsoid_chord_limits(point, direction, precision)
        bracketed, width = ball_bracket_ellipsoid_end(point, direction, precision)
        assert width < 1e-6
        assert abs(bracketed - closed_high) < 1e-5
        assert closed_low < 0 < closed_high


def test_covariance_and_hybrid_ball_chains_match_uniform_moments():
    rng = np.random.default_rng(2)
    target = 1.0 / 4.0
    covariance = covariance_ball_chain(2, 6000, rng, adapt_steps=500)
    hybrid, acceptance = hybrid_ball_chain(2, 6000, rng)
    assert abs(float(np.mean(covariance**2)) - target) < 0.03
    assert abs(float(np.mean(hybrid**2)) - target) < 0.03
    assert 0.0 < acceptance < 1.0


def test_split_chains_that_are_constant_at_different_levels_are_not_one():
    value = gelman_rubin([np.full(10, -1.0), np.full(10, 1.0)])
    assert math.isinf(value)


def test_line_profile_matches_the_objective_and_the_chord_is_feasible():
    fit = _quadratic_fit(dimension=8)
    direction = torch.randn(8, dtype=torch.float64)
    direction = direction / torch.linalg.vector_norm(direction)
    profile = _line(fit, fit.weights, direction)
    for position in (0.0, 0.4, -0.25):
        direct = float(
            objective_value(
                fit.features,
                fit.labels,
                fit.weights + position * direction,
                fit.identity,
                fit.lam,
            )
        )
        assert abs(profile.value(position) - direct) < 1e-8
    chord = corrected_chord(fit, fit.weights, direction, 0.20)
    assert not chord["outside_ball"]
    bound = 1.20 * fit.objective
    for detail in (chord["low_detail"], chord["high_detail"]):
        assert detail["bracket_width"] < 1e-4
        assert detail["slack"] >= -1e-6
        assert profile.value(detail["position"]) <= bound + 1e-6


def test_quadratic_head_is_exact_and_its_committee_stays_inside():
    generator = torch.Generator().manual_seed(4)
    features = torch.randn(60, 16, generator=generator, dtype=torch.float64)
    identity = torch.zeros(16, 4, dtype=torch.float64)
    for class_index in range(4):
        identity[class_index * 4 : (class_index + 1) * 4, class_index] = 1
    labels = torch.randint(0, 4, (60,), generator=generator)
    fit = fit_quadratic(features, labels, identity)
    assert fit.gradient_norm < 1e-8
    vector = fit.weights.detach().requires_grad_(True)
    quadratic_objective(features, labels, vector, identity, fit.lam).backward()
    assert float(torch.linalg.vector_norm(vector.grad, ord=2)) < 1e-8
    delta = torch.randn(16, dtype=torch.float64)
    shifted = fit.weights + 0.3 * delta
    direct = float(fit.value(shifted))
    excess = float(fit.excess(shifted))
    assert abs(direct - (fit.objective + excess)) < 1e-8
    committee = quadratic_committee(fit, 0.20, 300, np.random.default_rng(1))
    assert bool(torch.all(committee["inside_sublevel"]))
    assert float(committee["quad_form"].max()) <= 2.0 + 1e-5
    assert committee["identity_error"] < 1e-6
    assert abs(float(committee["quad_form"].mean()) - 2.0 * 16 / 18) < 0.08
    factor = quadratic_ellipsoid_axis(fit, 0.20, degrees=5.0)
    covariance = (factor @ factor.T) * (5.0 / 3.0)
    eigenvalues, eigenvectors = torch.linalg.eigh(fit.hessian)
    rotated = eigenvectors.T @ covariance @ eigenvectors
    expected = (2.0 * 0.20 * fit.objective) / (16 + 2) / eigenvalues
    assert torch.allclose(torch.diagonal(rotated), expected, rtol=1e-6, atol=1e-8)
    fast = quadratic_weights(features, labels, identity, fit.lam)
    assert torch.allclose(fast, fit.weights, atol=1e-10)


def test_class_preserving_resample_keeps_singleton_classes():
    labels = np.array([0, 0, 0, 1, 1, 2])
    rng = np.random.default_rng(0)
    for _ in range(40):
        indices = class_preserving_resample(labels, rng)
        assert len(indices) == len(labels) + 3
        assert set(labels[indices].tolist()) == {0, 1, 2}
        assert 5 in set(indices.tolist())


def _small_identity(classes: int = 4, width: int = 4) -> torch.Tensor:
    identity = torch.zeros(classes * width, classes, dtype=torch.float64)
    for class_index in range(classes):
        identity[class_index * width : (class_index + 1) * width, class_index] = 1
    return identity


def test_ordinary_bootstrap_can_omit_a_singleton_class():
    labels = np.array([0, 0, 0, 0, 0, 1])
    rng = np.random.default_rng(1)
    omitted = False
    for _ in range(80):
        sample = ordinary_resample(labels, rng)
        assert sample.shape == (labels.shape[0],)
        omitted = omitted or (1 not in set(labels[sample].tolist()))
    assert omitted


def test_batched_bootstrap_matches_the_row_loop():
    generator = torch.Generator().manual_seed(11)
    features = torch.randn(36, 16, generator=generator, dtype=torch.float64)
    identity = _small_identity()
    labels = torch.randint(0, 4, (36,), generator=generator)
    labels_np = labels.numpy()
    for anchored in (True, False):
        loop_rng = np.random.default_rng(19)
        batch_rng = np.random.default_rng(19)
        members = []
        for _ in range(16):
            sample = class_preserving_resample(labels_np, loop_rng) if anchored else ordinary_resample(labels_np, loop_rng)
            members.append(quadratic_weights(features[sample], labels[sample], identity))
        batched, _seconds = batched_quadratic_bootstrap(
            features, labels, identity, 16, batch_rng, anchored=anchored
        )
        assert torch.allclose(torch.stack(members), batched, atol=1e-8)


def test_dense_quadratic_is_exact_and_its_committee_stays_inside():
    generator = torch.Generator().manual_seed(21)
    features = torch.randn(40, 8, generator=generator, dtype=torch.float64)
    labels = torch.randint(0, 3, (40,), generator=generator)
    fit = fit_dense_quadratic(features, labels, classes=3)
    assert fit.gradient_norm < 1e-8
    assert fit.dimension == 24
    delta = 0.2 * torch.randn(8, 3, dtype=torch.float64)
    shifted = fit.weights + delta
    direct = float(dense_objective(features, labels, shifted, fit.lam))
    assert abs(direct - (fit.objective + float(fit.excess(shifted)))) < 1e-8
    fast = dense_weights(features, labels, classes=3, lam=fit.lam)
    assert torch.allclose(fast, fit.weights, atol=1e-10)
    committee = dense_committee(fit, 0.20, 300, np.random.default_rng(2), identity_members=300)
    assert bool(torch.all(committee["inside_sublevel"]))
    assert float(committee["quad_form"].max()) <= 2.0 + 1e-5
    assert committee["identity_error"] < 1e-6
    assert abs(float(committee["quad_form"].mean()) - 2.0 * 24 / 26) < 0.08


def test_dense_null_space_sits_on_the_ridge_floor():
    generator = torch.Generator().manual_seed(23)
    features = torch.randn(5, 8, generator=generator, dtype=torch.float64)
    labels = torch.tensor([0, 1, 2, 0, 1])
    fit = fit_dense_quadratic(features, labels, classes=3, lam=1e-4)
    assert abs(fit.minimum_eigenvalue - 2e-4) < 1e-8
    floor = int(torch.sum(fit.eigenvalues <= 2e-4 * 1.01))
    assert floor == 3


def test_dense_committee_ranking_repeats_for_the_same_seed():
    generator = torch.Generator().manual_seed(24)
    features = torch.randn(30, 6, generator=generator, dtype=torch.float64)
    labels = torch.randint(0, 3, (30,), generator=generator)
    fit = fit_dense_quadratic(features, labels, classes=3)
    candidates = torch.randn(12, 6, dtype=torch.float64)

    def scores(seed: int) -> np.ndarray:
        from scipy.stats import entropy

        committee = dense_committee(fit, 0.10, 48, np.random.default_rng(seed))
        logits = torch.einsum("np,mpc->mnc", candidates, committee["weights"])
        predictions = logits.argmax(dim=-1).detach().cpu().numpy().T
        counts = np.zeros((12, 3), dtype=np.int32)
        grid = np.broadcast_to(np.arange(12)[:, None], predictions.shape)
        np.add.at(counts, (grid.ravel(), predictions.ravel().astype(int)), 1)
        probabilities = counts / 48
        return entropy(probabilities.T)

    assert np.allclose(scores(7), scores(7))
    assert not np.allclose(scores(7), scores(9))


def test_dense_bootstrap_and_one_step_match_full_refits():
    generator = torch.Generator().manual_seed(22)
    features = torch.randn(28, 6, generator=generator, dtype=torch.float64)
    labels = torch.randint(0, 3, (28,), generator=generator)
    labels_np = labels.numpy()
    loop_rng = np.random.default_rng(5)
    batch_rng = np.random.default_rng(5)
    members = []
    for _ in range(10):
        sample = class_preserving_resample(labels_np, loop_rng)
        members.append(dense_weights(features[sample], labels[sample], classes=3))
    batched, _seconds = batched_dense_bootstrap(features, labels, 3, 10, batch_rng, anchored=True)
    assert torch.allclose(torch.stack(members), batched, atol=1e-8)
    ordinary_loop = np.random.default_rng(6)
    ordinary_batch = np.random.default_rng(6)
    ordinary_members = []
    for _ in range(8):
        sample = ordinary_resample(labels_np, ordinary_loop)
        ordinary_members.append(dense_weights(features[sample], labels[sample], classes=3))
    ordinary, _seconds = batched_dense_bootstrap(
        features, labels, 3, 8, ordinary_batch, anchored=False
    )
    assert torch.allclose(torch.stack(ordinary_members), ordinary, atol=1e-8)
    labeled = features[:20]
    labeled_labels = labels[:20]
    candidates = features[20:]
    candidate_labels = labels[20:]
    updated = one_step_dense_weights(labeled, labeled_labels, candidates, candidate_labels, classes=3)
    for index in range(candidates.shape[0]):
        combined = torch.cat([labeled, candidates[index : index + 1]], dim=0)
        combined_labels = torch.cat([labeled_labels, candidate_labels[index : index + 1]], dim=0)
        expected = dense_weights(combined, combined_labels, classes=3)
        assert torch.allclose(updated[index], expected, atol=1e-8)


def test_threshold_crossings_keep_curves_that_never_arrive():
    from src.utils.quadratic_acquire import first_crossing, horizon_label

    series = [0.40, 0.50, 0.62, 0.59, 0.70]
    assert first_crossing(series, 0.60, origin=40) == 42
    assert first_crossing(series, 0.40, origin=40) == 40
    assert first_crossing(series, 0.71, origin=40) is None
    assert horizon_label(42, horizon=44) == 42
    assert horizon_label(None, horizon=44) == 45
    assert horizon_label(None, horizon=44) > horizon_label(44, horizon=44)


def test_normalized_auc_is_the_trapezoid_mean():
    constant = np.full(161, 0.5)
    assert abs(normalized_auc(constant, 40, 200) - 0.5) < 1e-12
    ramp = np.arange(161, dtype=float)
    assert abs(normalized_auc(ramp, 40, 200) - 80.0) < 1e-12
    assert abs(normalized_auc(ramp, 40, 100) - 30.0) < 1e-12


def test_margin_leverage_and_vectorized_bootstrap_match_their_definitions():
    scores = torch.tensor([[0.9, 0.2, 0.1], [0.4, 0.4, 0.0], [0.3, 0.1, 0.2]], dtype=torch.float64)
    margins = score_margins(scores)
    assert torch.allclose(margins, torch.tensor([0.7, 0.0, 0.1], dtype=torch.float64))
    generator = torch.Generator().manual_seed(30)
    labeled = torch.randn(12, 5, generator=generator, dtype=torch.float64)
    candidates = torch.randn(7, 5, generator=generator, dtype=torch.float64)
    gram = (labeled.T @ labeled) / labeled.shape[0]
    system = gram + 1e-4 * torch.eye(5, dtype=torch.float64)
    inverse = torch.linalg.inv(system)
    manual = torch.einsum("np,pq,nq->n", candidates, inverse, candidates)
    assert torch.allclose(ridge_leverage(candidates, inverse), manual, atol=1e-10)
    labels = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2])
    counts = vectorized_bootstrap_counts(labels.numpy(), 6, np.random.default_rng(4), anchored=True)
    assert np.allclose(counts.sum(axis=1), labels.shape[0] + 3)
    assert np.all(counts[:, labels.numpy() == 0].sum(axis=1) >= 1)
    ordinary = vectorized_bootstrap_counts(
        np.array([0, 1, 1, 1, 1]), 40, np.random.default_rng(5), anchored=False
    )
    assert np.any(ordinary[:, 0] == 0)
    features = torch.randn(12, 5, dtype=torch.float64)
    for row in range(counts.shape[0]):
        indices = np.repeat(np.arange(labels.shape[0]), counts[row].astype(int))
        expected = dense_weights(features[indices], labels[indices], classes=3)
        solved = dense_weights_from_multiplicities(
            features, labels, torch.tensor(counts[row]), classes=3
        )
        assert torch.allclose(solved, expected, atol=1e-8)


def test_rashomon_score_variance_matches_the_uniform_ellipsoid():
    generator = torch.Generator().manual_seed(31)
    features = torch.randn(18, 4, generator=generator, dtype=torch.float64)
    labels = torch.randint(0, 2, (18,), generator=generator)
    fit = fit_dense_quadratic(features, labels, classes=2, lam=1e-3)
    committee = dense_committee(fit, 0.20, 800, np.random.default_rng(3), identity_members=20)
    inverse = torch.linalg.inv(fit.system())
    probes = torch.randn(6, 4, dtype=torch.float64)
    formula = predictive_score_variance(probes, inverse, 0.20, fit.objective, fit.dimension)
    delta = committee["weights"] - fit.weights
    empirical = []
    for class_index in range(2):
        shifts = torch.einsum("mp,np->mn", delta[:, :, class_index], probes)
        empirical.append(shifts.var(dim=0, unbiased=False))
    empirical = torch.stack(empirical).mean(dim=0)
    assert torch.allclose(empirical, formula, rtol=0.2, atol=1e-6)
    eigenvalues, eigenvectors = torch.linalg.eigh(fit.gram)
    pool = torch.cat([features, torch.randn(10, 4, dtype=torch.float64)], dim=0)
    energy = perturbation_energy(eigenvalues, eigenvectors, pool, fit.lam)
    assert abs(energy["quadratic_fraction_labeled_null"] + energy["quadratic_fraction_labeled_identified"] - 1) < 1e-12
    assert energy["euclidean_fraction_labeled_null"] >= energy["quadratic_fraction_labeled_null"] - 1e-8


def test_one_step_update_matches_a_full_refit():
    generator = torch.Generator().manual_seed(13)
    features = torch.randn(24, 16, generator=generator, dtype=torch.float64)
    identity = _small_identity()
    labels = torch.randint(0, 4, (24,), generator=generator)
    labeled = features[:18]
    labeled_labels = labels[:18]
    candidates = features[18:]
    candidate_labels = labels[18:]
    updated = one_step_weights(labeled, labeled_labels, candidates, candidate_labels, identity)
    for index in range(candidates.shape[0]):
        combined = torch.cat([labeled, candidates[index : index + 1]], dim=0)
        combined_labels = torch.cat([labeled_labels, candidate_labels[index : index + 1]], dim=0)
        expected = quadratic_weights(combined, combined_labels, identity)
        assert torch.allclose(updated[index], expected, atol=1e-8)
