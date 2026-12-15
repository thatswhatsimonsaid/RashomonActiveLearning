"""Geometry checks for the expanded acquisition rules. No test labels are read."""

import numpy as np
from scipy.stats import chi2

from experiments.continuous_unreal.realpic_expansion_plan import (
    AL_SEEDS,
    FINAL_LABELS,
    REPLICATES,
    assert_expansion_path,
    expansion_seed_decision,
)
from src.utils.realpic_geometry import (
    bald_scores,
    breal_alpha,
    breal_squared_radius,
    effective_committee_size,
    gaussian_matched_coordinates,
    kcenter_scores,
    log_rashomon_volume,
    pairwise_hamming,
    prediction_signature_counts,
    softmax_probabilities,
    uniform_squared_radius,
    update_kcenter,
)


def test_uniform_radius_has_the_known_mean():
    dimension = 20
    draws = uniform_squared_radius(dimension, 200_000, np.random.default_rng(0))
    assert abs(draws.mean() - 2.0 * dimension / (dimension + 2.0)) < 0.01
    assert draws.max() <= 2.0


def test_gaussian_matches_the_uniform_covariance():
    dimension = 6
    count = 400_000
    draws = gaussian_matched_coordinates(dimension, count, np.random.default_rng(1))
    covariance = np.cov(draws, rowvar=False)
    target = 2.0 / (dimension + 2.0)
    assert abs(np.trace(covariance) / dimension - target) < 0.002
    off = covariance.copy()
    np.fill_diagonal(off, 0.0)
    assert np.max(np.abs(off)) < 0.01


def test_breal_radius_is_truncated_and_sits_at_the_prespecified_mode():
    dimension = 40
    alpha = breal_alpha(dimension, mode_squared_radius=1.0)
    assert abs(alpha - (dimension - 1)) < 1e-12
    draws = breal_squared_radius(dimension, 20_000, np.random.default_rng(2), alpha)
    assert draws.max() <= 2.0 + 1e-8
    # The radial mode is at 1. The mean of the nearly untruncated Gaussian is d/(d-1).
    assert abs(draws.mean() - dimension / (dimension - 1.0)) < 0.02


def test_breal_temperature_depends_on_dimension_and_stays_inside_the_ball():
    previous = None
    for dimension in (160, 1600):
        alpha = breal_alpha(dimension)
        assert alpha == dimension - 1
        assert previous is None or alpha != previous
        previous = alpha
        draws = breal_squared_radius(dimension, 4_000, np.random.default_rng(dimension))
        assert draws.max() <= 2.0 + 1e-8
        assert abs(draws.mean() - dimension / (dimension - 1.0)) < 0.02


def test_breal_inverse_cdf_matches_a_chi_square_truncated_by_rejection():
    dimension = 8
    alpha = 1.0
    rng = np.random.default_rng(3)
    exact = breal_squared_radius(dimension, 50_000, rng, alpha)
    rejected = []
    generator = np.random.default_rng(4)
    while len(rejected) < 50_000:
        draw = chi2.rvs(dimension, size=1000, random_state=generator) / alpha
        rejected.extend(draw[draw <= 2.0].tolist())
    rejected = np.asarray(rejected[:50_000])
    assert abs(np.quantile(exact, 0.9) - np.quantile(rejected, 0.9)) < 0.05


def test_log_volume_of_a_disk():
    # δᵀ I δ ≤ 2 is a disk of radius sqrt(2), area 2π.
    volume = np.exp(log_rashomon_volume(0.0, 2))
    assert abs(volume - 2.0 * np.pi) < 1e-9


def test_softmax_and_bald_reduce_to_known_binary_values():
    scores = np.array([[0.0, 0.0], [2.0, 0.0]])
    probabilities = softmax_probabilities(scores, temperature=1.0)
    assert abs(probabilities[0, 0] - 0.5) < 1e-12
    members = np.stack([probabilities, probabilities], axis=1)
    scores_bald = bald_scores(members)
    assert abs(scores_bald[0] - 0.0) < 1e-12


def test_kcenter_selects_the_farthest_point():
    features = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0], [1.0, 0.1]])
    distances = kcenter_scores(features, np.array([0, 1]))
    assert int(np.argmax(distances)) == 2
    assert distances[0] == 0.0


def test_incremental_kcenter_matches_the_full_minimum():
    features = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0], [1.0, 0.2], [3.0, 4.0]])
    running = kcenter_scores(features, np.array([0]))
    running = update_kcenter(running, features, 1)
    running = update_kcenter(running, features, 4)
    full = kcenter_scores(features, np.array([0, 1, 4]))
    assert np.allclose(running, full)


def test_seed_count_stays_at_ten_representations_and_ten_seeds():
    from experiments.continuous_unreal.realpic_expansion_plan import (
        HORIZON_SENTINEL,
        NEW_METHODS,
        launched_methods,
        new_method_contrasts,
    )

    decision = expansion_seed_decision()
    assert (REPLICATES, AL_SEEDS, FINAL_LABELS) == (10, 10, 500)
    assert decision["chosen_seeds"] == 10
    assert decision["rejected_seeds"] == 25
    assert len(launched_methods()) == 14
    assert "gaussian_head_bald" in NEW_METHODS and "rashomon_bald" in NEW_METHODS
    assert len(new_method_contrasts()) == 10
    assert HORIZON_SENTINEL == 501
    try:
        assert_expansion_path("/tmp/results/quadratic_replication/cifar10/seed.json")
    except RuntimeError:
        return
    raise AssertionError("locked directory was accepted")


def test_pairwise_hamming_is_the_fraction_of_disagreements():
    labels = np.array([[0, 0, 1], [0, 1, 1], [1, 1, 1]])
    distance = pairwise_hamming(labels, np.array([0, 1, 2]))
    # pairs (0,1), (0,2), (1,2) disagree on 1/3, 2/3, and 1/3 of the columns
    assert abs(distance - (1.0 / 3.0 + 2.0 / 3.0 + 1.0 / 3.0) / 3.0) < 1e-12


def test_signature_entropy_counts_duplicates_once():
    labels = np.array([[0, 1], [0, 1], [1, 0]])
    counts = prediction_signature_counts(labels)
    assert sorted(counts.tolist()) == [1.0, 2.0]
    size = effective_committee_size(counts)
    assert 1.0 < size < 3.0
