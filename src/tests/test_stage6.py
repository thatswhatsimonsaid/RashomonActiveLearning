"""Stage 6 checks for normalized BREAL. The pilot itself is not run here."""

import numpy as np

from experiments.study3_regression.stage2.objective import penalized_objective
from experiments.study3_regression.stage6.breal import (
    acquire,
    choose_optimal,
    effective_committee_size,
    gibbs_weights,
    normalized_objectives,
    objectives_from_predictions,
    total_sum_of_squares,
    weighted_prediction_variance,
)
from experiments.study3_regression.stage6.committee import (
    column_layout,
    fixed_thresholds,
    solve,
    transform,
)


def test_beta_zero_is_uniform_and_weights_sum_to_one():
    normalized = np.array([0.2, 1.5, 4.0])
    for beta in (0.0, 1.0, 10.0, 50.0):
        weights = gibbs_weights(normalized, beta)
        assert np.isclose(weights.sum(), 1.0)
        assert np.all(weights >= 0.0)
    assert np.allclose(gibbs_weights(normalized, 0.0), np.full(3, 1.0 / 3.0))
    concentrated = gibbs_weights(np.array([0.0, 100.0]), 50.0)
    assert concentrated[0] > 1.0 - 1e-8
    assert np.isclose(concentrated.sum(), 1.0)


def test_weighted_variance_matches_a_hand_calculation():
    predictions = np.array([[0.0, 2.0], [0.0, 2.0]])
    weights = np.array([0.25, 0.75])
    # mean 1.5; 0.25 * 2.25 + 0.75 * 0.25 = 0.75
    assert np.allclose(weighted_prediction_variance(predictions, weights), [0.75, 0.75])
    assert acquire([0.1, 0.4, 0.4]) == 1
    assert np.isclose(effective_committee_size(np.array([0.5, 0.5])), 2.0)


def test_normalized_objective_matches_the_verified_formula_and_not_the_per_row_loss():
    values = [1.0, 1.0, 1.0, 5.0]
    objective, sse, sst, leaves = penalized_objective([[1, 1, 1, 1]], values, 0.01)
    assert leaves == 1
    predictions = np.full((4, 1), 2.0)
    reconstructed, reconstructed_sse, reconstructed_sst = objectives_from_predictions(
        predictions, values, [1], 0.01
    )
    assert np.isclose(reconstructed_sst, sst)
    assert np.isclose(reconstructed_sse[0], sse)
    assert np.isclose(reconstructed[0], objective)
    normalized, degenerate = normalized_objectives(reconstructed, reconstructed_sst)
    assert not degenerate
    assert np.isclose(normalized[0], 1.01)
    per_row = reconstructed / 4.0
    assert not np.allclose(normalized, per_row)


def test_affine_invariance_given_fixed_structures():
    y = np.array([0.0, 0.0, 1.0, 3.0])
    train = np.array(
        [
            [0.0, 1.0],
            [0.0, 1.0],
            [0.0, 2.0],
            [0.0, 2.0],
        ]
    )
    pool = np.array(
        [
            [0.0, 1.0],
            [0.0, 2.0],
            [2.0, 2.0],
        ]
    )
    leaves = [1, 2]

    def snapshot(response, train_predictions, pool_predictions):
        objectives, _sse, sst = objectives_from_predictions(train_predictions, response, leaves, 0.05)
        normalized, degenerate = normalized_objectives(objectives, sst)
        assert not degenerate
        weights = gibbs_weights(normalized, 10.0, degenerate=False)
        query = acquire(weighted_prediction_variance(pool_predictions, weights))
        return normalized, weights, query

    left, weights, query = snapshot(y, train, pool)
    scale, shift = 3.0, 7.0
    right, weights_scaled, query_scaled = snapshot(
        scale * y + shift, scale * train + shift, scale * pool + shift
    )
    assert np.allclose(left, right)
    assert np.allclose(weights, weights_scaled)
    assert query == query_scaled


def test_zero_sst_is_uniform_and_marked_degenerate():
    y = np.array([2.0, 2.0, 2.0, 2.0])
    assert total_sum_of_squares(y) == 0.0
    predictions = np.full((4, 3), 2.0)
    objectives, _sse, sst = objectives_from_predictions(predictions, y, [1, 2, 3], 0.01)
    assert np.allclose(objectives, 0.0)
    normalized, degenerate = normalized_objectives(objectives, sst)
    assert degenerate
    weights = gibbs_weights(normalized, 50.0, degenerate=True)
    assert np.allclose(weights, np.full(3, 1.0 / 3.0))


def test_deterministic_and_uniform_optimal_selection():
    objectives = np.array([1.0, 0.5, 0.5, 0.5])
    leaves = np.array([1, 3, 2, 2])
    structures = ["b", "c", "a", "b"]
    chosen = choose_optimal(objectives, leaves, structures, "deterministic", None)
    # Tied at 0.5. Fewest leaves is index 2 (2 leaves, structure a) over index 3.
    assert chosen == 2
    rng = np.random.default_rng(0)
    counts = np.zeros(4)
    for _ in range(6000):
        counts[choose_optimal(objectives, leaves, structures, "uniform", rng)] += 1
    assert counts[0] == 0
    assert counts[1] > 1500
    assert counts[2] > 1500
    assert counts[3] > 1500


def test_thresholds_are_fixed_before_the_test_features_are_seen():
    initial = np.full((5, 1), -1.0)
    pool = np.full((5, 1), 1.0)
    cuts = fixed_thresholds(initial, pool, (0.5,))
    assert cuts == [[0.0]]
    layout = column_layout(np.vstack([initial, pool]), cuts)
    transformed, names = transform(np.array([[100.0], [-2.0]]), layout)
    assert names == ["x0>0"]
    assert transformed[0, 0] == 1.0
    assert transformed[1, 0] == 0.0
    contaminated = fixed_thresholds(np.vstack([initial, np.full((5, 1), 100.0)]), pool, (0.5,))
    assert contaminated != cuts
    binary = fixed_thresholds(np.zeros((4, 1)), np.ones((4, 1)), (0.5,))
    assert binary == [[]]


def _structures(x, y):
    committee = solve(x, y, 1.0, x, 0.01, 2, 200, 5.0)
    assert committee.flags["exact"]
    return committee


def test_solver_affine_invariance_when_the_eligible_set_is_unchanged():
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(30, 2))
    cuts = fixed_thresholds(raw[:20], raw[20:], (0.5,))
    binary, _names = transform(raw, column_layout(raw, cuts))
    y = np.where((raw[:, 0] > 0.0) & (raw[:, 1] > 0.0), 1.0, -1.0)
    y = y + 0.3 * rng.normal(size=30)

    def snapshot(response):
        committee = solve(binary[:20], response[:20], 1.0, binary[20:], 0.01, 2, 500, 5.0)
        assert committee.flags["exact"], committee.flags
        objectives, _sse, sst = objectives_from_predictions(
            committee.train_predictions, response[:20], committee.n_leaves, 0.01
        )
        normalized, degenerate = normalized_objectives(objectives, sst)
        assert not degenerate
        weights = gibbs_weights(normalized, 10.0)
        query = acquire(weighted_prediction_variance(committee.extra_predictions, weights))
        return sorted(committee.structures), np.sort(normalized), query

    structures, normalized, query = snapshot(y)
    scaled_structures, scaled_normalized, scaled_query = snapshot(3.0 * y + 7.0)
    assert structures == scaled_structures
    assert np.allclose(normalized, scaled_normalized, atol=1e-8)
    assert query == scaled_query


def test_solver_threshold_can_change_the_eligible_set():
    """An absolute trivial-split threshold is not affine invariant.

    The invariance claim is withheld whenever the eligible structures change.
    This test fails closed: it requires the change to be visible.
    """
    features = np.column_stack(
        [np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=float), np.zeros(10)]
    )
    tiny = np.array([0, 0, 0, 0, 0, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5], dtype=float)
    small = _structures(features, tiny)
    large = _structures(features, tiny * 1e5)
    assert small.structures != large.structures
    # The eligible sets differ, so the query is not claimed to be invariant.
