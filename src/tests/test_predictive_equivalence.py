"""Checks for predictive-cluster weights. These tests do not read experiment outputs."""

import inspect

import numpy as np
import pytest
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import entropy

from src.utils.predictive_equivalence import (
    allowed_disagreements,
    cluster_labels,
    cluster_weight_total_variation,
    cluster_weights,
    compare_scores,
    copy_generator,
    finite_pair_disagreement,
    independent_disagreement,
    redundancy_summary,
    score_weighting,
    uniform_weights,
    unique_signatures,
    vote_entropy,
    vote_probabilities,
)


def test_total_variation_matches_the_cluster_mass_formula():
    labels = np.array([0] * 80 + [1] * 15 + [2] * 5)
    frequency = np.array([80, 15, 5], dtype=float) / 100.0
    expected = 0.5 * np.abs(frequency - (1.0 / 3.0)).sum()
    assert cluster_weight_total_variation(labels) == pytest.approx(expected)
    assert cluster_weight_total_variation(np.zeros(8, dtype=int)) == pytest.approx(0.0)
    assert cluster_weight_total_variation(np.arange(6)) == pytest.approx(0.0)
    assert cluster_weight_total_variation(np.array([0, 0, 1, 1, 2, 2])) == pytest.approx(0.0)


def test_copy_generator_does_not_move_the_source():
    source = np.random.default_rng(7)
    fork = copy_generator(source)
    assert int(fork.integers(0, 1000)) == int(np.random.default_rng(7).integers(0, 1000))
    assert int(source.integers(0, 1000)) == int(np.random.default_rng(7).integers(0, 1000))


def test_weights_are_nonnegative_and_sum_to_one():
    labels = np.array([0, 0, 0, 1, 2, 2])
    weights = cluster_weights(labels)
    assert np.all(weights >= 0)
    assert weights.sum() == pytest.approx(1.0)


def test_every_cluster_has_equal_total_weight_and_members_share_it():
    labels = np.array([0, 0, 0, 1, 2, 2])
    weights = cluster_weights(labels)
    assert weights[:3].sum() == pytest.approx(1.0 / 3.0)
    assert weights[3] == pytest.approx(1.0 / 3.0)
    assert weights[4:].sum() == pytest.approx(1.0 / 3.0)
    assert np.allclose(weights[:3], weights[0])
    assert weights[4] == pytest.approx(weights[5])


def test_singletons_match_uniform_vote_entropy():
    predictions = np.array(
        [
            [0, 1, 2],
            [0, 1, 0],
            [1, 1, 2],
            [0, 2, 2],
        ]
    )
    labels = cluster_labels(predictions, delta=0.0)
    weighted = score_weighting(predictions, cluster_weights(labels), n_classes=3)
    uniform = score_weighting(predictions, uniform_weights(predictions.shape[0]), n_classes=3)
    assert np.allclose(weighted["scores"], uniform["scores"])


def test_delta_zero_is_exact_deduplication():
    predictions = np.array(
        [
            [0, 0, 1, 1],
            [0, 0, 1, 1],
            [1, 0, 1, 0],
            [0, 1, 1, 1],
            [1, 0, 1, 0],
        ]
    )
    labels = cluster_labels(predictions, delta=0.0)
    inverse, _signatures, _counts = unique_signatures(predictions)
    assert np.array_equal(labels[0], labels[1])
    assert np.array_equal(labels[2], labels[4])
    assert len(np.unique(labels)) == 3
    assert len(np.unique(inverse)) == 3
    # Equal cluster weight gives the same class shares as one copy of each signature.
    weighted = vote_probabilities(predictions, cluster_weights(labels), n_classes=2)
    representatives = vote_probabilities(predictions[[0, 2, 3]], uniform_weights(3), n_classes=2)
    assert np.allclose(weighted, representatives)


def test_identical_signatures_have_zero_entropy_on_the_reference_set():
    predictions = np.tile(np.array([[0, 1, 2, 1, 0]]), (12, 1))
    scored = score_weighting(predictions, uniform_weights(12), n_classes=3)
    assert scored["mean_entropy"] == pytest.approx(0.0)
    assert np.max(scored["scores"]) == pytest.approx(0.0)
    labels = cluster_labels(predictions, delta=0.05)
    clustered = score_weighting(predictions, cluster_weights(labels), n_classes=3)
    assert clustered["mean_entropy"] == pytest.approx(0.0)


def test_vote_probabilities_sum_to_one():
    predictions = np.array([[0, 1], [1, 1], [2, 0], [0, 1]])
    probabilities = vote_probabilities(predictions, uniform_weights(4), n_classes=3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_complete_linkage_respects_the_diameter():
    width = 200
    delta = 0.02
    assert allowed_disagreements(delta, width) == 4
    origin = np.zeros(width, dtype=int)
    within = origin.copy()
    within[:4] = 1
    beyond = origin.copy()
    beyond[:5] = 1
    within_labels = cluster_labels(np.vstack([origin, within]), delta=delta)
    beyond_labels = cluster_labels(np.vstack([origin, beyond]), delta=delta)
    assert within_labels[0] == within_labels[1]
    assert beyond_labels[0] != beyond_labels[1]
    # An earlier merge can keep a nearby signature out of a cluster. The
    # diameter promise is about pairs that did end up together.
    near = origin.copy()
    near[10:11] = 1
    chained = np.vstack([origin, within, near, beyond])
    chained_labels = cluster_labels(chained, delta=delta)
    for cluster in np.unique(chained_labels):
        rows = chained[chained_labels == cluster]
        if rows.shape[0] == 1:
            continue
        distance = pdist(rows.astype(np.float64), metric="hamming")
        assert np.max(distance) <= delta + 1e-12


def test_clustering_is_reproducible_and_deduplication_ignores_duplicate_copies():
    base = np.array(
        [
            [0, 0, 0, 1],
            [0, 0, 1, 1],
            [1, 1, 1, 0],
        ]
    )
    duplicated = np.vstack([base, base[0], base[0], base[1]])
    assert np.array_equal(cluster_labels(base, 0.0), cluster_labels(base, 0.0))
    assert np.array_equal(cluster_labels(duplicated, 0.05), cluster_labels(duplicated, 0.05))
    base_votes = vote_probabilities(base, cluster_weights(cluster_labels(base, 0.0)), n_classes=2)
    copied_votes = vote_probabilities(
        duplicated, cluster_weights(cluster_labels(duplicated, 0.0)), n_classes=2
    )
    assert np.allclose(base_votes, copied_votes)


def test_duplicating_a_signature_changes_a_mixed_cluster_vote():
    width = 100
    left = np.zeros(width, dtype=int)
    right = left.copy()
    right[:2] = 1
    far = np.ones(width, dtype=int)
    original = np.vstack([left, right, far])
    labels = cluster_labels(original, delta=0.02)
    assert labels[0] == labels[1]
    assert labels[2] != labels[0]
    # The two near signatures disagree on the first coordinate. Extra copies of
    # the left signature pull the within-cluster vote toward class 0.
    original_vote = vote_probabilities(original, cluster_weights(labels), n_classes=2)[0, 0]
    duplicated = np.vstack([original, np.repeat(left[None, :], 9, axis=0)])
    duplicated_labels = cluster_labels(duplicated, delta=0.02)
    duplicated_vote = vote_probabilities(duplicated, cluster_weights(duplicated_labels), n_classes=2)[0, 0]
    assert duplicated_vote > original_vote


def test_uniform_entropy_matches_the_vote_count_formula():
    predictions = np.array(
        [
            [0, 1, 0],
            [0, 1, 1],
            [1, 1, 0],
            [0, 2, 0],
        ]
    )
    probabilities = vote_probabilities(predictions, uniform_weights(4), n_classes=3)
    counts = np.zeros_like(probabilities)
    for member in predictions:
        for candidate, label in enumerate(member):
            counts[candidate, label] += 1
    counts /= 4
    assert np.allclose(probabilities, counts)
    assert np.allclose(vote_entropy(probabilities), entropy(counts.T))
    pair = finite_pair_disagreement(predictions)
    drawn = independent_disagreement(probabilities)
    assert pair.shape == drawn.shape
    assert not np.allclose(pair, drawn)


def test_clustering_api_does_not_accept_labels_or_a_test_split():
    signature = inspect.signature(cluster_labels)
    assert list(signature.parameters) == ["predictions", "delta"]
    score_signature = inspect.signature(score_weighting)
    assert "labels" not in score_signature.parameters
    assert "test" not in score_signature.parameters


def test_compare_scores_detects_a_changed_query_and_a_tie():
    baseline = np.array([0.1, 0.4, 0.4, 0.2])
    same = baseline.copy()
    shifted = np.array([0.5, 0.4, 0.4, 0.2])
    unchanged = compare_scores(baseline, same)
    changed = compare_scores(baseline, shifted)
    assert unchanged["query_set_changed"] is False
    assert changed["query_set_changed"] is True
    assert score_weighting(np.array([[0, 0], [1, 0]]), uniform_weights(2), n_classes=2)["tie_count"] >= 1


def test_unique_first_matches_complete_linkage_when_distances_have_no_ties():
    predictions = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [1, 1, 1, 0, 0],
        ]
    )
    canonical = cluster_labels(predictions, delta=0.2)
    condensed = np.rint(pdist(predictions.astype(np.float64), metric="hamming") * 5)
    raw = fcluster(linkage(condensed, method="complete"), t=1, criterion="distance")
    # Both partitions put the two identical rows together and apart from the far row.
    assert canonical[0] == canonical[1]
    assert raw[0] == raw[1]
    assert canonical[0] != canonical[3]
    assert raw[0] != raw[3]


def test_redundancy_summary_counts_duplicate_pairs_as_zero_distance():
    predictions = np.array([[0, 0, 1], [0, 0, 1], [1, 1, 0]])
    summary = redundancy_summary(predictions, deltas=(0.0, 0.5))
    assert summary["members"] == 3
    assert summary["unique_signatures"] == 2
    assert summary["unique_ratio"] == pytest.approx(2 / 3)
    assert summary["effective_signatures"] == pytest.approx(1.0 / ((2 / 3) ** 2 + (1 / 3) ** 2))
    separated = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0]])
    separated_summary = redundancy_summary(separated, deltas=(0.0,))
    assert separated_summary["pairwise_hamming_quantiles"]["0.00"] == pytest.approx(0.25)
    assert summary["clusters"]["0.000"]["clusters"] == 2
    assert summary["clusters"]["0.500"]["max_within_cluster_hamming"] <= 0.5
