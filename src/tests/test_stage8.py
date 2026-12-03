"""Stage 8 acquisition algebra. These tests do not read a learning curve."""

import numpy as np

from experiments.study3_regression.stage8.scores import (
    argmax_score,
    committee_variance,
    integrated_variance_reduction,
    ivr_is_degenerate,
    plugin_sigma2,
    signature_weights,
)


def test_signature_weights_collapse_duplicates():
    predictions = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 2.0],
        ]
    )
    weights = signature_weights(predictions)
    assert weights.shape == (3,)
    assert np.isclose(weights.sum(), 1.0)
    assert np.allclose(weights[:2], 0.25)
    assert np.isclose(weights[2], 0.5)


def test_plugin_sigma_uses_labeled_residuals_only():
    sigma = plugin_sigma2([0.0, 2.0], [0.0, 0.0])
    assert np.isclose(sigma, 2.0)
    assert ivr_is_degenerate(0.0)
    assert not ivr_is_degenerate(0.2)


def test_rank_one_ivr_selects_the_same_point_as_variance():
    # Two equally weighted models make K rank one, so A is increasing in K(x, x).
    predictions = np.array(
        [
            [0.0, 4.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ]
    )
    weights = np.array([0.5, 0.5])
    variance = committee_variance(predictions, weights)
    ivr = integrated_variance_reduction(predictions, weights, sigma2=1.0)
    assert argmax_score(variance) == argmax_score(ivr) == 0
    assert variance[0] > variance[1]


def test_higher_rank_ivr_can_prefer_the_shared_direction():
    # One spike and eight copies of a shared disagreement. Variance picks the
    # spike. With sigma^2 = 0 the integrated score prefers a shared point.
    spike = np.array([3.0, 0.0, 0.0])
    shared = np.array([1.0, -1.0, 0.0])
    predictions = np.vstack([spike, np.repeat(shared.reshape(1, -1), 8, axis=0)])
    weights = np.full(3, 1.0 / 3.0)
    variance = committee_variance(predictions, weights)
    ivr = integrated_variance_reduction(predictions, weights, sigma2=0.0)
    assert argmax_score(variance) == 0
    assert argmax_score(ivr) != 0
    assert ivr[1] > ivr[0]


def test_ivr_matches_the_explicit_covariance_sum():
    predictions = np.array(
        [
            [0.0, 2.0],
            [1.0, 1.0],
            [0.0, 0.0],
        ]
    )
    weights = np.array([0.25, 0.75])
    mean = predictions @ weights
    centered = predictions - mean.reshape(-1, 1)
    covariance = (centered * weights.reshape(1, -1)) @ centered.T
    sigma2 = 0.3
    manual = np.array(
        [
            np.mean(covariance[index] ** 2) / (covariance[index, index] + sigma2)
            for index in range(3)
        ]
    )
    got = integrated_variance_reduction(predictions, weights, sigma2)
    assert np.allclose(got, manual)


def test_pool_scores_do_not_read_test_labels():
    from experiments.study3_regression.stage8.data import draw_dataset
    from experiments.study3_regression.stage8.fits import rashomon_score_bundle
    from experiments.study3_regression.stage8.protocol import DIAGNOSTIC_POOL, DIAGNOSTIC_TEST
    from experiments.study3_regression.stage6.pilot import N0

    data = draw_dataset("gaussian_noise", [81542, 1, 0, 0], DIAGNOSTIC_POOL, DIAGNOSTIC_TEST)
    labeled = list(range(N0))
    pool = list(range(N0, N0 + DIAGNOSTIC_POOL))
    first = rashomon_score_bundle(data["binary"], data["observed"], labeled, pool, 0.5)
    data["observed"][N0 + DIAGNOSTIC_POOL :] += 50.0
    data["mean"][N0 + DIAGNOSTIC_POOL :] += 50.0
    second = rashomon_score_bundle(data["binary"], data["observed"], labeled, pool, 0.5)
    for name in first["scores"]:
        assert np.allclose(first["scores"][name], second["scores"][name])


def test_zero_local_variance_scores_zero():
    predictions = np.array([[1.0, 1.0], [0.0, 2.0]])
    weights = np.array([0.5, 0.5])
    ivr = integrated_variance_reduction(predictions, weights, sigma2=1.0)
    assert ivr[0] == 0.0
    assert ivr[1] > 0.0
