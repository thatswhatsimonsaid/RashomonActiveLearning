"""Shared PySORTD fits for Stage 8. Stage 6 query functions are not modified."""

from __future__ import annotations

import numpy as np

from experiments.study3_regression.stage6.breal import (
    choose_optimal,
    objectives_from_predictions,
    optimal_indices,
    signature_count,
)
from experiments.study3_regression.stage6.committee import solve
from experiments.study3_regression.stage6.pilot import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_MAX_TREES,
    LAMBDA,
    RASHOMON_MAX_TREES,
    TIME_LIMIT,
)
from experiments.study3_regression.stage8.compat import patch_binarizer
from experiments.study3_regression.stage8.scores import (
    argmax_score,
    committee_variance,
    integrated_variance_reduction,
    ivr_is_degenerate,
    plugin_sigma2,
    rashomon_weights,
    signature_weights,
)

DEPTH = 2


def ensure_runtime():
    patch_binarizer()


def optimal_excess(binary, responses, labeled, test, target):
    """Excess risk of the tie-broken optimal tree. target is the true mean."""
    committee = solve(
        binary[labeled],
        responses,
        0.0,
        binary[test],
        LAMBDA,
        DEPTH,
        RASHOMON_MAX_TREES,
        TIME_LIMIT,
    )
    if committee.size == 0:
        return None, committee.flags
    objectives, _sse, _sst = objectives_from_predictions(
        committee.train_predictions, responses, committee.n_leaves, LAMBDA
    )
    chosen = choose_optimal(objectives, committee.n_leaves, committee.structures, "deterministic", None)
    prediction = committee.extra_predictions[:, chosen]
    excess = float(np.mean((prediction - np.asarray(target, dtype=float)) ** 2))
    flags = dict(committee.flags)
    flags["n_tied"] = int(optimal_indices(objectives).size)
    return excess, flags


def rashomon_score_bundle(binary, observed, labeled, pool, epsilon):
    """Variance, Gibbs variance, signature variance, and IVR on one Rashomon set."""
    committee = solve(
        binary[labeled],
        observed[labeled],
        float(epsilon),
        binary[pool],
        LAMBDA,
        DEPTH,
        RASHOMON_MAX_TREES,
        TIME_LIMIT,
    )
    flags = dict(committee.flags)
    empty = {
        "flags": flags,
        "size": int(committee.size),
        "sigma2": None,
        "degenerate_sigma": True,
        "scores": {},
    }
    if committee.flags["failed"] or committee.size == 0:
        return empty
    objectives, _sse, sst = objectives_from_predictions(
        committee.train_predictions, observed[labeled], committee.n_leaves, LAMBDA
    )
    uniform, _deg = rashomon_weights(objectives, sst, 0.0)
    gibbs, _deg = rashomon_weights(objectives, sst, 1.0)
    signatures = signature_weights(committee.extra_predictions)
    chosen = choose_optimal(objectives, committee.n_leaves, committee.structures, "deterministic", None)
    sigma2 = plugin_sigma2(observed[labeled], committee.train_predictions[:, chosen])
    degenerate = ivr_is_degenerate(sigma2)
    variance = committee_variance(committee.extra_predictions, uniform)
    if degenerate:
        ivr = variance.copy()
    else:
        ivr = integrated_variance_reduction(committee.extra_predictions, uniform, sigma2)
    return {
        "flags": flags,
        "size": int(committee.size),
        "signatures": signature_count(committee.extra_predictions),
        "sigma2": sigma2,
        "degenerate_sigma": bool(degenerate),
        "scores": {
            "unreal_variance": variance,
            "breal_variance": committee_variance(committee.extra_predictions, gibbs),
            "signature_variance": committee_variance(committee.extra_predictions, signatures),
            "ivr_rashomon": ivr,
        },
        "ivr_equals_variance": bool(np.array_equal(argmax_score(ivr), argmax_score(variance))),
    }


def bootstrap_predictions(binary, observed, labeled, pool, rng, record):
    """Twenty optimal trees on bootstrap draws. Returns pool predictions (n, 20)."""
    chosen_rows = []
    labeled_x = binary[labeled]
    labeled_y = observed[labeled]
    n_rows = labeled_x.shape[0]
    for _draw in range(BOOTSTRAP_DRAWS):
        take = rng.integers(0, n_rows, size=n_rows)
        committee = solve(
            labeled_x[take],
            labeled_y[take],
            0.0,
            binary[pool],
            LAMBDA,
            DEPTH,
            BOOTSTRAP_MAX_TREES,
            TIME_LIMIT,
        )
        record["fits"] += 1
        record["seconds"] += float(committee.flags["seconds"])
        if not committee.flags["exact"]:
            record["approximate"] += 1
        if committee.flags["failed"] or committee.size == 0:
            record["error"] = committee.flags["error"] or "empty bootstrap fit"
            return None
        objectives, _sse, _sst = objectives_from_predictions(
            committee.train_predictions, labeled_y[take], committee.n_leaves, LAMBDA
        )
        if optimal_indices(objectives).size > 1:
            record["ties"] += 1
        chosen = choose_optimal(
            objectives, committee.n_leaves, committee.structures, "uniform", rng
        )
        chosen_rows.append(committee.extra_predictions[:, chosen])
    return np.column_stack(chosen_rows)


def bootstrap_score_bundle(binary, observed, labeled, pool, rng):
    """Variance and IVR on the randomized bootstrap committee.

    sigma^2 is the residual variance of the deterministic optimal tree on the
    original labeled sample, not a bootstrap residual.
    """
    record = {"fits": 0, "seconds": 0.0, "approximate": 0, "ties": 0, "error": None}
    matrix = bootstrap_predictions(binary, observed, labeled, pool, rng, record)
    if matrix is None:
        return {"record": record, "sigma2": None, "degenerate_sigma": True, "scores": {}}
    excess_fit = solve(
        binary[labeled],
        observed[labeled],
        0.0,
        binary[pool[:1]],
        LAMBDA,
        DEPTH,
        RASHOMON_MAX_TREES,
        TIME_LIMIT,
    )
    record["fits"] += 1
    record["seconds"] += float(excess_fit.flags["seconds"])
    if excess_fit.size == 0:
        sigma2 = None
        degenerate = True
        variance = matrix.var(axis=1)
        ivr = variance.copy()
    else:
        objectives, _sse, _sst = objectives_from_predictions(
            excess_fit.train_predictions, observed[labeled], excess_fit.n_leaves, LAMBDA
        )
        chosen = choose_optimal(
            objectives, excess_fit.n_leaves, excess_fit.structures, "deterministic", None
        )
        sigma2 = plugin_sigma2(observed[labeled], excess_fit.train_predictions[:, chosen])
        degenerate = ivr_is_degenerate(sigma2)
        weights = np.full(matrix.shape[1], 1.0 / matrix.shape[1])
        variance = committee_variance(matrix, weights)
        ivr = variance.copy() if degenerate else integrated_variance_reduction(matrix, weights, sigma2)
    return {
        "record": record,
        "sigma2": sigma2,
        "degenerate_sigma": bool(degenerate),
        "scores": {"bootstrap_variance": variance, "ivr_bootstrap": ivr},
        "ivr_equals_variance": bool(np.array_equal(argmax_score(ivr), argmax_score(variance))),
    }
