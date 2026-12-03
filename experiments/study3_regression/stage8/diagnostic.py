"""One-step oracle diagnostic.

Every score is computed from the labeled sample and the pool features.
The true mean and fresh response noise are used only after the scores exist,
to measure the excess risk of the refit optimal tree.

A query is informative when its realized risk reduction is at least the 75th
percentile of the pool. That cutoff is an evaluation rule, not an acquisition rule.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor

from experiments.study3_regression.stage6.pilot import N0, RF_TREES
from experiments.study3_regression.stage8.data import DGPS, draw_dataset, split_indices
from experiments.study3_regression.stage8.fits import (
    bootstrap_score_bundle,
    ensure_runtime,
    optimal_excess,
    rashomon_score_bundle,
)
from experiments.study3_regression.stage8.protocol import (
    BREAL_BETA,
    DIAGNOSTIC_NOISE_DRAWS,
    DIAGNOSTIC_POOL,
    DIAGNOSTIC_REPS,
    DIAGNOSTIC_TEST,
    PRIMARY_EPSILON,
    SEED_DIAGNOSTIC,
)
from experiments.study3_regression.stage8.scores import argmax_score

# β is recorded so a reader can see that the diagnostic uses the frozen value.
_ = BREAL_BETA


def _spearman(score, reduction):
    left = np.asarray(score, dtype=float)
    right = np.asarray(reduction, dtype=float)
    if left.size < 3 or np.std(left) == 0 or np.std(right) == 0:
        return None
    value = spearmanr(left, right).correlation
    if value is None or not np.isfinite(value):
        return None
    return float(value)


def _metrics(score, realized_excess, expected_excess, initial):
    selected = argmax_score(score)
    realized_reduction = initial - realized_excess
    expected_reduction = initial - expected_excess
    best_realized = int(np.argmin(realized_excess))
    best_expected = int(np.argmin(expected_excess))
    cutoff = float(np.quantile(realized_reduction, 0.75))
    informative = bool(realized_reduction[selected] >= cutoff - 1e-12)
    return {
        "selected": int(selected),
        "oracle_realized": best_realized,
        "oracle_expected": best_expected,
        "spearman_realized": _spearman(score, realized_reduction),
        "spearman_expected": _spearman(score, expected_reduction),
        "regret_realized": float(realized_excess[selected] - realized_excess[best_realized]),
        "regret_expected": float(expected_excess[selected] - expected_excess[best_expected]),
        "informative": informative,
        "top1_realized": bool(realized_excess[selected] <= realized_excess[best_realized] + 1e-12),
        "reduction_realized": float(realized_reduction[selected]),
        "reduction_expected": float(expected_reduction[selected]),
        "best_reduction_realized": float(realized_reduction[best_realized]),
    }


def _oracle_curves(data, labeled, pool, test, rng):
    """Refit the optimal tree after each candidate, once for the realized label
    and once averaged over fresh noise at the true mean.
    """
    binary = data["binary"]
    observed = data["observed"]
    mean = data["mean"]
    scale = data["scale"]
    base_y = observed[labeled]
    initial, initial_flags = optimal_excess(binary, base_y, labeled, test, mean[test])
    if initial is None:
        return None
    realized = np.empty(len(pool), dtype=float)
    expected = np.empty(len(pool), dtype=float)
    inexact = 0
    fits = 1
    for index, row in enumerate(pool):
        labeled_plus = labeled + [row]
        realized_y = np.concatenate([base_y, [observed[row]]])
        excess, flags = optimal_excess(binary, realized_y, labeled_plus, test, mean[test])
        fits += 1
        if excess is None:
            return None
        if not flags.get("exact", False):
            inexact += 1
        realized[index] = excess
        draws = []
        n_draws = 1 if float(scale[row]) == 0.0 else DIAGNOSTIC_NOISE_DRAWS
        for _draw in range(n_draws):
            noisy = float(mean[row] + scale[row] * rng.normal())
            draw_y = np.concatenate([base_y, [noisy]])
            draw_excess, draw_flags = optimal_excess(
                binary, draw_y, labeled_plus, test, mean[test]
            )
            fits += 1
            if draw_excess is None:
                return None
            if not draw_flags.get("exact", False):
                inexact += 1
            draws.append(draw_excess)
        expected[index] = float(np.mean(draws))
    return {
        "initial": float(initial),
        "initial_exact": bool(initial_flags.get("exact", False)),
        "realized": realized,
        "expected": expected,
        "fits": fits,
        "inexact": inexact,
    }


def _rf_variance(binary, observed, labeled, pool, rng):
    forest = RandomForestRegressor(
        n_estimators=RF_TREES,
        max_features="sqrt",
        bootstrap=True,
        random_state=int(rng.integers(0, 2**31 - 1)),
        n_jobs=1,
    )
    forest.fit(binary[labeled], observed[labeled])
    matrix = np.column_stack([tree.predict(binary[pool]) for tree in forest.estimators_])
    return matrix.var(axis=1)


def run_diagnostic_rep(task):
    ensure_runtime()
    name = DGPS[task["dgp_index"]]["name"]
    rep = int(task["rep"])
    try:
        data = draw_dataset(
            name,
            [SEED_DIAGNOSTIC, task["dgp_index"], rep, 0],
            DIAGNOSTIC_POOL,
            DIAGNOSTIC_TEST,
        )
        labeled, pool, test = split_indices(DIAGNOSTIC_POOL, DIAGNOSTIC_TEST)
        started = time.perf_counter()
        rashomon = rashomon_score_bundle(
            data["binary"], data["observed"], labeled, pool, PRIMARY_EPSILON
        )
        boot_rng = np.random.default_rng(
            np.random.SeedSequence([SEED_DIAGNOSTIC, task["dgp_index"], rep, 1])
        )
        bootstrap = bootstrap_score_bundle(
            data["binary"], data["observed"], labeled, pool, boot_rng
        )
        rf_rng = np.random.default_rng(
            np.random.SeedSequence([SEED_DIAGNOSTIC, task["dgp_index"], rep, 2])
        )
        rf = _rf_variance(data["binary"], data["observed"], labeled, pool, rf_rng)
        score_seconds = time.perf_counter() - started
        oracle_rng = np.random.default_rng(
            np.random.SeedSequence([SEED_DIAGNOSTIC, task["dgp_index"], rep, 3])
        )
        oracle_started = time.perf_counter()
        oracle = _oracle_curves(data, labeled, pool, test, oracle_rng)
        oracle_seconds = time.perf_counter() - oracle_started
        if oracle is None or not rashomon["scores"] or not bootstrap["scores"]:
            return {
                "dgp": name,
                "rep": rep,
                "failed": True,
                "error": "empty committee or predictor",
            }
        scores = dict(rashomon["scores"])
        scores.update(bootstrap["scores"])
        scores["rf_variance"] = rf
        methods = {}
        for method, score in scores.items():
            methods[method] = _metrics(
                score, oracle["realized"], oracle["expected"], oracle["initial"]
            )
        return {
            "dgp": name,
            "rep": rep,
            "failed": False,
            "error": None,
            "n0": N0,
            "pool": DIAGNOSTIC_POOL,
            "initial_excess": oracle["initial"],
            "initial_exact": oracle["initial_exact"],
            "oracle_fits": oracle["fits"],
            "oracle_inexact": oracle["inexact"],
            "score_seconds": score_seconds,
            "oracle_seconds": oracle_seconds,
            "committee_size": rashomon["size"],
            "signatures": rashomon.get("signatures"),
            "sigma2": rashomon["sigma2"],
            "degenerate_sigma": rashomon["degenerate_sigma"],
            "bootstrap_sigma2": bootstrap["sigma2"],
            "bootstrap_degenerate_sigma": bootstrap["degenerate_sigma"],
            "ivr_equals_unreal": rashomon.get("ivr_equals_variance"),
            "ivr_equals_bootstrap": bootstrap.get("ivr_equals_variance"),
            "rashomon_exact": bool(rashomon["flags"].get("exact", False)),
            "bootstrap_approximate": int(bootstrap["record"]["approximate"]),
            "methods": methods,
        }
    except Exception as exc:
        return {
            "dgp": name,
            "rep": rep,
            "failed": True,
            "error": f"{type(exc).__name__}: {exc}",
        }


def diagnostic_tasks():
    return [
        {"dgp_index": dgp_index, "rep": rep}
        for dgp_index in range(len(DGPS))
        for rep in range(DIAGNOSTIC_REPS)
    ]
