"""Learning curves for Stage 7.

Acquisition calls the Stage 6 query functions. The confirmation and complexity
draws use the Stage 6 row layout, so the Stage 6 evaluator scores them.
Real-data curves pass an explicit test index because those matrices are shorter.
"""

from __future__ import annotations

import numpy as np

from experiments.study3_regression.stage6.breal import (
    choose_optimal,
    objectives_from_predictions,
    optimal_indices,
)
from experiments.study3_regression.stage6.committee import (
    column_layout,
    fixed_thresholds,
    signature_count,
    solve,
    transform,
)
from experiments.study3_regression.stage6.pilot import (
    BOOTSTRAP_MAX_TREES,
    BUDGET,
    LAMBDA,
    N0,
    POOL,
    QUANTILES,
    RASHOMON_MAX_TREES,
    TEST,
    TIME_LIMIT,
    _blank_curve,
    _evaluate,
    _query_bootstrap,
    _query_igs,
    _query_rashomon,
    _query_rf,
    regression_signal,
)
from experiments.study3_regression.stage7.protocol import (
    COMPLEX_FEATURES,
    COMPLEX_NOISE,
    GAUSSIAN,
    HISTORICAL_EPSILON,
    LEARNER_DEPTHS,
    PRIMARY_EPSILON,
    SEED_COMPLEX,
    SEED_CONFIRM,
    depth3_mean,
)


def draw_gaussian(rep: int):
    return _draw_continuous(
        GAUSSIAN["n_features"],
        GAUSSIAN["alpha"],
        GAUSSIAN["phi"],
        [SEED_CONFIRM, 0, int(rep), 0],
        regression_signal,
    )


def draw_complex(noise_index: int, rep: int):
    phi = COMPLEX_NOISE[noise_index]
    data = _draw_continuous(
        COMPLEX_FEATURES,
        0.0,
        phi,
        [SEED_COMPLEX, int(noise_index), int(rep), 0],
        depth3_mean,
    )
    data["phi"] = float(phi)
    data["noise_index"] = int(noise_index)
    return data


def _draw_continuous(n_features, alpha, phi, seed_parts, mean_function):
    rng = np.random.default_rng(np.random.SeedSequence(seed_parts))
    n_rows = N0 + POOL + TEST
    raw = rng.normal(size=(n_rows, n_features))
    if mean_function is regression_signal:
        mean = regression_signal(raw, alpha)
    else:
        mean = mean_function(raw)
    observed = mean.copy()
    if phi > 0:
        observed = observed + float(phi) * rng.normal(size=n_rows)
    labeled_and_pool = raw[: N0 + POOL]
    cuts = fixed_thresholds(labeled_and_pool[:N0], labeled_and_pool[N0:], QUANTILES)
    layout = column_layout(labeled_and_pool, cuts)
    binary, names = transform(raw, layout)
    return {
        "binary": binary,
        "observed": observed,
        "mean": mean,
        "names": names,
        "n_columns": int(binary.shape[1]),
        "labeled": list(range(N0)),
        "pool": list(range(N0, N0 + POOL)),
        "cuts": cuts,
        "explicit_test": None,
    }


def prepare_real(features, response, seed_parts, pool_cap=POOL):
    """Hold out 20% as test, then a labeled set of 20 and a pool of at most `pool_cap`.

    Thresholds see the labeled set and the pool only. The integer passed to
    ``train_test_split`` is the first word of this seed, folded into 31 bits.
    """
    from sklearn.model_selection import train_test_split

    rng = np.random.default_rng(np.random.SeedSequence(list(seed_parts)))
    split_seed = int(rng.integers(0, 2**31 - 1))
    index = np.arange(len(response))
    working, test = train_test_split(index, test_size=0.2, random_state=split_seed)
    if len(working) <= N0:
        raise ValueError("the working pool does not contain 20 labeled rows")
    labeled_local = rng.choice(len(working), size=N0, replace=False)
    labeled = working[labeled_local]
    candidate = np.delete(working, labeled_local)
    if len(candidate) > pool_cap:
        take = rng.choice(len(candidate), size=pool_cap, replace=False)
        pool_rows = candidate[np.sort(take)]
    else:
        pool_rows = candidate
    raw = np.asarray(features, dtype=float)
    observed = np.asarray(response, dtype=float)
    ordered = np.concatenate([labeled, pool_rows, test])
    cuts = fixed_thresholds(raw[labeled], raw[pool_rows], QUANTILES)
    layout = column_layout(raw[np.concatenate([labeled, pool_rows])], cuts)
    binary, names = transform(raw[ordered], layout)
    n_labeled = len(labeled)
    n_pool = len(pool_rows)
    return {
        "binary": binary,
        "observed": observed[ordered],
        "mean": observed[ordered],
        "names": names,
        "n_columns": int(binary.shape[1]),
        "labeled": list(range(n_labeled)),
        "pool": list(range(n_labeled, n_labeled + n_pool)),
        "cuts": cuts,
        "explicit_test": list(range(n_labeled + n_pool, n_labeled + n_pool + len(test))),
        "n_test": int(len(test)),
        "n_pool": int(n_pool),
        "n_rows": int(len(response)),
    }


def run_method(spec, data, depth, rng):
    record = _blank_curve()
    binary = data["binary"]
    observed = data["observed"]
    mean = data["mean"]
    labeled = list(data["labeled"])
    pool = list(data["pool"])
    for step in range(BUDGET + 1):
        if data["explicit_test"] is None:
            primary, averaged, flags = _evaluate(binary, observed, mean, labeled, depth)
        else:
            primary, averaged, flags = _evaluate_at(
                binary, observed, mean, labeled, data["explicit_test"], depth
            )
        record["predictor_fits"] += 1
        if primary is None:
            record["failed_at"] = step
            record["error"] = flags.get("error") or "predictor fit failed"
            record["risk"].append(None)
            record["risk_averaged"].append(None)
            return record
        record["seconds"] += flags["seconds"]
        if not flags["exact"]:
            record["predictor_approximate"] += 1
        if flags["n_tied"] > 1:
            record["predictor_ties"] += 1
        record["risk"].append(primary)
        record["risk_averaged"].append(averaged)
        if step == BUDGET:
            break
        kind = spec["kind"]
        if kind == "passive":
            choice = int(rng.integers(0, len(pool)))
        elif kind == "rf":
            choice = _query_rf(binary, observed, labeled, pool, rng)
        elif kind == "igs":
            choice = _query_igs(binary, observed, labeled, pool)
        elif kind == "bootstrap":
            choice = _query_bootstrap(
                binary, observed, labeled, pool, spec["mode"], depth, rng, record
            )
        elif kind == "rashomon":
            choice = _query_rashomon(
                binary, observed, labeled, pool, spec["epsilon"], spec["beta"], depth, record
            )
        else:
            raise ValueError(spec["kind"])
        if choice is None:
            record["failed_at"] = step
            return record
        labeled.append(pool.pop(int(choice)))
    return record


def _evaluate_at(binary, observed, target, labeled, test, depth):
    committee = solve(
        binary[labeled],
        observed[labeled],
        0.0,
        binary[test],
        LAMBDA,
        depth,
        RASHOMON_MAX_TREES,
        TIME_LIMIT,
    )
    if committee.size == 0:
        return None, None, committee.flags
    objectives, _sse, _sst = objectives_from_predictions(
        committee.train_predictions, observed[labeled], committee.n_leaves, LAMBDA
    )
    chosen = choose_optimal(objectives, committee.n_leaves, committee.structures, "deterministic", None)
    tied = optimal_indices(objectives)
    primary = committee.extra_predictions[:, chosen]
    averaged = committee.extra_predictions[:, tied].mean(axis=1)
    truth = np.asarray(target, dtype=float)[test]
    flags = dict(committee.flags)
    flags["n_tied"] = int(tied.size)
    return (
        float(np.mean((primary - truth) ** 2)),
        float(np.mean((averaged - truth) ** 2)),
        flags,
    )


def cut_summary(cuts, n_signal=3):
    signal = list(cuts)[:n_signal]
    distances = [abs(float(value)) for feature in signal for value in feature]
    return {
        "min_abs_cut_on_signal": None if not distances else float(min(distances)),
        "signal_cuts": [[float(value) for value in feature] for feature in signal],
        "any_cut_exactly_zero": any(float(value) == 0.0 for feature in signal for value in feature),
    }


def initial_committee(data, depth, epsilon):
    binary = data["binary"]
    labeled = list(data["labeled"])
    pool = list(data["pool"])
    committee = solve(
        binary[labeled],
        data["observed"][labeled],
        float(epsilon),
        binary[pool],
        LAMBDA,
        int(depth),
        RASHOMON_MAX_TREES,
        TIME_LIMIT,
    )
    payload = {
        "size": int(committee.size),
        "exact": bool(committee.flags["exact"]),
        "exhausted": bool(committee.flags["exhausted"]),
        "hit_cap": bool(committee.flags["hit_cap"]),
        "optimal": bool(committee.flags["optimal"]),
        "failed": bool(committee.flags["failed"]),
        "seconds": float(committee.flags["seconds"]),
        "error": committee.flags["error"],
        "signatures": 0 if committee.size == 0 else int(signature_count(committee.extra_predictions)),
    }
    return payload


def oracle_excess(data, depth):
    """Penalized optimal tree fit to the noise-free mean on the initial rows and the pool.

    This is not an acquisition method. It measures the learner class.
    """
    if data["explicit_test"] is not None:
        return None
    binary = data["binary"]
    mean = data["mean"]
    rows = list(range(N0 + POOL))
    test = list(range(N0 + POOL, N0 + POOL + TEST))
    committee = solve(
        binary[rows],
        mean[rows],
        0.0,
        binary[test],
        LAMBDA,
        int(depth),
        RASHOMON_MAX_TREES,
        TIME_LIMIT,
    )
    if committee.size == 0:
        return {
            "risk": None,
            "exact": False,
            "size": 0,
            "error": committee.flags["error"] or "empty oracle fit",
        }
    objectives, _sse, _sst = objectives_from_predictions(
        committee.train_predictions, mean[rows], committee.n_leaves, LAMBDA
    )
    chosen = choose_optimal(objectives, committee.n_leaves, committee.structures, "deterministic", None)
    predicted = committee.extra_predictions[:, chosen]
    return {
        "risk": float(np.mean((predicted - mean[test]) ** 2)),
        "exact": bool(committee.flags["exact"]),
        "size": int(committee.size),
        "error": None,
    }


def method_rng(seed_parts):
    return np.random.default_rng(np.random.SeedSequence(list(seed_parts)))


def json_record(record):
    return {
        "risk": [None if value is None else float(value) for value in record["risk"]],
        "risk_averaged": [None if value is None else float(value) for value in record["risk_averaged"]],
        "failed_at": record["failed_at"],
        "error": record["error"],
        "acquisition_fits": int(record["acquisition_fits"]),
        "approximate_fits": int(record["approximate_fits"]),
        "degenerate_queries": int(record["degenerate_queries"]),
        "predictor_ties": int(record["predictor_ties"]),
        "predictor_fits": int(record["predictor_fits"]),
        "predictor_approximate": int(record["predictor_approximate"]),
        "committee_size_sum": float(record["committee_size_sum"]),
        "signature_sum": float(record["signature_sum"]),
        "effective_sum": float(record["effective_sum"]),
        "committee_queries": int(record["committee_queries"]),
        "seconds": float(record["seconds"]),
        "bootstrap_tie_draws": int(record["bootstrap_tie_draws"]),
        "bootstrap_draws": int(record["bootstrap_draws"]),
        "sst_degenerate_queries": int(record["sst_degenerate_queries"]),
    }


def query_once(spec, data, depth):
    """Time a single acquisition. The returned score is discarded by the caller."""
    import time

    record = _blank_curve()
    rng = np.random.default_rng(0)
    started = time.perf_counter()
    if spec["kind"] == "bootstrap":
        choice = _query_bootstrap(
            data["binary"],
            data["observed"],
            list(data["labeled"]),
            list(data["pool"]),
            spec["mode"],
            depth,
            rng,
            record,
        )
    elif spec["kind"] == "rashomon":
        choice = _query_rashomon(
            data["binary"],
            data["observed"],
            list(data["labeled"]),
            list(data["pool"]),
            spec["epsilon"],
            spec["beta"],
            depth,
            record,
        )
    else:
        raise ValueError(spec["kind"])
    return {
        "seconds": time.perf_counter() - started,
        "choice": None if choice is None else int(choice),
        "exact_fits": int(record["acquisition_fits"] - record["approximate_fits"]),
        "acquisition_fits": int(record["acquisition_fits"]),
        "approximate_fits": int(record["approximate_fits"]),
        "committee_size": None
        if record["committee_queries"] == 0
        else float(record["committee_size_sum"] / record["committee_queries"]),
        "error": record["error"],
        "solver_seconds": float(record["seconds"]),
    }


# Re-exported so a reader of this module sees the grids the engine is allowed to run.
ALLOWED_DEPTHS = LEARNER_DEPTHS
ALLOWED_EPSILONS = (PRIMARY_EPSILON, HISTORICAL_EPSILON)
UNUSED_BOOTSTRAP_CAP = BOOTSTRAP_MAX_TREES
