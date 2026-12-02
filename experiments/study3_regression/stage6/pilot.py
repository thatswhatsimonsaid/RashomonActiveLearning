"""Paired pilot for normalized regression BREAL.

The depth, epsilon grid, beta grid, sample sizes, and noise levels below are
fixed before any excess-risk number from this pilot is computed. Beta and
epsilon are not chosen from held-out results.

Depth is 2 on every DGP. A depth-3 committee at epsilon 1, on four continuous
features cut at three quantiles, runs past 20,000 trees. Materializing that
committee on the pool is several seconds per query, which is too expensive
for a paired 30-replication curve. The feasibility probe records that fact
and the pilot does not switch depth afterward.

The primary final predictor is one globally optimal tree: lowest J, then fewer
leaves, then structure text. Averaging the predictions of trees tied for that
J is stored separately and does not choose the next query.

Randomized bootstrap draws one tree uniformly from the tied optimal
structures on each resample. That draw is Monte Carlo of size BOOTSTRAP_DRAWS.
If a resample's enumeration is not exhausted, the draw is marked approximate
and is still kept.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from scipy.spatial.distance import cdist

from experiments.study3_regression.stage6.breal import (
    choose_optimal,
    objectives_from_predictions,
    optimal_indices,
)
from experiments.study3_regression.stage6.committee import (
    apply_thresholds,
    column_layout,
    committee_scores,
    fixed_thresholds,
    solve,
    transform,
)

SEED = 1542
N0 = 20
POOL = 100
BUDGET = 20
TEST = 400
REPS = 30
LAMBDA = 0.01
QUANTILES = (0.25, 0.5, 0.75)
EPSILONS = (0.05, 0.2, 0.5, 1.0)
BETAS = (0.0, 1.0, 10.0, 50.0)
BOOTSTRAP_DRAWS = 20
BOOTSTRAP_MAX_TREES = 200
RASHOMON_MAX_TREES = 50000
TIME_LIMIT = 8.0
RF_TREES = 40
DEPTH = 2

# A practical advantage, stated before the pilot results exist:
# the paired 95% interval for the terminal excess-risk difference lies
# entirely below zero on more than one DGP, and the integrated-curve
# difference on those DGPs has the same sign. An interval that contains
# zero is not evidence of equivalence, and a single DGP is not a practical
# advantage. This rule does not choose beta or epsilon.
ADVANTAGE_RULE = (
    "both the terminal and the integrated paired 95% intervals lie entirely "
    "below zero, on more than one DGP"
)

DGPS = (
    {"name": "piecewise", "n_features": 2, "alpha": 0.0, "phi": 0.0},
    {"name": "irrelevant", "n_features": 6, "alpha": 0.0, "phi": 0.0},
    {"name": "gaussian_noise", "n_features": 2, "alpha": 0.0, "phi": 0.5},
    {"name": "misspecified", "n_features": 4, "alpha": 0.5, "phi": 0.25},
)


def method_specs():
    specs = [
        {"name": "passive", "kind": "passive"},
        {"name": "rf_qbc", "kind": "rf"},
        {"name": "bootstrap_det", "kind": "bootstrap", "mode": "deterministic"},
        {"name": "bootstrap_rand", "kind": "bootstrap", "mode": "uniform"},
        {"name": "igs", "kind": "igs"},
    ]
    for epsilon in EPSILONS:
        specs.append({"name": f"unreal_e{epsilon:g}", "kind": "rashomon", "epsilon": epsilon, "beta": 0.0})
        for beta in BETAS:
            if beta == 0.0:
                continue
            specs.append(
                {
                    "name": f"breal_e{epsilon:g}_b{beta:g}",
                    "kind": "rashomon",
                    "epsilon": epsilon,
                    "beta": beta,
                }
            )
    return specs


def regression_signal(features, alpha):
    """Noise-free mean from generate_synthetic_regression."""
    tree = np.where((features[:, 0] > 0.0) & (features[:, 1] > 0.0), 1.0, -1.0)
    linear = 0.5 * features[:, 0] + 0.5 * features[:, 1]
    return (1.0 - alpha) * tree + alpha * linear


def draw_replicate(dgp, rep):
    """One paired dataset. Test labels are generated and then discarded."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, DGPS.index(dgp), rep, 0]))
    n_rows = N0 + POOL + TEST
    raw = rng.normal(size=(n_rows, dgp["n_features"]))
    mean = regression_signal(raw, dgp["alpha"])
    observed = mean.copy()
    if dgp["phi"] > 0:
        observed = observed + dgp["phi"] * rng.normal(size=n_rows)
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
    }


def _blank_curve():
    return {
        "risk": [],
        "risk_averaged": [],
        "failed_at": None,
        "error": None,
        "acquisition_fits": 0,
        "approximate_fits": 0,
        "degenerate_queries": 0,
        "predictor_ties": 0,
        "predictor_fits": 0,
        "predictor_approximate": 0,
        "committee_size_sum": 0.0,
        "signature_sum": 0.0,
        "effective_sum": 0.0,
        "committee_queries": 0,
        "seconds": 0.0,
        "bootstrap_tie_draws": 0,
        "bootstrap_draws": 0,
        "sst_degenerate_queries": 0,
    }


def _evaluate(binary, observed, mean, labeled, depth):
    test = np.arange(N0 + POOL, N0 + POOL + TEST)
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
    target = mean[test]
    flags = dict(committee.flags)
    flags["n_tied"] = int(tied.size)
    return (
        float(np.mean((primary - target) ** 2)),
        float(np.mean((averaged - target) ** 2)),
        flags,
    )


def _query_rashomon(binary, observed, labeled, pool, epsilon, beta, depth, record):
    committee = solve(
        binary[labeled],
        observed[labeled],
        epsilon,
        binary[pool],
        LAMBDA,
        depth,
        RASHOMON_MAX_TREES,
        TIME_LIMIT,
    )
    record["acquisition_fits"] += 1
    record["seconds"] += committee.flags["seconds"]
    if not committee.flags["exact"]:
        record["approximate_fits"] += 1
    if committee.flags["failed"] or committee.size == 0:
        record["error"] = committee.flags["error"] or "empty Rashomon set"
        return None
    scored = committee_scores(committee, observed[labeled], LAMBDA, beta)
    record["committee_size_sum"] += committee.size
    record["signature_sum"] += scored["signatures"]
    record["effective_sum"] += scored["effective_size"]
    record["committee_queries"] += 1
    if scored["degenerate"]:
        record["sst_degenerate_queries"] += 1
    if committee.size < 2:
        record["degenerate_queries"] += 1
    return scored["query"]


def _query_bootstrap(binary, observed, labeled, pool, mode, depth, rng, record):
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
            depth,
            BOOTSTRAP_MAX_TREES,
            TIME_LIMIT,
        )
        record["acquisition_fits"] += 1
        record["seconds"] += committee.flags["seconds"]
        record["bootstrap_draws"] += 1
        if not committee.flags["exact"]:
            record["approximate_fits"] += 1
        if committee.flags["failed"] or committee.size == 0:
            record["error"] = committee.flags["error"] or "empty bootstrap fit"
            return None
        objectives, _sse, _sst = objectives_from_predictions(
            committee.train_predictions, labeled_y[take], committee.n_leaves, LAMBDA
        )
        if optimal_indices(objectives).size > 1:
            record["bootstrap_tie_draws"] += 1
        chosen = choose_optimal(objectives, committee.n_leaves, committee.structures, mode, rng)
        chosen_rows.append(committee.extra_predictions[:, chosen])
    matrix = np.column_stack(chosen_rows)
    variance = matrix.var(axis=1)
    return int(np.argmax(variance))


def _query_rf(binary, observed, labeled, pool, rng):
    forest = RandomForestRegressor(
        n_estimators=RF_TREES,
        max_features="sqrt",
        bootstrap=True,
        random_state=int(rng.integers(0, 2**31 - 1)),
        n_jobs=1,
    )
    forest.fit(binary[labeled], observed[labeled])
    matrix = np.column_stack([tree.predict(binary[pool]) for tree in forest.estimators_])
    return int(np.argmax(matrix.var(axis=1)))


def _query_igs(binary, observed, labeled, pool):
    ridge = Ridge(alpha=0.01)
    ridge.fit(binary[labeled], observed[labeled])
    predicted = ridge.predict(binary[pool])
    input_distance = cdist(binary[pool], binary[labeled], metric="euclidean")
    output_distance = np.abs(predicted.reshape(-1, 1) - observed[labeled].reshape(1, -1))
    scores = (input_distance * output_distance).min(axis=1)
    return int(np.argmax(scores))


def _run_method(spec, data, rep_index, dgp_index):
    record = _blank_curve()
    binary = data["binary"]
    observed = data["observed"]
    mean = data["mean"]
    labeled = list(range(N0))
    pool = list(range(N0, N0 + POOL))
    method_index = next(index for index, item in enumerate(method_specs()) if item["name"] == spec["name"])
    rng = np.random.default_rng(np.random.SeedSequence([SEED, dgp_index, rep_index, 1, method_index]))
    depth = DEPTH
    for step in range(BUDGET + 1):
        primary, averaged, flags = _evaluate(binary, observed, mean, labeled, depth)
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


def _one_step(binary, observed, mean, pool, query):
    labeled = list(range(N0)) + [pool[int(query)]]
    primary, _averaged, flags = _evaluate(binary, observed, mean, labeled, DEPTH)
    return primary, flags


def _mechanism(data):
    """Initial-committee diagnostics. Same labeled set for every method."""
    binary = data["binary"]
    observed = data["observed"]
    mean = data["mean"]
    labeled = list(range(N0))
    pool = list(range(N0, N0 + POOL))
    by_epsilon = {}
    for epsilon in EPSILONS:
        committee = solve(
            binary[labeled],
            observed[labeled],
            epsilon,
            binary[pool],
            LAMBDA,
            DEPTH,
            RASHOMON_MAX_TREES,
            TIME_LIMIT,
        )
        entry = {
            "exact": bool(committee.flags["exact"]),
            "size": int(committee.size),
            "failed": bool(committee.flags["failed"]),
            "betas": {},
        }
        if committee.size == 0:
            by_epsilon[f"{epsilon:g}"] = entry
            continue
        base_scores = None
        queries_seen = {}
        for beta in BETAS:
            scored = committee_scores(committee, observed[labeled], LAMBDA, beta)
            if beta == 0.0:
                base_scores = scored
            normalized = scored["normalized"]
            weights = scored["weights"]
            median = float(np.median(normalized)) if normalized.size else 0.0
            worse = normalized > median
            optimal_mass = float(weights[optimal_indices(scored["objectives"])].sum()) if weights.size else 0.0
            correlation = None
            if base_scores is not None and beta != 0.0:
                left = base_scores["variance"]
                right = scored["variance"]
                if np.std(left) > 0 and np.std(right) > 0:
                    correlation = float(spearmanr(left, right)[0])
            query = scored["query"]
            if query not in queries_seen:
                risk, flags = _one_step(binary, observed, mean, pool, query)
                queries_seen[query] = {
                    "risk": risk,
                    "exact": bool(flags.get("exact", False)),
                }
            entry["betas"][f"{beta:g}"] = {
                "effective_size": scored["effective_size"],
                "signatures": scored["signatures"],
                "degenerate": scored["degenerate"],
                "optimal_mass": optimal_mass,
                "worse_half_mass": float(weights[worse].sum()) if weights.size else 0.0,
                "max_weight": float(weights.max()) if weights.size else 0.0,
                "query": None if query is None else int(query),
                "query_changed": bool(query != base_scores["query"]) if base_scores is not None else False,
                "variance_spearman_vs_unreal": correlation,
                "one_step_risk": queries_seen[query]["risk"],
                "one_step_exact": queries_seen[query]["exact"],
            }
        by_epsilon[f"{epsilon:g}"] = entry
    return by_epsilon


def run_replicate(task):
    """One DGP, one replication, every method. Exceptions stay in the result."""
    dgp = DGPS[task["dgp_index"]]
    try:
        data = draw_replicate(dgp, task["rep"])
        mechanism = _mechanism(data)
        methods = {}
        for spec in method_specs():
            methods[spec["name"]] = _run_method(spec, data, task["rep"], task["dgp_index"])
        return {
            "dgp": dgp["name"],
            "rep": task["rep"],
            "failed": False,
            "error": None,
            "n_columns": data["n_columns"],
            "methods": methods,
            "mechanism": mechanism,
        }
    except Exception as exc:
        return {
            "dgp": dgp["name"],
            "rep": task["rep"],
            "failed": True,
            "error": f"{type(exc).__name__}: {exc}",
            "n_columns": None,
            "methods": {},
            "mechanism": {},
        }


def feasibility_probe():
    """Time one depth-2 fit and one depth-3 fit. Does not read a risk."""
    rng = np.random.default_rng(SEED)
    probes = []
    for depth, n_features, cap in ((2, 6, RASHOMON_MAX_TREES), (3, 4, 20000)):
        raw = rng.normal(size=(N0 + POOL, n_features))
        cuts = fixed_thresholds(raw[:N0], raw[N0:], QUANTILES)
        binary, _names = apply_thresholds(raw, cuts)
        mean = regression_signal(raw, 0.0)
        committee = solve(
            binary[:N0],
            mean[:N0],
            1.0,
            binary[N0:],
            LAMBDA,
            depth,
            cap,
            20.0,
        )
        probes.append(
            {
                "depth": depth,
                "n_features": n_features,
                "cap": cap,
                "columns": int(binary.shape[1]),
                "size": int(committee.size),
                "seconds": committee.flags["seconds"],
                "exact": bool(committee.flags["exact"]),
                "exhausted": bool(committee.flags["exhausted"]),
                "hit_cap": bool(committee.flags["hit_cap"]),
                "optimal": bool(committee.flags["optimal"]),
            }
        )
    return probes


def config_dict():
    return {
        "seed": SEED,
        "n0": N0,
        "pool": POOL,
        "budget": BUDGET,
        "test": TEST,
        "reps": REPS,
        "lambda": LAMBDA,
        "quantiles": list(QUANTILES),
        "epsilons": list(EPSILONS),
        "betas": list(BETAS),
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_max_trees": BOOTSTRAP_MAX_TREES,
        "rashomon_max_trees": RASHOMON_MAX_TREES,
        "time_limit": TIME_LIMIT,
        "rf_trees": RF_TREES,
        "depth": DEPTH,
        "tie_band": {"atol": 1e-8, "rtol": 1e-8},
        "advantage_rule": ADVANTAGE_RULE,
        "dgps": [dict(item) for item in DGPS],
        "methods": [spec["name"] for spec in method_specs()],
        "objective": "J = SSE + lambda * SST * n_leaves; normalized = J / SST when SST > 0",
        "final_predictor": "single optimal tree: lowest J, fewer leaves, structure text",
        "secondary_predictor": "unweighted average of predictions of trees tied for that J",
        "thresholds": "quantiles of the initial labeled features and the pool only, frozen",
        "randomized_bootstrap": (
            "one uniform draw among optimal structures per resample; "
            "Monte Carlo, and approximate whenever a resample is not exhausted"
        ),
    }
