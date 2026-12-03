"""Learning curves for the two frozen Stage 8 extensions and the Stage 6 baselines.

The final predictor is the tie-broken optimal tree for every method.
IVR on a Rashomon committee and IVR on a bootstrap committee use the same
formula. Their comparison is the committee-versus-acquisition ablation.
"""

from __future__ import annotations

import numpy as np

from experiments.study3_regression.stage6.pilot import (
    BUDGET,
    N0,
    POOL,
    TEST,
    _query_bootstrap,
    _query_igs,
    _query_rf,
)
from experiments.study3_regression.stage8.data import DGPS, draw_dataset, split_indices
from experiments.study3_regression.stage8.fits import (
    DEPTH,
    ensure_runtime,
    optimal_excess,
    rashomon_score_bundle,
    bootstrap_score_bundle,
)
from experiments.study3_regression.stage8.protocol import (
    CURVE_REPS,
    EPSILON_GRID,
    EPSILON_REPS,
    PRIMARY_EPSILON,
    SEED_CURVES,
    SEED_EPSILON,
)
from experiments.study3_regression.stage8.scores import argmax_score

CURVE_METHODS = (
    {"name": "passive", "kind": "passive"},
    {"name": "igs", "kind": "igs"},
    {"name": "rf_qbc", "kind": "rf"},
    {"name": "bootstrap_det", "kind": "bootstrap", "mode": "deterministic"},
    {"name": "bootstrap_rand", "kind": "bootstrap", "mode": "uniform"},
    {"name": "unreal", "kind": "unreal", "epsilon": PRIMARY_EPSILON},
    {"name": "breal", "kind": "breal", "epsilon": PRIMARY_EPSILON},
    {"name": "ivr_rashomon", "kind": "ivr_rashomon", "epsilon": PRIMARY_EPSILON},
    {"name": "ivr_bootstrap", "kind": "ivr_bootstrap"},
)


def _blank():
    return {
        "risk": [],
        "failed_at": None,
        "error": None,
        "acquisition_fits": 0,
        "approximate_fits": 0,
        "degenerate_queries": 0,
        "sigma_fallbacks": 0,
        "ivr_disagreements": 0,
        "committee_size_sum": 0.0,
        "signature_sum": 0.0,
        "committee_queries": 0,
        "seconds": 0.0,
        "predictor_approximate": 0,
        "bootstrap_tie_draws": 0,
        "bootstrap_draws": 0,
    }


def _evaluate(data, labeled):
    _labeled, _pool, test = split_indices(data["n_pool"], data["n_test"])
    del _labeled, _pool
    return optimal_excess(
        data["binary"],
        data["observed"][labeled],
        labeled,
        test,
        data["mean"][test],
    )


def _query(spec, data, labeled, pool, rng, record):
    kind = spec["kind"]
    binary = data["binary"]
    observed = data["observed"]
    if kind == "passive":
        return int(rng.integers(0, len(pool)))
    if kind == "rf":
        return _query_rf(binary, observed, labeled, pool, rng)
    if kind == "igs":
        return _query_igs(binary, observed, labeled, pool)
    if kind == "bootstrap":
        return _query_bootstrap(binary, observed, labeled, pool, spec["mode"], DEPTH, rng, record)
    if kind in ("unreal", "breal", "ivr_rashomon"):
        bundle = rashomon_score_bundle(binary, observed, labeled, pool, spec["epsilon"])
        record["acquisition_fits"] += 1
        record["seconds"] += float(bundle["flags"].get("seconds", 0.0))
        if not bundle["flags"].get("exact", False):
            record["approximate_fits"] += 1
        if not bundle["scores"]:
            record["error"] = bundle["flags"].get("error") or "empty Rashomon set"
            return None
        record["committee_size_sum"] += bundle["size"]
        record["signature_sum"] += float(bundle.get("signatures") or 0)
        record["committee_queries"] += 1
        if bundle["size"] < 2:
            record["degenerate_queries"] += 1
        if kind == "unreal":
            return argmax_score(bundle["scores"]["unreal_variance"])
        if kind == "breal":
            return argmax_score(bundle["scores"]["breal_variance"])
        if bundle["degenerate_sigma"]:
            record["sigma_fallbacks"] += 1
        if not bundle.get("ivr_equals_variance", True):
            record["ivr_disagreements"] += 1
        return argmax_score(bundle["scores"]["ivr_rashomon"])
    if kind == "ivr_bootstrap":
        bundle = bootstrap_score_bundle(binary, observed, labeled, pool, rng)
        record["acquisition_fits"] += bundle["record"]["fits"]
        record["seconds"] += bundle["record"]["seconds"]
        record["approximate_fits"] += bundle["record"]["approximate"]
        if not bundle["scores"]:
            record["error"] = bundle["record"]["error"] or "empty bootstrap committee"
            return None
        record["committee_queries"] += 1
        if bundle["degenerate_sigma"]:
            record["sigma_fallbacks"] += 1
        if not bundle.get("ivr_equals_variance", True):
            record["ivr_disagreements"] += 1
        return argmax_score(bundle["scores"]["ivr_bootstrap"])
    raise ValueError(kind)


def run_curve(data, spec, rng):
    record = _blank()
    labeled, pool, _test = split_indices(data["n_pool"], data["n_test"])
    labeled = list(labeled)
    pool = list(pool)
    for step in range(BUDGET + 1):
        excess, flags = _evaluate(data, labeled)
        if excess is None:
            record["failed_at"] = step
            record["error"] = flags.get("error") or "predictor fit failed"
            record["risk"].append(None)
            return record
        record["seconds"] += float(flags.get("seconds", 0.0))
        if not flags.get("exact", False):
            record["predictor_approximate"] += 1
        record["risk"].append(excess)
        if step == BUDGET:
            break
        choice = _query(spec, data, labeled, pool, rng, record)
        if choice is None:
            record["failed_at"] = step
            return record
        labeled.append(pool.pop(int(choice)))
    return record


def _run_bundle(seed, dgp_index, rep, methods):
    ensure_runtime()
    name = DGPS[dgp_index]["name"]
    try:
        data = draw_dataset(name, [seed, dgp_index, rep, 0], POOL, TEST)
        methods_out = {}
        for index, spec in enumerate(methods):
            rng = np.random.default_rng(np.random.SeedSequence([seed, dgp_index, rep, 1, index]))
            methods_out[spec["name"]] = run_curve(data, spec, rng)
        failed = any(item.get("failed_at") is not None for item in methods_out.values())
        return {
            "dgp": name,
            "rep": rep,
            "failed": failed,
            "error": None,
            "n_columns": data["n_columns"],
            "methods": methods_out,
        }
    except Exception as exc:
        return {
            "dgp": name,
            "rep": rep,
            "failed": True,
            "error": f"{type(exc).__name__}: {exc}",
            "methods": {},
        }


def curve_tasks():
    return [
        {"dgp_index": dgp_index, "rep": rep, "seed": SEED_CURVES, "phase": "curves"}
        for dgp_index in range(len(DGPS))
        for rep in range(CURVE_REPS)
    ]


def epsilon_tasks():
    gaussian = next(index for index, item in enumerate(DGPS) if item["name"] == "gaussian_noise")
    return [
        {
            "dgp_index": gaussian,
            "rep": rep,
            "seed": SEED_EPSILON,
            "phase": "epsilon",
            "epsilon": float(epsilon),
        }
        for epsilon in EPSILON_GRID
        for rep in range(EPSILON_REPS)
    ]


def epsilon_methods(epsilon):
    return (
        {"name": f"unreal_e{epsilon:g}", "kind": "unreal", "epsilon": float(epsilon)},
        {"name": f"ivr_e{epsilon:g}", "kind": "ivr_rashomon", "epsilon": float(epsilon)},
    )


def run_task(task):
    if task["phase"] == "curves":
        return _run_bundle(task["seed"], task["dgp_index"], task["rep"], CURVE_METHODS)
    methods = epsilon_methods(task["epsilon"])
    result = _run_bundle(task["seed"], task["dgp_index"], task["rep"], methods)
    result["epsilon"] = task["epsilon"]
    return result


# N0 is part of the documented design. Imported so a missing constant fails here.
_ = N0
