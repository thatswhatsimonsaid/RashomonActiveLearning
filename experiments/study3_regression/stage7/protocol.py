"""Prespecified Stage 7 design.

These constants are the experiment. A later change to a repetition count is
allowed only when a feasibility probe's wall clock, not a risk, makes the
original count too expensive. Epsilon and beta are not chosen from held-out
error.
"""

from __future__ import annotations

from experiments.study3_regression.stage6.pilot import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_MAX_TREES,
    BUDGET,
    DGPS,
    LAMBDA,
    N0,
    POOL,
    QUANTILES,
    RASHOMON_MAX_TREES,
    RF_TREES,
    TEST,
    TIME_LIMIT,
)

# Stage 6 Gaussian-noise cell, copied by identity rather than retyped.
GAUSSIAN = DGPS[2]
assert GAUSSIAN == {"name": "gaussian_noise", "n_features": 2, "alpha": 0.0, "phi": 0.5}

# Distinct from the Stage 6 stream SeedSequence([1542, 2, rep, 0]).
SEED_CONFIRM = 71542
SEED_COMPLEX = 71543
SEED_REAL = 71544

REPS_CONFIRM = 100
REPS_COMPLEX = 30
REPS_REAL = 20

PRIMARY_EPSILON = 0.5
HISTORICAL_EPSILON = 1.0
BREAL_BETA = 1.0
LEARNER_DEPTHS = (2, 3)
COMPLEX_NOISE = (0.0, 0.25, 0.5, 1.0)
COMPLEX_FEATURES = 5
COMPLEX_SIGNAL = 3
COMPLEX_IRRELEVANT = 2

# Real-data eligibility uses shape and a timing probe, not Study 0 error.
# Synthetic_Regression_* is excluded before any file is opened.
REAL_DATASETS = (
    "airquality",
    "yacht",
    "sync",
    "enb-cool",
    "concrete-slump",
    "enb-heat",
    "servo",
    "optical",
    "real-estate",
    "autompg",
    "concrete",
    "concrete-flow",
    "cps",
    "no2",
    "concrete-cs",
    "pm10",
)
MIN_ROWS = 80
MAX_FEATURES = 12
N_BRIDGE_DATASETS = 4
# One depth-3 acquisition step. Above this, the dataset is too expensive
# for the bridge and the next-smallest eligible dataset replaces it.
MAX_UNREAL_QUERY_SECONDS = 20.0
# Above this, randomized bootstrap is omitted on that dataset and the probe
# time is kept. The other methods still run.
MAX_BOOTSTRAP_QUERY_SECONDS = 40.0

CONFIRMATION_CRITERION = (
    "The Stage 6 terminal separation is replicated for a baseline when the "
    "new paired 95% interval for UNREAL at epsilon 0.5 minus that baseline, "
    "at 40 labels, lies entirely below zero. The integrated non-separation "
    "is replicated when the integrated interval contains zero. The two "
    "samples are not pooled. An interval that contains zero is not equivalence."
)


def confirm_methods():
    return _baselines() + [_unreal(PRIMARY_EPSILON)]


def complex_methods():
    return confirm_methods()


def bridge_methods(include_bootstrap: bool):
    methods = [
        {"name": "passive", "kind": "passive"},
        {"name": "rf_qbc", "kind": "rf"},
        {"name": "igs", "kind": "igs"},
        _unreal(PRIMARY_EPSILON),
        _breal(PRIMARY_EPSILON, BREAL_BETA),
        _unreal(HISTORICAL_EPSILON),
        _breal(HISTORICAL_EPSILON, BREAL_BETA),
    ]
    if include_bootstrap:
        methods.append({"name": "bootstrap_rand", "kind": "bootstrap", "mode": "uniform"})
    return methods


def _baselines():
    return [
        {"name": "passive", "kind": "passive"},
        {"name": "rf_qbc", "kind": "rf"},
        {"name": "bootstrap_rand", "kind": "bootstrap", "mode": "uniform"},
        {"name": "igs", "kind": "igs"},
    ]


def _unreal(epsilon: float):
    return {"name": f"unreal_e{epsilon:g}", "kind": "rashomon", "epsilon": float(epsilon), "beta": 0.0}


def _breal(epsilon: float, beta: float):
    return {
        "name": f"breal_e{epsilon:g}_b{beta:g}",
        "kind": "rashomon",
        "epsilon": float(epsilon),
        "beta": float(beta),
    }


def depth3_mean(features):
    """Depth-3 piecewise constant mean on the first three columns.

    The eight orthants of the coordinatewise sign patterns get the eight
    distinct values 0, 1, 2, 3, 4, 5, 6, 7. An unrestricted regression tree
    of depth 3 represents this function with splits at 0. A tree of depth at
    most 2 has at most four leaves, so it cannot.
    """
    import numpy as np

    raw = np.asarray(features, dtype=float)
    code = (
        (raw[:, 0] > 0.0).astype(float)
        + 2.0 * (raw[:, 1] > 0.0).astype(float)
        + 4.0 * (raw[:, 2] > 0.0).astype(float)
    )
    return code


def select_by_shape(rows):
    """Smallest eligible real datasets. `rows` carry name, n, p, and nothing about error.

    Identical covariate matrices are one table. The slump file stores three
    responses on one design, and the energy file stores two. The alphabetically
    first response is kept. The response values are not used.
    """
    eligible = [
        row
        for row in rows
        if row["name"] in REAL_DATASETS
        and int(row["n"]) >= MIN_ROWS
        and int(row["p"]) <= MAX_FEATURES
        and int(row["n"]) * 0.8 >= N0 + BUDGET
    ]
    eligible.sort(key=lambda row: (int(row["n"]), int(row["p"]), row["name"]))
    seen = set()
    unique = []
    for row in eligible:
        key = row.get("xhash")
        if key is not None:
            if key in seen:
                continue
            seen.add(key)
        unique.append(row)
    return unique


def config_dict():
    return {
        "seed_confirm": SEED_CONFIRM,
        "seed_complex": SEED_COMPLEX,
        "seed_real": SEED_REAL,
        "reps_confirm": REPS_CONFIRM,
        "reps_complex": REPS_COMPLEX,
        "reps_real": REPS_REAL,
        "n0": N0,
        "pool": POOL,
        "budget": BUDGET,
        "test": TEST,
        "lambda": LAMBDA,
        "quantiles": list(QUANTILES),
        "primary_epsilon": PRIMARY_EPSILON,
        "historical_epsilon": HISTORICAL_EPSILON,
        "breal_beta": BREAL_BETA,
        "learner_depths": list(LEARNER_DEPTHS),
        "complex_noise": list(COMPLEX_NOISE),
        "complex_features": COMPLEX_FEATURES,
        "complex_signal": COMPLEX_SIGNAL,
        "complex_irrelevant": COMPLEX_IRRELEVANT,
        "gaussian": dict(GAUSSIAN),
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_max_trees": BOOTSTRAP_MAX_TREES,
        "rashomon_max_trees": RASHOMON_MAX_TREES,
        "time_limit": TIME_LIMIT,
        "rf_trees": RF_TREES,
        "confirmation_criterion": CONFIRMATION_CRITERION,
        "stage6_seed_stream": "[1542, gaussian dgp index 2, rep, 0] for reps 0..29",
        "objective": "J = SSE + lambda * SST * n_leaves; BREAL weights use J/SST",
        "final_predictor": "single optimal tree: lowest J, fewer leaves, structure text",
        "thresholds": "quantiles of the initial labeled features and the pool only, frozen",
    }
