"""Frozen Stage 8 design.

The acquisition rules and the noise variance below are fixed before any
Stage 8 risk or rank correlation is read. Exploratory diagnostics and the
later learning curves use different seeds.
"""

from __future__ import annotations

from experiments.study3_regression.stage6.pilot import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_MAX_TREES,
    BUDGET,
    LAMBDA,
    N0,
    POOL,
    QUANTILES,
    RASHOMON_MAX_TREES,
    RF_TREES,
    TEST,
    TIME_LIMIT,
)

# Diagnostic seed is not reused for the learning curves.
SEED_DIAGNOSTIC = 81542
SEED_CURVES = 82542
SEED_EPSILON = 83542

DIAGNOSTIC_REPS = 10
DIAGNOSTIC_POOL = 50
DIAGNOSTIC_TEST = 300
DIAGNOSTIC_NOISE_DRAWS = 4

CURVE_REPS = 20
EPSILON_REPS = 12
EPSILON_GRID = (0.2, 0.5, 1.0)
PRIMARY_EPSILON = 0.5
BREAL_BETA = 1.0

# Plug-in observation variance for integrated variance reduction.
# SSE/n of the current optimal tree. Below the floor the criterion is
# treated as degenerate and the query falls back to committee variance.
SIGMA_FLOOR = 1e-8

# Reference distribution for the integral: the current unlabeled pool.
# Test features are not included.
REFERENCE = "pool"


def config_dict():
    return {
        "seed_diagnostic": SEED_DIAGNOSTIC,
        "seed_curves": SEED_CURVES,
        "seed_epsilon": SEED_EPSILON,
        "diagnostic_reps": DIAGNOSTIC_REPS,
        "diagnostic_pool": DIAGNOSTIC_POOL,
        "diagnostic_test": DIAGNOSTIC_TEST,
        "diagnostic_noise_draws": DIAGNOSTIC_NOISE_DRAWS,
        "curve_reps": CURVE_REPS,
        "epsilon_reps": EPSILON_REPS,
        "epsilon_grid": list(EPSILON_GRID),
        "primary_epsilon": PRIMARY_EPSILON,
        "breal_beta": BREAL_BETA,
        "sigma_floor": SIGMA_FLOOR,
        "reference": REFERENCE,
        "n0": N0,
        "pool": POOL,
        "budget": BUDGET,
        "test": TEST,
        "lambda": LAMBDA,
        "quantiles": list(QUANTILES),
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_max_trees": BOOTSTRAP_MAX_TREES,
        "rashomon_max_trees": RASHOMON_MAX_TREES,
        "time_limit": TIME_LIMIT,
        "rf_trees": RF_TREES,
        "depth": 2,
        "ivr": (
            "A(x) = mean_z K(x,z)^2 / (K(x,x) + sigma^2), "
            "K the committee predictive covariance, sigma^2 = SSE/n of the optimal tree"
        ),
        "frozen_extensions": ["ivr_rashomon", "ivr_bootstrap"],
    }
