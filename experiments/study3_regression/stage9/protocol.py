"""Frozen Stage 9 catalog. Nothing here is chosen from a risk result.

The continuous-curve decision is also frozen: a learning curve is run only
if, on this catalog, a Rashomon mixture selects a refit whose excess risk is
strictly smaller than both structural variance and the single optimal tree's
calibrated leaf variance. Otherwise the algebraic comparison is the result.
"""

from __future__ import annotations

# Historical Stage 5 regularization on Design B, and the Stage 6 value.
LAMBDA_ATOM = 0.01
LAMBDA_DESIGN_B = 1.0 / 20.0
LAMBDA_UNPENALIZED = 0.0
# Large enough that a constant fit can beat a split on the four-atom scale.
# It is not chosen from a query or a risk.
LAMBDA_COARSE = 1.0

PRIMARY_EPSILON = 0.5
EPSILON_GRID = (0.0, 0.5, 1.0)
DEPTH = 2

# Plug-in noise variance is SSE/n of the fitted tree. Below the floor the
# calibrated within-leaf term is zero.
SIGMA_FLOOR = 1e-8

RUN_CURVE_RULE = (
    "run a learning curve only if some Rashomon mixture, at the primary "
    "epsilon, selects a one-step refit with strictly smaller population "
    "excess risk than both structural variance and single-tree calibrated "
    "variance, on at least one prespecified state"
)


def config_dict():
    return {
        "lambda_atom": LAMBDA_ATOM,
        "lambda_design_b": LAMBDA_DESIGN_B,
        "lambda_unpenalized": LAMBDA_UNPENALIZED,
        "primary_epsilon": PRIMARY_EPSILON,
        "epsilon_grid": list(EPSILON_GRID),
        "depth": DEPTH,
        "sigma_floor": SIGMA_FLOOR,
        "curve_rule": RUN_CURVE_RULE,
        "constructions": {
            "tolerance": "uniform on structures, then uniform on each objective ellipsoid",
            "calibrated": "uniform on structures, then Var(leaf mean) = sigma^2 / n_leaf",
            "single_tree": "calibrated variance of the tie-broken optimal tree only",
        },
    }
