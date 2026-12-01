"""Compare the independent enumerator with the installed PySORTD.

Run this where pysortd commit d987ddfa is importable. It writes a JSON
report and exits nonzero if the penalized objectives or the epsilon
committees disagree.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from experiments.study3_regression.stage2.trees import (
    ATOMS,
    RESPONSE,
    enumerate_fitted,
    rashomon_committee,
    structure_text,
)


def _patch_pysortd():
    """sklearn 1.6 removed BaseEstimator._validate_data. The Study 0 wrapper patches it."""
    from sklearn.utils.validation import check_X_y, check_array
    from pysortd.regression import SORTDRegressor

    def _validate_data(self, X, y="no_validation", **check_params):
        check_params.pop("reset", None)
        if y == "no_validation":
            return check_array(X, **check_params)
        return check_X_y(X, y, **check_params)

    if not hasattr(SORTDRegressor, "_validate_data"):
        SORTDRegressor._validate_data = _validate_data
    return SORTDRegressor


def _fit(x_values, y_values, epsilon, max_trees, time_limit, depth, lam, ignore_trivial):
    SORTDRegressor = _patch_pysortd()

    model = SORTDRegressor(
        max_depth=depth,
        cost_complexity=lam,
        rashomon_multiplier=epsilon,
        use_rashomon_multiplier=True,
        max_num_trees=max_trees,
        time_limit=time_limit,
        n_thresholds=1,
        ignore_trivial_extensions=ignore_trivial,
        verbose=False,
    )
    started = time.perf_counter()
    x_matrix = np.asarray(x_values, dtype=float)
    model.fit(x_matrix, np.asarray(y_values, dtype=float))
    elapsed = time.perf_counter() - started
    if not hasattr(model, "fit_result"):
        return {
            "size": 0,
            "materialized": 0,
            "optimal": False,
            "complete_flag": False,
            "exhausted": False,
            "score": None,
            "seconds": elapsed,
            "trees": [],
            "feasible": False,
        }
    trees = []
    probe = np.asarray(ATOMS, dtype=float) if x_matrix.shape[1] == 2 else x_matrix[:1]
    # Materializing tens of thousands of trees is not needed for the cap check.
    limit = int(model.rashomon_set_size) if x_matrix.shape[1] == 2 else 0
    for index in range(limit):
        tree = model.get_tree_n(index)
        prediction = np.asarray(model.predict(probe, tree=tree), dtype=float)
        trees.append(
            {
                "leaves": int(tree.get_num_leaf_nodes()),
                "prediction": [round(float(value), 8) for value in prediction],
                "text": str(tree),
            }
        )
    return {
        "size": int(model.rashomon_set_size),
        "materialized": len(trees),
        "optimal": bool(model.fit_result.is_optimal()),
        "complete_flag": bool(model.fit_result.is_complete_enumaration()),
        "exhausted": bool(model.fit_result.is_exhausted()),
        "score": float(model.fit_result.score()),
        "seconds": elapsed,
        "trees": trees,
    }


def _rows(counts):
    x_values = []
    y_values = []
    for atom, count, value in zip(ATOMS, counts, RESPONSE):
        for _ in range(int(count)):
            x_values.append(atom)
            y_values.append(value)
    return x_values, y_values


def _compare(counts, lam, depth, epsilon, ignore_trivial=True):
    x_values, y_values = _rows(counts)
    solver = _fit(x_values, y_values, epsilon, 100000, 30, depth, lam, ignore_trivial)
    independent = enumerate_fitted(counts, lam, depth, ignore_trivial=ignore_trivial)
    members, optimal, bound = rashomon_committee(independent, epsilon)
    solver_signatures = sorted(tree["prediction"] for tree in solver["trees"])
    ours = sorted([round(value, 8) for value in tree.prediction] for tree in members)
    return {
        "counts": list(counts),
        "epsilon": epsilon,
        "depth": depth,
        "lambda": lam,
        "ignore_trivial": ignore_trivial,
        "solver_size": solver["size"],
        "solver_flags": {
            "optimal": solver["optimal"],
            "complete_flag": solver["complete_flag"],
            "exhausted": solver["exhausted"],
            "score": solver["score"],
        },
        "independent_committee": len(members),
        "independent_optimal_objective": optimal.objective,
        "independent_optimal_sse": optimal.sse,
        "bound": bound,
        "score_matches_training_mse": abs(solver["score"] - optimal.sse / sum(counts)) < 1e-6,
        "signatures_match": solver_signatures == ours,
        "solver_signatures": solver_signatures,
        "independent_signatures": ours,
        "solver_texts": [tree["text"] for tree in solver["trees"]],
        "independent_structures": [structure_text(tree.structure) for tree in members],
    }


def main():
    lam = 0.05
    report = {"comparisons": [], "cap": [], "time_limit": []}
    for epsilon in (0.0, 0.1, 0.5, 1.0):
        report["comparisons"].append(_compare((1, 1, 1, 1), lam, 2, epsilon))
    report["comparisons"].append(_compare((1, 1, 1, 1), lam, 2, 1.0, ignore_trivial=False))
    report["comparisons"].append(_compare((3, 0, 1, 0), lam, 2, 1.0))

    x_values, y_values = _rows((1, 1, 1, 1))
    for cap in (1, 2, 3):
        fitted = _fit(x_values, y_values, 1.0, cap, 30, 2, lam, True)
        report["cap"].append(
            {
                "cap": cap,
                "size": fitted["size"],
                "materialized": fitted["materialized"],
                "optimal": fitted["optimal"],
                "complete_flag": fitted["complete_flag"],
                "exhausted": fitted["exhausted"],
                "size_exceeds_cap": fitted["size"] > cap,
            }
        )

    # sklearn rejects time_limit=0. The stopwatch uses time(nullptr), so a
    # limit below one second does not bind unless the wall clock ticks.
    rng = np.random.default_rng(0)
    wide_x = rng.integers(0, 2, size=(40, 8)).astype(float)
    wide_y = wide_x[:, 0] * 2 + wide_x[:, 1] - wide_x[:, 2] + rng.normal(scale=0.1, size=40)
    for limit, depth in ((1e-4, 3), (30.0, 3), (1.0, 4)):
        fitted = _fit(wide_x, wide_y, 1.0, 10**9, limit, depth, 0.01, True)
        report["time_limit"].append(
            {
                "time_limit": limit,
                "depth": depth,
                "size": fitted["size"],
                "seconds": fitted["seconds"],
                "optimal": fitted["optimal"],
                "complete_flag": fitted["complete_flag"],
                "exhausted": fitted["exhausted"],
            }
        )

    # A wider Rashomon set can cross max_num_trees inside one solution bundle.
    wide_cap = _fit(wide_x, wide_y, 1.0, 5, 30, 3, 0.01, True)
    report["cap"].append(
        {
            "cap": 5,
            "features": 8,
            "depth": 3,
            "size": wide_cap["size"],
            "optimal": wide_cap["optimal"],
            "complete_flag": wide_cap["complete_flag"],
            "exhausted": wide_cap["exhausted"],
            "size_exceeds_cap": wide_cap["size"] > 5,
        }
    )

    destination = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("pysortd_audit.json")
    destination.write_text(json.dumps(report, indent=2))
    mismatches = [row for row in report["comparisons"] if not row["signatures_match"]]
    print(json.dumps({"mismatches": len(mismatches), "caps": report["cap"], "time": report["time_limit"]}, indent=2))
    if mismatches:
        print(json.dumps(mismatches, indent=2)[:4000])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
