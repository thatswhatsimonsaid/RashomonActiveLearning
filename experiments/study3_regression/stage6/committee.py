"""PySORTD committees for the Stage 6 pilot.

Thresholds are computed once from the initial labeled features and the
unlabeled pool. Test features never enter that calculation, and the cuts are
not refit after a query. The solver then sees only those frozen indicators
(n_thresholds=1), so it cannot add a new cut on the growing labeled set.

A fit is exact only when the solver reports an optimal solution and an
exhausted Rashomon set, and the tree cap was not hit. is_complete_enumaration
alone is not that check: it can be true when the set stops at max_num_trees.
"""

from __future__ import annotations

import time

import numpy as np

from experiments.study3_regression.stage6.breal import (
    acquire,
    effective_committee_size,
    gibbs_weights,
    normalized_objectives,
    objectives_from_predictions,
    signature_count,
    weighted_prediction_variance,
)


def patch_sklearn():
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


def structure_key(node) -> str:
    """Split features only. Leaf means are not part of the structure."""
    if node.is_leaf_node():
        return "L"
    return f"[{int(node.feature)} {structure_key(node.left_child)} {structure_key(node.right_child)}]"


def fixed_thresholds(initial_x, pool_x, quantiles=(0.25, 0.5, 0.75)):
    """Quantile cuts of the concatenated initial sample and the pool.

    A cut that does not fall strictly inside the observed range is dropped,
    because the indicator would be constant. Already-binary columns are left
    uncut and returned as an empty threshold list.
    """
    initial = np.asarray(initial_x, dtype=float)
    pool = np.asarray(pool_x, dtype=float)
    if initial.ndim != 2 or pool.ndim != 2 or initial.shape[1] != pool.shape[1]:
        raise ValueError("initial and pool features must share their columns")
    combined = np.vstack([initial, pool])
    cuts = []
    for column_index in range(combined.shape[1]):
        column = combined[:, column_index]
        unique = np.unique(column)
        if unique.size <= 2 and set(np.round(unique, 10)).issubset({0.0, 1.0}):
            cuts.append([])
            continue
        raw = np.quantile(column, quantiles)
        lower = float(column.min())
        upper = float(column.max())
        kept = []
        for value in raw:
            value = float(value)
            if not (lower < value < upper):
                continue
            if any(abs(value - previous) <= 1e-12 for previous in kept):
                continue
            kept.append(value)
        cuts.append(kept)
    return cuts


def column_layout(x, cuts):
    """Choose indicators from this matrix only.

    Pass the initial sample and the pool, not the test matrix. A later
    transform applies the same layout to any rows, including test rows.
    """
    matrix = np.asarray(x, dtype=float)
    layout = []
    for index, thresholds in enumerate(cuts):
        if not thresholds:
            column = matrix[:, index]
            if np.unique(column).size > 1:
                layout.append((index, None))
            continue
        for threshold in thresholds:
            column = (matrix[:, index] > float(threshold)).astype(np.float64)
            if column.min() < column.max():
                layout.append((index, float(threshold)))
    if not layout:
        raise ValueError("the frozen thresholds produced no usable column")
    return layout


def transform(x, layout):
    """Apply a layout chosen on the initial sample and the pool."""
    matrix = np.asarray(x, dtype=float)
    columns = []
    names = []
    for index, threshold in layout:
        if threshold is None:
            columns.append(matrix[:, index].astype(np.float64))
            names.append(f"x{index}")
        else:
            columns.append((matrix[:, index] > threshold).astype(np.float64))
            names.append(f"x{index}>{threshold:.6g}")
    return np.column_stack(columns), names


def apply_thresholds(x, cuts):
    """Map rows through cuts chosen on these same rows."""
    layout = column_layout(x, cuts)
    return transform(x, layout)


class Committee:
    """One Rashomon fit, with predictions on the training rows and on extra rows."""

    def __init__(self, train_predictions, extra_predictions, n_leaves, structures, flags):
        self.train_predictions = train_predictions
        self.extra_predictions = extra_predictions
        self.n_leaves = n_leaves
        self.structures = structures
        self.flags = flags

    @property
    def size(self) -> int:
        return int(self.train_predictions.shape[1])


def solve(x, y, epsilon, extra_x, lam, depth, max_trees, time_limit):
    """Fit cost-complex regression and materialize every returned tree.

    extra_x is predicted in the same call as the training rows. A failure
    returns an empty committee and flags['failed'] = True. The caller keeps
    the failure; it does not substitute another method.
    """
    SORTDRegressor = patch_sklearn()
    started = time.perf_counter()
    flags = {
        "epsilon": float(epsilon),
        "optimal": False,
        "complete_flag": False,
        "exhausted": False,
        "hit_cap": False,
        "exact": False,
        "failed": False,
        "error": None,
        "seconds": 0.0,
        "size": 0,
    }
    try:
        model = SORTDRegressor(
            max_depth=int(depth),
            cost_complexity=float(lam),
            rashomon_multiplier=float(epsilon),
            use_rashomon_multiplier=True,
            max_num_trees=int(max_trees),
            time_limit=float(time_limit),
            n_thresholds=1,
            ignore_trivial_extensions=True,
            min_leaf_node_size=1,
            verbose=False,
            random_seed=0,
        )
        train = np.ascontiguousarray(x, dtype=np.float64)
        labels = np.ascontiguousarray(y, dtype=np.float64).reshape(-1)
        model.fit(train, labels)
        size = int(model.rashomon_set_size)
        both = train if extra_x is None else np.ascontiguousarray(
            np.vstack([train, np.asarray(extra_x, dtype=np.float64)]), dtype=np.float64
        )
        train_columns = []
        extra_columns = []
        leaves = []
        structures = []
        n_train = train.shape[0]
        for index in range(size):
            tree = model.get_tree_n(index)
            predicted = np.asarray(model.predict(both, tree=tree), dtype=float).reshape(-1)
            train_columns.append(predicted[:n_train])
            if extra_x is not None:
                extra_columns.append(predicted[n_train:])
            leaves.append(int(tree.get_num_leaf_nodes()))
            structures.append(structure_key(tree))
        result = model.fit_result
        flags["optimal"] = bool(result.is_optimal())
        flags["complete_flag"] = bool(result.is_complete_enumaration())
        flags["exhausted"] = bool(result.is_exhausted())
        flags["size"] = size
        flags["hit_cap"] = size >= int(max_trees) and not flags["exhausted"]
        flags["exact"] = bool(flags["optimal"] and flags["exhausted"] and not flags["hit_cap"] and size > 0)
        flags["seconds"] = time.perf_counter() - started
        if size == 0:
            flags["failed"] = True
            flags["error"] = "the solver returned no tree"
            flags["exact"] = False
            empty_extra = np.zeros((0 if extra_x is None else len(extra_x), 0))
            return Committee(
                np.zeros((n_train, 0)), empty_extra, np.zeros(0), [], flags
            )
        extra = (
            np.column_stack(extra_columns)
            if extra_columns
            else np.zeros((0, size))
        )
        return Committee(
            np.column_stack(train_columns),
            extra,
            np.asarray(leaves, dtype=int),
            structures,
            flags,
        )
    except Exception as exc:
        flags["failed"] = True
        flags["error"] = f"{type(exc).__name__}: {exc}"
        flags["seconds"] = time.perf_counter() - started
        n_extra = 0 if extra_x is None else len(extra_x)
        n_train = len(y)
        return Committee(
            np.zeros((n_train, 0)),
            np.zeros((n_extra, 0)),
            np.zeros(0, dtype=int),
            [],
            flags,
        )


def committee_scores(committee: Committee, y, lam, beta):
    """Normalized objectives, Gibbs weights, and pool variance for one β.

    The variance is computed on extra_predictions, which the pilot sets to the
    current unlabeled pool.
    """
    if committee.size == 0:
        return {
            "weights": np.zeros(0),
            "variance": np.zeros(committee.extra_predictions.shape[0]),
            "normalized": np.zeros(0),
            "objectives": np.zeros(0),
            "sst": total_or_nan(y),
            "degenerate": True,
            "effective_size": 0.0,
            "signatures": 0,
            "query": None,
        }
    objectives, _sse, sst = objectives_from_predictions(
        committee.train_predictions, y, committee.n_leaves, lam
    )
    normalized, degenerate = normalized_objectives(objectives, sst)
    weights = gibbs_weights(normalized, beta, degenerate=degenerate)
    variance = weighted_prediction_variance(committee.extra_predictions, weights)
    return {
        "weights": weights,
        "variance": variance,
        "normalized": normalized,
        "objectives": objectives,
        "sst": float(sst),
        "degenerate": bool(degenerate),
        "effective_size": effective_committee_size(weights),
        "signatures": signature_count(committee.extra_predictions),
        "query": acquire(variance) if variance.size else None,
    }


def total_or_nan(y) -> float:
    from experiments.study3_regression.stage6.breal import total_sum_of_squares

    try:
        return float(total_sum_of_squares(y))
    except ValueError:
        return float("nan")
