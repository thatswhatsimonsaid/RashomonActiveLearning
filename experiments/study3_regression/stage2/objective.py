"""Penalized regression objective used by PySORTD cost-complex regression.

Source of the formula, PySORTD commit d987ddfa:

- src/tasks/regression/cost_complex_regression.cpp
  PreprocessTrainData lines 86-89: branching_cost = λ * SST,
  with SST = Σ y^2 - (Σ y)^2 / n. normalize_scale is hard-coded to 1
  at line 46, so this scaling always runs.
- SolveLeafNode lines 197-206: a leaf predicts the weighted mean and
  contributes SSE = Σ y^2 - (Σ y)^2 / weight. A depth-0 leaf (the
  constant model) also pays one branching_cost.
- include/tasks/regression/cost_complex_regression.h lines 75-82:
  a split at depth 0 costs 2 * branching_cost and every deeper split
  costs 1 * branching_cost. leaf_penalty is true (line 51).
- The two rules together charge λ * SST once per leaf.
- GetLabel line 254-256: one mean per leaf. Alternative leaf values
  are not enumerated.
- solver.cpp lines 235-236 and 1218: the Rashomon bound is
  best_obj * (1 + rashomon_multiplier).
- fit_result.score() is not the penalized objective. ComputeTrainScore
  (header line 108) and ComputeTrainTestScore (line 109) divide by n.
  GetTestBranchingCosts (header line 74) is 0, so a split tree's score
  is SSE/n. GetTestLeafCosts still charges the depth-0 leaf penalty,
  so the constant model's score is (SSE + λ·SST)/n.
"""

from __future__ import annotations

SOLUTION_PRECISION = 1e-4


def sums(counts, values):
    """Return (weight, sum y, sum y^2) for parallel count and value lists."""
    weight = 0
    ys = 0.0
    yys = 0.0
    for count, value in zip(counts, values):
        count = int(count)
        if count < 0:
            raise ValueError("counts must be nonnegative")
        weight += count
        ys += count * float(value)
        yys += count * float(value) * float(value)
    return weight, ys, yys


def total_sum_of_squares(counts, values):
    weight, ys, yys = sums(counts, values)
    if weight <= 0:
        raise ValueError("SST is undefined for an empty sample")
    return yys - (ys * ys) / weight


def leaf_sse(counts, values):
    """SSE of one leaf. None if the leaf is empty."""
    weight, ys, yys = sums(counts, values)
    if weight <= 0:
        return None
    return max(0.0, yys - (ys * ys) / weight)


def leaf_mean(counts, values):
    weight, ys, _yys = sums(counts, values)
    if weight <= 0:
        return None
    return ys / weight


def penalized_objective(leaf_counts, values, lam):
    """SSE + λ * SST * (number of leaves), on the whole sample.

    leaf_counts is a list of count-vectors, one per leaf. SST is computed
    from the sum of those leaves, so it is the SST of the training sample
    that the leaves partition. λ is the cost_complexity parameter.
    """
    if lam < 0:
        raise ValueError("regularization must be nonnegative")
    total = [0 for _ in values]
    sse = 0.0
    for counts in leaf_counts:
        if len(counts) != len(values):
            raise ValueError("leaf counts do not match the response")
        leaf = leaf_sse(counts, values)
        if leaf is None:
            raise ValueError("a leaf is empty")
        sse += leaf
        for index, count in enumerate(counts):
            total[index] += int(count)
    sst = total_sum_of_squares(total, values)
    n_leaves = len(leaf_counts)
    return sse + float(lam) * sst * n_leaves, sse, sst, n_leaves
