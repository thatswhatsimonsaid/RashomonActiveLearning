"""Independent enumeration of depth-bounded trees on two binary features.

A unique structure is a rooted tree of feature tests. The left child is
feature value 0 and the right child is feature value 1. A feature is not
reused on a path. Each legal structure has one leaf prediction, the mean
of the training rows that reach that leaf.

A structure is illegal when any leaf contains no training row. With
ignore_trivial=True, any split whose two children are leaves and whose
means differ by less than SOLUTION_PRECISION is removed. That is the
regression case of PySORTD ignore_trivial_extensions
(src/rashomon/split_tracker.cpp lines 91-96,
src/rashomon/rashomon_terminal_solver.cpp lines 482-486,
SOLUTION_PRECISION = 1e-4 in include/base.h line 51).

Two structures are predictively equivalent when their four atom
predictions agree to 1e-8. The experiment records both structure counts
and unique signatures.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from experiments.study3_regression.stage2.objective import (
    SOLUTION_PRECISION,
    leaf_mean,
    penalized_objective,
)

ATOMS = ((0, 0), (0, 1), (1, 0), (1, 1))
RESPONSE = (-2.0, -2.0, 1.0, 3.0)


def target(atom):
    x1, x2 = atom
    if x1 == 0:
        return -2.0
    if x2 == 0:
        return 1.0
    return 3.0


@dataclass(frozen=True)
class FittedTree:
    structure: tuple
    prediction: tuple
    n_leaves: int
    sse: float
    sst: float
    objective: float

    @property
    def signature(self):
        return tuple(round(value, 8) for value in self.prediction)


def structures(max_depth, n_features=2):
    def rec(banned, depth):
        yield ("leaf",)
        if depth >= max_depth:
            return
        for feature in range(n_features):
            if feature in banned:
                continue
            lefts = list(rec(banned | {feature}, depth + 1))
            rights = list(rec(banned | {feature}, depth + 1))
            for left in lefts:
                for right in rights:
                    yield ("split", feature, left, right)

    return list(rec(frozenset(), 0))


def leaf_regions(structure):
    """Atom-index tuples for each leaf, left to right."""

    def walk(node, reachable):
        if node[0] == "leaf":
            yield reachable
            return
        feature = node[1]
        left = tuple(index for index in reachable if ATOMS[index][feature] == 0)
        right = tuple(index for index in reachable if ATOMS[index][feature] == 1)
        yield from walk(node[2], left)
        yield from walk(node[3], right)

    return list(walk(structure, (0, 1, 2, 3)))


def _count_vector(region, counts):
    vector = [0, 0, 0, 0]
    for index in region:
        vector[index] = int(counts[index])
    return vector


def _trivial_in_context(structure, counts):
    """True if any leaf-leaf split in the full tree has equal child means.

    Means are computed from the atoms that actually reach that split, so a
    split under X1 = 0 does not see the X1 = 1 rows.
    """

    def walk(node, reachable):
        if node[0] != "split":
            return False
        feature = node[1]
        left_atoms = tuple(index for index in reachable if ATOMS[index][feature] == 0)
        right_atoms = tuple(index for index in reachable if ATOMS[index][feature] == 1)
        left, right = node[2], node[3]
        if left[0] == "leaf" and right[0] == "leaf":
            left_mean = leaf_mean(_count_vector(left_atoms, counts), RESPONSE)
            right_mean = leaf_mean(_count_vector(right_atoms, counts), RESPONSE)
            if (
                left_mean is not None
                and right_mean is not None
                and abs(left_mean - right_mean) < SOLUTION_PRECISION
            ):
                return True
        return walk(left, left_atoms) or walk(right, right_atoms)

    return walk(structure, (0, 1, 2, 3))


def fit_structure(structure, counts, lam):
    regions = leaf_regions(structure)
    vectors = [_count_vector(region, counts) for region in regions]
    if any(sum(vector) <= 0 for vector in vectors):
        return None
    objective, sse, sst, n_leaves = penalized_objective(vectors, RESPONSE, lam)
    prediction = []
    for atom_index in range(4):
        region = next(region for region in regions if atom_index in region)
        prediction.append(leaf_mean(_count_vector(region, counts), RESPONSE))
    return FittedTree(
        structure=structure,
        prediction=tuple(prediction),
        n_leaves=n_leaves,
        sse=sse,
        sst=sst,
        objective=objective,
    )


def enumerate_fitted(counts, lam, max_depth, ignore_trivial=True):
    """Legal fitted trees, lowest objective first."""
    return _enumerate_fitted(tuple(int(count) for count in counts), float(lam), int(max_depth), bool(ignore_trivial))


@lru_cache(maxsize=None)
def _enumerate_fitted(counts, lam, max_depth, ignore_trivial):
    fitted = []
    for structure in structures(max_depth):
        if ignore_trivial and _trivial_in_context(structure, counts):
            continue
        tree = fit_structure(structure, counts, lam)
        if tree is not None:
            fitted.append(tree)
    fitted.sort(key=lambda tree: (tree.objective, _tie_key(tree)))
    return fitted


def _tie_key(tree):
    return (tree.n_leaves, _structure_sort_key(tree.structure))


def _structure_sort_key(structure):
    if structure[0] == "leaf":
        return (0,)
    return (1, structure[1], _structure_sort_key(structure[2]), _structure_sort_key(structure[3]))


def select_optimal(trees):
    """Lowest objective, then fewer leaves, then a fixed structure order."""
    if not trees:
        raise ValueError("no legal tree")
    best = min(tree.objective for tree in trees)
    tied = [tree for tree in trees if tree.objective <= best + 1e-8]
    tied.sort(key=_tie_key)
    return tied[0], tied


def rashomon_committee(trees, epsilon):
    """Structures with objective <= (1 + epsilon) * optimal objective."""
    if epsilon < 0:
        raise ValueError("epsilon must be nonnegative")
    optimal, _tied = select_optimal(trees)
    bound = (1.0 + float(epsilon)) * optimal.objective
    members = [tree for tree in trees if tree.objective <= bound + 1e-7]
    members.sort(key=lambda tree: (tree.objective, _tie_key(tree)))
    return members, optimal, bound


def critical_epsilons(trees):
    """Smallest epsilon at which each structure enters the committee."""
    optimal, _tied = select_optimal(trees)
    rows = []
    for tree in trees:
        if optimal.objective <= 1e-15:
            epsilon = 0.0 if tree.objective <= 1e-8 else None
        else:
            epsilon = max(0.0, tree.objective / optimal.objective - 1.0)
        rows.append(
            {
                "epsilon": epsilon,
                "objective": tree.objective,
                "n_leaves": tree.n_leaves,
                "signature": list(tree.signature),
                "structure": structure_text(tree.structure),
            }
        )
    rows.sort(key=lambda row: ((1e300 if row["epsilon"] is None else row["epsilon"]), row["structure"]))
    return rows


def structure_text(structure):
    if structure[0] == "leaf":
        return "leaf"
    return f"[{structure[1]} {structure_text(structure[2])} | {structure_text(structure[3])}]"


def population_risk(prediction, probabilities):
    risk = 0.0
    for probability, predicted, truth in zip(probabilities, prediction, RESPONSE):
        gap = float(predicted) - float(truth)
        risk += float(probability) * gap * gap
    return risk


def predictive_variance(members, atom_index, unique_signatures=False):
    if unique_signatures:
        values = list({tree.signature[atom_index] for tree in members})
    else:
        values = [tree.prediction[atom_index] for tree in members]
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    return sum((value - mean) ** 2 for value in values) / len(values)
