"""Exhaustive depth-bounded trees on a fixed binary design.

Certification of the small experiments is this enumeration. It does not
call PySORTD and it does not read is_complete_enumaration. The two-feature
case matches the Stage 2 enumerator, which matched PySORTD on the audited
samples. ignore_trivial follows the same leaf-leaf rule as Stage 2.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from experiments.study3_regression.stage2.objective import (
    SOLUTION_PRECISION,
    leaf_mean,
    leaf_sse,
    total_sum_of_squares,
)


@dataclass(frozen=True)
class Geometry:
    structure: tuple
    prediction: tuple
    n_leaves: int
    sse: float
    tie: tuple

    @property
    def signature(self):
        return tuple(round(value, 8) for value in self.prediction)


def structures(max_depth, n_features):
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


def _structure_sort_key(structure):
    if structure[0] == "leaf":
        return (0,)
    return (1, structure[1], _structure_sort_key(structure[2]), _structure_sort_key(structure[3]))


def structure_text(structure):
    if structure[0] == "leaf":
        return "leaf"
    return f"[{structure[1]} {structure_text(structure[2])} | {structure_text(structure[3])}]"


def _regions(structure, atoms):
    def walk(node, reachable):
        if node[0] == "leaf":
            yield reachable
            return
        feature = node[1]
        left = tuple(index for index in reachable if atoms[index][feature] == 0)
        right = tuple(index for index in reachable if atoms[index][feature] == 1)
        yield from walk(node[2], left)
        yield from walk(node[3], right)

    return list(walk(structure, tuple(range(len(atoms)))))


def _count_vector(region, counts, n_atoms):
    vector = [0] * n_atoms
    for index in region:
        vector[index] = int(counts[index])
    return vector


def _trivial(structure, counts, atoms, response):
    def walk(node, reachable):
        if node[0] != "split":
            return False
        feature = node[1]
        left_atoms = tuple(index for index in reachable if atoms[index][feature] == 0)
        right_atoms = tuple(index for index in reachable if atoms[index][feature] == 1)
        left, right = node[2], node[3]
        if left[0] == "leaf" and right[0] == "leaf":
            left_mean = leaf_mean(_count_vector(left_atoms, counts, len(atoms)), response)
            right_mean = leaf_mean(_count_vector(right_atoms, counts, len(atoms)), response)
            if (
                left_mean is not None
                and right_mean is not None
                and abs(left_mean - right_mean) < SOLUTION_PRECISION
            ):
                return True
        return walk(left, left_atoms) or walk(right, right_atoms)

    return walk(structure, tuple(range(len(atoms))))


def _fit_one(structure, counts, atoms, response):
    regions = _regions(structure, atoms)
    n_atoms = len(atoms)
    vectors = [_count_vector(region, counts, n_atoms) for region in regions]
    if any(sum(vector) <= 0 for vector in vectors):
        return None
    sse = 0.0
    for vector in vectors:
        sse += leaf_sse(vector, response)
    prediction = []
    for atom_index in range(n_atoms):
        region = next(region for region in regions if atom_index in region)
        prediction.append(leaf_mean(_count_vector(region, counts, n_atoms), response))
    geometry = Geometry(
        structure=structure,
        prediction=tuple(prediction),
        n_leaves=len(regions),
        sse=sse,
        tie=(len(regions), _structure_sort_key(structure)),
    )
    return geometry


@lru_cache(maxsize=None)
def _catalog(design_name, max_depth):
    from experiments.study3_regression.stage3.designs import make_design

    design = make_design(design_name)
    return tuple(structures(max_depth, design["n_features"]))


@lru_cache(maxsize=None)
def fitted_geometry(design_name, counts, max_depth, ignore_trivial=True):
    """Legal trees for one count vector. Leaf means do not depend on λ or SST."""
    from experiments.study3_regression.stage3.designs import make_design

    design = make_design(design_name)
    atoms = design["atoms"]
    response = design["response"]
    fitted = []
    for structure in _catalog(design_name, max_depth):
        if ignore_trivial and _trivial(structure, counts, atoms, response):
            continue
        geometry = _fit_one(structure, counts, atoms, response)
        if geometry is not None:
            fitted.append(geometry)
    sst = total_sum_of_squares(counts, response)
    return tuple(fitted), sst


def penalized(geometry, lam, sst):
    return geometry.sse + float(lam) * float(sst) * geometry.n_leaves


def rank_of(geometry, lam, sst):
    return (penalized(geometry, lam, sst), geometry.tie)


def select_geometry(geometries, lam, sst):
    """Lowest penalized objective, then fewer leaves, then structure order."""
    if not geometries:
        raise ValueError("no legal tree")
    best = min(geometries, key=lambda geometry: rank_of(geometry, lam, sst))
    best_objective = penalized(best, lam, sst)
    tied = [
        geometry
        for geometry in geometries
        if penalized(geometry, lam, sst) <= best_objective + 1e-8
    ]
    tied.sort(key=lambda geometry: geometry.tie)
    return tied[0], tied, best_objective


def champions_by_leaves(geometries):
    """Best SSE tree at each leaf count. SST and λ cannot change this choice."""
    champs = {}
    for geometry in geometries:
        current = champs.get(geometry.n_leaves)
        if current is None or (geometry.sse, geometry.tie) < (current.sse, current.tie):
            champs[geometry.n_leaves] = geometry
    return champs


def select_from_champions(champs, lam, sst):
    return select_geometry(tuple(champs.values()), lam, sst)
