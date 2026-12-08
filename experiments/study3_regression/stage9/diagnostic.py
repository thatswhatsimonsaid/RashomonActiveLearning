"""Exact one-step comparisons on the binary designs.

Every tree is enumerated. PySORTD is not called. Population probabilities
and the true atom responses are used only to score a refit, never as an
acquisition input. The acquisition inputs are the counts, the atom responses
observed on positive-count atoms, the penalty, and epsilon.
"""

from __future__ import annotations

import numpy as np

from experiments.study3_regression.stage2.experiment import _mixture_variance, bootstrap_winner_law
from experiments.study3_regression.stage3.designs import FOUR_POPULATIONS, make_design
from experiments.study3_regression.stage3.enumerate import (
    fitted_geometry,
    penalized,
    select_geometry,
    structure_text,
)
from experiments.study3_regression.stage9.moments import (
    calibrated_leaf_variance,
    ellipsoid_leaf_variance,
    ellipsoid_volume_factor,
    fixed_partition_reduction,
    mixture_moments,
    parameter_slack,
)
from experiments.study3_regression.stage9.protocol import (
    DEPTH,
    EPSILON_GRID,
    LAMBDA_ATOM,
    LAMBDA_COARSE,
    LAMBDA_DESIGN_B,
    LAMBDA_UNPENALIZED,
    PRIMARY_EPSILON,
    SIGMA_FLOOR,
)


def regions(structure, atoms):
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


def _leaf_table(structure, atoms, counts):
    """For each atom: leaf id, leaf count, fitted mean of that leaf."""
    assignment = np.empty(len(atoms), dtype=int)
    leaf_counts = []
    for leaf_id, region in enumerate(regions(structure, atoms)):
        total = 0
        for index in region:
            assignment[index] = leaf_id
            total += int(counts[index])
        leaf_counts.append(total)
    return assignment, np.asarray(leaf_counts, dtype=float)


def _population_risk(prediction, probabilities, response):
    gap = np.asarray(prediction, dtype=float) - np.asarray(response, dtype=float)
    return float(np.sum(np.asarray(probabilities, dtype=float) * gap ** 2))


def _committee(geometries, sst, lam, epsilon):
    optimal, _tied, j_star = select_geometry(geometries, lam, sst)
    bound = (1.0 + float(epsilon)) * j_star
    members = [tree for tree in geometries if penalized(tree, lam, sst) <= bound + 1e-8]
    members.sort(key=lambda tree: (penalized(tree, lam, sst), tree.tie))
    return members, optimal, j_star


def _scores(design, counts, lam, epsilon, population, depth=DEPTH):
    atoms = design["atoms"]
    response = design["response"]
    geometries, sst = fitted_geometry(design["name"], tuple(int(c) for c in counts), depth, True)
    if not geometries:
        raise RuntimeError("no legal tree")
    members, optimal, j_star = _committee(geometries, sst, lam, epsilon)
    n_atoms = len(atoms)
    fitted = np.zeros((n_atoms, len(members)))
    tolerance = np.zeros_like(fitted)
    calibrated = np.zeros_like(fitted)
    slacks = []
    volumes = []
    dimensions = []
    for column, tree in enumerate(members):
        assignment, leaf_counts = _leaf_table(tree.structure, atoms, counts)
        objective = penalized(tree, lam, sst)
        slack = parameter_slack(objective, j_star, epsilon)
        leaf_var = ellipsoid_leaf_variance(slack, leaf_counts)
        sigma2 = float(tree.sse) / float(sum(counts))
        if sigma2 <= SIGMA_FLOOR:
            sigma2 = 0.0
        leaf_cal = calibrated_leaf_variance(sigma2, leaf_counts)
        for atom in range(n_atoms):
            fitted[atom, column] = tree.prediction[atom]
            leaf_id = int(assignment[atom])
            tolerance[atom, column] = leaf_var[leaf_id]
            calibrated[atom, column] = leaf_cal[leaf_id]
        slacks.append(slack)
        volumes.append(ellipsoid_volume_factor(max(slack, 0.0), leaf_counts))
        dimensions.append(int(np.sum(leaf_counts > 0)))
    weights = np.full(len(members), 1.0 / len(members))
    total_tol, between, within_tol = mixture_moments(fitted, weights, tolerance)
    total_cal, _between_cal, within_cal = mixture_moments(fitted, weights, calibrated)
    opt_assignment, opt_counts = _leaf_table(optimal.structure, atoms, counts)
    opt_sigma = float(optimal.sse) / float(sum(counts))
    if opt_sigma <= SIGMA_FLOOR:
        opt_sigma = 0.0
    opt_leaf_var = calibrated_leaf_variance(opt_sigma, opt_counts)
    single = np.array([opt_leaf_var[int(opt_assignment[atom])] for atom in range(n_atoms)])
    # Fixed-partition oracle uses the true noise only when the caller passes it
    # through the population record. Here the structural refit is separate.
    return {
        "n_trees": len(geometries),
        "n_members": len(members),
        "n_signatures": len({tree.signature for tree in members}),
        "j_star": j_star,
        "sst": sst,
        "optimal_structure": structure_text(optimal.structure),
        "optimal_leaves": int(optimal.n_leaves),
        "optimal_sse": float(optimal.sse),
        "optimal_slack": parameter_slack(penalized(optimal, lam, sst), j_star, epsilon),
        "member_slacks": slacks,
        "member_volumes": volumes,
        "member_dimensions": dimensions,
        "structural": between,
        "tolerance_within": within_tol,
        "tolerance_total": total_tol,
        "calibrated_within": within_cal,
        "calibrated_total": total_cal,
        "single_tree": single,
        "optimal_assignment": opt_assignment,
        "optimal_leaf_counts": opt_counts,
        "initial_risk": _population_risk(optimal.prediction, population, response),
    }


def _refit_risk(design, counts, atom, lam, population, depth=DEPTH):
    updated = list(counts)
    updated[atom] += 1
    geometries, sst = fitted_geometry(design["name"], tuple(updated), depth, True)
    optimal, _tied, _j = select_geometry(geometries, lam, sst)
    risk = _population_risk(optimal.prediction, population, design["response"])
    return risk, structure_text(optimal.structure)


def _fixed_update_risk(design, counts, lam, population, atom, depth=DEPTH):
    geometries, sst = fitted_geometry(design["name"], tuple(int(c) for c in counts), depth, True)
    optimal, _tied, _j = select_geometry(geometries, lam, sst)
    assignment, leaf_counts = _leaf_table(optimal.structure, design["atoms"], counts)
    leaf_id = int(assignment[atom])
    # Atoms in the leaf keep their means except the added response moves the mean.
    region_mass = 0.0
    weighted = 0.0
    for index, assigned in enumerate(assignment):
        if int(assigned) != leaf_id:
            continue
        region_mass += float(counts[index])
        weighted += float(counts[index]) * float(design["response"][index])
    new_mean = (weighted + float(design["response"][atom])) / (region_mass + 1.0)
    prediction = list(optimal.prediction)
    for index, assigned in enumerate(assignment):
        if int(assigned) == leaf_id:
            prediction[index] = new_mean
    risk = _population_risk(prediction, population, design["response"])
    return risk, int(leaf_counts[leaf_id])


def _argmax(scores):
    values = np.asarray(scores, dtype=float)
    if not np.isfinite(values).any():
        return 0
    cleaned = np.where(np.isfinite(values), values, -np.inf)
    return int(np.argmax(cleaned))


def evaluate_state(design_name, counts, lam, population, epsilon, depth=DEPTH):
    design = make_design(design_name)
    counts = tuple(int(c) for c in counts)
    population = tuple(float(p) for p in population)
    scores = _scores(design, counts, lam, epsilon, population, depth)
    names = {
        "structural": scores["structural"],
        "tolerance": scores["tolerance_total"],
        "calibrated": scores["calibrated_total"],
        "single_tree": scores["single_tree"],
        "tolerance_within": scores["tolerance_within"],
        "calibrated_within": scores["calibrated_within"],
    }
    refit = []
    fixed = []
    for atom in range(len(design["atoms"])):
        risk, structure = _refit_risk(design, counts, atom, lam, population, depth)
        fixed_risk, _n = _fixed_update_risk(design, counts, lam, population, atom, depth)
        refit.append({"risk": risk, "structure": structure, "reduction": scores["initial_risk"] - risk})
        fixed.append({"risk": fixed_risk, "reduction": scores["initial_risk"] - fixed_risk})
    refit_risks = np.array([row["risk"] for row in refit])
    best = int(np.argmin(refit_risks))
    methods = {}
    for name, vector in names.items():
        chosen = _argmax(vector)
        methods[name] = {
            "selected": chosen,
            "score": [float(value) for value in np.asarray(vector)],
            "refit_risk": float(refit_risks[chosen]),
            "refit_reduction": float(scores["initial_risk"] - refit_risks[chosen]),
            "regret": float(refit_risks[chosen] - refit_risks[best]),
            "matches_oracle": bool(chosen == best),
        }
    # Fixed-partition analytical reduction at σ² = 1, using the optimal tree's
    # leaves and the population mass of each leaf. Independent of the refit.
    assignment = scores["optimal_assignment"]
    leaf_counts = scores["optimal_leaf_counts"]
    analytical = np.zeros(len(design["atoms"]))
    for atom in range(len(design["atoms"])):
        leaf_id = int(assignment[atom])
        mass = float(sum(population[index] for index, assigned in enumerate(assignment) if int(assigned) == leaf_id))
        count = float(leaf_counts[leaf_id])
        if count > 0:
            analytical[atom] = fixed_partition_reduction(mass, 1.0, count)
    if design_name == "four":
        mass, _tie_probability = bootstrap_winner_law(counts, lam, depth)
        boot = np.array([_mixture_variance(mass, atom) for atom in range(len(design["atoms"]))])
        chosen = _argmax(boot)
        methods["bootstrap"] = {
            "selected": chosen,
            "score": [float(value) for value in boot],
            "refit_risk": float(refit_risks[chosen]),
            "refit_reduction": float(scores["initial_risk"] - refit_risks[chosen]),
            "regret": float(refit_risks[chosen] - refit_risks[best]),
            "matches_oracle": bool(chosen == best),
        }
    analytical_choice = _argmax(analytical)
    single_choice = methods["single_tree"]["selected"]
    return {
        "design": design_name,
        "counts": list(counts),
        "lambda": lam,
        "epsilon": epsilon,
        "depth": depth,
        "population": list(population),
        "initial_risk": scores["initial_risk"],
        "n_trees": scores["n_trees"],
        "n_members": scores["n_members"],
        "n_signatures": scores["n_signatures"],
        "j_star": scores["j_star"],
        "optimal_structure": scores["optimal_structure"],
        "optimal_leaves": scores["optimal_leaves"],
        "optimal_sse": scores["optimal_sse"],
        "optimal_slack": scores["optimal_slack"],
        "max_member_slack": float(max(scores["member_slacks"])),
        "member_dimensions": scores["member_dimensions"],
        "oracle_atom": best,
        "oracle_reduction": float(scores["initial_risk"] - refit_risks[best]),
        "oracle_structure": refit[best]["structure"],
        "structure_changed": bool(refit[best]["structure"] != scores["optimal_structure"]),
        "refit_reductions": [row["reduction"] for row in refit],
        "fixed_structure_reductions": [row["reduction"] for row in fixed],
        "analytical_unit_noise_choice": analytical_choice,
        "analytical_matches_single_tree": bool(analytical_choice == single_choice),
        "methods": methods,
    }


def prespecified_states():
    four_uniform = FOUR_POPULATIONS["uniform"]
    four_skew = FOUR_POPULATIONS["mass_on_00"]
    eight = make_design("design_b")["uniform"]
    rows = []
    for counts, population, lam in (
        ((5, 1, 4, 2), four_uniform, LAMBDA_ATOM),
        ((5, 1, 4, 2), four_skew, LAMBDA_ATOM),
        ((2, 2, 2, 2), four_uniform, LAMBDA_ATOM),
        ((4, 2, 2, 0), four_uniform, LAMBDA_ATOM),
        ((5, 1, 4, 2), four_uniform, LAMBDA_UNPENALIZED),
        ((6, 1, 1, 0), four_skew, LAMBDA_ATOM),
    ):
        for epsilon in EPSILON_GRID:
            rows.append(("four", counts, lam, population, epsilon))
    for counts in ((1, 1, 1, 1, 1, 1, 1, 1), (3, 1, 2, 1, 3, 1, 2, 1)):
        for epsilon in EPSILON_GRID:
            rows.append(("design_b", counts, LAMBDA_DESIGN_B, eight, epsilon))
    # Coarse penalty and a depth-0 stump. These are the unique-structure,
    # positive-SSE states. Depth is the sixth field when it is not 2.
    for epsilon in EPSILON_GRID:
        rows.append(("four", (5, 1, 4, 2), LAMBDA_COARSE, four_uniform, epsilon, 2))
        rows.append(("four", (5, 1, 4, 2), LAMBDA_ATOM, four_uniform, epsilon, 0))
    return rows


def skewed_leaf_counterexample():
    """Two leaves. Raw 1/n and the fixed-partition reduction disagree.

    Leaf sizes 1 and 5. Population masses 0.02 and 0.98. Unit noise.
    Reduction on the large leaf is larger. Variance of the leaf mean is
    larger on the small leaf.
    """
    sizes = (1.0, 5.0)
    masses = (0.02, 0.98)
    variance = [1.0 / size for size in sizes]
    reduction = [fixed_partition_reduction(mass, 1.0, size) for mass, size in zip(masses, sizes)]
    return {
        "sizes": list(sizes),
        "masses": list(masses),
        "leaf_mean_variance": variance,
        "risk_reduction": reduction,
        "variance_choice": int(np.argmax(variance)),
        "reduction_choice": int(np.argmax(reduction)),
        "disagree": bool(int(np.argmax(variance)) != int(np.argmax(reduction))),
    }


def heteroskedastic_counterexample():
    """Equal leaf sizes, unequal noise. A pooled σ² ties the leaves."""
    sizes = (4.0, 4.0)
    true_variance = (1.0 / 4.0, 4.0 / 4.0)
    pooled = ((1.0 + 4.0) / 2.0) / 4.0
    return {
        "sizes": list(sizes),
        "true_leaf_variance": list(true_variance),
        "pooled_leaf_variance": [pooled, pooled],
        "pooled_ties": True,
        "true_choice": int(np.argmax(true_variance)),
    }


def run_catalog():
    states = [evaluate_state(*row) for row in prespecified_states()]
    primary = [
        state
        for state in states
        if state["epsilon"] == PRIMARY_EPSILON
    ]
    improvements = []
    for state in primary:
        mixture_names = ("tolerance", "calibrated")
        structural = state["methods"]["structural"]["refit_risk"]
        single = state["methods"]["single_tree"]["refit_risk"]
        for name in mixture_names:
            risk = state["methods"][name]["refit_risk"]
            if risk < structural - 1e-12 and risk < single - 1e-12:
                improvements.append(
                    {
                        "design": state["design"],
                        "counts": state["counts"],
                        "lambda": state["lambda"],
                        "method": name,
                        "risk": risk,
                        "structural": structural,
                        "single_tree": single,
                    }
                )
    return {
        "states": states,
        "curve_triggered": bool(improvements),
        "improvements": improvements,
        "skewed_leaf": skewed_leaf_counterexample(),
        "heteroskedastic": heteroskedastic_counterexample(),
    }
