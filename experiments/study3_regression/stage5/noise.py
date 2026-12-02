"""One-step noisy regression pilot on Designs A and B.

Y = m(X) + sigma Z with Z standard normal. The candidate pool is a finite set
of observation IDs, disjoint from the initial labeled sample. Several IDs may
share an input atom. Acquisition scores depend on the atom; the tie-break is
the smallest ID. The reported risk is excess squared error against m, averaged
on the uniform evaluation distribution, not error against a noisy label.

P_X, Q_X, and C_X are all uniform on the eight atoms. This file does not tune
those distributions.
"""

from __future__ import annotations

import numpy as np

from experiments.study3_regression.stage3.designs import make_design
from experiments.study3_regression.stage4.exact import SHAPES, structure_key, structure_text

# Prespecified pilot. Not a search.
SEED = 1542
REPS = 48
POOL = 32
BOOT = 64
EPSILONS = (0.0, 0.5, 1.0)
SIGMAS = (0.0, 0.25, 0.75)
SAMPLE_SIZES = (8, 20)
LAMBDA = 0.05
TIE_ATOL = 1e-8
SENSITIVITY_BOOTS = (32, 64, 128)
SENSITIVITY_REPS = 24


def _leaf_maps():
    """Atom-to-leaf tables for the 28 depth-2 shapes, in structure order."""
    maps = []
    for shape in SHAPES:
        leaves = []
        trivial = []

        def walk(node, reachable):
            if node[0] == "leaf":
                leaves.append(tuple(reachable))
                return
            feature = node[1]
            left = tuple(index for index in reachable if ((index >> (2 - feature)) & 1) == 0)
            right = tuple(index for index in reachable if ((index >> (2 - feature)) & 1) == 1)
            # ATOMS in stage 4 are (x1, x2, x3) with x3 the least bit, so bit 2 is x1.
            if node[2][0] == "leaf" and node[3][0] == "leaf":
                trivial.append((len(leaves), len(leaves) + 1))
            walk(node[2], left)
            walk(node[3], right)

        # Feature bit: stage-4 atom index has x1 = bit 2, x2 = bit 1, x3 = bit 0.
        # The walk above used (2 - feature), which is correct for that encoding:
        # feature 0 -> bit 2, feature 1 -> bit 1, feature 2 -> bit 0.
        walk(shape, tuple(range(8)))
        atom_leaf = np.full(8, -1, dtype=int)
        for leaf_id, atoms in enumerate(leaves):
            for atom in atoms:
                atom_leaf[atom] = leaf_id
        maps.append(
            {
                "atom_leaf": atom_leaf,
                "n_leaves": len(leaves),
                "trivial": tuple(trivial),
                "text": structure_text(shape),
                "key": (len(leaves), structure_key(shape)),
            }
        )
    return tuple(maps)


LEAF_MAPS = _leaf_maps()


def _fit_batch(atom_rows, labels, lam):
    """Fit every legal shape on each row of a batch.

    Returns objective (B, S) with +inf for illegal trees, prediction (B, S, 8),
    and the number of leaves (S,).
    """
    batch, n = atom_rows.shape
    n_shapes = len(LEAF_MAPS)
    objective = np.full((batch, n_shapes), np.inf)
    prediction = np.zeros((batch, n_shapes, 8))
    leaves = np.array([item["n_leaves"] for item in LEAF_MAPS])
    total_y = labels.sum(axis=1)
    total_yy = np.square(labels).sum(axis=1)
    sst = total_yy - np.square(total_y) / n
    for shape_id, item in enumerate(LEAF_MAPS):
        leaf_of = item["atom_leaf"][atom_rows]
        n_leaves = item["n_leaves"]
        sse = np.zeros(batch)
        means = np.zeros((batch, n_leaves))
        legal = np.ones(batch, dtype=bool)
        for leaf_id in range(n_leaves):
            mask = leaf_of == leaf_id
            count = mask.sum(axis=1).astype(float)
            sum_y = (labels * mask).sum(axis=1)
            sum_yy = (np.square(labels) * mask).sum(axis=1)
            legal &= count > 0
            safe = np.maximum(count, 1.0)
            means[:, leaf_id] = sum_y / safe
            sse += sum_yy - np.square(sum_y) / safe
        for left_id, right_id in item["trivial"]:
            legal &= np.abs(means[:, left_id] - means[:, right_id]) > 1e-10
        prediction[:, shape_id, :] = means[:, item["atom_leaf"]]
        objective[:, shape_id] = np.where(legal, sse + lam * sst * n_leaves, np.inf)
    return objective, prediction, leaves


def _tied_indices(objective_row, keys):
    finite = np.isfinite(objective_row)
    best = objective_row[finite].min()
    tied = [index for index in range(objective_row.shape[0]) if objective_row[index] <= best + TIE_ATOL]
    tied.sort(key=lambda index: (objective_row[index], keys[index]))
    return tied


def _excess(prediction, response):
    return float(np.mean(np.square(prediction - response)))


def _t_interval(values):
    """Mean and normal-theory 95% interval. Scipy supplies the t critical value."""
    from scipy import stats

    array = np.asarray(values, dtype=float)
    mean = float(array.mean())
    if len(array) < 2:
        return {"mean": mean, "low": mean, "high": mean, "se": 0.0}
    se = float(array.std(ddof=1) / np.sqrt(len(array)))
    width = float(stats.t.ppf(0.975, len(array) - 1)) * se
    return {"mean": mean, "low": mean - width, "high": mean + width, "se": se}


def _summarize(rows, epsilons, meta):
    summary = {}
    for key, value in rows[0].items():
        if isinstance(value, float):
            summary[key] = _t_interval([row[key] for row in rows])
    paired = {}
    for epsilon in epsilons:
        name = f"unreal_{epsilon}"
        for other in ("det", "uniform", "average", "passive"):
            paired[f"{name}_minus_{other}"] = _t_interval([row[name] - row[other] for row in rows])
    meta = dict(meta)
    meta["summary"] = summary
    meta["paired"] = paired
    return meta


def run_cell(design, n, sigma, reps, boot, seed, epsilons=EPSILONS, boot_sizes=None):
    """One design, sample size, and noise level. Methods share every replicate.

    ``boot_sizes`` evaluates several committee prefixes of the same resamples.
    The returned object is one cell, or a list of cells in that order.
    """
    sizes = tuple(boot_sizes) if boot_sizes is not None else (boot,)
    max_boot = max(sizes)
    rng = np.random.default_rng(seed)
    response = np.asarray(design["response"], dtype=float)
    lam = LAMBDA
    keys = [item["key"] for item in LEAF_MAPS]
    stored = {size: [] for size in sizes}
    gap_bands = {1e-8: 0, 1e-4: 0, 1e-2: 0}
    gap_draws = 0
    tied_sizes = []
    distinct_gaps = []
    disagreement = 0
    within_vars = []
    between_vars = {size: [] for size in sizes}
    for _rep in range(reps):
        initial_atoms = rng.integers(0, 8, size=n)
        pool_atoms = rng.integers(0, 8, size=POOL)
        noise = 0.0 if sigma == 0 else sigma
        initial_y = response[initial_atoms] + rng.normal(0.0, noise, size=n)
        pool_y = response[pool_atoms] + rng.normal(0.0, noise, size=POOL)
        boot_index = rng.integers(0, n, size=(max_boot, n))
        objective, prediction, _leaves = _fit_batch(initial_atoms[boot_index], initial_y[boot_index], lam)
        initial_obj, initial_pred, _initial_leaves = _fit_batch(
            initial_atoms.reshape(1, -1), initial_y.reshape(1, -1), lam
        )
        initial_tied = _tied_indices(initial_obj[0], keys)
        initial_winner = initial_tied[0]
        det_pred = np.zeros((max_boot, 8))
        uni_mean = np.zeros((max_boot, 8))
        uni_second = np.zeros((max_boot, 8))
        avg_pred = np.zeros((max_boot, 8))
        fixed_ok = []
        fixed_rows = []
        for draw in range(max_boot):
            tied = _tied_indices(objective[draw], keys)
            order = np.partition(objective[draw], 1)
            second = order[1] if np.isfinite(objective[draw]).sum() > 1 else order[0]
            best = objective[draw, tied[0]]
            gap = (second - best) / max(abs(best), 1e-12)
            gap_draws += 1
            tied_sizes.append(len(tied))
            if len(tied) > 1 and np.max(np.abs(prediction[draw, tied] - prediction[draw, tied[0]])) > 1e-8:
                disagreement += 1
            finite_obj = np.sort(objective[draw, np.isfinite(objective[draw])])
            later = finite_obj[finite_obj > finite_obj[0] + TIE_ATOL]
            distinct_gaps.append(
                float((later[0] - finite_obj[0]) / max(abs(finite_obj[0]), 1e-12)) if len(later) else None
            )
            for band in gap_bands:
                if gap < band:
                    gap_bands[band] += 1
            member = prediction[draw, tied]
            det_pred[draw] = member[0]
            avg_pred[draw] = member.mean(axis=0)
            uni_mean[draw] = member.mean(axis=0)
            uni_second[draw] = np.square(member).mean(axis=0)
            if np.isfinite(objective[draw, initial_winner]):
                fixed_ok.append(draw)
                fixed_rows.append(prediction[draw, initial_winner])
        if fixed_rows:
            within_vars.append(float(np.var(np.stack(fixed_rows), axis=0).mean()))

        def refit_risk(index):
            atoms = np.concatenate([initial_atoms, pool_atoms[index : index + 1]])
            labels = np.concatenate([initial_y, pool_y[index : index + 1]])
            obj, pred, _ignored = _fit_batch(atoms.reshape(1, -1), labels.reshape(1, -1), lam)
            winner = _tied_indices(obj[0], keys)[0]
            return _excess(pred[0, winner], response)

        pool_risk = [refit_risk(index) for index in range(POOL)]
        best_initial = initial_obj[0, initial_tied].min()
        unreal_index = {}
        for epsilon in epsilons:
            members = [
                index
                for index in range(len(LEAF_MAPS))
                if np.isfinite(initial_obj[0, index])
                and initial_obj[0, index] <= (1.0 + epsilon) * best_initial + TIE_ATOL
            ]
            member_pred = initial_pred[0, members]
            unreal_var = member_pred.var(axis=0) if len(members) > 1 else np.zeros(8)
            scores = unreal_var[pool_atoms]
            unreal_index[epsilon] = min(
                index for index, value in enumerate(scores) if value >= scores.max() - 1e-12
            )

        for size in sizes:
            det_var = det_pred[:size].var(axis=0)
            avg_var = avg_pred[:size].var(axis=0)
            uni_var = uni_second[:size].mean(axis=0) - np.square(uni_mean[:size].mean(axis=0))
            between_vars[size].append(float(det_var.mean()))

            def choose_id(score_by_atom):
                scores = score_by_atom[pool_atoms]
                best_score = scores.max()
                return min(index for index, value in enumerate(scores) if value >= best_score - 1e-12)

            record = {
                "det": pool_risk[choose_id(det_var)],
                "uniform": pool_risk[choose_id(uni_var)],
                "average": pool_risk[choose_id(avg_var)],
                "passive": float(np.mean(pool_risk)),
            }
            for epsilon, index in unreal_index.items():
                record[f"unreal_{float(epsilon)}"] = pool_risk[index]
            stored[size].append(record)

    cells = []
    for size in sizes:
        cells.append(
            _summarize(
                stored[size],
                epsilons,
                {
                    "design": design["name"],
                    "n": n,
                    "sigma": sigma,
                    "reps": reps,
                    "boot": size,
                    "pool": POOL,
                    "tie_frequency": {str(band): gap_bands[band] / gap_draws for band in gap_bands},
                    "mean_tied_structures": float(np.mean(tied_sizes)),
                    "prediction_disagreement_given_tie": disagreement / max(sum(1 for size in tied_sizes if size > 1), 1),
                    "median_distinct_relative_gap": float(np.median([gap for gap in distinct_gaps if gap is not None]))
                    if any(gap is not None for gap in distinct_gaps)
                    else None,
                    "within_structure_variance": float(np.mean(within_vars)) if within_vars else None,
                    "committee_variance": float(np.mean(between_vars[size])),
                    "legal_fixed_structure_rate": len(within_vars) / reps,
                },
            )
        )
    return cells[0] if boot_sizes is None else cells


def run_pilot():
    """The prespecified grid, plus one paired committee-size check on Design B."""
    designs = [make_design(name) for name in ("design_a", "design_b")]
    cells = []
    seed = SEED
    for design in designs:
        for n in SAMPLE_SIZES:
            for sigma in SIGMAS:
                cells.append(run_cell(design, n, sigma, REPS, BOOT, seed))
                seed += 1
    design_b = make_design("design_b")
    sensitivity = run_cell(
        design_b,
        8,
        0.25,
        SENSITIVITY_REPS,
        max(SENSITIVITY_BOOTS),
        SEED + 1000,
        epsilons=(1.0,),
        boot_sizes=SENSITIVITY_BOOTS,
    )
    return {
        "cells": cells,
        "sensitivity": sensitivity,
        "tie_atol": TIE_ATOL,
        "lambda": LAMBDA,
        "seed": SEED,
        "pool": POOL,
        "distributions": {"P_X": "uniform", "Q_X": "uniform", "C_X": "uniform"},
    }
