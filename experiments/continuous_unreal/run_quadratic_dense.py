"""Masked versus dense quadratic heads, then fixed-state acquisition diagnostics.

No active-learning trajectory is run. Lambda stays at 1e-4. Epsilon is not
chosen from test accuracy. New files go only under
``results/study_vision_continuous/quadratic_dense``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import entropy, spearmanr

from experiments.continuous_unreal.common import (
    feature_matrix,
    json_ready,
    nested_label_positions,
    unlabeled_positions,
)
from src.utils.acquisition import choose_maximum
from src.utils.masked_head import logits
from src.utils.quadratic_dense import (
    batched_dense_bootstrap,
    dense_committee,
    dense_logits,
    dense_weights,
    fit_dense_quadratic,
    one_step_dense_weights,
)
from src.utils.quadratic_head import (
    batched_quadratic_bootstrap,
    fit_quadratic,
    one_step_weights,
    quadratic_committee,
    quadratic_weights,
)

BUDGETS = (40, 60, 100, 150, 200, 500, 1000)
MECHANISM_BUDGETS = (40, 100, 200)
EPSILONS = (0.05, 0.10, 0.20, 0.50)
COMMITTEE_SIZES = (128, 256, 512, 1024, 2048, 4096)
SPEARMAN_TARGET = 0.95
SWEEP_SEEDS = (0, 1, 2, 3, 4)
SWEEP_BUDGETS = (40, 100, 200)
SEEDS = tuple(range(25))
CLASSES = 10
CLASS_NAMES = {
    "cifar10": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
    "stl10": ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"],
}
HEADS = ("masked", "dense")
METHODS = (
    ("anchored_bootstrap", None, True),
    ("ordinary_bootstrap", None, False),
    ("quadratic_eps0.05", 0.05, None),
    ("quadratic_eps0.10", 0.10, None),
    ("quadratic_eps0.20", 0.20, None),
    ("quadratic_eps0.50", 0.50, None),
)


def stream(*parts) -> np.random.Generator:
    text = "quadratic-dense:" + ":".join(str(part) for part in parts)
    digest = hashlib.sha256(text.encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def refuse_preserved(path: Path) -> None:
    parts = path.resolve().parts
    if "quadratic_dense" not in parts:
        raise SystemExit(f"refusing to write outside quadratic_dense: {path}")
    blocked = {
        "quadratic_pilot",
        "quadratic_mechanism",
        "quadratic_validation",
        "sampler_followup",
        "validation",
    }
    if blocked.intersection(parts):
        raise SystemExit(f"refusing to write into a preserved directory: {path}")


def safe_spearman(left: np.ndarray, right: np.ndarray):
    if np.std(left) <= 1e-15 or np.std(right) <= 1e-15:
        return None
    value = spearmanr(left, right).correlation
    if value is None or not np.isfinite(value):
        return None
    return float(value)


def mean_std(values) -> dict:
    array = np.asarray([value for value in values if value is not None and np.isfinite(value)], dtype=float)
    return {
        "mean": None if array.size == 0 else float(array.mean()),
        "std": None if array.size < 2 else float(array.std(ddof=1)),
        "n": int(array.size),
    }


def paired(left, right) -> dict:
    delta = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    return {
        "mean": float(delta.mean()),
        "std": float(delta.std(ddof=1)) if delta.size > 1 else None,
        "n": int(delta.size),
        "positive": int(np.sum(delta > 0)),
    }


def top_indices(scores: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-scores, kind="mergesort")[:k]


def jaccard(left: np.ndarray, right: np.ndarray) -> float:
    a = set(int(item) for item in left)
    b = set(int(item) for item in right)
    union = a | b
    return 1.0 if not union else len(a & b) / len(union)


def vote_counts(predictions: np.ndarray) -> np.ndarray:
    rows, _members = predictions.shape
    votes = np.zeros((rows, CLASSES), dtype=np.int32)
    grid = np.broadcast_to(np.arange(rows)[:, None], predictions.shape)
    np.add.at(votes, (grid.ravel(), predictions.ravel().astype(int)), 1)
    return votes


def score_predictions(predictions: np.ndarray, rng: np.random.Generator) -> dict:
    counts = vote_counts(predictions)
    members = predictions.shape[1]
    probabilities = counts / members
    scores = entropy(probabilities.T)
    agreements = np.sum(counts * (counts - 1) / 2.0, axis=1)
    total_pairs = members * (members - 1) / 2.0
    choice, ties, margin = choose_maximum(scores, rng)
    top20 = top_indices(scores, 20)
    return {
        "scores": scores,
        "probabilities": probabilities,
        "choice": int(choice),
        "ties": int(ties),
        "margin": float(margin),
        "disagreement": float(np.mean(1.0 - agreements / total_pairs)),
        "mean_entropy": float(np.mean(scores)),
        "unanimous_fraction": float(np.mean(scores <= 1e-12)),
        "top20": top20,
        "top20_boundary_ties": int(np.sum(np.abs(scores - scores[top20[-1]]) <= 1e-12)),
    }


def compare_scores(left: dict, right: dict) -> dict:
    return {
        "spearman": safe_spearman(left["scores"], right["scores"]),
        "top20_jaccard": jaccard(left["top20"], right["top20"]),
        "same_selection": bool(left["choice"] == right["choice"]),
        "vote_tv": float(np.mean(0.5 * np.abs(left["probabilities"] - right["probabilities"]).sum(axis=1))),
    }


def class_recall(predicted: np.ndarray, labels: np.ndarray) -> list:
    predicted = np.asarray(predicted).reshape(-1).astype(int)
    labels = np.asarray(labels).reshape(-1).astype(int)
    recall = []
    for class_index in range(CLASSES):
        mask = labels == class_index
        recall.append(None if not np.any(mask) else float(np.mean(predicted[mask] == class_index)))
    return recall


def single_metrics(scores: torch.Tensor, labels: np.ndarray) -> dict:
    predicted = scores.argmax(dim=-1).detach().cpu().numpy()
    label_tensor = torch.as_tensor(labels, dtype=torch.long)
    one_hot = torch.nn.functional.one_hot(label_tensor, num_classes=CLASSES).to(dtype=scores.dtype)
    mse = float(((scores - one_hot) ** 2).sum(dim=-1).mean())
    accuracy = float(np.mean(predicted == np.asarray(labels)))
    return {"accuracy": accuracy, "mse": mse, "class_recall": class_recall(predicted, labels)}


def batch_gain(scores: torch.Tensor, labels: np.ndarray, base_accuracy: float, base_mse: float):
    label_tensor = torch.as_tensor(labels, dtype=torch.long)
    predicted = scores.argmax(dim=-1)
    accuracy = predicted.eq(label_tensor[None, :]).to(dtype=torch.float64).mean(dim=-1)
    one_hot = torch.nn.functional.one_hot(label_tensor, num_classes=CLASSES).to(dtype=scores.dtype)
    mse = ((scores - one_hot[None, :, :]) ** 2).sum(dim=-1).mean(dim=-1)
    gain = accuracy.detach().cpu().numpy() - base_accuracy
    reduction = base_mse - mse.detach().cpu().numpy()
    return gain, reduction


def utility_record(scores: np.ndarray, choice: int, gain: np.ndarray, reduction: np.ndarray) -> dict:
    record = {
        "spearman_accuracy": safe_spearman(scores, gain),
        "spearman_mse": safe_spearman(scores, reduction),
        "selected_accuracy_gain": float(gain[choice]),
        "selected_mse_reduction": float(reduction[choice]),
        "selected_accuracy_rank": int(np.sum(gain > gain[choice] + 1e-15)) + 1,
    }
    for k in (1, 5, 20):
        chosen = top_indices(scores, k)
        record[f"top{k}_accuracy_gain"] = float(np.mean(gain[chosen]))
        record[f"top{k}_mse_reduction"] = float(np.mean(reduction[chosen]))
    return record


def spectrum(eigenvalues: torch.Tensor, lam: float) -> dict:
    values = eigenvalues.detach().cpu().numpy()
    floor = 2.0 * lam * 1.01
    smallest = float(values.min())
    largest = float(values.max())
    return {
        "lambda_min": smallest,
        "lambda_max": largest,
        "condition_number": None if smallest <= 0 else largest / smallest,
        "ridge_floor_directions": int(np.sum(values <= floor)),
        "gram_rank": int(np.sum(values / 2.0 - lam > 1e-8)),
    }


def masked_predictions(fit, weights: torch.Tensor, features: torch.Tensor) -> np.ndarray:
    from src.utils.acquisition import class_predictions

    return class_predictions(fit, weights, features)


def dense_predictions(weights: torch.Tensor, features: torch.Tensor) -> np.ndarray:
    scores = dense_logits(features, weights)
    if weights.ndim == 2:
        return scores.argmax(dim=-1).detach().cpu().numpy()[:, None]
    return scores.argmax(dim=-1).detach().cpu().numpy().T


def evaluate_split(kind: str, fit, features: torch.Tensor, labels: np.ndarray) -> dict:
    if kind == "masked":
        scores = logits(features, fit.weights, fit.identity)
    else:
        scores = dense_logits(features, fit.weights)
    return single_metrics(scores, labels)


def fit_head(kind: str, features: torch.Tensor, labels: np.ndarray, identity: torch.Tensor):
    label_tensor = torch.tensor(labels, dtype=torch.long)
    started = time.perf_counter()
    if kind == "masked":
        fit = fit_quadratic(features, label_tensor, identity)
        spec = spectrum(fit.eigenvalues, fit.lam)
    else:
        fit = fit_dense_quadratic(features, label_tensor, CLASSES)
        spec = spectrum(fit.eigenvalues, fit.lam)
        spec["full_hessian_multiplicity"] = CLASSES
    elapsed = time.perf_counter() - started
    if fit.gradient_norm > 1e-6:
        raise RuntimeError(f"{kind} gradient norm is {fit.gradient_norm}")
    return fit, spec, elapsed


def draw_method(kind, fit, labeled_features, labeled_labels, epsilon, anchored, count, rng):
    if kind == "masked":
        if epsilon is None:
            weights, seconds = batched_quadratic_bootstrap(
                labeled_features, labeled_labels, fit.identity, count, rng, anchored=anchored
            )
            return weights, seconds, None
        committee = quadratic_committee(fit, epsilon, count, rng)
        if float(committee["quad_form"].max()) > 2.0 + 1e-4 or committee["identity_error"] > 1e-5:
            raise RuntimeError(
                f"masked committee failed membership quad {float(committee['quad_form'].max())} "
                f"identity {committee['identity_error']}"
            )
        return committee["weights"], float(committee["seconds"]), committee
    if epsilon is None:
        weights, seconds = batched_dense_bootstrap(
            labeled_features, labeled_labels, CLASSES, count, rng, anchored=anchored
        )
        return weights, seconds, None
    committee = dense_committee(fit, epsilon, count, rng)
    if float(committee["quad_form"].max()) > 2.0 + 1e-4 or committee["identity_error"] > 1e-5:
        raise RuntimeError(
            f"dense committee failed membership quad {float(committee['quad_form'].max())} "
            f"identity {committee['identity_error']}"
        )
    if not bool(torch.all(committee["inside_sublevel"])):
        raise RuntimeError("dense committee left the ellipsoid")
    return committee["weights"], float(committee["seconds"]), committee


def predictions_for(kind, fit, weights, features):
    if kind == "masked":
        return masked_predictions(fit, weights, features)
    return dense_predictions(weights, features)


def one_step_gain(kind, fit, labeled_features, labeled_labels, candidate_features, candidate_labels, diagnostic_features, diagnostic_labels):
    if kind == "masked":
        base_scores = logits(diagnostic_features, fit.weights, fit.identity)
        updated = one_step_weights(
            labeled_features,
            labeled_labels,
            candidate_features,
            torch.tensor(candidate_labels, dtype=torch.long),
            fit.identity,
        )
        new_scores = logits(diagnostic_features, updated, fit.identity)
    else:
        base_scores = dense_logits(diagnostic_features, fit.weights)
        updated = one_step_dense_weights(
            labeled_features,
            labeled_labels,
            candidate_features,
            torch.tensor(candidate_labels, dtype=torch.long),
            CLASSES,
        )
        new_scores = dense_logits(diagnostic_features, updated)
    base = single_metrics(base_scores, diagnostic_labels)
    gain, reduction = batch_gain(new_scores, diagnostic_labels, base["accuracy"], base["mse"])
    return base, gain, reduction


def load_diagnostic(root: Path, dataset: str) -> dict:
    path = root / "results/study_vision_continuous/quadratic_mechanism" / f"diagnostic_{dataset}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"missing diagnostic cache {path}")
    diagnostic = torch.load(path, map_location="cpu")
    if float(diagnostic["feature_check_max_abs_diff"]) > 1e-3:
        raise RuntimeError("diagnostic cache failed its pool-feature check")
    return diagnostic


def run_random_labeling(dataset, pool_features, pool_labels, test_features, test_labels, diagnostic, identity) -> list:
    rows = []
    for seed in SEEDS:
        nested = nested_label_positions(pool_labels, list(BUDGETS), seed=seed)
        if seed == 0:
            full = set(nested[1000].tolist())
            if full != set(range(pool_labels.shape[0])):
                raise RuntimeError("the size-1000 nested set is not the full pool")
        for size in BUDGETS:
            labeled = nested[size]
            labeled_features = pool_features[labeled]
            labeled_labels = pool_labels[labeled]
            for kind in HEADS:
                solve_started = time.perf_counter()
                if kind == "masked":
                    quadratic_weights(labeled_features, torch.tensor(labeled_labels, dtype=torch.long), identity)
                else:
                    dense_weights(labeled_features, torch.tensor(labeled_labels, dtype=torch.long), CLASSES)
                solve_seconds = time.perf_counter() - solve_started
                fit, spec, elapsed = fit_head(kind, labeled_features, labeled_labels, identity)
                record = {
                    "seed": int(seed),
                    "labels": int(size),
                    "head": kind,
                    "fit_seconds": elapsed,
                    "solve_seconds": solve_seconds,
                    "objective": float(fit.objective),
                    "mse": float(fit.mse),
                    "penalty": float(fit.penalty),
                    "gradient_norm": float(fit.gradient_norm),
                    "spectrum": spec,
                    "train": evaluate_split(kind, fit, labeled_features, labeled_labels),
                    "diagnostic": evaluate_split(kind, fit, diagnostic["features"], diagnostic["labels"]),
                    "test": evaluate_split(kind, fit, test_features, test_labels),
                }
                rows.append(record)
        dense_40 = next(row for row in rows if row["seed"] == seed and row["labels"] == 40 and row["head"] == "dense")
        masked_40 = next(row for row in rows if row["seed"] == seed and row["labels"] == 40 and row["head"] == "masked")
        print(
            f"random {dataset} seed {seed} diag40 masked {masked_40['diagnostic']['accuracy']:.3f} "
            f"dense {dense_40['diagnostic']['accuracy']:.3f} "
            f"cond {dense_40['spectrum']['condition_number']:.3e}",
            flush=True,
        )
    return rows


def summarize_random(rows: list) -> dict:
    summary = {}
    for size in BUDGETS:
        block = {"heads": {}, "paired": {}}
        for kind in HEADS:
            chosen = [row for row in rows if row["labels"] == size and row["head"] == kind]
            full = [row for row in rows if row["labels"] == 1000 and row["head"] == kind]
            by_seed = {row["seed"]: row for row in full}
            block["heads"][kind] = {
                "diagnostic_accuracy": mean_std([row["diagnostic"]["accuracy"] for row in chosen]),
                "diagnostic_mse": mean_std([row["diagnostic"]["mse"] for row in chosen]),
                "test_accuracy": mean_std([row["test"]["accuracy"] for row in chosen]),
                "test_mse": mean_std([row["test"]["mse"] for row in chosen]),
                "train_accuracy": mean_std([row["train"]["accuracy"] for row in chosen]),
                "train_mse": mean_std([row["train"]["mse"] for row in chosen]),
                "fit_seconds": mean_std([row["fit_seconds"] for row in chosen]),
                "solve_seconds": mean_std([row["solve_seconds"] for row in chosen]),
                "penalty_share": mean_std(
                    [row["penalty"] / row["objective"] if row["objective"] else None for row in chosen]
                ),
                "condition_number": mean_std([row["spectrum"]["condition_number"] for row in chosen]),
                "lambda_min": mean_std([row["spectrum"]["lambda_min"] for row in chosen]),
                "gram_rank": mean_std([row["spectrum"]["gram_rank"] for row in chosen]),
                "ridge_floor_directions": mean_std([row["spectrum"]["ridge_floor_directions"] for row in chosen]),
                "diagnostic_class_recall": [
                    mean_std([row["diagnostic"]["class_recall"][class_index] for row in chosen])
                    for class_index in range(CLASSES)
                ],
                "test_class_recall": [
                    mean_std([row["test"]["class_recall"][class_index] for row in chosen])
                    for class_index in range(CLASSES)
                ],
                "diagnostic_headroom": mean_std(
                    [
                        by_seed[row["seed"]]["diagnostic"]["accuracy"] - row["diagnostic"]["accuracy"]
                        for row in chosen
                    ]
                ),
                "test_headroom": mean_std(
                    [by_seed[row["seed"]]["test"]["accuracy"] - row["test"]["accuracy"] for row in chosen]
                ),
            }
        dense = [row for row in rows if row["labels"] == size and row["head"] == "dense"]
        masked = [row for row in rows if row["labels"] == size and row["head"] == "masked"]
        dense.sort(key=lambda row: row["seed"])
        masked.sort(key=lambda row: row["seed"])
        block["paired"] = {
            "diagnostic_accuracy": paired(
                [row["diagnostic"]["accuracy"] for row in dense],
                [row["diagnostic"]["accuracy"] for row in masked],
            ),
            "test_accuracy": paired(
                [row["test"]["accuracy"] for row in dense],
                [row["test"]["accuracy"] for row in masked],
            ),
            "train_accuracy": paired(
                [row["train"]["accuracy"] for row in dense],
                [row["train"]["accuracy"] for row in masked],
            ),
            "diagnostic_mse": paired(
                [row["diagnostic"]["mse"] for row in masked],
                [row["diagnostic"]["mse"] for row in dense],
            ),
        }
        summary[str(size)] = block
    return summary


def run_sweep(dataset, pool_features, pool_labels, identity) -> list:
    rows = []
    for seed in SWEEP_SEEDS:
        nested = nested_label_positions(pool_labels, list(SWEEP_BUDGETS), seed=seed)
        for size in SWEEP_BUDGETS:
            labeled = nested[size]
            labeled_features = pool_features[labeled]
            labeled_labels = pool_labels[labeled]
            fit, _spec, _elapsed = fit_head("dense", labeled_features, labeled_labels, identity)
            unlabeled = unlabeled_positions(pool_features.shape[0], labeled)
            unlabeled_features = pool_features[unlabeled]
            label_tensor = torch.tensor(labeled_labels, dtype=torch.long)
            for epsilon in EPSILONS:
                for committee_size in COMMITTEE_SIZES:
                    scored = []
                    for replicate in (0, 1):
                        rng = stream(dataset, "sweep", seed, size, f"{epsilon:.2f}", committee_size, replicate)
                        weights, seconds, committee = draw_method(
                            "dense", fit, labeled_features, label_tensor, epsilon, None, committee_size, rng
                        )
                        predictions = predictions_for("dense", fit, weights, unlabeled_features)
                        scored.append(score_predictions(predictions, rng))
                        quad_max = float(committee["quad_form"].max())
                        rows.append(
                            {
                                "seed": int(seed),
                                "labels": int(size),
                                "epsilon": float(epsilon),
                                "committee_size": int(committee_size),
                                "replicate": int(replicate),
                                "seconds": float(seconds),
                                "quad_form_mean": float(committee["quad_form"].mean()),
                                "quad_form_max": quad_max,
                                "identity_error": float(committee["identity_error"]),
                                "mean_entropy": scored[-1]["mean_entropy"],
                                "disagreement": scored[-1]["disagreement"],
                                "unanimous_fraction": scored[-1]["unanimous_fraction"],
                            }
                        )
                    agreement = compare_scores(scored[0], scored[1])
                    rows.append(
                        {
                            "seed": int(seed),
                            "labels": int(size),
                            "epsilon": float(epsilon),
                            "committee_size": int(committee_size),
                            "replicate": "pair",
                            "spearman": agreement["spearman"],
                            "top20_jaccard": agreement["top20_jaccard"],
                            "same_selection": agreement["same_selection"],
                            "vote_tv": agreement["vote_tv"],
                        }
                    )
            print(f"sweep {dataset} seed {seed} labels {size}", flush=True)
    return rows


def choose_committee_size(rows: list) -> dict:
    report = {}
    chosen = None
    for committee_size in COMMITTEE_SIZES:
        pairs = [
            row["spearman"]
            for row in rows
            if row["committee_size"] == committee_size and row["replicate"] == "pair"
        ]
        finite = [value for value in pairs if value is not None]
        minimum = min(finite) if finite and len(finite) == len(pairs) else None
        by_epsilon = {}
        for epsilon in EPSILONS:
            values = [
                row["spearman"]
                for row in rows
                if row["committee_size"] == committee_size
                and row["replicate"] == "pair"
                and row["epsilon"] == epsilon
            ]
            by_epsilon[f"{epsilon:.2f}"] = mean_std(values) | {
                "min": None if any(value is None for value in values) or not values else float(min(values))
            }
        report[str(committee_size)] = {
            "min_spearman": minimum,
            "mean_spearman": mean_std(pairs)["mean"],
            "undefined": int(sum(value is None for value in pairs)),
            "n": len(pairs),
            "by_epsilon": by_epsilon,
            "mean_top20_jaccard": mean_std(
                [
                    row["top20_jaccard"]
                    for row in rows
                    if row["committee_size"] == committee_size and row["replicate"] == "pair"
                ]
            ),
            "mean_seconds": mean_std(
                [
                    row["seconds"]
                    for row in rows
                    if row["committee_size"] == committee_size and row["replicate"] != "pair"
                ]
            ),
        }
        if chosen is None and minimum is not None and minimum >= SPEARMAN_TARGET:
            chosen = committee_size
    stable = chosen is not None
    if chosen is None:
        chosen = COMMITTEE_SIZES[-1]
    return {"chosen": int(chosen), "stable": bool(stable), "target": SPEARMAN_TARGET, "sizes": report}


def pack_replicate(scored, unlabeled, pool_labels, seconds, omitted, committee, gain, reduction) -> dict:
    choice = scored["choice"]
    membership = None
    if committee is not None and "inside_sublevel" in committee:
        membership = {
            "inside_fraction": float(committee["inside_sublevel"].double().mean()),
            "quad_form_mean": float(committee["quad_form"].mean()),
            "quad_form_max": float(committee["quad_form"].max()),
            "identity_error": float(committee["identity_error"]),
        }
    return {
        "choice_local": int(choice),
        "choice_pool_row": int(unlabeled[choice]),
        "choice_class": int(pool_labels[unlabeled[choice]]),
        "ties": scored["ties"],
        "margin": scored["margin"],
        "mean_entropy": scored["mean_entropy"],
        "disagreement": scored["disagreement"],
        "unanimous_fraction": scored["unanimous_fraction"],
        "committee_seconds": float(seconds),
        "omitted_class_fraction": None if omitted is None else float(omitted),
        "membership": membership,
        "top20_pool_rows": unlabeled[scored["top20"]].astype(int).tolist(),
        "top20_boundary_ties": scored["top20_boundary_ties"],
        "utility": utility_record(scored["scores"], choice, gain, reduction),
    }


def omitted_fraction(kind, weights, labels) -> float | None:
    present = np.unique(labels)
    if kind == "dense":
        column_max = weights.abs().amax(dim=1)
        return float((column_max[:, present] <= 1e-8).any(dim=1).double().mean())
    return None


def run_mechanism(dataset, pool_features, pool_labels, diagnostic, identity, committee_size: int) -> list:
    states = []
    for seed in SEEDS:
        nested = nested_label_positions(pool_labels, list(MECHANISM_BUDGETS), seed=seed)
        for size in MECHANISM_BUDGETS:
            labeled = nested[size]
            labeled_features = pool_features[labeled]
            labeled_labels = pool_labels[labeled]
            label_tensor = torch.tensor(labeled_labels, dtype=torch.long)
            unlabeled = unlabeled_positions(pool_features.shape[0], labeled)
            unlabeled_features = pool_features[unlabeled]
            candidate_labels = pool_labels[unlabeled]
            state = {"seed": int(seed), "labels": int(size), "candidate_count": int(unlabeled.shape[0]), "heads": {}}
            for kind in HEADS:
                fit, _spec, _elapsed = fit_head(kind, labeled_features, labeled_labels, identity)
                base, gain, reduction = one_step_gain(
                    kind,
                    fit,
                    labeled_features,
                    label_tensor,
                    unlabeled_features,
                    candidate_labels,
                    diagnostic["features"],
                    diagnostic["labels"],
                )
                methods = {}
                draws = {}
                held_scores = {}
                for name, epsilon, anchored in METHODS:
                    replicates = []
                    scored_reps = []
                    for replicate in (0, 1):
                        rng = stream(dataset, "mechanism", seed, size, kind, name, replicate)
                        weights, seconds, committee = draw_method(
                            kind,
                            fit,
                            labeled_features,
                            label_tensor,
                            epsilon,
                            anchored,
                            committee_size,
                            rng,
                        )
                        predictions = predictions_for(kind, fit, weights, unlabeled_features)
                        scored = score_predictions(predictions, rng)
                        omitted = None
                        if epsilon is None and kind == "dense":
                            omitted = omitted_fraction(kind, weights, labeled_labels)
                        if epsilon is None and kind == "masked":
                            present = np.unique(labeled_labels)
                            supports = [
                                torch.nonzero(identity[:, class_index] > 0.5, as_tuple=False).flatten()
                                for class_index in range(CLASSES)
                            ]
                            missing = torch.zeros(weights.shape[0], dtype=torch.bool)
                            for class_index in present:
                                missing |= weights[:, supports[class_index]].abs().amax(dim=1) <= 1e-8
                            omitted = float(missing.double().mean())
                        replicates.append(
                            pack_replicate(
                                scored, unlabeled, pool_labels, seconds, omitted, committee, gain, reduction
                            )
                        )
                        scored_reps.append(scored)
                    methods[name] = {
                        "replicates": replicates,
                        "within": compare_scores(scored_reps[0], scored_reps[1]),
                    }
                    draws[name] = scored_reps
                    held_scores[name] = scored_reps[0]["scores"]
                between = {}
                names = [name for name, _epsilon, _anchored in METHODS]
                for left_index, left_name in enumerate(names):
                    for right_name in names[left_index + 1 :]:
                        between[f"{left_name}__{right_name}"] = compare_scores(
                            draws[left_name][0], draws[right_name][0]
                        )
                random_rng = stream(dataset, "mechanism", seed, size, kind, "random", 0)
                random_choice = int(random_rng.integers(0, gain.shape[0]))
                state["heads"][kind] = {
                    "diagnostic_accuracy": base["accuracy"],
                    "diagnostic_mse": base["mse"],
                    "random_accuracy_gain": float(gain.mean()),
                    "random_mse_reduction": float(reduction.mean()),
                    "oracle_accuracy_gain": float(gain.max()),
                    "oracle_mse_reduction": float(reduction.max()),
                    "gain_std": float(gain.std()),
                    "accuracy_gain_positive_fraction": float(np.mean(gain > 1e-15)),
                    "accuracy_gain_zero_fraction": float(np.mean(np.abs(gain) <= 1e-15)),
                    "random_selected_accuracy_gain": float(gain[random_choice]),
                    "random_selected_class": int(candidate_labels[random_choice]),
                    "methods": methods,
                    "between_replicate0": between,
                    "replicate0_scores": held_scores,
                }
            cross = {}
            for name, _epsilon, _anchored in METHODS:
                masked_choice = state["heads"]["masked"]["methods"][name]["replicates"][0]["choice_pool_row"]
                dense_choice = state["heads"]["dense"]["methods"][name]["replicates"][0]["choice_pool_row"]
                masked_top = state["heads"]["masked"]["methods"][name]["replicates"][0]["top20_pool_rows"]
                dense_top = state["heads"]["dense"]["methods"][name]["replicates"][0]["top20_pool_rows"]
                cross[name] = {
                    "same_selection": bool(masked_choice == dense_choice),
                    "top20_jaccard": jaccard(np.asarray(masked_top), np.asarray(dense_top)),
                    "spearman": safe_spearman(
                        state["heads"]["masked"]["replicate0_scores"][name],
                        state["heads"]["dense"]["replicate0_scores"][name],
                    ),
                }
            for kind in HEADS:
                state["heads"][kind].pop("replicate0_scores")
            state["masked_versus_dense"] = cross
            print(
                f"mechanism {dataset} seed {seed} n={size} "
                f"oracle dense {state['heads']['dense']['oracle_accuracy_gain']:+.4f} "
                f"masked {state['heads']['masked']['oracle_accuracy_gain']:+.4f}",
                flush=True,
            )
            states.append(state)
    return states


def summarize_mechanism(states: list) -> dict:
    summary = {}
    for size in MECHANISM_BUDGETS:
        chosen = [state for state in states if state["labels"] == size]
        block = {"heads": {}}
        for kind in HEADS:
            methods = {}
            for name, _epsilon, _anchored in METHODS:
                methods[name] = {
                    "within_spearman": mean_std(
                        [state["heads"][kind]["methods"][name]["within"]["spearman"] for state in chosen]
                    ),
                    "within_top20_jaccard": mean_std(
                        [state["heads"][kind]["methods"][name]["within"]["top20_jaccard"] for state in chosen]
                    ),
                    "within_same_selection": mean_std(
                        [
                            float(state["heads"][kind]["methods"][name]["within"]["same_selection"])
                            for state in chosen
                        ]
                    ),
                    "disagreement": mean_std(
                        [state["heads"][kind]["methods"][name]["replicates"][0]["disagreement"] for state in chosen]
                    ),
                    "mean_entropy": mean_std(
                        [state["heads"][kind]["methods"][name]["replicates"][0]["mean_entropy"] for state in chosen]
                    ),
                    "unanimous_fraction": mean_std(
                        [
                            state["heads"][kind]["methods"][name]["replicates"][0]["unanimous_fraction"]
                            for state in chosen
                        ]
                    ),
                    "spearman_accuracy": mean_std(
                        [
                            state["heads"][kind]["methods"][name]["replicates"][0]["utility"]["spearman_accuracy"]
                            for state in chosen
                        ]
                    ),
                    "spearman_mse": mean_std(
                        [
                            state["heads"][kind]["methods"][name]["replicates"][0]["utility"]["spearman_mse"]
                            for state in chosen
                        ]
                    ),
                    "selected_accuracy_gain": mean_std(
                        [
                            state["heads"][kind]["methods"][name]["replicates"][0]["utility"][
                                "selected_accuracy_gain"
                            ]
                            for state in chosen
                        ]
                    ),
                    "top20_accuracy_gain": mean_std(
                        [
                            state["heads"][kind]["methods"][name]["replicates"][0]["utility"]["top20_accuracy_gain"]
                            for state in chosen
                        ]
                    ),
                    "selected_accuracy_rank": mean_std(
                        [
                            state["heads"][kind]["methods"][name]["replicates"][0]["utility"]["selected_accuracy_rank"]
                            for state in chosen
                        ]
                    ),
                    "omitted_class_fraction": mean_std(
                        [
                            state["heads"][kind]["methods"][name]["replicates"][0]["omitted_class_fraction"]
                            for state in chosen
                        ]
                    ),
                }
            pair_summary = {}
            for pair in chosen[0]["heads"][kind]["between_replicate0"]:
                pair_summary[pair] = {
                    "spearman": mean_std(
                        [state["heads"][kind]["between_replicate0"][pair]["spearman"] for state in chosen]
                    ),
                    "top20_jaccard": mean_std(
                        [state["heads"][kind]["between_replicate0"][pair]["top20_jaccard"] for state in chosen]
                    ),
                    "same_selection": mean_std(
                        [
                            float(state["heads"][kind]["between_replicate0"][pair]["same_selection"])
                            for state in chosen
                        ]
                    ),
                    "vote_tv": mean_std(
                        [state["heads"][kind]["between_replicate0"][pair]["vote_tv"] for state in chosen]
                    ),
                }
            block["heads"][kind] = {
                "methods": methods,
                "between_replicate0": pair_summary,
                "random_accuracy_gain": mean_std([state["heads"][kind]["random_accuracy_gain"] for state in chosen]),
                "oracle_accuracy_gain": mean_std([state["heads"][kind]["oracle_accuracy_gain"] for state in chosen]),
                "gain_std": mean_std([state["heads"][kind]["gain_std"] for state in chosen]),
                "random_selected_accuracy_gain": mean_std(
                    [state["heads"][kind]["random_selected_accuracy_gain"] for state in chosen]
                ),
                "diagnostic_accuracy": mean_std([state["heads"][kind]["diagnostic_accuracy"] for state in chosen]),
                "accuracy_gain_zero_fraction": mean_std(
                    [state["heads"][kind]["accuracy_gain_zero_fraction"] for state in chosen]
                ),
            }
        cross = {}
        for name, _epsilon, _anchored in METHODS:
            cross[name] = {
                "same_selection": mean_std(
                    [float(state["masked_versus_dense"][name]["same_selection"]) for state in chosen]
                ),
                "top20_jaccard": mean_std(
                    [state["masked_versus_dense"][name]["top20_jaccard"] for state in chosen]
                ),
                "spearman": mean_std([state["masked_versus_dense"][name]["spearman"] for state in chosen]),
            }
        block["masked_versus_dense"] = cross
        summary[str(size)] = block
    return summary


def write_figures(dataset: str, random_summary: dict, sweep_summary: dict, mechanism_summary: dict, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    budgets = list(BUDGETS)
    figure, axis = plt.subplots(figsize=(7.4, 4.2))
    for kind, marker in (("masked", "o"), ("dense", "s")):
        means = [random_summary[str(size)]["heads"][kind]["diagnostic_accuracy"]["mean"] for size in budgets]
        stds = [random_summary[str(size)]["heads"][kind]["diagnostic_accuracy"]["std"] for size in budgets]
        axis.errorbar(budgets, means, yerr=stds, marker=marker, label=kind, capsize=3)
    axis.set_xlabel("Labeled pool images")
    axis.set_ylabel("Diagnostic accuracy")
    axis.set_title(f"{dataset}: random labeling")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output / f"{dataset}_random_accuracy.png", dpi=140)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7.4, 4.2))
    for kind, marker in (("masked", "o"), ("dense", "s")):
        means = [random_summary[str(size)]["heads"][kind]["condition_number"]["mean"] for size in budgets]
        axis.plot(budgets, means, marker=marker, label=kind)
    axis.set_yscale("log")
    axis.set_xlabel("Labeled pool images")
    axis.set_ylabel("Hessian condition number")
    axis.set_title(f"{dataset}: conditioning")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output / f"{dataset}_condition.png", dpi=140)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7.4, 4.2))
    sizes = [int(size) for size in sweep_summary["sizes"]]
    for epsilon in EPSILONS:
        means = [
            sweep_summary["sizes"][str(size)]["by_epsilon"][f"{epsilon:.2f}"]["mean"] or 0.0 for size in sizes
        ]
        axis.plot(sizes, means, marker="o", label=f"ε={epsilon:.2f}")
    axis.axhline(SPEARMAN_TARGET, color="black", linewidth=0.7, linestyle="--")
    axis.set_xscale("log")
    axis.set_xlabel("Committee size")
    axis.set_ylabel("Mean replicate Spearman")
    axis.set_title(f"{dataset}: dense ranking reproducibility")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output / f"{dataset}_committee_size.png", dpi=140)
    plt.close(figure)

    names = [name for name, _epsilon, _anchored in METHODS]
    short = ["anchored", "ordinary", "0.05", "0.10", "0.20", "0.50"]
    figure, axis = plt.subplots(figsize=(8.0, 4.2))
    positions = np.arange(len(names))
    width = 0.36
    for offset, kind in enumerate(HEADS):
        means = [
            mechanism_summary["40"]["heads"][kind]["methods"][name]["spearman_accuracy"]["mean"] or 0.0
            for name in names
        ]
        axis.bar(positions + (offset - 0.5) * width, means, width=width, label=kind)
    axis.axhline(0.0, color="black", linewidth=0.6)
    axis.set_xticks(positions)
    axis.set_xticklabels(short)
    axis.set_ylabel("Spearman, entropy vs one-step gain")
    axis.set_title(f"{dataset}: acquisition utility at 40 labels")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output / f"{dataset}_utility.png", dpi=140)
    plt.close(figure)


def write_json(path: Path, payload) -> None:
    refuse_preserved(path)
    path.write_text(json.dumps(json_ready(payload)))
    print(f"wrote {path}", flush=True)


def run_dataset(root: Path, dataset: str) -> None:
    torch.set_num_threads(4)
    output = root / "results/study_vision_continuous/quadratic_dense"
    output.mkdir(parents=True, exist_ok=True)
    refuse_preserved(output)
    bundle_path = root / "results/study_vision_continuous" / dataset / "bundle.pt"
    print(f"loading {dataset}", flush=True)
    bundle = torch.load(bundle_path, map_location="cpu")
    identity = bundle["identity"].to(dtype=torch.float64)
    per_class = identity.sum(dim=0)
    if identity.shape != (160, 10) or not torch.allclose(per_class, torch.full((10,), 16.0, dtype=per_class.dtype)):
        raise RuntimeError(f"unexpected prototype mask {tuple(identity.shape)} {per_class.tolist()}")
    pool_features = feature_matrix(bundle, bundle["df_pool"])
    test_features = feature_matrix(bundle, bundle["df_test"])
    pool_labels = np.asarray(bundle["df_pool"]["Y"], dtype=int)
    test_labels = np.asarray(bundle["df_test"]["Y"], dtype=int)
    diagnostic = load_diagnostic(root, dataset)
    random_path = output / f"{dataset}_random.json"
    if random_path.exists():
        random_rows = json.loads(random_path.read_text())
        print(f"loaded {random_path}", flush=True)
    else:
        random_rows = run_random_labeling(
            dataset, pool_features, pool_labels, test_features, test_labels, diagnostic, identity
        )
        write_json(random_path, random_rows)
    random_summary = summarize_random(random_rows)
    sweep_path = output / f"{dataset}_sweep.json"
    if sweep_path.exists():
        sweep_rows = json.loads(sweep_path.read_text())
        print(f"loaded {sweep_path}", flush=True)
    else:
        sweep_rows = run_sweep(dataset, pool_features, pool_labels, identity)
        write_json(sweep_path, sweep_rows)
    sweep_summary = choose_committee_size(sweep_rows)
    print(
        f"committee size {dataset} chosen {sweep_summary['chosen']} stable {sweep_summary['stable']}",
        flush=True,
    )
    mechanism_path = output / f"{dataset}_mechanism.json"
    if mechanism_path.exists():
        mechanism_states = json.loads(mechanism_path.read_text())
        print(f"loaded {mechanism_path}", flush=True)
    else:
        mechanism_states = run_mechanism(
            dataset, pool_features, pool_labels, diagnostic, identity, sweep_summary["chosen"]
        )
        write_json(mechanism_path, mechanism_states)
    mechanism_summary = summarize_mechanism(mechanism_states)
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    write_figures(dataset, random_summary, sweep_summary, mechanism_summary, figure_dir)
    payload = {
        "dataset": dataset,
        "class_names": CLASS_NAMES[dataset],
        "design": {
            "lambda": 1e-4,
            "parameters": {"masked": 160, "dense": 1600},
            "budgets": list(BUDGETS),
            "seeds": len(SEEDS),
            "labeled_states": "nested_label_positions shared by both heads. Size 40 of seeds 0-4 matches the quadratic pilot.",
            "diagnostic": "representation_validation, 500 images. Untouched by regularization or epsilon choices.",
            "test_policy": "Official test metrics are reported and are not used to choose lambda, epsilon, or committee size.",
            "committee_size_rule": (
                f"Smallest of {list(COMMITTEE_SIZES)} whose minimum replicate Spearman on seeds 0-4, "
                f"budgets {list(SWEEP_BUDGETS)}, and all four epsilons is at least {SPEARMAN_TARGET}."
            ),
            "bootstrap": "Batched sufficient-statistic ridge. Anchored keeps one row from each class. Ordinary can omit a class.",
            "trajectories": "none",
            "epsilon_policy": "All four epsilons are reported. None is selected.",
        },
        "random_summary": random_summary,
        "sweep_summary": sweep_summary,
        "mechanism_summary": mechanism_summary,
    }
    write_json(output / f"{dataset}_summary.json", payload)
    for size in (40, 200, 1000):
        paired_row = random_summary[str(size)]["paired"]["diagnostic_accuracy"]
        print(
            f"PAIRED_DIAG {dataset} n={size} {paired_row['mean']:+.4f} ± {paired_row['std']:.4f} "
            f"positive {paired_row['positive']}/25",
            flush=True,
        )
    print("QUADRATIC_DENSE_TASK_DONE", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("cifar10", "stl10"), required=True)
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    run_dataset(Path(args.root), args.dataset)


if __name__ == "__main__":
    main()
