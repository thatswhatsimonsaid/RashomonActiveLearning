"""Mechanism diagnostics for the finished Quadratic-UNREAL pilot.

The pilot trajectories are read and left in place. New files go only under
``results/study_vision_continuous/quadratic_mechanism``. Cross-entropy
Continuous-UNREAL is not started, and no acquisition trajectory is run.

Study 1 scores committees on one shared labeled set per seed and budget.
Those sets are the nested uniform draws of sizes 40, 100, and 200. Size 40 is
the pilot's initial set. Sizes 100 and 200 extend that same permutation; they
are not the labeled sets of any pilot arm.

Study 2 measures the change in a separate diagnostic predictor after revealing
one candidate label. The diagnostic images are the representation-validation
split. Candidate labels are used only in that retrospective refit. They do not
enter the vote entropy.

Study 3 evaluates the quadratic head on the official test images, including the
head fit to all 1,000 pool labels, and compares class acquisition on the pilot
trajectories with class-wise test accuracy.

Study 4 times the pilot's Python bootstrap loop against a batched
sufficient-statistic solve. The pilot's recorded step times are copied from
its JSON and are not replaced.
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
from experiments.continuous_unreal.run_quadratic_pilot import membership_record
from experiments.continuous_unreal.train_disjoint import skip_stl_checksum
from src.utils.acquisition import choose_maximum, class_predictions
from src.utils.masked_head import logits
from src.utils.quadratic_head import (
    batched_quadratic_bootstrap,
    fit_quadratic,
    one_step_weights,
    quadratic_bootstrap,
    quadratic_committee,
)

EPSILONS = (0.05, 0.10, 0.20, 0.50)
COMMITTEE_SIZE = 1024
BUDGETS = (40, 100, 200)
REPLICATES = (0, 1)
TOP_KS = (1, 5, 20)
CLASSES = 10

CLASS_NAMES = {
    "cifar10": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
    "stl10": ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"],
}

DATASETS = {
    "cifar10": {
        "data_dir": "data/CIFAR10",
        "model_dir": "models/disjoint_cifar10",
        "bundle": "results/study_vision_continuous/cifar10/bundle.pt",
    },
    "stl10": {
        "data_dir": "data/STL10",
        "model_dir": "models/disjoint_stl10",
        "bundle": "results/study_vision_continuous/stl10/bundle.pt",
    },
}

METHOD_SPECS = (
    ("anchored_bootstrap", None, True),
    ("ordinary_bootstrap", None, False),
    ("quadratic_eps0.05", 0.05, None),
    ("quadratic_eps0.10", 0.10, None),
    ("quadratic_eps0.20", 0.20, None),
    ("quadratic_eps0.50", 0.50, None),
)

PILOT_FILES = {
    "random": "seed{seed}_random.json",
    "anchored_bootstrap": "seed{seed}_bootstrap.json",
    "quadratic_eps0.05": "seed{seed}_quadratic_eps0.05.json",
    "quadratic_eps0.10": "seed{seed}_quadratic_eps0.10.json",
    "quadratic_eps0.20": "seed{seed}_quadratic_eps0.20.json",
    "quadratic_eps0.50": "seed{seed}_quadratic_eps0.50.json",
}


def stream(*parts) -> np.random.Generator:
    text = "quadratic-mechanism:" + ":".join(str(part) for part in parts)
    digest = hashlib.sha256(text.encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def refuse_preserved(path: Path) -> None:
    parts = path.resolve().parts
    if "quadratic_mechanism" not in parts:
        raise SystemExit(f"refusing to write outside quadratic_mechanism: {path}")
    blocked = {"quadratic_pilot", "quadratic_validation", "sampler_followup", "validation"}
    if blocked.intersection(parts):
        raise SystemExit(f"refusing to write into a preserved directory: {path}")


def safe_spearman(left: np.ndarray, right: np.ndarray):
    if np.std(left) <= 1e-15 or np.std(right) <= 1e-15:
        return None
    value = spearmanr(left, right).correlation
    if value is None or not np.isfinite(value):
        return None
    return float(value)


def top_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Highest scores, with tied cutoff rows kept in candidate order."""
    return np.argsort(-scores, kind="mergesort")[:k]


def jaccard(left: np.ndarray, right: np.ndarray) -> float:
    a = set(int(item) for item in left)
    b = set(int(item) for item in right)
    union = a | b
    if not union:
        return 1.0
    return len(a & b) / len(union)


def vote_counts(predictions: np.ndarray, classes: int = CLASSES) -> np.ndarray:
    rows, _members = predictions.shape
    votes = np.zeros((rows, classes), dtype=np.int32)
    grid = np.broadcast_to(np.arange(rows)[:, None], predictions.shape)
    np.add.at(votes, (grid.ravel(), predictions.ravel().astype(int)), 1)
    return votes


def entropy_and_disagreement(predictions: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    counts = vote_counts(predictions)
    members = predictions.shape[1]
    probabilities = counts / members
    scores = entropy(probabilities.T)
    agreements = np.sum(counts * (counts - 1) / 2.0, axis=1)
    total_pairs = members * (members - 1) / 2.0
    disagreement = float(np.mean(1.0 - agreements / total_pairs))
    return scores, probabilities, disagreement


def omitted_class_fraction(weights: torch.Tensor, identity: torch.Tensor, labels: np.ndarray) -> float:
    """Share of members with a numerically zero block for a class that is present.

    An ordinary bootstrap can omit a class. That class block of the ridge
    solution is then exactly zero. The anchored bootstrap keeps every class.
    """
    present = np.unique(labels).tolist()
    supports = [
        torch.nonzero(identity[:, class_index] > 0.5, as_tuple=False).flatten()
        for class_index in range(identity.shape[1])
    ]
    omitted = 0
    for member in weights:
        missing = False
        for class_index in present:
            if float(member[supports[class_index]].abs().max()) <= 1e-8:
                missing = True
                break
        omitted += int(missing)
    return omitted / float(weights.shape[0])


def predictive_metrics(weights: torch.Tensor, features: torch.Tensor, labels: np.ndarray, identity: torch.Tensor):
    scores = logits(features.to(dtype=torch.float64), weights, identity)
    single = weights.ndim == 1
    if single:
        scores = scores[None, :, :]
    predicted = scores.argmax(dim=-1)
    label_tensor = torch.as_tensor(labels, dtype=torch.long)
    accuracy = predicted.eq(label_tensor[None, :]).to(dtype=torch.float64).mean(dim=-1)
    one_hot = torch.nn.functional.one_hot(label_tensor, num_classes=scores.shape[-1]).to(dtype=scores.dtype)
    mse = (scores - one_hot[None, :, :]).square().sum(dim=-1).mean(dim=-1)
    if single:
        return float(accuracy[0]), float(mse[0])
    return accuracy.detach().cpu().numpy(), mse.detach().cpu().numpy()


def class_report(predicted: np.ndarray, labels: np.ndarray) -> tuple[list, list]:
    predicted = np.asarray(predicted).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    confusion = np.zeros((CLASSES, CLASSES), dtype=np.int64)
    np.add.at(confusion, (labels.astype(int), predicted.astype(int)), 1)
    recall = []
    for class_index in range(CLASSES):
        total = int(confusion[class_index].sum())
        recall.append(None if total == 0 else float(confusion[class_index, class_index] / total))
    return recall, confusion.tolist()


def finite_mean(values) -> float | None:
    array = np.asarray([value for value in values if value is not None and np.isfinite(value)], dtype=float)
    if array.size == 0:
        return None
    return float(array.mean())


def finite_std(values) -> float | None:
    array = np.asarray([value for value in values if value is not None and np.isfinite(value)], dtype=float)
    if array.size < 2:
        return None
    return float(array.std(ddof=1))


def mean_std(values) -> dict:
    return {"mean": finite_mean(values), "std": finite_std(values), "n": int(sum(value is not None for value in values))}


def open_train(dataset: str, data_dir: Path, transform):
    from torchvision import datasets

    if dataset == "stl10":
        skip_stl_checksum(str(data_dir))
        return datasets.STL10(root=str(data_dir), split="train", download=False, transform=transform)
    return datasets.CIFAR10(root=str(data_dir), train=True, download=False, transform=transform)


def load_images(dataset_obj, indices: np.ndarray) -> torch.Tensor:
    rows = [dataset_obj[int(index)][0] for index in indices]
    return torch.stack(rows)


def similarity_rows(model, images: torch.Tensor, batch_size: int = 64) -> torch.Tensor:
    """Same prototype-similarity forward pass the bundle cache used."""
    device = next(model.parameters()).device
    model.eval()
    pieces = []
    with torch.no_grad():
        for start in range(0, images.shape[0], batch_size):
            batch = images[start : start + batch_size].to(device)
            output = model(batch, return_similarity_score_to_each_prototype=True)
            pieces.append(output["similarity_score_to_each_prototype"].detach().cpu())
    return torch.cat(pieces, dim=0).to(dtype=torch.float64)


def cache_diagnostic(root: Path, dataset: str, bundle: dict, output: Path) -> dict:
    """Featurize the representation-validation images and check the pool cache."""
    from torchvision import transforms

    spec = DATASETS[dataset]
    model_dir = root / spec["model_dir"]
    split = json.loads((model_dir / "split.json").read_text())
    validation_index = np.asarray(split["representation_validation"], dtype=int)
    pool_index = np.asarray(split["acquisition_pool"], dtype=int)
    test_index = np.asarray(split["test"], dtype=int)
    if set(validation_index.tolist()) & set(pool_index.tolist()):
        raise RuntimeError("representation validation overlaps the acquisition pool")
    # Validation and pool indices both address the official training split.
    # Test indices address the official test split, so the same integer is a
    # different image. The two official splits do not share images.
    if validation_index.shape[0] != 500 or test_index.shape[0] != 500:
        raise RuntimeError("expected 500 representation-validation images and 500 test images")
    checkpoint = Path(bundle["checkpoint"])
    print(f"diagnostic checkpoint {checkpoint}", flush=True)
    model = torch.load(checkpoint, map_location="cpu")
    model.eval()
    transform = transforms.Compose(
        [transforms.Resize((56, 56)), transforms.ToTensor()]
    )
    train = open_train(dataset, root / spec["data_dir"], transform)
    targets = np.asarray(train.targets if hasattr(train, "targets") else train.labels)
    check_ids = np.asarray(bundle["df_pool"]["image_id"][:8], dtype=int)
    recomputed = similarity_rows(model, load_images(train, check_ids))
    diffs = []
    for row, image_id in enumerate(check_ids):
        cached = np.asarray(bundle["similarity_cache"][int(image_id)], dtype=np.float64)
        diffs.append(float(np.max(np.abs(cached - recomputed[row].numpy()))))
    feature_diff = float(max(diffs))
    print(f"pool feature check max abs diff {feature_diff:.3e}", flush=True)
    if feature_diff > 1e-3:
        raise RuntimeError("recomputed pool similarities do not match the bundle cache")
    features = similarity_rows(model, load_images(train, validation_index))
    labels = targets[validation_index].astype(int)
    if features.shape != (validation_index.shape[0], bundle["identity"].shape[0]):
        raise RuntimeError(f"unexpected diagnostic feature shape {tuple(features.shape)}")
    counts = np.bincount(labels, minlength=CLASSES)
    if int(counts.min()) != 50 or int(counts.sum()) != 500:
        raise RuntimeError(f"diagnostic class counts are {counts.tolist()}")
    payload = {
        "dataset": dataset,
        "source": "representation_validation",
        "indices": validation_index,
        "labels": labels,
        "features": features,
        "class_counts": counts.tolist(),
        "feature_check_max_abs_diff": feature_diff,
        "checkpoint": str(checkpoint),
        "disjoint_from_pool": True,
        "disjoint_from_official_test": True,
    }
    refuse_preserved(output)
    torch.save(payload, output)
    print(f"wrote {output}", flush=True)
    return payload


def draw_committee(fit, labeled_features, labeled_labels, name, epsilon, anchored, rng):
    if epsilon is None:
        weights, seconds = batched_quadratic_bootstrap(
            labeled_features,
            labeled_labels,
            fit.identity,
            COMMITTEE_SIZE,
            rng,
            anchored=anchored,
        )
        membership = None
        omitted = omitted_class_fraction(weights, fit.identity, labeled_labels.detach().cpu().numpy())
    else:
        committee = quadratic_committee(fit, epsilon, COMMITTEE_SIZE, rng)
        weights = committee["weights"]
        seconds = float(committee["seconds"])
        membership = membership_record(committee)
        omitted = None
    return weights, seconds, membership, omitted


def score_draw(fit, weights, unlabeled_features, rng) -> dict:
    predictions = class_predictions(fit, weights, unlabeled_features)
    scores, probabilities, disagreement = entropy_and_disagreement(predictions)
    choice, ties, margin = choose_maximum(scores, rng)
    return {
        "scores": scores,
        "probabilities": probabilities,
        "choice": int(choice),
        "ties": int(ties),
        "margin": float(margin),
        "disagreement": disagreement,
        "mean_entropy": float(np.mean(scores)),
        "unanimous_fraction": float(np.mean(scores <= 1e-12)),
        "top20": top_indices(scores, 20),
    }


def utility_record(scores: np.ndarray, choice: int, gain: np.ndarray, reduction: np.ndarray) -> dict:
    record = {
        "spearman_accuracy": safe_spearman(scores, gain),
        "spearman_mse": safe_spearman(scores, reduction),
        "selected_accuracy_gain": float(gain[choice]),
        "selected_mse_reduction": float(reduction[choice]),
        "selected_accuracy_rank": int(np.sum(gain > gain[choice] + 1e-15)) + 1,
        "selected_mse_rank": int(np.sum(reduction > reduction[choice] + 1e-15)) + 1,
    }
    for k in TOP_KS:
        chosen = top_indices(scores, k)
        record[f"top{k}_accuracy_gain"] = float(np.mean(gain[chosen]))
        record[f"top{k}_mse_reduction"] = float(np.mean(reduction[chosen]))
    return record


def compare_draws(left: dict, right: dict) -> dict:
    return {
        "spearman": safe_spearman(left["scores"], right["scores"]),
        "top20_jaccard": jaccard(left["top20"], right["top20"]),
        "same_selection": bool(left["choice"] == right["choice"]),
        "vote_tv": float(np.mean(0.5 * np.abs(left["probabilities"] - right["probabilities"]).sum(axis=1))),
    }


def class_fraction(local_indices: np.ndarray, candidate_rows: np.ndarray, pool_labels: np.ndarray) -> list:
    classes = pool_labels[candidate_rows[np.asarray(local_indices, dtype=int)]]
    return np.bincount(classes.astype(int), minlength=CLASSES).astype(float).tolist()


def run_matched_state(dataset, seed, size, labeled, pool_features, pool_labels, identity, diagnostic) -> dict:
    labeled_features = pool_features[labeled]
    labeled_labels = torch.tensor(pool_labels[labeled], dtype=torch.long)
    unlabeled = unlabeled_positions(pool_features.shape[0], labeled)
    unlabeled_features = pool_features[unlabeled]
    fit = fit_quadratic(labeled_features, labeled_labels, identity)
    draws = {}
    for name, epsilon, anchored in METHOD_SPECS:
        replicates = []
        for replicate in REPLICATES:
            rng = stream(dataset, seed, size, name, replicate)
            weights, seconds, membership, omitted = draw_committee(
                fit, labeled_features, labeled_labels, name, epsilon, anchored, rng
            )
            scored = score_draw(fit, weights, unlabeled_features, rng)
            replicates.append(
                {
                    "scored": scored,
                    "seconds": float(seconds),
                    "membership": membership,
                    "omitted_class_fraction": None if omitted is None else float(omitted),
                }
            )
        draws[name] = replicates
    base_accuracy, base_mse = predictive_metrics(
        fit.weights, diagnostic["features"], diagnostic["labels"], identity
    )
    updated = one_step_weights(
        labeled_features,
        labeled_labels,
        unlabeled_features,
        torch.tensor(pool_labels[unlabeled], dtype=torch.long),
        identity,
    )
    new_accuracy, new_mse = predictive_metrics(
        updated, diagnostic["features"], diagnostic["labels"], identity
    )
    gain = np.asarray(new_accuracy) - base_accuracy
    reduction = base_mse - np.asarray(new_mse)
    methods = {}
    for name, replicates in draws.items():
        packed = []
        for replicate in replicates:
            scored = replicate["scored"]
            packed.append(
                {
                    "choice_local": scored["choice"],
                    "choice_pool_row": int(unlabeled[scored["choice"]]),
                    "choice_class": int(pool_labels[unlabeled[scored["choice"]]]),
                    "ties": scored["ties"],
                    "margin": scored["margin"],
                    "mean_entropy": scored["mean_entropy"],
                    "disagreement": scored["disagreement"],
                    "unanimous_fraction": scored["unanimous_fraction"],
                    "committee_seconds": replicate["seconds"],
                    "omitted_class_fraction": (
                        None if replicate["omitted_class_fraction"] is None else float(replicate["omitted_class_fraction"])
                    ),
                    "membership": replicate["membership"],
                    "top20_boundary_ties": int(np.sum(np.abs(scored["scores"] - scored["scores"][scored["top20"][-1]]) <= 1e-12)),
                    "top20_pool_rows": unlabeled[scored["top20"]].astype(int).tolist(),
                    "top20_class_counts": class_fraction(scored["top20"], unlabeled, pool_labels),
                    "utility": utility_record(scored["scores"], scored["choice"], gain, reduction),
                    "entropy": scored["scores"].tolist(),
                }
            )
        methods[name] = {
            "replicates": packed,
            "within": compare_draws(replicates[0]["scored"], replicates[1]["scored"]),
        }
    between = {}
    names = [name for name, _epsilon, _anchored in METHOD_SPECS]
    for left_index, left_name in enumerate(names):
        for right_name in names[left_index + 1 :]:
            between[f"{left_name}__{right_name}"] = compare_draws(
                draws[left_name][0]["scored"], draws[right_name][0]["scored"]
            )
    positive = float(np.mean(gain > 1e-15))
    negative = float(np.mean(gain < -1e-15))
    print(
        f"state {dataset} seed {seed} labels {size} "
        f"diagnostic {base_accuracy:.4f} gain mean {float(gain.mean()):+.5f} "
        f"oracle {float(gain.max()):+.5f} nonzero {positive + negative:.3f}",
        flush=True,
    )
    return {
        "seed": int(seed),
        "labels": int(size),
        "candidate_count": int(unlabeled.shape[0]),
        "labeled_class_counts": np.bincount(pool_labels[labeled], minlength=CLASSES).astype(int).tolist(),
        "predictor_objective": float(fit.objective),
        "predictor_gradient_norm": float(fit.gradient_norm),
        "diagnostic_accuracy": base_accuracy,
        "diagnostic_mse": base_mse,
        "random_accuracy_gain": float(gain.mean()),
        "random_mse_reduction": float(reduction.mean()),
        "oracle_accuracy_gain": float(gain.max()),
        "oracle_accuracy_count": int(np.sum(np.abs(gain - gain.max()) <= 1e-15)),
        "oracle_mse_reduction": float(reduction.max()),
        "accuracy_gain_positive_fraction": positive,
        "accuracy_gain_negative_fraction": negative,
        "accuracy_gain_zero_fraction": float(np.mean(np.abs(gain) <= 1e-15)),
        "methods": methods,
        "between_replicate0": between,
        "accuracy_gain": gain.tolist(),
        "mse_reduction": reduction.tolist(),
        "candidate_pool_rows": unlabeled.astype(int).tolist(),
    }


def trajectory_indices(payload: dict, size: int) -> np.ndarray:
    labeled = [int(index) for index in payload["initial_labeled_positions"]]
    acquired = [
        int(row["selected_pool_row"])
        for row in payload["history"]
        if row["selected_pool_row"] is not None
    ]
    if size < len(labeled) or size > len(labeled) + len(acquired):
        raise RuntimeError(f"budget {size} is outside the recorded trajectory")
    chosen = labeled + acquired[: size - len(labeled)]
    if len(set(chosen)) != size:
        raise RuntimeError("trajectory labeled set repeats a pool row")
    return np.asarray(chosen, dtype=int)


def evaluate_labeled(pool_features, pool_labels, test_features, test_labels, identity, labeled) -> dict:
    labels = torch.tensor(pool_labels[labeled], dtype=torch.long)
    fit = fit_quadratic(pool_features[labeled], labels, identity)
    accuracy, mse = predictive_metrics(fit.weights, test_features, test_labels, identity)
    predicted = class_predictions(fit, fit.weights, test_features).reshape(-1)
    recall, confusion = class_report(predicted, test_labels)
    return {
        "test_accuracy": accuracy,
        "test_mse": mse,
        "class_recall": recall,
        "confusion": confusion,
        "objective": float(fit.objective),
        "gradient_norm": float(fit.gradient_norm),
    }


def recorded_step_seconds(payload: dict) -> dict:
    steps = [float(row["seconds"]) for row in payload["history"] if row.get("selected_pool_row") is not None]
    committee = [
        float(row["committee_seconds"])
        for row in payload["history"]
        if row.get("committee_seconds") is not None
    ]
    return {
        "acquisitions": len(steps),
        "mean_step_seconds": float(np.mean(steps)) if steps else None,
        "total_step_seconds": float(np.sum(steps)) if steps else None,
        "mean_committee_seconds": float(np.mean(committee)) if committee else None,
    }


def run_representation(dataset, pool_features, pool_labels, test_features, test_labels, identity, pilot_dir: Path) -> dict:
    full_labels = torch.tensor(pool_labels, dtype=torch.long)
    full = fit_quadratic(pool_features, full_labels, identity)
    full_accuracy, full_mse = predictive_metrics(full.weights, test_features, test_labels, identity)
    full_pool_accuracy, _full_pool_mse = predictive_metrics(full.weights, pool_features, pool_labels, identity)
    predicted = class_predictions(full, full.weights, test_features).reshape(-1)
    full_recall, full_confusion = class_report(predicted, test_labels)
    nested_rows = []
    trajectory_rows = []
    recorded = {}
    for seed in range(5):
        nested = nested_label_positions(pool_labels, list(BUDGETS), seed=seed)
        for size in BUDGETS:
            evaluation = evaluate_labeled(
                pool_features, pool_labels, test_features, test_labels, identity, nested[size]
            )
            evaluation["seed"] = seed
            evaluation["labels"] = size
            evaluation["state"] = "nested_uniform"
            nested_rows.append(evaluation)
        for method, pattern in PILOT_FILES.items():
            payload = json.loads((pilot_dir / pattern.format(seed=seed)).read_text())
            if method == "random":
                recorded_initial = trajectory_indices(payload, 40)
                if not np.array_equal(np.sort(recorded_initial), np.sort(nested[40])):
                    raise RuntimeError(f"seed {seed} pilot initial set is not the nested size-40 draw")
            recorded.setdefault(method, []).append(recorded_step_seconds(payload))
            acquired = np.asarray(payload["acquired_class_counts"], dtype=float)
            start = None
            end = None
            for size in BUDGETS:
                labeled = trajectory_indices(payload, size)
                evaluation = evaluate_labeled(
                    pool_features, pool_labels, test_features, test_labels, identity, labeled
                )
                evaluation["seed"] = seed
                evaluation["labels"] = size
                evaluation["method"] = method
                evaluation["state"] = "pilot_trajectory"
                trajectory_rows.append(evaluation)
                if size == 40:
                    start = evaluation
                if size == 200:
                    end = evaluation
            trajectory_rows.append(
                {
                    "seed": seed,
                    "method": method,
                    "state": "acquisition_summary",
                    "acquired_class_counts": acquired.astype(int).tolist(),
                    "acquired_class_fraction": (acquired / acquired.sum()).tolist(),
                    "recall_change_40_to_200": [
                        None if end["class_recall"][c] is None or start["class_recall"][c] is None
                        else float(end["class_recall"][c] - start["class_recall"][c])
                        for c in range(CLASSES)
                    ],
                }
            )
    within_seed_ranges = []
    for seed in range(5):
        accuracies_at_40 = [
            row["test_accuracy"]
            for row in trajectory_rows
            if row.get("seed") == seed and row.get("labels") == 40 and row.get("state") == "pilot_trajectory"
        ]
        span = float(max(accuracies_at_40) - min(accuracies_at_40))
        within_seed_ranges.append(span)
        if span > 1e-9:
            raise RuntimeError(f"seed {seed} pilot arms disagree at the shared 40-label state by {span}")
    accuracy_range = float(max(within_seed_ranges))
    return {
        "full_pool": {
            "labels": 1000,
            "test_accuracy": full_accuracy,
            "test_mse": full_mse,
            "pool_accuracy": full_pool_accuracy,
            "class_recall": full_recall,
            "confusion": full_confusion,
            "objective": float(full.objective),
            "gradient_norm": float(full.gradient_norm),
        },
        "nested": nested_rows,
        "trajectories": trajectory_rows,
        "pilot_recorded_runtime": {
            method: {
                "mean_step_seconds": finite_mean([item["mean_step_seconds"] for item in rows]),
                "std_step_seconds": finite_std([item["mean_step_seconds"] for item in rows]),
                "mean_committee_seconds": finite_mean([item["mean_committee_seconds"] for item in rows]),
            }
            for method, rows in recorded.items()
        },
        "trajectory_accuracy_range_at_40": accuracy_range,
    }


def benchmark_runtime(pool_features, pool_labels, identity, labeled_by_size, unlabeled_by_size) -> list:
    rows = []
    for size in BUDGETS:
        labeled = labeled_by_size[size]
        labeled_features = pool_features[labeled]
        labeled_labels = torch.tensor(pool_labels[labeled], dtype=torch.long)
        fit = fit_quadratic(labeled_features, labeled_labels, identity)
        loop_weights, loop_seconds = quadratic_bootstrap(
            labeled_features, labeled_labels, identity, COMMITTEE_SIZE, np.random.default_rng(1000 + size)
        )
        batch_weights, batch_seconds = batched_quadratic_bootstrap(
            labeled_features,
            labeled_labels,
            identity,
            COMMITTEE_SIZE,
            np.random.default_rng(1000 + size),
            anchored=True,
        )
        weight_diff = float((loop_weights - batch_weights).abs().max())
        batch_times = [batch_seconds]
        ordinary_times = []
        volume_times = []
        for repeat in range(3):
            _weights, seconds = batched_quadratic_bootstrap(
                labeled_features,
                labeled_labels,
                identity,
                COMMITTEE_SIZE,
                np.random.default_rng(2000 + size * 10 + repeat),
                anchored=True,
            )
            batch_times.append(seconds)
            _weights, seconds = batched_quadratic_bootstrap(
                labeled_features,
                labeled_labels,
                identity,
                COMMITTEE_SIZE,
                np.random.default_rng(3000 + size * 10 + repeat),
                anchored=False,
            )
            ordinary_times.append(seconds)
            started = time.perf_counter()
            quadratic_committee(fit, 0.10, COMMITTEE_SIZE, np.random.default_rng(4000 + size * 10 + repeat))
            volume_times.append(time.perf_counter() - started)
        started = time.perf_counter()
        class_predictions(fit, batch_weights, pool_features[unlabeled_by_size[size]])
        score_seconds = time.perf_counter() - started
        row = {
            "labels": size,
            "committee_size": COMMITTEE_SIZE,
            "loop_anchored_seconds": float(loop_seconds),
            "batched_anchored_seconds": batch_times,
            "batched_anchored_median_seconds": float(np.median(batch_times)),
            "batched_ordinary_seconds": ordinary_times,
            "batched_ordinary_median_seconds": float(np.median(ordinary_times)),
            "volume_seconds": volume_times,
            "volume_median_seconds": float(np.median(volume_times)),
            "score_seconds": float(score_seconds),
            "max_abs_weight_difference": weight_diff,
        }
        print(
            f"benchmark n={size} loop {loop_seconds:.3f}s batch {row['batched_anchored_median_seconds']:.3f}s "
            f"volume {row['volume_median_seconds']:.3f}s diff {weight_diff:.3e}",
            flush=True,
        )
        if weight_diff > 1e-5:
            raise RuntimeError("batched bootstrap weights do not match the row loop")
        rows.append(row)
    return rows


def build_summary(states: list, representation: dict) -> dict:
    names = [name for name, _epsilon, _anchored in METHOD_SPECS]
    by_budget = {}
    for size in BUDGETS:
        chosen = [state for state in states if state["labels"] == size]
        methods = {}
        for name in names:
            methods[name] = {
                "within_spearman": mean_std([state["methods"][name]["within"]["spearman"] for state in chosen]),
                "within_top20_jaccard": mean_std([state["methods"][name]["within"]["top20_jaccard"] for state in chosen]),
                "within_same_selection": mean_std(
                    [float(state["methods"][name]["within"]["same_selection"]) for state in chosen]
                ),
                "within_vote_tv": mean_std([state["methods"][name]["within"]["vote_tv"] for state in chosen]),
                "disagreement": mean_std([state["methods"][name]["replicates"][0]["disagreement"] for state in chosen]),
                "mean_entropy": mean_std([state["methods"][name]["replicates"][0]["mean_entropy"] for state in chosen]),
                "unanimous_fraction": mean_std(
                    [state["methods"][name]["replicates"][0]["unanimous_fraction"] for state in chosen]
                ),
                "omitted_class_fraction": mean_std(
                    [state["methods"][name]["replicates"][0]["omitted_class_fraction"] for state in chosen]
                ),
                "spearman_accuracy": mean_std(
                    [state["methods"][name]["replicates"][0]["utility"]["spearman_accuracy"] for state in chosen]
                ),
                "spearman_mse": mean_std(
                    [state["methods"][name]["replicates"][0]["utility"]["spearman_mse"] for state in chosen]
                ),
                "selected_accuracy_gain": mean_std(
                    [state["methods"][name]["replicates"][0]["utility"]["selected_accuracy_gain"] for state in chosen]
                ),
                "selected_mse_reduction": mean_std(
                    [state["methods"][name]["replicates"][0]["utility"]["selected_mse_reduction"] for state in chosen]
                ),
                "selected_accuracy_rank": mean_std(
                    [state["methods"][name]["replicates"][0]["utility"]["selected_accuracy_rank"] for state in chosen]
                ),
                "top1_accuracy_gain": mean_std(
                    [state["methods"][name]["replicates"][0]["utility"]["top1_accuracy_gain"] for state in chosen]
                ),
                "top5_accuracy_gain": mean_std(
                    [state["methods"][name]["replicates"][0]["utility"]["top5_accuracy_gain"] for state in chosen]
                ),
                "top20_accuracy_gain": mean_std(
                    [state["methods"][name]["replicates"][0]["utility"]["top20_accuracy_gain"] for state in chosen]
                ),
                "top20_mse_reduction": mean_std(
                    [state["methods"][name]["replicates"][0]["utility"]["top20_mse_reduction"] for state in chosen]
                ),
                "selected_class_counts": np.sum(
                    [
                        np.bincount([state["methods"][name]["replicates"][0]["choice_class"]], minlength=CLASSES)
                        for state in chosen
                    ],
                    axis=0,
                ).astype(int).tolist(),
            }
        pair_summary = {}
        for pair, _payload in chosen[0]["between_replicate0"].items():
            pair_summary[pair] = {
                "spearman": mean_std([state["between_replicate0"][pair]["spearman"] for state in chosen]),
                "top20_jaccard": mean_std([state["between_replicate0"][pair]["top20_jaccard"] for state in chosen]),
                "same_selection": mean_std(
                    [float(state["between_replicate0"][pair]["same_selection"]) for state in chosen]
                ),
                "vote_tv": mean_std([state["between_replicate0"][pair]["vote_tv"] for state in chosen]),
            }
        by_budget[str(size)] = {
            "methods": methods,
            "between_replicate0": pair_summary,
            "random_accuracy_gain": mean_std([state["random_accuracy_gain"] for state in chosen]),
            "oracle_accuracy_gain": mean_std([state["oracle_accuracy_gain"] for state in chosen]),
            "random_mse_reduction": mean_std([state["random_mse_reduction"] for state in chosen]),
            "oracle_mse_reduction": mean_std([state["oracle_mse_reduction"] for state in chosen]),
            "diagnostic_accuracy": mean_std([state["diagnostic_accuracy"] for state in chosen]),
            "accuracy_gain_zero_fraction": mean_std([state["accuracy_gain_zero_fraction"] for state in chosen]),
            "accuracy_gain_positive_fraction": mean_std(
                [state["accuracy_gain_positive_fraction"] for state in chosen]
            ),
        }
    nested_summary = {}
    for size in BUDGETS:
        rows = [row for row in representation["nested"] if row["labels"] == size]
        nested_summary[str(size)] = {
            "test_accuracy": mean_std([row["test_accuracy"] for row in rows]),
            "class_recall": [
                mean_std([row["class_recall"][class_index] for row in rows]) for class_index in range(CLASSES)
            ],
            "headroom": mean_std(
                [representation["full_pool"]["test_accuracy"] - row["test_accuracy"] for row in rows]
            ),
        }
    trajectory_summary = {}
    for method in PILOT_FILES:
        trajectory_summary[method] = {}
        for size in BUDGETS:
            rows = [
                row
                for row in representation["trajectories"]
                if row.get("method") == method and row.get("labels") == size and row.get("state") == "pilot_trajectory"
            ]
            trajectory_summary[method][str(size)] = {
                "test_accuracy": mean_std([row["test_accuracy"] for row in rows]),
                "class_recall": [
                    mean_std([row["class_recall"][class_index] for row in rows]) for class_index in range(CLASSES)
                ],
                "headroom": mean_std(
                    [representation["full_pool"]["test_accuracy"] - row["test_accuracy"] for row in rows]
                ),
            }
        summaries = [
            row
            for row in representation["trajectories"]
            if row.get("method") == method and row.get("state") == "acquisition_summary"
        ]
        fractions = np.vstack([row["acquired_class_fraction"] for row in summaries])
        changes = np.vstack([row["recall_change_40_to_200"] for row in summaries])
        correlations = []
        for row in summaries:
            seed_rows = [
                item
                for item in representation["trajectories"]
                if item.get("seed") == row["seed"]
                and item.get("method") == method
                and item.get("labels") == 40
                and item.get("state") == "pilot_trajectory"
            ]
            error = [1.0 - value for value in seed_rows[0]["class_recall"]]
            correlations.append(safe_spearman(np.asarray(row["acquired_class_fraction"]), np.asarray(error)))
        trajectory_summary[method]["acquired_fraction"] = {
            "mean": fractions.mean(axis=0).tolist(),
            "std": fractions.std(axis=0, ddof=1).tolist(),
        }
        trajectory_summary[method]["recall_change_40_to_200"] = {
            "mean": changes.mean(axis=0).tolist(),
            "std": changes.std(axis=0, ddof=1).tolist(),
        }
        trajectory_summary[method]["spearman_acquisition_vs_initial_error"] = mean_std(correlations)
    return {
        "matched_states": by_budget,
        "nested_test": nested_summary,
        "trajectory_test": trajectory_summary,
        "full_pool_test_accuracy": representation["full_pool"]["test_accuracy"],
        "full_pool_class_recall": representation["full_pool"]["class_recall"],
    }


def write_figures(dataset: str, summary: dict, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [name for name, _epsilon, _anchored in METHOD_SPECS]
    short = {
        "anchored_bootstrap": "anchored",
        "ordinary_bootstrap": "ordinary",
        "quadratic_eps0.05": "0.05",
        "quadratic_eps0.10": "0.10",
        "quadratic_eps0.20": "0.20",
        "quadratic_eps0.50": "0.50",
    }
    figure, axis = plt.subplots(figsize=(8.2, 4.2))
    positions = np.arange(len(names))
    width = 0.24
    for offset, size in enumerate(BUDGETS):
        means = [
            summary["matched_states"][str(size)]["methods"][name]["spearman_accuracy"]["mean"] or 0.0
            for name in names
        ]
        axis.bar(positions + (offset - 1) * width, means, width=width, label=f"{size} labels")
    axis.axhline(0.0, color="black", linewidth=0.6)
    axis.set_xticks(positions)
    axis.set_xticklabels([short[name] for name in names])
    axis.set_ylabel("Spearman, entropy vs accuracy gain")
    axis.set_title(f"{dataset}: one-step rank correlation")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output / f"{dataset}_utility.png", dpi=140)
    plt.close(figure)

    labels = [short[name] for name in names]
    matrix = np.zeros((len(names), len(names)))
    for left, left_name in enumerate(names):
        matrix[left, left] = finite_mean(
            [
                summary["matched_states"][str(size)]["methods"][left_name]["within_top20_jaccard"]["mean"]
                for size in BUDGETS
            ]
        )
        for right in range(left + 1, len(names)):
            pair = f"{left_name}__{names[right]}"
            value = finite_mean(
                [
                    summary["matched_states"][str(size)]["between_replicate0"][pair]["top20_jaccard"]["mean"]
                    for size in BUDGETS
                ]
            )
            matrix[left, right] = value
            matrix[right, left] = value
    figure, axis = plt.subplots(figsize=(6.2, 5.2))
    image = axis.imshow(matrix, vmin=0.0, vmax=1.0, cmap="Blues")
    axis.set_xticks(range(len(labels)))
    axis.set_yticks(range(len(labels)))
    axis.set_xticklabels(labels, rotation=45, ha="right")
    axis.set_yticklabels(labels)
    for row in range(len(labels)):
        for column in range(len(labels)):
            axis.text(column, row, f"{matrix[row, column]:.2f}", ha="center", va="center", fontsize=8)
    axis.set_title(f"{dataset}: top-20 Jaccard")
    figure.colorbar(image, ax=axis, fraction=0.046)
    figure.tight_layout()
    figure.savefig(output / f"{dataset}_overlap.png", dpi=140)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8.2, 4.2))
    axis.plot(range(CLASSES), summary["full_pool_class_recall"], marker="o", label="1,000 labels")
    for size, style in ((40, "--"), (200, "-")):
        recalls = [item["mean"] for item in summary["nested_test"][str(size)]["class_recall"]]
        axis.plot(range(CLASSES), recalls, linestyle=style, marker="o", label=f"nested {size}")
    axis.set_xticks(range(CLASSES))
    axis.set_xticklabels(CLASS_NAMES[dataset], rotation=45, ha="right")
    axis.set_ylabel("Test recall")
    axis.set_ylim(0.0, 1.0)
    axis.set_title(f"{dataset}: class recall")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output / f"{dataset}_class_recall.png", dpi=140)
    plt.close(figure)


def run_dataset(root: Path, dataset: str) -> None:
    torch.set_num_threads(4)
    output = root / "results/study_vision_continuous/quadratic_mechanism"
    output.mkdir(parents=True, exist_ok=True)
    refuse_preserved(output)
    spec = DATASETS[dataset]
    print(f"loading {dataset} bundle", flush=True)
    bundle = torch.load(root / spec["bundle"], map_location="cpu")
    print(f"loaded {dataset} bundle", flush=True)
    identity = bundle["identity"].to(dtype=torch.float64)
    pool_features = feature_matrix(bundle, bundle["df_pool"])
    test_features = feature_matrix(bundle, bundle["df_test"])
    pool_labels = np.asarray(bundle["df_pool"]["Y"], dtype=int)
    test_labels = np.asarray(bundle["df_test"]["Y"], dtype=int)
    cache_path = output / f"diagnostic_{dataset}.pt"
    if cache_path.exists():
        diagnostic = torch.load(cache_path, map_location="cpu")
        print(f"loaded {cache_path}", flush=True)
    else:
        diagnostic = cache_diagnostic(root, dataset, bundle, cache_path)
    pilot_dir = root / "results/study_vision_continuous/quadratic_pilot" / dataset
    states = []
    for seed in range(5):
        nested = nested_label_positions(pool_labels, list(BUDGETS), seed=seed)
        for size in BUDGETS:
            states.append(
                run_matched_state(
                    dataset,
                    seed,
                    size,
                    nested[size],
                    pool_features,
                    pool_labels,
                    identity,
                    diagnostic,
                )
            )
    representation = run_representation(
        dataset, pool_features, pool_labels, test_features, test_labels, identity, pilot_dir
    )
    labeled_by_size = nested_label_positions(pool_labels, list(BUDGETS), seed=0)
    unlabeled_by_size = {
        size: unlabeled_positions(pool_features.shape[0], labeled_by_size[size]) for size in BUDGETS
    }
    benchmark = benchmark_runtime(pool_features, pool_labels, identity, labeled_by_size, unlabeled_by_size)
    membership_failures = 0
    membership_checks = 0
    for state in states:
        for method in state["methods"].values():
            for replicate in method["replicates"]:
                membership = replicate["membership"]
                if membership is None:
                    continue
                membership_checks += 1
                membership_failures += int(not membership["membership_ok"])
    print(f"membership failures {membership_failures} of {membership_checks}", flush=True)
    summary = build_summary(states, representation)
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    write_figures(dataset, summary, figure_dir)
    payload = {
        "dataset": dataset,
        "class_names": CLASS_NAMES[dataset],
        "design": {
            "matched_states": (
                "nested_label_positions at 40, 100, and 200. Size 40 matches the pilot initial set. "
                "Sizes 100 and 200 are nested uniform extensions, not pilot trajectories."
            ),
            "committee_size": COMMITTEE_SIZE,
            "replicates": 2,
            "tie_break": "uniform among scores within 1e-12 of the maximum, after the committee draw",
            "top_k": "mergesort on the negated entropy, so a tied cutoff keeps earlier candidate rows",
            "diagnostic": (
                "representation_validation, 500 images, 50 per class. Disjoint from the pool and the "
                "official test split. Used for retrospective one-step utility only."
            ),
            "candidate_labels": "used only by the retrospective ridge update, never by vote entropy",
            "bootstrap": (
                "anchored is the pilot's class-preserving resample. ordinary is a size-n with-replacement "
                "sample and can omit a class. Study 1 draws both with the batched sufficient-statistic solve, "
                "which the runtime check matches to the Python loop."
            ),
            "rng": "sha256('quadratic-mechanism:{dataset}:{seed}:{labels}:{method}:{replicate}')",
            "epsilon_policy": "all four pilot epsilons are reported; none is selected from these diagnostics",
        },
        "diagnostic": {
            "source": diagnostic["source"],
            "count": int(len(diagnostic["labels"])),
            "class_counts": diagnostic["class_counts"],
            "feature_check_max_abs_diff": diagnostic["feature_check_max_abs_diff"],
            "checkpoint": diagnostic["checkpoint"],
        },
        "membership_failures": membership_failures,
        "membership_checks": membership_checks,
        "summary": summary,
        "states": states,
        "representation": representation,
        "benchmark": benchmark,
    }
    destination = output / f"{dataset}.json"
    refuse_preserved(destination)
    destination.write_text(json.dumps(json_ready(payload)))
    print(f"wrote {destination}", flush=True)
    accuracy = representation["full_pool"]["test_accuracy"]
    print(f"FULL_POOL_TEST {dataset} {accuracy:.4f}", flush=True)
    for size in BUDGETS:
        nested_accuracy = summary["nested_test"][str(size)]["test_accuracy"]
        print(
            f"NESTED_TEST {dataset} n={size} {nested_accuracy['mean']:.4f} ± {nested_accuracy['std']:.4f}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("cifar10", "stl10"), required=True)
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    run_dataset(Path(args.root), args.dataset)
    print("QUADRATIC_MECHANISM_TASK_DONE", flush=True)


if __name__ == "__main__":
    main()
