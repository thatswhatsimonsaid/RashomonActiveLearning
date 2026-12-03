"""Quadratic active-learning trajectories for CIFAR-10 and STL-10.

Both heads predict with the exact ridge minimizer of mean squared score error
plus λ ||W||², λ = 1e-4. Seeds 25–49 are new draws. Seeds 0–24 stay with the
fixed-state studies. The primary evaluation images are the official test
images that were not in the 500-image slice already reported. That slice is
scored only as a previously exposed comparison.

Epsilon 0.10 is the prespecified Quadratic-UNREAL setting. The other
tolerances are reported and are not chosen from accuracy. This script does
not start cross-entropy Continuous-UNREAL or the nine-dataset experiment.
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
from src.utils.quadratic_acquire import (
    perturbation_energy,
    predictive_score_variance,
    ridge_leverage,
    score_margins,
    vectorized_bootstrap_counts,
)
from src.utils.quadratic_dense import (
    dense_committee,
    dense_logits,
    dense_weights_from_multiplicities,
    fit_dense_quadratic,
)
from src.utils.quadratic_head import (
    fit_quadratic,
    quadratic_committee,
    weights_from_multiplicities,
)

DATASETS = {
    "cifar10": {
        "data_dir": "data/CIFAR10",
        "model_dir": "models/disjoint_cifar10",
        "bundle": "results/study_vision_continuous/cifar10/bundle.pt",
        "official_test_count": 10000,
        "fresh_per_class": 950,
    },
    "stl10": {
        "data_dir": "data/STL10",
        "model_dir": "models/disjoint_stl10",
        "bundle": "results/study_vision_continuous/stl10/bundle.pt",
        "official_test_count": 8000,
        "fresh_per_class": 750,
    },
}
HEADS = ("masked", "dense")
METHODS = (
    ("random", None, None),
    ("ordinary_bootstrap", None, False),
    ("anchored_bootstrap", None, True),
    ("margin", None, None),
    ("leverage", None, None),
    ("quadratic_eps0.05", 0.05, None),
    ("quadratic_eps0.10", 0.10, None),
    ("quadratic_eps0.20", 0.20, None),
    ("quadratic_eps0.50", 0.50, None),
)
PRIMARY_EPSILON = 0.10
FIRST_SEED = 25
SEED_COUNT = 25
INITIAL_LABELS = 40
FINAL_LABELS = 200
CHECKPOINTS = (40, 60, 100, 150, 200)
MASKED_COMMITTEE = 1024
STABILITY_SIZES = (4096, 8192)
STABILITY_SEEDS = (25, 26, 27, 28, 29)
SPEARMAN_TARGET = 0.95
EPSILONS = (0.05, 0.10, 0.20, 0.50)
QUAD_TOLERANCE = 1e-4
IDENTITY_TOLERANCE = 1e-5
CLASSES = 10
TEST_ID_OFFSET = 10_000_000


def stream(*parts) -> np.random.Generator:
    text = "quadratic-traj:" + ":".join(str(part) for part in parts)
    digest = hashlib.sha256(text.encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def output_root(root: Path) -> Path:
    path = root / "results/study_vision_continuous/quadratic_trajectories"
    path.mkdir(parents=True, exist_ok=True)
    blocked = {
        "quadratic_pilot",
        "quadratic_mechanism",
        "quadratic_dense",
        "quadratic_validation",
        "sampler_followup",
        "validation",
    }
    parts = set(path.resolve().parts)
    if "quadratic_trajectories" not in parts or blocked & parts:
        raise SystemExit(f"refusing to write outside quadratic_trajectories: {path}")
    return path


def write_json(path: Path, payload) -> None:
    if "quadratic_trajectories" not in path.resolve().parts:
        raise SystemExit(f"refusing to write {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_ready(payload)))
    print(f"wrote {path}", flush=True)


def load_bundle(root: Path, dataset: str):
    bundle = torch.load(root / DATASETS[dataset]["bundle"], map_location="cpu")
    identity = bundle["identity"].to(dtype=torch.float64)
    per_class = identity.sum(dim=0)
    expected = torch.full((CLASSES,), 16.0, dtype=per_class.dtype)
    if identity.shape != (160, CLASSES) or not torch.allclose(per_class, expected):
        raise RuntimeError(f"unexpected prototype mask {tuple(identity.shape)}")
    pool_features = feature_matrix(bundle, bundle["df_pool"])
    exposed_features = feature_matrix(bundle, bundle["df_test"])
    pool_labels = np.asarray(bundle["df_pool"]["Y"], dtype=int)
    exposed_labels = np.asarray(bundle["df_test"]["Y"], dtype=int)
    return bundle, identity, pool_features, pool_labels, exposed_features, exposed_labels


def fresh_cache_path(root: Path, dataset: str) -> Path:
    return output_root(root) / f"fresh_test_{dataset}.pt"


def load_fresh(root: Path, dataset: str):
    path = fresh_cache_path(root, dataset)
    if not path.is_file():
        raise FileNotFoundError(f"missing fresh test cache {path}")
    payload = torch.load(path, map_location="cpu")
    features = payload["features"].to(dtype=torch.float64)
    labels = np.asarray(payload["labels"], dtype=int)
    return features, labels, payload


def class_recall(predicted: np.ndarray, labels: np.ndarray) -> list:
    recall = []
    for class_index in range(CLASSES):
        mask = labels == class_index
        recall.append(float(np.mean(predicted[mask] == class_index)) if np.any(mask) else None)
    return recall


def predict_scores(kind: str, weights: torch.Tensor, identity: torch.Tensor, features: torch.Tensor):
    if kind == "masked":
        return logits(features, weights, identity)
    return dense_logits(features, weights)


def evaluate_split(kind, weights, identity, features, labels) -> dict:
    scores = predict_scores(kind, weights, identity, features)
    predicted = scores.argmax(dim=-1).detach().cpu().numpy()
    label_tensor = torch.as_tensor(labels, dtype=torch.long)
    one_hot = torch.nn.functional.one_hot(label_tensor, num_classes=CLASSES).to(dtype=scores.dtype)
    mse = float(((scores - one_hot) ** 2).sum(dim=-1).mean())
    return {
        "accuracy": float(np.mean(predicted == labels)),
        "mse": mse,
        "class_recall": class_recall(predicted, labels),
    }


def fit_head(kind, features, labels, identity):
    label_tensor = torch.as_tensor(labels, dtype=torch.long)
    if kind == "masked":
        return fit_quadratic(features, label_tensor, identity)
    return fit_dense_quadratic(features, label_tensor, CLASSES)


def system_inverse(kind, fit) -> torch.Tensor:
    if kind == "dense":
        return torch.linalg.inv(fit.system())
    return 2.0 * torch.linalg.inv(fit.hessian)


def committee_scores(kind, weights, identity, features, chunk: int = 256) -> tuple[np.ndarray, float]:
    candidates = features.shape[0]
    members = weights.shape[0]
    counts = np.zeros((candidates, CLASSES), dtype=np.int32)
    for start in range(0, members, chunk):
        part = weights[start : start + chunk]
        predicted = predict_scores(kind, part, identity, features).argmax(dim=-1).detach().cpu().numpy()
        flat = predicted.reshape(-1).astype(int)
        columns = np.broadcast_to(np.arange(candidates), predicted.shape).reshape(-1)
        np.add.at(counts, (columns, flat), 1)
    probabilities = counts / members
    scores = entropy(probabilities.T)
    agreements = np.sum(counts * (counts - 1) / 2.0, axis=1)
    total_pairs = members * (members - 1) / 2.0
    disagreement = float(np.mean(1.0 - agreements / total_pairs))
    return scores, disagreement


def draw_committee(kind, fit, features, labels, epsilon, anchored, count, rng):
    label_tensor = torch.as_tensor(labels, dtype=torch.long)
    if epsilon is None:
        counts = vectorized_bootstrap_counts(np.asarray(labels), count, rng, anchored)
        multiplicities = torch.tensor(counts)
        if kind == "dense":
            weights = dense_weights_from_multiplicities(features, label_tensor, multiplicities, CLASSES)
        else:
            weights = weights_from_multiplicities(features, label_tensor, fit.identity, multiplicities)
        return weights, None
    if kind == "dense":
        committee = dense_committee(fit, epsilon, count, rng)
    else:
        committee = quadratic_committee(fit, epsilon, count, rng)
    quad_max = float(committee["quad_form"].max())
    identity_error = float(committee["identity_error"])
    inside = bool(torch.all(committee["inside_sublevel"]))
    if quad_max > 2.0 + QUAD_TOLERANCE or identity_error > IDENTITY_TOLERANCE or not inside:
        raise RuntimeError(
            f"{kind} committee left the ellipsoid quad {quad_max} identity {identity_error} inside {inside}"
        )
    return committee["weights"], committee


def run_arm(
    kind,
    method,
    epsilon,
    anchored,
    dataset,
    seed,
    pool_features,
    pool_labels,
    identity,
    fresh_features,
    fresh_labels,
    exposed_features,
    exposed_labels,
    initial,
    bootstrap_size,
    unreal_size,
    query_count,
) -> dict:
    labeled = [int(index) for index in initial]
    rng = stream(dataset, seed, kind, method if epsilon is None else f"{method}:{epsilon:.2f}")
    history = []
    started = time.perf_counter()
    for step in range(query_count + 1):
        labeled_index = np.asarray(labeled, dtype=int)
        labeled_features = pool_features[labeled_index]
        labeled_labels = pool_labels[labeled_index]
        fit = fit_head(kind, labeled_features, labeled_labels, identity)
        budget = INITIAL_LABELS + step
        fresh = evaluate_split(kind, fit.weights, identity, fresh_features, fresh_labels)
        exposed = evaluate_split(kind, fit.weights, identity, exposed_features, exposed_labels)
        record = {
            "labels": budget,
            "fresh_accuracy": fresh["accuracy"],
            "fresh_mse": fresh["mse"],
            "exposed_accuracy": exposed["accuracy"],
            "exposed_mse": exposed["mse"],
            "objective": float(fit.objective),
            "penalty": float(fit.penalty),
            "gradient_norm": float(fit.gradient_norm),
        }
        if budget in CHECKPOINTS:
            record["fresh_class_recall"] = fresh["class_recall"]
            record["exposed_class_recall"] = exposed["class_recall"]
        if step == query_count:
            history.append(record)
            break
        unlabeled = unlabeled_positions(pool_features.shape[0], labeled_index)
        unlabeled_features = pool_features[unlabeled]
        step_started = time.perf_counter()
        committee = None
        if method == "random":
            choice = int(rng.integers(0, unlabeled.shape[0]))
            ties, margin = 1, 0.0
        elif method == "margin":
            gaps = score_margins(predict_scores(kind, fit.weights, identity, unlabeled_features))
            choice, ties, margin = choose_maximum((-gaps).detach().cpu().numpy(), rng)
        elif method == "leverage":
            gains = ridge_leverage(unlabeled_features, system_inverse(kind, fit))
            choice, ties, margin = choose_maximum(gains.detach().cpu().numpy(), rng)
        else:
            size = bootstrap_size if epsilon is None else unreal_size
            weights, committee = draw_committee(
                kind, fit, labeled_features, labeled_labels, epsilon, anchored, size, rng
            )
            scores, disagreement = committee_scores(kind, weights, identity, unlabeled_features)
            choice, ties, margin = choose_maximum(scores, rng)
            record["disagreement"] = disagreement
            record["mean_entropy"] = float(np.mean(scores))
            record["selected_entropy"] = float(scores[choice])
            record["unanimous_fraction"] = float(np.mean(scores <= 1e-12))
            del weights
        if committee is not None:
            record["inside_fraction"] = float(committee["inside_sublevel"].to(dtype=torch.float64).mean())
            record["quad_form_max"] = float(committee["quad_form"].max())
            record["identity_error"] = float(committee["identity_error"])
        selected = int(unlabeled[choice])
        record["selected_pool_row"] = selected
        record["selected_class"] = int(pool_labels[selected])
        record["ties"] = int(ties)
        record["selection_margin"] = float(margin)
        record["seconds"] = time.perf_counter() - step_started
        history.append(record)
        labeled.append(selected)
        if step % 20 == 0:
            print(
                f"{dataset} seed {seed} {kind} {method} labels {budget} "
                f"fresh {fresh['accuracy']:.3f}",
                flush=True,
            )
    failures = [
        row for row in history
        if "inside_fraction" in row and (row["inside_fraction"] < 1.0 or row["quad_form_max"] > 2.0 + QUAD_TOLERANCE)
    ]
    return {
        "dataset": dataset,
        "seed": int(seed),
        "head": kind,
        "method": method,
        "epsilon": None if epsilon is None else float(epsilon),
        "bootstrap_committee_size": None if method not in {"ordinary_bootstrap", "anchored_bootstrap"} else int(bootstrap_size),
        "unreal_committee_size": None if epsilon is None else int(unreal_size),
        "lambda": 1e-4,
        "initial_labeled_positions": [int(index) for index in initial],
        "query_count": int(query_count),
        "seconds": time.perf_counter() - started,
        "membership_failures": len(failures),
        "evaluation": {
            "primary": "official test images withheld from the previously reported 500-image slice",
            "exposed_slice": "the 500 official test images reported in the pilot and the dense-head study",
            "representation_validation": "used to select the ProtoPNet checkpoint and, earlier, for one-step diagnostics; not scored here",
        },
        "history": history,
    }


def run_seed(
    root: Path,
    dataset: str,
    seed: int,
    query_count: int,
    destination: Path,
    unreal_size: int,
    bootstrap_size: int = MASKED_COMMITTEE,
) -> None:
    torch.set_num_threads(4)
    _bundle, identity, pool_features, pool_labels, exposed_features, exposed_labels = load_bundle(root, dataset)
    fresh_features, fresh_labels, _fresh = load_fresh(root, dataset)
    initial = nested_label_positions(pool_labels, [INITIAL_LABELS], seed=seed)[INITIAL_LABELS]
    for kind in HEADS:
        for method, epsilon, anchored in METHODS:
            path = destination / f"seed{seed}_{kind}_{method}.json"
            if path.is_file():
                print(f"keep {path}", flush=True)
                continue
            payload = run_arm(
                kind,
                method,
                epsilon,
                anchored,
                dataset,
                seed,
                pool_features,
                pool_labels,
                identity,
                fresh_features,
                fresh_labels,
                exposed_features,
                exposed_labels,
                initial,
                MASKED_COMMITTEE if kind == "masked" else bootstrap_size,
                MASKED_COMMITTEE if kind == "masked" else unreal_size,
                query_count,
            )
            if payload["membership_failures"]:
                raise RuntimeError(f"membership failed in {path}")
            write_json(path, payload)


def safe_spearman(left: np.ndarray, right: np.ndarray):
    if np.std(left) <= 1e-15 or np.std(right) <= 1e-15:
        return None
    value = spearmanr(left, right).correlation
    if value is None or not np.isfinite(value):
        return None
    return float(value)


def run_stability(root: Path, dataset: str) -> dict:
    torch.set_num_threads(4)
    _bundle, identity, pool_features, pool_labels, _exposed_features, _exposed_labels = load_bundle(root, dataset)
    rows = []
    for seed in STABILITY_SEEDS:
        nested = nested_label_positions(pool_labels, [40, 200], seed=seed)
        for size in (40, 200):
            labeled = nested[size]
            fit = fit_head("dense", pool_features[labeled], pool_labels[labeled], identity)
            unlabeled = unlabeled_positions(pool_features.shape[0], labeled)
            unlabeled_features = pool_features[unlabeled]
            for epsilon in EPSILONS:
                for committee_size in STABILITY_SIZES:
                    scored = []
                    for replicate in (0, 1):
                        rng = stream(dataset, "stability", seed, size, f"{epsilon:.2f}", committee_size, replicate)
                        weights, committee = draw_committee(
                            "dense", fit, pool_features[labeled], pool_labels[labeled], epsilon, None, committee_size, rng
                        )
                        scores, disagreement = committee_scores("dense", weights, identity, unlabeled_features)
                        scored.append(scores)
                        rows.append(
                            {
                                "seed": int(seed),
                                "labels": int(size),
                                "epsilon": float(epsilon),
                                "committee_size": int(committee_size),
                                "replicate": int(replicate),
                                "quad_form_max": float(committee["quad_form"].max()),
                                "identity_error": float(committee["identity_error"]),
                                "disagreement": disagreement,
                                "mean_entropy": float(np.mean(scores)),
                            }
                        )
                        del weights
                    rows.append(
                        {
                            "seed": int(seed),
                            "labels": int(size),
                            "epsilon": float(epsilon),
                            "committee_size": int(committee_size),
                            "replicate": "pair",
                            "spearman": safe_spearman(scored[0], scored[1]),
                        }
                    )
            print(f"stability {dataset} seed {seed} labels {size}", flush=True)
    chosen = None
    report = {}
    for committee_size in STABILITY_SIZES:
        values = [
            row["spearman"]
            for row in rows
            if row["committee_size"] == committee_size and row["replicate"] == "pair"
        ]
        finite = [value for value in values if value is not None]
        minimum = min(finite) if finite and len(finite) == len(values) else None
        report[str(committee_size)] = {
            "min_spearman": minimum,
            "mean_spearman": None if not finite else float(np.mean(finite)),
            "undefined": int(sum(value is None for value in values)),
            "n": len(values),
        }
        if chosen is None and minimum is not None and minimum >= SPEARMAN_TARGET:
            chosen = committee_size
    stable = chosen is not None
    if chosen is None:
        chosen = STABILITY_SIZES[-1]
    payload = {
        "dataset": dataset,
        "seeds": list(STABILITY_SEEDS),
        "budgets": [40, 200],
        "epsilons": list(EPSILONS),
        "target": SPEARMAN_TARGET,
        "chosen": int(chosen),
        "stable": bool(stable),
        "sizes": report,
        "rows": rows,
    }
    write_json(output_root(root) / f"committee_{dataset}.json", payload)
    print(f"committee {dataset} chosen {chosen} stable {stable}", flush=True)
    return payload


def run_geometry(root: Path, dataset: str) -> None:
    torch.set_num_threads(4)
    _bundle, identity, pool_features, pool_labels, _exposed_features, _exposed_labels = load_bundle(root, dataset)
    states = []
    for seed in STABILITY_SEEDS:
        nested = nested_label_positions(pool_labels, [40, 100, 200], seed=seed)
        for size in (40, 100, 200):
            labeled = nested[size]
            for kind in HEADS:
                fit = fit_head(kind, pool_features[labeled], pool_labels[labeled], identity)
                if kind == "dense":
                    eigenvalues, eigenvectors = torch.linalg.eigh(fit.gram)
                    inverse = torch.linalg.inv(fit.system())
                    dimension = fit.dimension
                else:
                    gram = fit.hessian / 2.0 - fit.lam * torch.eye(fit.hessian.shape[0], dtype=torch.float64)
                    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
                    inverse = 2.0 * torch.linalg.inv(fit.hessian)
                    dimension = int(fit.weights.numel())
                energy = perturbation_energy(eigenvalues, eigenvectors, pool_features, fit.lam)
                variances = {}
                for epsilon in EPSILONS:
                    variance = predictive_score_variance(
                        pool_features, inverse, epsilon, fit.objective, dimension
                    )
                    variances[f"{epsilon:.2f}"] = {
                        "mean": float(variance.mean()),
                        "max": float(variance.max()),
                    }
                check = None
                if kind == "dense" and seed == STABILITY_SEEDS[0] and size == 40:
                    rng = stream(dataset, "geometry-check", seed, size)
                    weights, _committee = draw_committee(
                        "dense", fit, pool_features[labeled], pool_labels[labeled], 0.10, None, 512, rng
                    )
                    delta = weights - fit.weights
                    formula = predictive_score_variance(pool_features, inverse, 0.10, fit.objective, dimension)
                    empirical = []
                    for class_index in range(CLASSES):
                        shifts = torch.einsum("mp,np->mn", delta[:, :, class_index], pool_features)
                        empirical.append(shifts.var(dim=0, unbiased=False))
                    empirical = torch.stack(empirical).mean(dim=0)
                    ratio = (empirical.mean() / formula.mean()).item()
                    check = {"empirical_over_formula": float(ratio), "members": 512, "epsilon": 0.10}
                    if abs(ratio - 1.0) > 0.2:
                        raise RuntimeError(f"score-variance formula ratio is {ratio}")
                states.append(
                    {
                        "seed": int(seed),
                        "labels": int(size),
                        "head": kind,
                        "objective": float(fit.objective),
                        "dimension": int(dimension),
                        "energy": energy,
                        "score_variance": variances,
                        "variance_check": check,
                    }
                )
        print(f"geometry {dataset} seed {seed}", flush=True)
    write_json(output_root(root) / f"geometry_{dataset}.json", {"dataset": dataset, "states": states})


def similarity_rows(model, images: torch.Tensor, batch_size: int = 64) -> torch.Tensor:
    model.eval()
    pieces = []
    with torch.no_grad():
        for start in range(0, images.shape[0], batch_size):
            output = model(images[start : start + batch_size], return_similarity_score_to_each_prototype=True)
            pieces.append(output["similarity_score_to_each_prototype"].detach().cpu())
    return torch.cat(pieces, dim=0).to(dtype=torch.float64)


def build_fresh_test(root: Path, dataset: str) -> None:
    from torchvision import datasets, transforms

    from experiments.continuous_unreal.train_disjoint import skip_stl_checksum

    torch.set_num_threads(4)
    destination = fresh_cache_path(root, dataset)
    if destination.is_file():
        print(f"keep {destination}", flush=True)
        return
    spec = DATASETS[dataset]
    bundle, _identity, _pool_features, _pool_labels, _exposed_features, _exposed_labels = load_bundle(root, dataset)
    split = json.loads((root / spec["model_dir"] / "split.json").read_text())
    exposed = np.asarray(split["test"], dtype=int)
    if dataset == "stl10":
        skip_stl_checksum(str(root / spec["data_dir"]))
    transform = transforms.Compose([transforms.Resize((56, 56)), transforms.ToTensor()])
    if dataset == "cifar10":
        official = datasets.CIFAR10(root=str(root / spec["data_dir"]), train=False, download=False, transform=transform)
        targets = np.asarray(official.targets)
    else:
        official = datasets.STL10(root=str(root / spec["data_dir"]), split="test", download=False, transform=transform)
        targets = np.asarray(official.labels)
    if targets.shape[0] != spec["official_test_count"]:
        raise RuntimeError(f"unexpected official test count {targets.shape[0]}")
    if exposed.shape[0] != 500:
        raise RuntimeError("the previously reported test slice is not 500 images")
    fresh_index = np.setdiff1d(np.arange(targets.shape[0]), exposed, assume_unique=False)
    if fresh_index.shape[0] != spec["official_test_count"] - 500:
        raise RuntimeError("fresh test complement has an unexpected size")
    counts = np.bincount(targets[fresh_index], minlength=CLASSES)
    if not np.all(counts == spec["fresh_per_class"]):
        raise RuntimeError(f"fresh test class counts {counts.tolist()}")
    checkpoint = Path(bundle["checkpoint"])
    model = torch.load(checkpoint, map_location="cpu")
    model.eval()
    exposed_ids = np.asarray(bundle["df_test"]["source_index"][:4], dtype=int)
    recomputed = []
    for source_index in exposed_ids:
        image = official[int(source_index)][0].unsqueeze(0)
        recomputed.append(similarity_rows(model, image)[0].numpy())
    cached = [bundle["similarity_cache"][int(source_index) + TEST_ID_OFFSET] for source_index in exposed_ids]
    gap = max(float(np.max(np.abs(left - right))) for left, right in zip(recomputed, cached))
    if gap > 1e-4:
        raise RuntimeError(f"fresh-test model does not reproduce the bundle cache, gap {gap}")
    features = []
    batch = []
    for count, source_index in enumerate(fresh_index, start=1):
        batch.append(official[int(source_index)][0])
        if len(batch) == 128 or count == fresh_index.shape[0]:
            features.append(similarity_rows(model, torch.stack(batch)))
            batch = []
            if count % 1024 == 0:
                print(f"fresh {dataset} {count}/{fresh_index.shape[0]}", flush=True)
    payload = {
        "dataset": dataset,
        "checkpoint": str(checkpoint),
        "features": torch.cat(features, dim=0),
        "labels": torch.tensor(targets[fresh_index].astype(int)),
        "source_index": torch.tensor(fresh_index.astype(int)),
        "exposed_source_index": torch.tensor(exposed.astype(int)),
        "cache_gap": gap,
        "exposure": (
            "These official test images were not in the 500-image slice. "
            "That slice was reported for the quadratic pilot, the mechanism study, "
            "and the dense-head fixed-state study. Representation-validation images "
            "were used to select the checkpoint and for earlier one-step diagnostics."
        ),
    }
    if payload["features"].shape[0] != fresh_index.shape[0]:
        raise RuntimeError("fresh feature count does not match the index list")
    torch.save(payload, destination)
    print(f"wrote {destination} rows {payload['features'].shape[0]} gap {gap}", flush=True)


def run_smoke(root: Path, dataset: str) -> None:
    destination = output_root(root) / "smoke" / dataset
    run_seed(root, dataset, FIRST_SEED, query_count=3, destination=destination, unreal_size=128, bootstrap_size=128)
    _bundle, identity, pool_features, pool_labels, _exposed_features, _exposed_labels = load_bundle(root, dataset)
    initial = nested_label_positions(pool_labels, [INITIAL_LABELS], seed=FIRST_SEED)[INITIAL_LABELS]
    starts = []
    indices = []
    for kind in HEADS:
        for method, _epsilon, _anchored in METHODS:
            payload = json.loads((destination / f"seed{FIRST_SEED}_{kind}_{method}.json").read_text())
            if payload["membership_failures"]:
                raise RuntimeError(f"smoke membership failure {kind} {method}")
            if payload["history"][0]["labels"] != 40 or payload["history"][-1]["labels"] != 43:
                raise RuntimeError("smoke did not record the requested label range")
            starts.append((kind, payload["history"][0]["fresh_accuracy"]))
            indices.append(payload["initial_labeled_positions"])
    if any(index != indices[0] for index in indices):
        raise RuntimeError("smoke arms do not share the initial labeled set")
    for kind in HEADS:
        values = [value for name, value in starts if name == kind]
        if max(values) - min(values) > 1e-9:
            raise RuntimeError(f"smoke {kind} arms disagree at 40 labels")
    labeled = pool_labels[initial]
    fit = fit_head("dense", pool_features[initial], labeled, identity)
    unlabeled = unlabeled_positions(pool_features.shape[0], initial)
    gaps = score_margins(dense_logits(pool_features[unlabeled], fit.weights)).detach().cpu().numpy()
    choice, _ties, _margin = choose_maximum(-gaps, stream(dataset, FIRST_SEED, "dense", "margin"))
    recorded = json.loads((destination / f"seed{FIRST_SEED}_dense_margin.json").read_text())
    if int(unlabeled[choice]) != recorded["history"][0]["selected_pool_row"]:
        raise RuntimeError("smoke margin selection does not match the smallest score gap")
    gains = ridge_leverage(pool_features[unlabeled], system_inverse("dense", fit)).detach().cpu().numpy()
    leverage_choice, _ties, _margin = choose_maximum(gains, stream(dataset, FIRST_SEED, "dense", "leverage"))
    recorded = json.loads((destination / f"seed{FIRST_SEED}_dense_leverage.json").read_text())
    if int(unlabeled[leverage_choice]) != recorded["history"][0]["selected_pool_row"]:
        raise RuntimeError("smoke leverage selection does not match the largest ridge leverage")
    print("QUADRATIC_TRAJECTORY_SMOKE_OK", flush=True)


def dense_committee_size(root: Path, dataset: str) -> int:
    path = output_root(root) / f"committee_{dataset}.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing committee choice {path}")
    payload = json.loads(path.read_text())
    print(
        f"using dense committee {payload['chosen']} stable {payload['stable']} "
        f"min {payload['sizes'][str(payload['chosen'])]['min_spearman']}",
        flush=True,
    )
    return int(payload["chosen"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("cifar10", "stl10"), required=True)
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--mode",
        choices=("fresh-test", "geometry", "stability", "smoke", "seed"),
        required=True,
    )
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    root = Path(args.root)
    if args.mode == "fresh-test":
        build_fresh_test(root, args.dataset)
    elif args.mode == "geometry":
        run_geometry(root, args.dataset)
    elif args.mode == "stability":
        run_stability(root, args.dataset)
    elif args.mode == "smoke":
        run_smoke(root, args.dataset)
    else:
        if args.seed is None:
            raise SystemExit("seed mode requires --seed")
        destination = output_root(root) / args.dataset
        run_seed(
            root,
            args.dataset,
            args.seed,
            query_count=FINAL_LABELS - INITIAL_LABELS,
            destination=destination,
            unreal_size=dense_committee_size(root, args.dataset),
        )
        print("QUADRATIC_TRAJECTORY_SEED_DONE", flush=True)


if __name__ == "__main__":
    main()
