"""Fixed-state checks for a calibrated Student-t and for Quadratic-UNREAL.

Quadratic-UNREAL is a separate method. It does not replace cross-entropy
Continuous-UNREAL, and this script does not start an active-learning trajectory.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.continuous_unreal.common import (
    feature_matrix,
    json_ready,
    nested_label_positions,
    rank_agreement,
    unlabeled_positions,
)
from src.utils.acquisition import class_predictions, vote_entropy
from src.utils.continuous_samplers import (
    independence_metropolis,
    inverse_hessian_student_axis,
    location_scale_draws,
    proposal_containment,
    quadratic_ellipsoid_axis,
    volume_points,
)
from src.utils.masked_head import LAM, fit_center, objective_value
from src.utils.quadratic_head import fit_quadratic, quadratic_bootstrap, quadratic_committee

LABEL_COUNTS = (40, 100, 200)
EPSILONS = (0.05, 0.10, 0.20, 0.50)
COMMITTEE_SIZES = (12, 48, 192, 1024)
PRIMARY_EPSILON = 0.10
PROPOSALS = 2000
IMH_STEPS = 800
STUDENT_DF = 5.0


def accuracy(fit, weights: torch.Tensor, features: torch.Tensor, labels: np.ndarray) -> float:
    predicted = class_predictions(fit, weights, features).reshape(-1)
    return float(np.mean(predicted == labels))


def pairwise_disagreement(predictions: np.ndarray, classes: int = 10) -> float:
    count = predictions.shape[1]
    if count < 2:
        return 0.0
    total_pairs = count * (count - 1) / 2.0
    rates = []
    for image in predictions:
        votes = np.bincount(image.astype(int), minlength=classes)
        agreements = float(np.sum(votes * (votes - 1) / 2.0))
        rates.append(1.0 - agreements / total_pairs)
    return float(np.mean(rates))


def top_jaccard(left: np.ndarray, right: np.ndarray, k: int = 20) -> float:
    left_top = set(np.argsort(left)[-k:].tolist())
    right_top = set(np.argsort(right)[-k:].tolist())
    return len(left_top & right_top) / len(left_top | right_top)


def _containment_row(fit, epsilon: float, draws: torch.Tensor) -> dict:
    return proposal_containment(fit, epsilon, draws)


def student_report(fit, epsilon: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    calibrated = quadratic_ellipsoid_axis(fit, epsilon, STUDENT_DF)
    gaussian = quadratic_ellipsoid_axis(fit, epsilon, None)
    raw = inverse_hessian_student_axis(fit, STUDENT_DF)
    calibrated_draws = location_scale_draws(fit.weights, calibrated, PROPOSALS, rng, STUDENT_DF)
    gaussian_draws = location_scale_draws(fit.weights, gaussian, PROPOSALS, rng, None)
    raw_draws = location_scale_draws(fit.weights, raw, PROPOSALS, rng, STUDENT_DF)
    center = independence_metropolis(
        fit, epsilon, IMH_STEPS, rng, calibrated, STUDENT_DF, start=fit.weights
    )
    interior = _interior_point(fit, epsilon, rng)
    dispersed = None
    if interior is not None:
        dispersed = independence_metropolis(
            fit, epsilon, IMH_STEPS, rng, calibrated, STUDENT_DF, start=interior
        )
    return {
        "degrees_of_freedom": STUDENT_DF,
        "proposals": PROPOSALS,
        "calibrated_student": _containment_row(fit, epsilon, calibrated_draws),
        "calibrated_gaussian": _containment_row(fit, epsilon, gaussian_draws),
        "unscaled_inverse_hessian_student": _containment_row(fit, epsilon, raw_draws),
        "imh_from_center": center,
        "imh_from_ellipsoid_boundary": dispersed,
    }


def _interior_point(fit, epsilon: float, rng: np.random.Generator) -> torch.Tensor | None:
    bound = (1.0 + epsilon) * fit.objective
    stretch = fit.stretch(epsilon)
    best = None
    best_quad = -1.0
    for _ in range(10):
        batch = volume_points(fit.weights, stretch, 40, rng)
        values = objective_value(fit.features, fit.labels, batch, fit.identity, fit.lam)
        delta = batch - fit.weights
        quad = torch.einsum("md,df,mf->m", delta, stretch, delta)
        inside = values <= bound + 1e-5
        if not bool(inside.any()):
            continue
        quads = quad[inside]
        index = int(torch.argmax(quads))
        if float(quads[index]) > best_quad:
            best_quad = float(quads[index])
            best = batch[inside][index]
    return best


def _score(fit, weights: torch.Tensor, features: torch.Tensor) -> tuple[np.ndarray, float]:
    predictions = class_predictions(fit, weights, features)
    scores = vote_entropy(predictions, num_classes=10)
    return scores, pairwise_disagreement(predictions)


def quadratic_size_report(fit, features: torch.Tensor, epsilon: float, size: int, seed: int) -> dict:
    replicates = []
    for replicate in range(2):
        rng = np.random.default_rng(seed + 17 * replicate)
        started = time.perf_counter()
        committee = quadratic_committee(fit, epsilon, size, rng)
        scores, disagreement = _score(fit, committee["weights"], features)
        replicates.append(
            {
                "seconds": time.perf_counter() - started,
                "scores": scores,
                "disagreement": disagreement,
                "inside_fraction": float(committee["inside_sublevel"].double().mean()),
                "quad_mean": float(committee["quad_form"].mean()),
                "quad_max": float(committee["quad_form"].max()),
                "identity_error": committee["identity_error"],
                "objective_max_ratio": float(committee["objective"].max() / fit.objective),
            }
        )
    agreement = rank_agreement(replicates[0]["scores"], replicates[1]["scores"])
    agreement["top20_jaccard"] = top_jaccard(replicates[0]["scores"], replicates[1]["scores"])
    for replicate in replicates:
        replicate.pop("scores")
    return {
        "size": size,
        "first": replicates[0],
        "second": replicates[1],
        "replicate_agreement": agreement,
    }


def bootstrap_report(features, labels, identity, unlabeled: torch.Tensor, size: int, seed: int) -> dict:
    replicates = []
    for replicate in range(2):
        rng = np.random.default_rng(seed + 19 * replicate)
        weights, seconds = quadratic_bootstrap(features, labels, identity, size, rng, LAM)
        started = time.perf_counter()
        scores, disagreement = _score(type("Fit", (), {"identity": identity})(), weights, unlabeled)
        replicates.append(
            {
                "seconds": seconds + (time.perf_counter() - started),
                "fit_seconds": seconds,
                "scores": scores,
                "disagreement": disagreement,
            }
        )
    agreement = rank_agreement(replicates[0]["scores"], replicates[1]["scores"])
    agreement["top20_jaccard"] = top_jaccard(replicates[0]["scores"], replicates[1]["scores"])
    for replicate in replicates:
        replicate.pop("scores")
    return {"size": size, "first": replicates[0], "second": replicates[1], "replicate_agreement": agreement}


def run_state(bundle, count: int, state_index: int) -> dict:
    pool = feature_matrix(bundle, bundle["df_pool"])
    test = feature_matrix(bundle, bundle["df_test"])
    pool_labels = bundle["df_pool"]["Y"].to_numpy().astype(int)
    test_labels = bundle["df_test"]["Y"].to_numpy().astype(int)
    identity = bundle["identity"].to(dtype=torch.float64)
    labeled = nested_label_positions(pool_labels, [count], seed=0)[count]
    unlabeled_index = unlabeled_positions(len(pool_labels), labeled)
    labeled_features = pool[labeled]
    labeled_targets = torch.tensor(pool_labels[labeled], dtype=torch.long)
    print(f"{bundle['dataset']} labels={count}", flush=True)
    started = time.perf_counter()
    cross_entropy = fit_center(labeled_features, labeled_targets, identity, max_iter=80)
    cross_seconds = time.perf_counter() - started
    started = time.perf_counter()
    quadratic = fit_quadratic(labeled_features, labeled_targets, identity, LAM)
    quadratic_seconds = time.perf_counter() - started
    print(
        f"  ce f={cross_entropy.objective:.6f} acc={accuracy(cross_entropy, cross_entropy.weights, test, test_labels):.3f} "
        f"quad f={quadratic.objective:.6f} grad={quadratic.gradient_norm:.3e} "
        f"acc={accuracy(quadratic, quadratic.weights, test, test_labels):.3f}",
        flush=True,
    )
    identity_probe = torch.randn(8, quadratic.weights.numel(), dtype=torch.float64)
    shifted = quadratic.weights + 0.2 * identity_probe
    direct = quadratic.value(shifted)
    excess = quadratic.excess(shifted)
    identity_error = float(torch.max(torch.abs(direct - (quadratic.objective + excess))))
    student = {}
    for epsilon in EPSILONS:
        student[f"{epsilon:.2f}"] = student_report(cross_entropy, epsilon, 20_000 + 100 * state_index + int(epsilon * 100))
        row = student[f"{epsilon:.2f}"]["calibrated_student"]
        center = student[f"{epsilon:.2f}"]["imh_from_center"]
        print(
            f"  student eps={epsilon:.2f} inside={row['inside_sublevel_fraction']:.3f} "
            f"imh_center={center['acceptance_rate']:.3f}",
            flush=True,
        )
    committees = {}
    for epsilon in EPSILONS:
        entry = {}
        for size in COMMITTEE_SIZES:
            entry[str(size)] = quadratic_size_report(
                quadratic,
                pool[unlabeled_index],
                epsilon,
                size,
                30_000 + 1000 * state_index + int(epsilon * 100) + size,
            )
            agreement = entry[str(size)]["replicate_agreement"]
            print(
                f"  quadratic eps={epsilon:.2f} size={size} "
                f"spear={agreement['spearman']} inside={entry[str(size)]['first']['inside_fraction']:.3f} "
                f"sec={entry[str(size)]['first']['seconds']:.3f}",
                flush=True,
            )
        committees[f"{epsilon:.2f}"] = entry
    bootstrap = {}
    for size in COMMITTEE_SIZES:
        bootstrap[str(size)] = bootstrap_report(
            labeled_features,
            labeled_targets,
            identity,
            pool[unlabeled_index],
            size,
            40_000 + 100 * state_index + size,
        )
        print(
            f"  bootstrap size={size} spear={bootstrap[str(size)]['replicate_agreement']['spearman']} "
            f"sec={bootstrap[str(size)]['first']['seconds']:.3f}",
            flush=True,
        )
    return {
        "dataset": bundle["dataset"],
        "label_count": count,
        "lambda": LAM,
        "cross_entropy": {
            "objective": cross_entropy.objective,
            "gradient_norm": cross_entropy.gradient_norm,
            "gap_upper_bound": cross_entropy.gap_upper_bound,
            "seconds": cross_seconds,
            "test_accuracy": accuracy(cross_entropy, cross_entropy.weights, test, test_labels),
            "pool_accuracy": accuracy(cross_entropy, cross_entropy.weights, pool, pool_labels),
            "labeled_accuracy": accuracy(cross_entropy, cross_entropy.weights, labeled_features, pool_labels[labeled]),
        },
        "quadratic": {
            "objective": quadratic.objective,
            "mse": quadratic.mse,
            "penalty": quadratic.penalty,
            "gradient_norm": quadratic.gradient_norm,
            "minimum_eigenvalue": quadratic.minimum_eigenvalue,
            "condition_number": quadratic.condition_number,
            "weight_norm": float(torch.linalg.vector_norm(quadratic.weights, ord=2)),
            "negative_weight_fraction": float((quadratic.weights < 0).double().mean()),
            "identity_error": identity_error,
            "seconds": quadratic_seconds,
            "test_accuracy": accuracy(quadratic, quadratic.weights, test, test_labels),
            "pool_accuracy": accuracy(quadratic, quadratic.weights, pool, pool_labels),
            "labeled_accuracy": accuracy(quadratic, quadratic.weights, labeled_features, pool_labels[labeled]),
        },
        "student": student,
        "quadratic_committees": committees,
        "bootstrap": bootstrap,
    }


def _mean(values: list[float | None]) -> float | None:
    finite = [value for value in values if value is not None]
    if not finite:
        return None
    return float(sum(finite) / len(finite))


def pilot_proposal(states: list[dict]) -> dict:
    """A proposal only. The numbers are fixed-state costs, not a launched run."""
    stability = {}
    for size in COMMITTEE_SIZES:
        correlations = []
        seconds = []
        for state in states:
            block = state["quadratic_committees"][f"{PRIMARY_EPSILON:.2f}"][str(size)]
            correlations.append(block["replicate_agreement"]["spearman"])
            seconds.append(block["first"]["seconds"])
        stability[str(size)] = {
            "mean_spearman": _mean(correlations),
            "min_spearman": None if any(value is None for value in correlations) else min(correlations),
            "mean_seconds": _mean(seconds),
        }
    chosen = COMMITTEE_SIZES[-1]
    for size in COMMITTEE_SIZES:
        minimum = stability[str(size)]["min_spearman"]
        if minimum is not None and minimum >= 0.95:
            chosen = size
            break
    runs = 160 * 5 * 2
    bootstrap_seconds = [state["bootstrap"][str(chosen)]["first"]["seconds"] for state in states]
    # The first analytical fit pays interpreter and BLAS startup. Later fits are the steady cost.
    fit_seconds = [state["quadratic"]["seconds"] for state in states[1:]] or [
        state["quadratic"]["seconds"] for state in states
    ]
    committee_seconds = stability[str(chosen)]["mean_seconds"]
    fit_mean = _mean(fit_seconds)
    bootstrap_mean = _mean(bootstrap_seconds)
    quadratic_query = None
    if committee_seconds is not None and fit_mean is not None:
        quadratic_query = committee_seconds + fit_mean
    estimated = None
    if quadratic_query is not None and bootstrap_mean is not None:
        estimated = runs * (bootstrap_mean + len(EPSILONS) * quadratic_query)
    return {
        "launch": False,
        "method": "Quadratic-UNREAL",
        "separate_from": "cross-entropy Continuous-UNREAL",
        "seeds": 5,
        "datasets": ["cifar10", "stl10"],
        "label_start": 40,
        "label_end": 200,
        "queries_per_run": 160,
        "epsilons": list(EPSILONS),
        "arms": ["random", "quadratic-bootstrap", "quadratic-unreal at each epsilon"],
        "committee_size": chosen,
        "committee_rule": (
            "smallest size whose replicate Spearman is at least 0.95 on every state at epsilon 0.10"
        ),
        "stability_at_epsilon_0.10": stability,
        "mean_quadratic_committee_seconds": committee_seconds,
        "mean_quadratic_fit_seconds": fit_mean,
        "mean_quadratic_query_seconds": quadratic_query,
        "mean_bootstrap_query_seconds": bootstrap_mean,
        "runs_per_arm": runs,
        "estimated_pilot_seconds": estimated,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", action="append", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    states = []
    for bundle_path in args.bundle:
        bundle = torch.load(bundle_path, map_location="cpu")
        dataset_states = []
        for state_index, count in enumerate(LABEL_COUNTS):
            state = run_state(bundle, count, state_index + (0 if bundle["dataset"] == "cifar10" else 3))
            dataset_states.append(state)
            states.append(state)
            path = output_dir / f"{bundle['dataset']}_{count}.json"
            path.write_text(json.dumps(json_ready(state), indent=2))
            print(f"wrote {path}", flush=True)
        (output_dir / f"{bundle['dataset']}.json").write_text(
            json.dumps(json_ready({"dataset": bundle["dataset"], "states": dataset_states}), indent=2)
        )
    payload = {
        "pilot_paused": True,
        "continuous_unreal_unchanged": True,
        "quadratic_definition": (
            "mean over examples of the squared Euclidean error between masked class scores "
            "and one-hot labels, plus lam * ||w||_2^2 with lam = 1e-4"
        ),
        "student_definition": (
            "Student-t centered at the cross-entropy minimizer. Its covariance equals "
            "2*epsilon*f/(d+2) * H^{-1}, the uniform covariance of the quadratic ellipsoid, "
            "after scaling the Student-t factor by (nu-2)/nu."
        ),
        "states": states,
        "pilot_proposal": pilot_proposal(states),
    }
    path = output_dir / "summary.json"
    path.write_text(json.dumps(json_ready(payload), indent=2))
    print(f"wrote {path}", flush=True)
    print("PILOT_NOT_LAUNCHED", flush=True)


if __name__ == "__main__":
    main()
