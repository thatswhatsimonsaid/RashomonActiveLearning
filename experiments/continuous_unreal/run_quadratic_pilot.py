"""Five-seed Quadratic-UNREAL pilot. Exploratory, and separate from cross-entropy.

Arms are random, class-preserving quadratic bootstrap QBC, and Quadratic-UNREAL
at excess tolerances 0.05, 0.10, 0.20, and 0.50. Every arm predicts with the
exact minimizer of the same quadratic masked objective. This script does not
read the cross-entropy pilot decision and does not start that pilot.

Bootstrap resampling is class-preserving by design. ``class_preserving_resample``
keeps one labeled row from each observed class and then appends an ordinary
with-replacement sample of size n. An ordinary nonparametric bootstrap is that
second sample alone and can drop a class.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.continuous_unreal.common import (
    feature_matrix,
    json_ready,
    nested_label_positions,
    unlabeled_positions,
)
from src.utils.acquisition import choose_maximum, class_predictions, vote_entropy
from src.utils.masked_head import LAM
from src.utils.quadratic_head import fit_quadratic, quadratic_bootstrap, quadratic_committee

EPSILONS = (0.05, 0.10, 0.20, 0.50)
COMMITTEE_SIZE = 1024
INITIAL_LABELS = 40
FINAL_LABELS = 200
QUAD_TOLERANCE = 1e-4
IDENTITY_TOLERANCE = 1e-6
BOOTSTRAP_DESCRIPTION = (
    "class-preserving: one uniform anchor from each observed class, concatenated "
    "with an ordinary with-replacement sample of the original length. The resample "
    "has n + C rows. This is not an ordinary nonparametric bootstrap, which can omit a class."
)


def stream(seed: int, method: str, epsilon: float | None) -> np.random.Generator:
    label = method if epsilon is None else f"{method}:{epsilon:.2f}"
    digest = hashlib.sha256(f"quadratic-pilot:{seed}:{label}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def accuracy(fit, features: torch.Tensor, labels: np.ndarray) -> float:
    predicted = class_predictions(fit, fit.weights, features).reshape(-1)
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


def score_votes(fit, weights: torch.Tensor, features: torch.Tensor, rng: np.random.Generator) -> dict:
    predictions = class_predictions(fit, weights, features)
    scores = vote_entropy(predictions, num_classes=10)
    choice, ties, margin = choose_maximum(scores, rng)
    selected_votes = np.bincount(predictions[choice].astype(int), minlength=10)
    return {
        "choice": int(choice),
        "ties": int(ties),
        "margin": float(margin),
        "disagreement": pairwise_disagreement(predictions),
        "mean_entropy": float(np.mean(scores)),
        "selected_entropy": float(scores[choice]),
        "unanimous_fraction": float(np.mean(scores <= 1e-12)),
        "selected_votes": selected_votes.tolist(),
        "negative_weight_fraction": float((weights < 0).double().mean()),
    }


def membership_record(committee: dict) -> dict:
    inside = float(committee["inside_sublevel"].double().mean())
    identity_error = float(committee["identity_error"])
    quad_max = float(committee["quad_form"].max())
    ok = inside == 1.0 and quad_max <= 2.0 + QUAD_TOLERANCE and identity_error <= IDENTITY_TOLERANCE
    return {
        "inside_fraction": inside,
        "identity_error": identity_error,
        "quad_form_mean": float(committee["quad_form"].mean()),
        "quad_form_max": quad_max,
        "membership_ok": bool(ok),
        "committee_seconds": float(committee["seconds"]),
    }


def _snapshot(fit, pool_labels, labeled, selected, acc, seconds, **extra) -> dict:
    counts = np.bincount(pool_labels[np.asarray(labeled, dtype=int)], minlength=10).tolist()
    payload = {
        "labels": len(labeled),
        "selected_pool_row": selected,
        "selected_class": None if selected is None else int(pool_labels[selected]),
        "accuracy": acc,
        "objective": fit.objective,
        "mse": fit.mse,
        "penalty": fit.penalty,
        "gradient_norm": fit.gradient_norm,
        "seconds": seconds,
        "class_counts": counts,
        "predictor_negative_fraction": float((fit.weights < 0).double().mean()),
    }
    payload.update(extra)
    return payload


def one_arm(bundle_arrays, seed: int, method: str, epsilon: float | None, initial: list[int]) -> dict:
    pool = bundle_arrays["pool"]
    test = bundle_arrays["test"]
    pool_labels = bundle_arrays["pool_labels"]
    test_labels = bundle_arrays["test_labels"]
    identity = bundle_arrays["identity"]
    labeled = list(initial)
    rng = stream(seed, method, epsilon)
    history = []
    started = time.perf_counter()
    print(
        f"start {bundle_arrays['dataset']} {method} eps={epsilon} seed={seed}",
        flush=True,
    )
    fit_started = time.perf_counter()
    fit = fit_quadratic(pool[labeled], torch.tensor(pool_labels[labeled]), identity, LAM)
    history.append(
        _snapshot(
            fit,
            pool_labels,
            labeled,
            None,
            accuracy(fit, test, test_labels),
            time.perf_counter() - fit_started,
        )
    )
    failures = 0
    for step in range(FINAL_LABELS - INITIAL_LABELS):
        step_started = time.perf_counter()
        unlabeled = unlabeled_positions(len(pool_labels), np.asarray(labeled, dtype=int))
        record = {
            "tie_count": 1,
            "margin": None,
            "disagreement": None,
            "mean_entropy": None,
            "selected_entropy": None,
            "unanimous_fraction": None,
            "selected_votes": None,
            "negative_weight_fraction": None,
        }
        if method == "random":
            local = int(rng.integers(0, len(unlabeled)))
        elif method == "bootstrap":
            weights, draw_seconds = quadratic_bootstrap(
                pool[labeled],
                torch.tensor(pool_labels[labeled]),
                identity,
                COMMITTEE_SIZE,
                rng,
                LAM,
            )
            scored = score_votes(fit, weights, pool[unlabeled], rng)
            local = scored["choice"]
            record = {
                "tie_count": scored["ties"],
                "margin": scored["margin"],
                "disagreement": scored["disagreement"],
                "mean_entropy": scored["mean_entropy"],
                "selected_entropy": scored["selected_entropy"],
                "unanimous_fraction": scored["unanimous_fraction"],
                "selected_votes": scored["selected_votes"],
                "negative_weight_fraction": scored["negative_weight_fraction"],
                "committee_seconds": draw_seconds,
            }
        elif method == "quadratic":
            committee = quadratic_committee(fit, epsilon, COMMITTEE_SIZE, rng)
            checked = membership_record(committee)
            if not checked["membership_ok"]:
                failures += 1
                if step == 0:
                    raise RuntimeError(
                        f"Rashomon membership failed on the first committee at seed {seed} "
                        f"epsilon {epsilon}: {checked}"
                    )
            scored = score_votes(fit, committee["weights"], pool[unlabeled], rng)
            local = scored["choice"]
            record = {
                "tie_count": scored["ties"],
                "margin": scored["margin"],
                "disagreement": scored["disagreement"],
                "mean_entropy": scored["mean_entropy"],
                "selected_entropy": scored["selected_entropy"],
                "unanimous_fraction": scored["unanimous_fraction"],
                "selected_votes": scored["selected_votes"],
                "negative_weight_fraction": scored["negative_weight_fraction"],
            }
            record.update(checked)
        else:
            raise ValueError(method)
        selected = int(unlabeled[local])
        labeled.append(selected)
        fit = fit_quadratic(pool[labeled], torch.tensor(pool_labels[labeled]), identity, LAM)
        history.append(
            _snapshot(
                fit,
                pool_labels,
                labeled,
                selected,
                accuracy(fit, test, test_labels),
                time.perf_counter() - step_started,
                **record,
            )
        )
        if step % 20 == 0:
            print(
                f"{bundle_arrays['dataset']} {method} eps={epsilon} seed={seed} "
                f"labels={len(labeled)} acc={history[-1]['accuracy']:.3f} "
                f"sec={history[-1]['seconds']:.3f}",
                flush=True,
            )
    acquired = [row["selected_class"] for row in history[1:]]
    return {
        "method": method,
        "epsilon": epsilon,
        "seed": seed,
        "dataset": bundle_arrays["dataset"],
        "committee_size": None if method == "random" else COMMITTEE_SIZE,
        "lambda": LAM,
        "bootstrap": BOOTSTRAP_DESCRIPTION if method == "bootstrap" else None,
        "predictor": "exact minimizer of mean squared score error plus lam * ||w||_2^2",
        "initial_labeled_positions": list(initial),
        "initial_labeled_seed": seed,
        "seconds": time.perf_counter() - started,
        "membership_failures": failures,
        "acquired_class_counts": np.bincount(np.asarray(acquired, dtype=int), minlength=10).tolist(),
        "final_accuracy": history[-1]["accuracy"],
        "final_labels": len(labeled),
        "history": history,
    }


def preflight(bundle, output_dir: Path) -> dict:
    parts = set(output_dir.parts)
    if "quadratic_pilot" not in parts:
        raise SystemExit(f"refusing to write outside quadratic_pilot: {output_dir}")
    if parts & {"validation", "sampler_followup", "pilot"}:
        raise SystemExit(f"refusing to write into an existing experiment directory: {output_dir}")
    pool = bundle["df_pool"]
    test = bundle["df_test"]
    if len(pool) != 1000 or len(test) != 500:
        raise SystemExit(f"unexpected split sizes pool={len(pool)} test={len(test)}")
    pool_ids = set(int(value) for value in pool["image_id"])
    test_ids = set(int(value) for value in test["image_id"])
    if pool_ids & test_ids:
        raise SystemExit("pool and test image ids overlap")
    if min(pool_ids) >= 10_000_000 or max(test_ids) < 10_000_000:
        raise SystemExit("pool and test ids are not in the expected namespaces")
    pool_labels = pool["Y"].to_numpy().astype(int)
    test_labels = test["Y"].to_numpy().astype(int)
    pool_counts = np.bincount(pool_labels, minlength=10)
    test_counts = np.bincount(test_labels, minlength=10)
    if pool_counts.sum() != 1000 or np.any(pool_counts == 0) or np.any(test_counts == 0):
        raise SystemExit(f"class coverage failed pool={pool_counts.tolist()} test={test_counts.tolist()}")
    budget = bundle.get("budget", {})
    if budget.get("acquisition_pool_images") not in (None, 1000):
        raise SystemExit(f"unexpected pool budget {budget}")
    if budget.get("pilot_label_start") not in (None, 40) or budget.get("pilot_label_cap") not in (None, 200):
        raise SystemExit(f"unexpected label budget {budget}")
    identity = bundle["identity"]
    if tuple(identity.shape)[1] != 10:
        raise SystemExit(f"unexpected identity shape {tuple(identity.shape)}")
    return {
        "dataset": bundle["dataset"],
        "pool_rows": 1000,
        "test_rows": 500,
        "pool_class_counts": pool_counts.tolist(),
        "test_class_counts": test_counts.tolist(),
        "pool_test_id_overlap": 0,
        "identity_shape": list(identity.shape),
        "budget": budget,
        "checkpoint": bundle.get("checkpoint"),
        "pool_row_order": bundle.get("pool_row_order"),
        "lambda": LAM,
        "committee_size": COMMITTEE_SIZE,
        "initial_labels": INITIAL_LABELS,
        "final_labels": FINAL_LABELS,
        "epsilons": list(EPSILONS),
        "bootstrap": BOOTSTRAP_DESCRIPTION,
        "predictor": "exact quadratic masked head, refit on the revealed labeled set after every query",
        "tie_break": "uniform among exact vote-entropy maxima",
        "test_labels": "evaluation accuracy only",
        "unlabeled_pool_labels": "revealed only for the selected image, after the acquisition choice",
        "cross_entropy_pilot": "not started",
    }


def load_arrays(bundle) -> dict:
    return {
        "dataset": bundle["dataset"],
        "pool": feature_matrix(bundle, bundle["df_pool"]),
        "test": feature_matrix(bundle, bundle["df_test"]),
        "pool_labels": bundle["df_pool"]["Y"].to_numpy().astype(int),
        "test_labels": bundle["df_test"]["Y"].to_numpy().astype(int),
        "identity": bundle["identity"].to(dtype=torch.float64),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if args.seed < 0 or args.seed > 4:
        raise SystemExit("this pilot uses seeds 0 through 4")
    output_dir = Path(args.output_dir)
    bundle = torch.load(args.bundle, map_location="cpu")
    controls = preflight(bundle, output_dir)
    arrays = load_arrays(bundle)
    output_dir.mkdir(parents=True, exist_ok=True)
    initial = nested_label_positions(arrays["pool_labels"], [INITIAL_LABELS], seed=args.seed)[
        INITIAL_LABELS
    ].tolist()
    reference = fit_quadratic(
        arrays["pool"][initial],
        torch.tensor(arrays["pool_labels"][initial]),
        arrays["identity"],
        LAM,
    )
    reference_accuracy = accuracy(reference, arrays["test"], arrays["test_labels"])
    print(
        f"preflight {arrays['dataset']} seed={args.seed} initial_acc={reference_accuracy:.4f} "
        f"objective={reference.objective:.6f} gradient={reference.gradient_norm:.3e}",
        flush=True,
    )
    arms = [("random", None), ("bootstrap", None), *[("quadratic", epsilon) for epsilon in EPSILONS]]
    for method, epsilon in arms:
        suffix = method if epsilon is None else f"{method}_eps{epsilon:.2f}"
        path = output_dir / f"seed{args.seed}_{suffix}.json"
        if path.exists():
            print(f"exists {path}", flush=True)
            continue
        result = one_arm(arrays, args.seed, method, epsilon, initial)
        if result["initial_labeled_positions"] != initial:
            raise RuntimeError("initial labeled set changed inside an arm")
        first = result["history"][0]
        if abs(first["accuracy"] - reference_accuracy) > 1e-12 or abs(first["objective"] - reference.objective) > 1e-12:
            raise RuntimeError(
                f"initial predictor mismatch for {suffix}: acc {first['accuracy']} vs {reference_accuracy}"
            )
        if first["labels"] != INITIAL_LABELS or result["final_labels"] != FINAL_LABELS:
            raise RuntimeError(f"label count mismatch for {suffix}")
        result["controls"] = controls
        path.write_text(json.dumps(json_ready(result)))
        print(
            f"wrote {path} acc={result['final_accuracy']:.3f} seconds={result['seconds']:.1f} "
            f"membership_failures={result['membership_failures']}",
            flush=True,
        )
    print("QUADRATIC_PILOT_TASK_DONE", flush=True)


if __name__ == "__main__":
    main()
