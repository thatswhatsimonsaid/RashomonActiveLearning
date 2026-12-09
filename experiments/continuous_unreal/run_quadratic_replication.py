"""Active-learning trajectories for the nine-dataset Quadratic-UNREAL replication.

Epsilon 0.10 is the prespecified setting. Both heads and all nine acquisition
rules share the initial labeled set inside a replicate and an active-learning
seed. Results are written only under ``quadratic_replication``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.continuous_unreal.common import json_ready, nested_label_positions, unlabeled_positions
from experiments.continuous_unreal.replication_checks import (
    assert_bootstrap_counts,
    assert_committee_membership,
    assert_multiplicity_matches_refit,
    ranking_stability,
    run_synthetic_checks,
)
from experiments.continuous_unreal.replication_plan import (
    AL_SEEDS,
    BOOTSTRAP_COMMITTEE,
    DATASETS,
    DENSE_COMMITTEE,
    FINAL_LABELS,
    HEADS,
    INITIAL_LABELS,
    MASKED_COMMITTEE,
    METHODS,
    PRETRAINING,
    PRIMARY_EPSILON,
    QUERY_COUNT,
    SMOKE_COMMITTEE,
    SMOKE_QUERIES,
    acquisition_seed,
    assert_writable,
    initial_seed,
    trajectory_dir,
    trajectory_task,
)
from experiments.continuous_unreal.run_quadratic_trajectories import (
    CHECKPOINTS,
    committee_scores,
    draw_committee,
    evaluate_split,
    fit_head,
    predict_scores,
    system_inverse,
)
from src.utils.acquisition import choose_maximum
from src.utils.quadratic_acquire import ridge_leverage, score_margins
from src.utils.quadratic_dense import dense_logits


def write_json(path: Path, payload) -> None:
    assert_writable(str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(json_ready(payload)))
    temporary.replace(path)
    print(f"wrote {path}", flush=True)


def load_replicate(root: Path, dataset: str, replicate: int):
    path = (
        root
        / "results/study_vision_continuous/quadratic_replication/bundles"
        / f"{dataset}_replicate{replicate}.pt"
    )
    if not path.is_file():
        raise FileNotFoundError(f"missing bundle {path}")
    bundle = torch.load(path, map_location="cpu")
    identity = bundle["identity"].to(dtype=torch.float64)
    pool_features = bundle["pool_features"].to(dtype=torch.float64)
    test_features = bundle["test_features"].to(dtype=torch.float64)
    pool_labels = bundle["pool_labels"].detach().cpu().numpy().astype(int)
    test_labels = bundle["test_labels"].detach().cpu().numpy().astype(int)
    if pool_features.shape[0] != 1000 or test_features.shape != (test_labels.shape[0], pool_features.shape[1]):
        raise RuntimeError(f"unexpected bundle shapes for {dataset} replicate {replicate}")
    return bundle, identity, pool_features, pool_labels, test_features, test_labels


def run_arm(
    kind: str,
    method: str,
    epsilon,
    anchored,
    dataset: str,
    replicate: int,
    al_seed: int,
    pool_features,
    pool_labels,
    identity,
    test_features,
    test_labels,
    initial: np.ndarray,
    query_count: int,
    unreal_size: int,
    bootstrap_size: int,
) -> dict:
    labeled = [int(index) for index in initial]
    rng = np.random.default_rng(acquisition_seed(dataset, replicate, al_seed, kind, method))
    history = []
    started = time.perf_counter()
    if kind == "masked":
        bootstrap_size = min(int(bootstrap_size), MASKED_COMMITTEE)
        committee_size = min(int(unreal_size), MASKED_COMMITTEE)
    else:
        committee_size = int(unreal_size)
    for step in range(query_count + 1):
        labeled_index = np.asarray(labeled, dtype=int)
        fit = fit_head(kind, pool_features[labeled_index], pool_labels[labeled_index], identity)
        budget = INITIAL_LABELS + step
        scored = evaluate_split(kind, fit.weights, identity, test_features, test_labels)
        record = {
            "labels": budget,
            "accuracy": scored["accuracy"],
            "mse": scored["mse"],
            "objective": float(fit.objective),
        }
        if budget in CHECKPOINTS or step == query_count:
            record["class_recall"] = scored["class_recall"]
        if step == query_count:
            history.append(record)
            break
        unlabeled = unlabeled_positions(pool_features.shape[0], labeled_index)
        unlabeled_features = pool_features[unlabeled]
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
            size = bootstrap_size if epsilon is None else committee_size
            weights, committee = draw_committee(
                kind,
                fit,
                pool_features[labeled_index],
                pool_labels[labeled_index],
                epsilon,
                anchored,
                size,
                rng,
            )
            scores, disagreement = committee_scores(kind, weights, identity, unlabeled_features)
            choice, ties, margin = choose_maximum(scores, rng)
            record["disagreement"] = disagreement
            # Bootstrap draws have no ellipsoid membership. Quadratic-UNREAL does.
            if committee is not None:
                record["inside_fraction"] = float(committee["inside_sublevel"].to(dtype=torch.float64).mean())
                record["quad_form_max"] = float(committee["quad_form"].max())
                record["identity_error"] = float(committee["identity_error"])
            del weights
        selected = int(unlabeled[choice])
        record["selected_pool_row"] = selected
        record["selected_class"] = int(pool_labels[selected])
        record["ties"] = int(ties)
        record["selection_margin"] = float(margin)
        history.append(record)
        labeled.append(selected)
        if step % 20 == 0:
            print(
                f"{dataset} r{replicate} seed {al_seed} {kind} {method} labels {budget} "
                f"acc {scored['accuracy']:.3f}",
                flush=True,
            )
    failures = [
        row
        for row in history
        if "inside_fraction" in row and (row["inside_fraction"] < 1.0 or row["quad_form_max"] > 2.0 + 1e-4)
    ]
    return {
        "dataset": dataset,
        "replicate": int(replicate),
        "al_seed": int(al_seed),
        "head": kind,
        "method": method,
        "epsilon": None if epsilon is None else float(epsilon),
        "primary_epsilon": PRIMARY_EPSILON,
        "pretraining": PRETRAINING[dataset],
        "initial_labeled_positions": [int(index) for index in initial],
        "initial_stream": int(initial_seed(dataset, replicate, al_seed)),
        "acquisition_stream": int(acquisition_seed(dataset, replicate, al_seed, kind, method)),
        "query_count": int(query_count),
        "seconds": time.perf_counter() - started,
        "membership_failures": len(failures),
        "evaluation": "full official test split",
        "representation_validation": "used to select the checkpoint and not scored",
        "history": history,
    }


def method_table():
    rows = []
    for method in METHODS:
        if method == "ordinary_bootstrap":
            rows.append((method, None, False))
        elif method == "anchored_bootstrap":
            rows.append((method, None, True))
        elif method.startswith("quadratic_eps"):
            rows.append((method, float(method.split("eps")[1]), None))
        else:
            rows.append((method, None, None))
    return rows


def run_seed(
    root: Path,
    dataset: str,
    replicate: int,
    al_seed: int,
    query_count: int,
    unreal_size: int,
    bootstrap_size: int,
) -> None:
    torch.set_num_threads(4)
    _bundle, identity, pool_features, pool_labels, test_features, test_labels = load_replicate(root, dataset, replicate)
    initial = nested_label_positions(
        pool_labels,
        [INITIAL_LABELS],
        seed=initial_seed(dataset, replicate, al_seed),
    )[INITIAL_LABELS]
    destination = root / trajectory_dir(dataset, replicate)
    for method, epsilon, anchored in method_table():
        for kind in HEADS:
            path = destination / f"seed{al_seed}_{kind}_{method}.json"
            if path.is_file():
                print(f"keep {path}", flush=True)
                continue
            payload = run_arm(
                kind,
                method,
                epsilon,
                anchored,
                dataset,
                replicate,
                al_seed,
                pool_features,
                pool_labels,
                identity,
                test_features,
                test_labels,
                initial,
                query_count,
                unreal_size,
                bootstrap_size,
            )
            if payload["membership_failures"]:
                raise RuntimeError(f"membership failed for {path}")
            write_json(path, payload)


def run_smoke(root: Path, dataset: str) -> None:
    torch.set_num_threads(4)
    destination = root / "results/study_vision_continuous/quadratic_replication/smoke" / dataset
    run_seed(root, dataset, 0, 0, SMOKE_QUERIES, SMOKE_COMMITTEE, SMOKE_COMMITTEE)
    # The smoke seed wrote into the trajectory directory. Move the check to the smoke folder
    # by re-reading those files. A 3-query file must not be mistaken for a full trajectory.
    produced = root / trajectory_dir(dataset, 0)
    initials = []
    starts = []
    for kind in HEADS:
        for method, _epsilon, _anchored in method_table():
            source = produced / f"seed0_{kind}_{method}.json"
            payload = json.loads(source.read_text())
            if payload["query_count"] != SMOKE_QUERIES:
                raise RuntimeError("smoke file does not have the smoke query count")
            if payload["membership_failures"]:
                raise RuntimeError(f"smoke membership failure {kind} {method}")
            if payload["history"][0]["labels"] != 40 or payload["history"][-1]["labels"] != 40 + SMOKE_QUERIES:
                raise RuntimeError("smoke label range drifted")
            initials.append(payload["initial_labeled_positions"])
            starts.append((kind, payload["history"][0]["accuracy"]))
            write_json(destination / source.name, payload)
            source.unlink()
    if any(index != initials[0] for index in initials):
        raise RuntimeError("smoke arms do not share the initial labeled set")
    for kind in HEADS:
        values = [value for name, value in starts if name == kind]
        if max(values) - min(values) > 1e-9:
            raise RuntimeError(f"smoke {kind} arms disagree at 40 labels")
    bundle, identity, pool_features, pool_labels, _test_features, _test_labels = load_replicate(root, dataset, 0)
    initial = np.asarray(initials[0], dtype=int)
    fit = fit_head("dense", pool_features[initial], pool_labels[initial], identity)
    unlabeled = unlabeled_positions(pool_features.shape[0], initial)
    gaps = score_margins(dense_logits(pool_features[unlabeled], fit.weights)).detach().cpu().numpy()
    choice, _ties, _margin = choose_maximum(
        -gaps,
        np.random.default_rng(acquisition_seed(dataset, 0, 0, "dense", "margin")),
    )
    recorded = json.loads((destination / "seed0_dense_margin.json").read_text())
    if int(unlabeled[choice]) != recorded["history"][0]["selected_pool_row"]:
        raise RuntimeError("smoke margin selection does not match the smallest score gap")
    gains = ridge_leverage(pool_features[unlabeled], system_inverse("dense", fit)).detach().cpu().numpy()
    leverage_choice, _ties, _margin = choose_maximum(
        gains,
        np.random.default_rng(acquisition_seed(dataset, 0, 0, "dense", "leverage")),
    )
    recorded = json.loads((destination / "seed0_dense_leverage.json").read_text())
    if int(unlabeled[leverage_choice]) != recorded["history"][0]["selected_pool_row"]:
        raise RuntimeError("smoke leverage selection does not match the largest ridge leverage")
    pool_source = set(int(index) for index in bundle["pool_source_index"].tolist())
    train_source = set(int(index) for index in bundle["representation_train_index"].tolist())
    val_source = set(int(index) for index in bundle["representation_validation_index"].tolist())
    if pool_source & train_source or pool_source & val_source or train_source & val_source:
        raise RuntimeError("bundle roles overlap inside the replicate")
    labels = torch.tensor(pool_labels[initial])
    assert_bootstrap_counts(pool_labels[initial])
    assert_multiplicity_matches_refit(pool_features[initial], labels, identity)
    assert_committee_membership(pool_features[initial], labels, identity, count=32)
    stability = [
        ranking_stability(kind, pool_features, pool_labels, initial, identity, dataset, 0) for kind in HEADS
    ]
    write_json(
        destination / "stability.json",
        {"dataset": dataset, "replicate": 0, "rows": stability, "committee_size_policy": "frozen"},
    )
    print("REPLICATION_SMOKE_OK", dataset, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--mode", choices=("synthetic", "smoke", "seed"), required=True)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--dataset-index", type=int)
    parser.add_argument("--task", type=int)
    parser.add_argument("--replicate", type=int)
    parser.add_argument("--al-seed", type=int)
    args = parser.parse_args()
    root = Path(args.root)
    if args.mode == "synthetic":
        run_synthetic_checks()
        return
    if args.mode == "smoke":
        if args.dataset is None:
            raise SystemExit("smoke requires --dataset")
        run_smoke(root, args.dataset)
        return
    if args.task is not None:
        dataset, replicate, al_seed = trajectory_task(args.dataset_index, args.task)
    else:
        if args.dataset is None or args.replicate is None or args.al_seed is None:
            raise SystemExit("seed mode requires a dataset, replicate, and active-learning seed")
        dataset, replicate, al_seed = args.dataset, args.replicate, args.al_seed
    if not 0 <= al_seed < AL_SEEDS:
        raise SystemExit(f"active-learning seed {al_seed} is outside 0..{AL_SEEDS - 1}")
    run_seed(root, dataset, replicate, al_seed, QUERY_COUNT, DENSE_COMMITTEE, BOOTSTRAP_COMMITTEE)
    print("REPLICATION_SEED_DONE", dataset, replicate, al_seed, flush=True)


if __name__ == "__main__":
    main()
