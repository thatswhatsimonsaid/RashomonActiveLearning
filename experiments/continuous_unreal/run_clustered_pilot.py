"""Exploratory masked pilot for equal predictive-cluster weighting.

The primary contrast was fixed before any pilot accuracy was computed:

    masked KMNIST, δ = 0.05, clustered Quadratic-UNREAL minus standard
    Quadratic-UNREAL at ε = 0.10, normalized accuracy AULC on labels 40
    through 200, paired at the representation-replicate level.

Imagewoof is the control on which these distance cuts are expected to move
little. Two representation replicates and two active-learning seeds are an
exploratory sample, not a confirmatory replication. This script does not
write into the locked trajectory files.

Clustering uses the fixed 1,000-image pool, including rows that are labeled
later. Only pool inputs and committee predictions enter the clustering.
Acquisition scores are computed on the still-unlabeled rows. Test images and
candidate labels are not inputs to the committee, the clustering, or the
choice.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.continuous_unreal.common import json_ready, nested_label_positions, unlabeled_positions
from experiments.continuous_unreal.replication_plan import (
    FINAL_LABELS,
    INITIAL_LABELS,
    MASKED_COMMITTEE,
    PRIMARY_EPSILON,
    QUERY_COUNT,
    acquisition_seed,
    assert_writable,
    initial_seed,
    trajectory_dir,
)
from experiments.continuous_unreal.run_quadratic_replication import load_replicate
from experiments.continuous_unreal.run_quadratic_trajectories import (
    CHECKPOINTS,
    draw_committee,
    evaluate_split,
    fit_head,
)
from experiments.continuous_unreal.clustered_diagnostics import predict_classes
from src.utils.acquisition import choose_maximum
from src.utils.predictive_equivalence import (
    cluster_labels,
    cluster_weight_total_variation,
    cluster_weights,
    copy_generator,
    finite_pair_disagreement,
    score_weighting,
    uniform_weights,
)

PRIMARY_CONTRAST = {
    "dataset": "kmnist",
    "head": "masked",
    "base_method": "quadratic_eps0.10",
    "epsilon": PRIMARY_EPSILON,
    "delta": 0.05,
    "metric": "normalized accuracy AULC, labels 40 through 200",
    "aggregation": "mean of the two active-learning seeds within each representation replicate",
    "direction": "clustered minus the paired standard trajectory",
    "status": "exploratory, specified before pilot accuracies",
    "control_dataset": "imagewoof",
}
DATASETS = ("kmnist", "cifar10", "imagewoof")
REPLICATES = (0, 1)
SEEDS = (0, 1)
METHODS = ("quadratic_eps0.10", "ordinary_bootstrap")
DELTAS = (0.05, 0.10)
TASK_COUNT = len(DATASETS) * len(REPLICATES) * len(SEEDS) * len(METHODS) * len(DELTAS)
HEAD = "masked"
QUAD_TOLERANCE = 1e-4


def task_spec(task: int) -> tuple[str, int, int, str, float]:
    if not 0 <= int(task) < TASK_COUNT:
        raise ValueError(f"pilot task {task} is outside 0..{TASK_COUNT - 1}")
    index = int(task)
    delta = DELTAS[index % len(DELTAS)]
    index //= len(DELTAS)
    method = METHODS[index % len(METHODS)]
    index //= len(METHODS)
    al_seed = SEEDS[index % len(SEEDS)]
    index //= len(SEEDS)
    replicate = REPLICATES[index % len(REPLICATES)]
    index //= len(REPLICATES)
    dataset = DATASETS[index]
    return dataset, replicate, al_seed, method, float(delta)


def method_draw(method: str) -> tuple[float | None, bool | None]:
    if method == "ordinary_bootstrap":
        return None, False
    if method == "quadratic_eps0.10":
        return PRIMARY_EPSILON, None
    raise KeyError(method)


def pilot_directory(root: Path) -> Path:
    path = root / "results/study_vision_continuous/quadratic_replication/clustered_pilot"
    assert_writable(str(path / "guard.json"))
    if path.name != "clustered_pilot":
        raise RuntimeError(f"refusing to write outside clustered_pilot: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def trajectory_path(root: Path, dataset: str, replicate: int, al_seed: int, method: str, delta: float) -> Path:
    name = f"{dataset}_r{replicate}_s{al_seed}_masked_{method}_delta{delta:.2f}.json"
    return pilot_directory(root) / name


def standard_path(root: Path, dataset: str, replicate: int, al_seed: int, method: str) -> Path:
    return root / trajectory_dir(dataset, replicate) / f"seed{al_seed}_{HEAD}_{method}.json"


def write_pilot(path: Path, payload: dict) -> None:
    if path.parent.name != "clustered_pilot":
        raise RuntimeError(f"refusing to write {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(json_ready(payload)))
    temporary.replace(path)
    print(f"wrote {path}", flush=True)


def cluster_size_summary(labels: np.ndarray) -> dict:
    counts = np.unique(labels, return_counts=True)[1]
    sizes, frequencies = np.unique(counts, return_counts=True)
    mass = counts / counts.sum()
    return {
        "clusters": int(counts.size),
        "min_size": int(counts.min()),
        "p25_size": float(np.quantile(counts, 0.25)),
        "median_size": float(np.median(counts)),
        "p75_size": float(np.quantile(counts, 0.75)),
        "max_size": int(counts.max()),
        "effective_clusters_under_model_weight": float(1.0 / np.sum(mass * mass)),
        "size_histogram": [[int(size), int(frequency)] for size, frequency in zip(sizes, frequencies)],
    }


def run_trajectory(root: Path, dataset: str, replicate: int, al_seed: int, method: str, delta: float) -> dict:
    torch.set_num_threads(4)
    epsilon, anchored = method_draw(method)
    saved_file = standard_path(root, dataset, replicate, al_seed, method)
    saved = json.loads(saved_file.read_text())
    _bundle, identity, pool_features, pool_labels, test_features, test_labels = load_replicate(root, dataset, replicate)
    initial = nested_label_positions(
        pool_labels,
        [INITIAL_LABELS],
        seed=initial_seed(dataset, replicate, al_seed),
    )[INITIAL_LABELS]
    if not np.array_equal(initial, np.asarray(saved["initial_labeled_positions"], dtype=int)):
        raise RuntimeError("saved initial labels do not match the initial stream")
    if saved["head"] != HEAD or saved["method"] != method:
        raise RuntimeError("saved trajectory is not the paired masked arm")
    print(
        f"PILOT_START {dataset} r{replicate} s{al_seed} {method} δ={delta:.2f} "
        f"paired {saved_file.name}",
        flush=True,
    )
    rng = np.random.default_rng(acquisition_seed(dataset, replicate, al_seed, HEAD, method))
    labeled = [int(index) for index in initial]
    history = []
    path_matched = True
    first_argmax_budget = None
    first_acquired_budget = None
    started = time.perf_counter()
    cluster_seconds = 0.0
    by_budget = {int(row["labels"]): row for row in saved["history"]}
    for step in range(QUERY_COUNT + 1):
        labeled_index = np.asarray(labeled, dtype=int)
        fit_started = time.perf_counter()
        fit = fit_head(HEAD, pool_features[labeled_index], pool_labels[labeled_index], identity)
        budget = INITIAL_LABELS + step
        scored = evaluate_split(HEAD, fit.weights, identity, test_features, test_labels)
        fit_seconds = time.perf_counter() - fit_started
        record = {
            "labels": budget,
            "accuracy": scored["accuracy"],
            "mse": scored["mse"],
            "objective": float(fit.objective),
            "fit_seconds": fit_seconds,
            "on_standard_path": path_matched,
        }
        if budget in CHECKPOINTS or step == QUERY_COUNT:
            record["class_recall"] = scored["class_recall"]
        if step == QUERY_COUNT:
            history.append(record)
            break
        unlabeled = unlabeled_positions(pool_features.shape[0], labeled_index)
        draw_started = time.perf_counter()
        weights, committee = draw_committee(
            HEAD,
            fit,
            pool_features[labeled_index],
            pool_labels[labeled_index],
            epsilon,
            anchored,
            MASKED_COMMITTEE,
            rng,
        )
        draw_seconds = time.perf_counter() - draw_started
        if committee is not None:
            quad_max = float(committee["quad_form"].max())
            inside = bool(torch.all(committee["inside_sublevel"]))
            if quad_max > 2.0 + QUAD_TOLERANCE or not inside:
                raise RuntimeError(f"committee left the ellipsoid at budget {budget}")
            record["inside_fraction"] = float(committee["inside_sublevel"].to(dtype=torch.float64).mean())
            record["quad_form_max"] = quad_max
        predict_started = time.perf_counter()
        predictions = predict_classes(HEAD, weights, identity, pool_features)
        predict_seconds = time.perf_counter() - predict_started
        del weights
        cluster_started = time.perf_counter()
        member_labels = cluster_labels(predictions, delta)
        step_cluster_seconds = time.perf_counter() - cluster_started
        cluster_seconds += step_cluster_seconds
        weights_cluster = cluster_weights(member_labels)
        unlabeled_predictions = predictions[:, unlabeled]
        uniform = score_weighting(unlabeled_predictions, uniform_weights(predictions.shape[0]))
        clustered = score_weighting(unlabeled_predictions, weights_cluster)
        uniform_choice, uniform_ties, uniform_margin = choose_maximum(uniform["scores"], copy_generator(rng))
        clustered_choice, clustered_ties, clustered_margin = choose_maximum(clustered["scores"], rng)
        uniform_row = int(unlabeled[uniform_choice])
        clustered_row = int(unlabeled[clustered_choice])
        saved_row = by_budget[budget]
        saved_row_index = int(saved_row["selected_pool_row"])
        if path_matched:
            if uniform_row != saved_row_index or int(uniform_ties) != int(saved_row["ties"]):
                raise RuntimeError(
                    f"uniform replay diverged at {dataset} r{replicate} s{al_seed} {method} "
                    f"budget {budget}: got row {uniform_row} ties {uniform_ties}, "
                    f"saved row {saved_row_index} ties {saved_row['ties']}"
                )
            saved_disagreement = saved_row.get("disagreement")
            replayed = float(np.mean(finite_pair_disagreement(unlabeled_predictions)))
            if saved_disagreement is not None and abs(replayed - float(saved_disagreement)) > 1e-8:
                raise RuntimeError(
                    f"disagreement replay drifted at budget {budget}: {replayed} vs {saved_disagreement}"
                )
        uniform_set = set(uniform["tied_positions"].tolist())
        clustered_set = set(clustered["tied_positions"].tolist())
        argmax_changed = uniform_set != clustered_set
        acquired_changed = clustered_row != uniform_row
        if path_matched and argmax_changed and first_argmax_budget is None:
            first_argmax_budget = budget
        if path_matched and clustered_row != saved_row_index:
            first_acquired_budget = budget
            path_matched = False
        sizes = cluster_size_summary(member_labels)
        record.update(
            {
                "clusters": sizes["clusters"],
                "min_cluster_size": sizes["min_size"],
                "p25_cluster_size": sizes["p25_size"],
                "median_cluster_size": sizes["median_size"],
                "p75_cluster_size": sizes["p75_size"],
                "max_cluster_size": sizes["max_size"],
                "effective_clusters_under_model_weight": sizes["effective_clusters_under_model_weight"],
                "cluster_size_histogram": sizes["size_histogram"],
                "total_variation": cluster_weight_total_variation(member_labels),
                "argmax_set_changed": argmax_changed,
                "acquired_row_changed_versus_uniform": acquired_changed,
                "uniform_tie_count": int(uniform_ties),
                "clustered_tie_count": int(clustered_ties),
                "uniform_selected_pool_row": uniform_row,
                "clustered_selected_pool_row": clustered_row,
                "saved_standard_pool_row": saved_row_index,
                "uniform_margin": float(uniform_margin),
                "clustered_margin": float(clustered_margin),
                "mean_uniform_entropy": uniform["mean_entropy"],
                "mean_clustered_entropy": clustered["mean_entropy"],
                "finite_pair_disagreement": float(np.mean(finite_pair_disagreement(unlabeled_predictions))),
                "draw_seconds": draw_seconds,
                "predict_seconds": predict_seconds,
                "cluster_seconds": step_cluster_seconds,
                "reference": "full_pool",
            }
        )
        history.append(record)
        labeled.append(clustered_row)
        if step % 20 == 0:
            print(
                f"{dataset} r{replicate} s{al_seed} {method} δ={delta:.2f} labels {budget} "
                f"acc {scored['accuracy']:.3f} K {sizes['clusters']} "
                f"tv {record['total_variation']:.4f} acquired_changed {acquired_changed}",
                flush=True,
            )
        del predictions
    return {
        "protocol": copy.deepcopy(PRIMARY_CONTRAST),
        "dataset": dataset,
        "replicate": int(replicate),
        "al_seed": int(al_seed),
        "head": HEAD,
        "method": method,
        "base_method": method,
        "epsilon": None if epsilon is None else float(epsilon),
        "delta": float(delta),
        "reference": "full_pool",
        "committee_size": MASKED_COMMITTEE,
        "initial_labeled_positions": [int(index) for index in initial],
        "acquisition_stream": int(acquisition_seed(dataset, replicate, al_seed, HEAD, method)),
        "paired_standard_file": str(saved_file),
        "paired_standard_seconds": float(saved["seconds"]),
        "query_count": QUERY_COUNT,
        "final_labels": FINAL_LABELS,
        "seconds": time.perf_counter() - started,
        "cluster_seconds": cluster_seconds,
        "first_argmax_divergence_budget": first_argmax_budget,
        "first_acquired_divergence_budget": first_acquired_budget,
        "diverged": first_acquired_budget is not None,
        "test_inputs_used_for_acquisition": False,
        "candidate_labels_used_for_acquisition": False,
        "status": "exploratory",
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--task", type=int)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--replicate", type=int)
    parser.add_argument("--al-seed", type=int)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--delta", type=float)
    args = parser.parse_args()
    root = Path(args.root)
    if args.task is not None:
        dataset, replicate, al_seed, method, delta = task_spec(args.task)
    else:
        if None in (args.dataset, args.replicate, args.al_seed, args.method, args.delta):
            raise SystemExit("a task index or the full specification is required")
        dataset, replicate, al_seed, method, delta = (
            args.dataset,
            args.replicate,
            args.al_seed,
            args.method,
            float(args.delta),
        )
        if delta not in DELTAS:
            raise SystemExit(f"delta {delta} is outside {DELTAS}")
    destination = trajectory_path(root, dataset, replicate, al_seed, method, delta)
    if destination.is_file():
        print(f"keep {destination}", flush=True)
        return
    payload = run_trajectory(root, dataset, replicate, al_seed, method, delta)
    write_pilot(destination, payload)
    print(
        f"PILOT_DONE {dataset} r{replicate} s{al_seed} {method} δ={delta:.2f} "
        f"diverged {payload['first_acquired_divergence_budget']} seconds {payload['seconds']:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
