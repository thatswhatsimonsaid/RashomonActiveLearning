"""Read the finished REALPIC trajectories into arrays for the figure package.

This script does not fit a model, draw a committee, or write a trajectory.
It does not edit the prespecified contrast tables. The only output is a new
cache of arrays under ``publication_cache``.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.continuous_unreal.realpic_expansion_plan import (
    AL_SEEDS,
    AULC_WINDOWS,
    DATASETS,
    DIVERSITY_LABELS,
    FINAL_LABELS,
    HEADS,
    HORIZON_SENTINEL,
    INITIAL_LABELS,
    MILESTONES,
    PRIMARY_METHOD,
    REPLICATES,
    expansion_trajectory_dir,
    launched_methods,
)
from src.utils.quadratic_acquire import first_crossing, horizon_label, normalized_auc

CURVE_LENGTH = FINAL_LABELS - INITIAL_LABELS + 1
METHODS = launched_methods()
WINDOWS = tuple(AULC_WINDOWS)
CURVE_KEYS = (
    "accuracy",
    "mse",
    "reference_agreement",
    "log_volume_change",
    "disagreement",
    "fit_seconds",
    "committee_seconds",
    "score_seconds",
    "evaluate_seconds",
)
ALWAYS_PRESENT = (
    "accuracy",
    "mse",
    "reference_agreement",
    "log_volume_change",
    "fit_seconds",
    "committee_seconds",
    "score_seconds",
    "evaluate_seconds",
)


def _series(history: list[dict], key: str) -> np.ndarray:
    labels = [int(row["labels"]) for row in history]
    expected = list(range(INITIAL_LABELS, FINAL_LABELS + 1))
    if labels != expected:
        raise RuntimeError(f"labels run {labels[0]}..{labels[-1]} rather than 40..500")
    return np.asarray([float(row[key]) for row in history], dtype=np.float64)


def _one_replicate(task: tuple[int, int, str]) -> dict:
    dataset_index, replicate, root = task
    dataset = DATASETS[dataset_index]
    base = Path(root) / expansion_trajectory_dir(dataset, replicate)
    n_head = len(HEADS)
    n_method = len(METHODS)
    n_seed = AL_SEEDS
    n_window = len(WINDOWS)
    n_milestone = len(MILESTONES)
    n_checkpoint = len(DIVERSITY_LABELS)
    means = {key: np.zeros((n_head, n_method, CURVE_LENGTH), dtype=np.float64) for key in CURVE_KEYS}
    disagree_count = np.zeros((n_head, n_method, CURVE_LENGTH), dtype=np.int16)
    accuracy_area = np.zeros((n_head, n_method, n_seed, n_window), dtype=np.float64)
    squared_area = np.zeros((n_head, n_method, n_seed, n_window), dtype=np.float64)
    hits = np.full((n_head, n_method, n_seed, n_milestone), -1, dtype=np.int16)
    random_flat = np.zeros((n_head, n_seed), dtype=bool)
    diversity = np.full((n_head, n_method, n_seed, n_checkpoint, 3), np.nan, dtype=np.float64)
    component_sums = np.zeros((n_head, n_method, n_seed, 4), dtype=np.float64)
    outside = np.full((n_head, n_method, n_seed), np.nan, dtype=np.float64)
    checkpoint_index = {int(label): index for index, label in enumerate(DIVERSITY_LABELS)}

    random_accuracy: dict[tuple[int, int], np.ndarray] = {}
    for seed in range(n_seed):
        for head_index, head in enumerate(HEADS):
            path = base / f"seed{seed}_{head}_random.json"
            history = json.loads(path.read_text())["history"]
            random_accuracy[(head_index, seed)] = _series(history, "accuracy")

    for seed in range(n_seed):
        for head_index, head in enumerate(HEADS):
            random_curve = random_accuracy[(head_index, seed)]
            growth = float(random_curve[-1] - random_curve[0])
            flat = growth <= 0.0
            random_flat[head_index, seed] = flat
            for method_index, method in enumerate(METHODS):
                path = base / f"seed{seed}_{head}_{method}.json"
                payload = json.loads(path.read_text())
                if not payload.get("complete"):
                    raise RuntimeError(f"incomplete trajectory {path}")
                history = payload["history"]
                accuracy = random_curve if method == "random" else _series(history, "accuracy")
                squared = _series(history, "mse")
                for key in ALWAYS_PRESENT:
                    series = accuracy if key == "accuracy" else squared if key == "mse" else _series(history, key)
                    means[key][head_index, method_index] += series
                disagreement = np.full(CURVE_LENGTH, np.nan, dtype=np.float64)
                outside_values = []
                for index, row in enumerate(history):
                    if row.get("disagreement") is not None:
                        disagreement[index] = float(row["disagreement"])
                    if row.get("outside_ellipsoid_fraction") is not None:
                        outside_values.append(float(row["outside_ellipsoid_fraction"]))
                present = np.isfinite(disagreement)
                means["disagreement"][head_index, method_index][present] += disagreement[present]
                disagree_count[head_index, method_index] += present.astype(np.int16)
                for window_index, (start, end) in enumerate(WINDOWS):
                    accuracy_area[head_index, method_index, seed, window_index] = normalized_auc(
                        accuracy, start, end, INITIAL_LABELS
                    )
                    squared_area[head_index, method_index, seed, window_index] = normalized_auc(
                        squared, start, end, INITIAL_LABELS
                    )
                if not flat:
                    origin = float(random_curve[0])
                    for milestone_index, milestone in enumerate(MILESTONES):
                        target = origin + float(milestone) * growth
                        hit = first_crossing(accuracy, target, INITIAL_LABELS)
                        hits[head_index, method_index, seed, milestone_index] = horizon_label(hit, FINAL_LABELS)
                component_sums[head_index, method_index, seed, 0] = float(np.sum(_series(history, "fit_seconds")))
                component_sums[head_index, method_index, seed, 1] = float(np.sum(_series(history, "committee_seconds")))
                component_sums[head_index, method_index, seed, 2] = float(np.sum(_series(history, "score_seconds")))
                component_sums[head_index, method_index, seed, 3] = float(np.sum(_series(history, "evaluate_seconds")))
                if outside_values:
                    outside[head_index, method_index, seed] = float(np.mean(outside_values))
                for row in history:
                    report = row.get("diversity")
                    if not report:
                        continue
                    slot = checkpoint_index[int(row["labels"])]
                    diversity[head_index, method_index, seed, slot, 0] = float(report["pairwise_hamming"])
                    diversity[head_index, method_index, seed, slot, 1] = float(report["unique_signatures"])
                    diversity[head_index, method_index, seed, slot, 2] = float(report["predictive_effective_size"])

    for key in ALWAYS_PRESENT:
        means[key] /= float(n_seed)
    return {
        "dataset_index": dataset_index,
        "replicate": replicate,
        "means": means,
        "disagree_count": disagree_count,
        "accuracy_area": accuracy_area,
        "squared_area": squared_area,
        "hits": hits,
        "random_flat": random_flat,
        "diversity": diversity,
        "component_sums": component_sums,
        "outside": outside,
    }


def extract(root: Path, workers: int) -> Path:
    destination = root / "results/study_vision_continuous/realpic_expansion/publication_cache"
    destination.mkdir(parents=True, exist_ok=True)
    tasks = [
        (dataset_index, replicate, str(root))
        for dataset_index in range(len(DATASETS))
        for replicate in range(REPLICATES)
    ]
    curves = {
        key: np.zeros((len(DATASETS), len(HEADS), len(METHODS), REPLICATES, CURVE_LENGTH), dtype=np.float32)
        for key in CURVE_KEYS
    }
    disagree_count = np.zeros((len(DATASETS), len(HEADS), len(METHODS), REPLICATES, CURVE_LENGTH), dtype=np.int16)
    accuracy_area = np.zeros((len(DATASETS), len(HEADS), len(METHODS), REPLICATES, AL_SEEDS, len(WINDOWS)))
    squared_area = np.zeros_like(accuracy_area)
    hits = np.full((len(DATASETS), len(HEADS), len(METHODS), REPLICATES, AL_SEEDS, len(MILESTONES)), -1, dtype=np.int16)
    random_flat = np.zeros((len(DATASETS), len(HEADS), REPLICATES, AL_SEEDS), dtype=bool)
    diversity = np.full(
        (len(DATASETS), len(HEADS), len(METHODS), REPLICATES, AL_SEEDS, len(DIVERSITY_LABELS), 3),
        np.nan,
    )
    component_sums = np.zeros((len(DATASETS), len(HEADS), len(METHODS), REPLICATES, AL_SEEDS, 4))
    outside = np.full((len(DATASETS), len(HEADS), len(METHODS), REPLICATES, AL_SEEDS), np.nan)

    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for item in pool.map(_one_replicate, tasks, chunksize=1):
            dataset_index = int(item["dataset_index"])
            replicate = int(item["replicate"])
            for key in CURVE_KEYS:
                curves[key][dataset_index, :, :, replicate] = item["means"][key]
            disagree_count[dataset_index, :, :, replicate] = item["disagree_count"]
            accuracy_area[dataset_index, :, :, replicate] = item["accuracy_area"]
            squared_area[dataset_index, :, :, replicate] = item["squared_area"]
            hits[dataset_index, :, :, replicate] = item["hits"]
            random_flat[dataset_index, :, replicate] = item["random_flat"]
            diversity[dataset_index, :, :, replicate] = item["diversity"]
            component_sums[dataset_index, :, :, replicate] = item["component_sums"]
            outside[dataset_index, :, :, replicate] = item["outside"]
            done += 1
            print(f"extracted {DATASETS[dataset_index]} replicate {replicate} ({done}/{len(tasks)})", flush=True)

    disagree = curves["disagreement"].astype(np.float64)
    present = disagree_count.astype(np.float64)
    disagree = np.divide(disagree, present, out=np.full_like(disagree, np.nan), where=present > 0)
    curves["disagreement"] = disagree.astype(np.float32)
    cache = destination / "figure_cache.npz"
    np.savez_compressed(
        cache,
        **{f"curve_{key}": curves[key] for key in CURVE_KEYS},
        accuracy_area=accuracy_area,
        squared_area=squared_area,
        hits=hits,
        random_flat=random_flat,
        diversity=diversity,
        component_sums=component_sums,
        outside=outside,
        datasets=np.asarray(DATASETS),
        heads=np.asarray(HEADS),
        methods=np.asarray(METHODS),
        windows=np.asarray([f"{start}-{end}" for start, end in WINDOWS]),
        milestones=np.asarray(MILESTONES),
        diversity_labels=np.asarray(DIVERSITY_LABELS),
        primary_method=np.asarray(PRIMARY_METHOD),
        labels=np.arange(INITIAL_LABELS, FINAL_LABELS + 1),
    )
    print(f"wrote {cache}", flush=True)
    return cache


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    extract(args.root, args.workers)


if __name__ == "__main__":
    main()
