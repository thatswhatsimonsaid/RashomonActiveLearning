"""Figures and descriptive tables for the locked replication summary.

The primary, secondary, epsilon, sensitivity, squared-error, and threshold
tests are computed by ``summarize_quadratic_replication.py``. This script
does not change those tests, ε = 0.10, or the committee sizes. Pointwise
accuracies and the plots are descriptive.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from experiments.continuous_unreal.common import json_ready
from experiments.continuous_unreal.replication_plan import (
    AL_SEEDS,
    DATASETS,
    FINAL_LABELS,
    HEADS,
    INITIAL_LABELS,
    METHODS,
    PRIMARY_EPSILON,
    PRIMARY_METHOD,
    REPLICATES,
    assert_writable,
    combine_datasets,
)
from experiments.continuous_unreal.summarize_quadratic_replication import (
    curve,
    load_runs,
    paired_seed_deltas,
    summarize_groups,
)
from src.utils.quadratic_acquire import normalized_auc

DISPLAY = {
    "cifar10": "CIFAR-10",
    "stl10": "STL-10",
    "svhn": "SVHN",
    "fashion_mnist": "Fashion-MNIST",
    "imagenette": "Imagenette",
    "mnist": "MNIST",
    "kmnist": "KMNIST",
    "usps": "USPS",
    "imagewoof": "Imagewoof",
}
METHOD_LABEL = {
    "random": "Random",
    "ordinary_bootstrap": "Ordinary bootstrap",
    "anchored_bootstrap": "Anchored bootstrap",
    "margin": "Margin",
    "leverage": "Ridge leverage",
    "quadratic_eps0.05": "Quadratic ε=0.05",
    "quadratic_eps0.10": "Quadratic ε=0.10",
    "quadratic_eps0.20": "Quadratic ε=0.20",
    "quadratic_eps0.50": "Quadratic ε=0.50",
}
CURVE_METHODS = ("random", "ordinary_bootstrap", "margin", "quadratic_eps0.10")
CURVE_COLOR = {
    "random": "#555555",
    "ordinary_bootstrap": "#0072B2",
    "margin": "#E69F00",
    "quadratic_eps0.10": "#D55E00",
}
CHECKPOINTS = (40, 60, 100, 150, 200)
LABELS = np.arange(INITIAL_LABELS, FINAL_LABELS + 1)


def replicate_curves(runs: dict, dataset: str, head: str, method: str, key: str = "accuracy") -> np.ndarray:
    grouped = []
    for replicate in range(REPLICATES):
        curves = []
        for al_seed in range(AL_SEEDS):
            cell = runs[dataset][replicate].get(al_seed, {}).get(head, {})
            if method not in cell:
                continue
            curves.append(curve(cell[method], key))
        if len(curves) >= 3:
            grouped.append(np.mean(curves, axis=0))
    if not grouped:
        raise RuntimeError(f"no curves for {dataset} {head} {method}")
    return np.vstack(grouped)


def level_groups(runs: dict, dataset: str, head: str, method: str, key: str = "accuracy") -> list[list[float]]:
    grouped = []
    for replicate in range(REPLICATES):
        values = []
        for al_seed in range(AL_SEEDS):
            cell = runs[dataset][replicate].get(al_seed, {}).get(head, {})
            if method not in cell:
                continue
            values.append(float(normalized_auc(curve(cell[method], key), INITIAL_LABELS, FINAL_LABELS)))
        if len(values) >= 3:
            grouped.append(values)
    return grouped


def point_groups(runs: dict, dataset: str, head: str, method: str, label: int, baseline: str | None) -> list[list[float]]:
    index = int(label) - INITIAL_LABELS
    grouped = []
    for replicate in range(REPLICATES):
        values = []
        for al_seed in range(AL_SEEDS):
            cell = runs[dataset][replicate].get(al_seed, {}).get(head, {})
            if method not in cell:
                continue
            left = float(curve(cell[method], "accuracy")[index])
            if baseline is None:
                values.append(left)
                continue
            if baseline not in cell:
                continue
            if cell[method]["initial_labeled_positions"] != cell[baseline]["initial_labeled_positions"]:
                continue
            values.append(left - float(curve(cell[baseline], "accuracy")[index]))
        if len(values) >= 3:
            grouped.append(values)
    return grouped


def pack(groups: list[list[float]]) -> dict:
    summary = summarize_groups(groups)
    if summary.get("mean") is not None:
        summary["replicate_means"] = [float(np.mean(group)) for group in groups]
        summary["positive_replicates"] = int(sum(np.mean(group) > 0 for group in groups))
    return summary


def style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "figure.dpi": 140,
            "savefig.dpi": 160,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def learning_curves(runs: dict, destination: Path, head: str) -> None:
    figure, axes = plt.subplots(3, 3, figsize=(11.2, 8.4), sharex=True, sharey=True)
    for axis, dataset in zip(axes.ravel(), DATASETS):
        for method in CURVE_METHODS:
            replicates = replicate_curves(runs, dataset, head, method)
            mean = replicates.mean(axis=0)
            for row in replicates:
                axis.plot(LABELS, row, color=CURVE_COLOR[method], alpha=0.18, linewidth=0.8)
            axis.plot(LABELS, mean, color=CURVE_COLOR[method], linewidth=1.6, label=METHOD_LABEL[method])
        axis.set_title(DISPLAY[dataset])
        axis.set_xlim(40, 200)
        axis.grid(axis="y", color="0.9", linewidth=0.6)
    axes[0, 0].legend(frameon=False, fontsize=7)
    for axis in axes[-1, :]:
        axis.set_xlabel("Labeled images")
    for axis in axes[:, 0]:
        axis.set_ylabel("Test accuracy")
    figure.suptitle(
        f"{head.capitalize()} head: mean of representation means, with the four representations behind it",
        fontsize=11,
    )
    figure.tight_layout()
    figure.savefig(destination / f"learning_curves_{head}.png")
    plt.close(figure)


def forest(summary: dict, destination: Path, baseline: str, filename: str) -> None:
    rows = [row for row in summary["primary_family"] if row["baseline"] == baseline]
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 5.6), sharex=True)
    for axis, row in zip(axes, rows):
        details = list(row["by_dataset"])
        names = [DISPLAY[item["dataset"]] for item in details] + ["Equal-weight"]
        means = [100 * item["mean"] for item in details] + [row["equal_weight"]["points"]]
        lows = [100 * item["ci95_low"] for item in details] + [row["equal_weight"]["points_ci95_low"]]
        highs = [100 * item["ci95_high"] for item in details] + [row["equal_weight"]["points_ci95_high"]]
        y = np.arange(len(names))[::-1]
        left = np.asarray(means) - np.asarray(lows)
        right = np.asarray(highs) - np.asarray(means)
        colors = ["#333333"] * len(details) + ["#D55E00"]
        axis.errorbar(means, y, xerr=[left, right], fmt="o", color="#333333", ecolor="#666666", capsize=2, markersize=4)
        axis.scatter([means[-1]], [y[-1]], color="#D55E00", zorder=3, s=28)
        axis.axvline(0, color="0.6", linewidth=0.8)
        axis.set_yticks(y)
        axis.set_yticklabels(names)
        axis.set_title(f"{row['head'].capitalize()} head")
        axis.set_xlabel("Paired accuracy AULC difference (percentage points)")
        axis.grid(axis="x", color="0.92", linewidth=0.6)
        del colors
    figure.suptitle(
        f"ε = {PRIMARY_EPSILON:.2f} minus {METHOD_LABEL[baseline]}: t interval on four representation means",
        fontsize=11,
    )
    figure.tight_layout()
    figure.savefig(destination / filename)
    plt.close(figure)


def epsilon_plot(summary: dict, destination: Path) -> None:
    figure, axis = plt.subplots(figsize=(6.4, 4.2))
    for head, color in (("masked", "#0072B2"), ("dense", "#D55E00")):
        rows = summary["epsilon_sweep_versus_random"][head]
        xs = [0.05, 0.10, 0.20, 0.50]
        means = [100 * row["equal_weight"]["mean"] for row in rows]
        lows = [100 * row["equal_weight"]["ci95_low"] for row in rows]
        highs = [100 * row["equal_weight"]["ci95_high"] for row in rows]
        yerr = [np.asarray(means) - np.asarray(lows), np.asarray(highs) - np.asarray(means)]
        axis.errorbar(xs, means, yerr=yerr, fmt="-o", color=color, capsize=3, label=f"{head.capitalize()} head")
    axis.axhline(0, color="0.6", linewidth=0.8)
    axis.set_xticks([0.05, 0.10, 0.20, 0.50])
    axis.set_xlabel("Excess tolerance ε")
    axis.set_ylabel("Equal-weight accuracy AULC minus random (percentage points)")
    axis.set_title("Epsilon sweep versus random. ε = 0.10 stays the primary setting.")
    axis.legend(frameon=False)
    axis.grid(axis="y", color="0.92", linewidth=0.6)
    figure.tight_layout()
    figure.savefig(destination / "epsilon_sensitivity.png")
    plt.close(figure)


def representation_plot(runs: dict, destination: Path) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(9.2, 6.2), sharex=True)
    for axis, head in zip(axes, HEADS):
        for index, dataset in enumerate(DATASETS):
            groups = paired_seed_deltas(runs, dataset, head, "random", "accuracy")
            means = [100 * float(np.mean(group)) for group in groups]
            jitter = np.linspace(-0.12, 0.12, len(means))
            axis.scatter(np.full(len(means), index) + jitter, means, color="#333333", s=22, zorder=3)
            axis.plot([index - 0.2, index + 0.2], [float(np.mean(means))] * 2, color="#D55E00", linewidth=1.6)
        axis.axhline(0, color="0.6", linewidth=0.8)
        axis.set_ylabel("Paired AULC difference (percentage points)")
        axis.set_title(f"{head.capitalize()} head, ε = 0.10 minus random")
        axis.grid(axis="y", color="0.92", linewidth=0.6)
    axes[-1].set_xticks(range(len(DATASETS)))
    axes[-1].set_xticklabels([DISPLAY[dataset] for dataset in DATASETS], rotation=25, ha="right")
    figure.suptitle("Representation-level paired effects. Each point is one representation's five-seed mean.", fontsize=11)
    figure.tight_layout()
    figure.savefig(destination / "representation_effects.png")
    plt.close(figure)


def heatmaps(level_table: dict, destination: Path) -> None:
    methods = list(METHODS)
    matrices = {
        head: np.asarray(
            [[level_table[dataset][head][method]["mean"] for method in methods] for dataset in DATASETS],
            dtype=float,
        )
        for head in HEADS
    }
    shared_min = min(float(matrix.min()) for matrix in matrices.values())
    shared_max = max(float(matrix.max()) for matrix in matrices.values())
    for head, matrix in matrices.items():
        figure, axis = plt.subplots(figsize=(10.6, 4.8))
        image = axis.imshow(matrix, cmap="viridis", aspect="auto", vmin=shared_min, vmax=shared_max)
        axis.set_xticks(range(len(methods)))
        axis.set_xticklabels([METHOD_LABEL[method] for method in methods], rotation=30, ha="right")
        axis.set_yticks(range(len(DATASETS)))
        axis.set_yticklabels([DISPLAY[dataset] for dataset in DATASETS])
        midpoint = 0.5 * (shared_min + shared_max)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                color = "white" if matrix[i, j] < midpoint else "black"
                axis.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", color=color, fontsize=7)
        axis.set_title(f"{head.capitalize()} head: accuracy AULC, mean of four representation means")
        figure.colorbar(image, ax=axis, fraction=0.03, label="Normalized accuracy AULC")
        figure.tight_layout()
        figure.savefig(destination / f"heatmap_aulc_{head}.png")
        plt.close(figure)
    delta = np.asarray(
        [
            [
                100
                * (
                    level_table[dataset][head][PRIMARY_METHOD]["mean"]
                    - level_table[dataset][head]["random"]["mean"]
                )
                for head in HEADS
            ]
            for dataset in DATASETS
        ],
        dtype=float,
    )
    limit = float(np.max(np.abs(delta)))
    figure, axis = plt.subplots(figsize=(4.8, 5.2))
    image = axis.imshow(delta, cmap="coolwarm", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), aspect="auto")
    axis.set_xticks([0, 1])
    axis.set_xticklabels(["Masked", "Dense"])
    axis.set_yticks(range(len(DATASETS)))
    axis.set_yticklabels([DISPLAY[dataset] for dataset in DATASETS])
    for i in range(delta.shape[0]):
        for j in range(delta.shape[1]):
            axis.text(j, i, f"{delta[i, j]:+.2f}", ha="center", va="center", fontsize=8)
    axis.set_title("ε = 0.10 minus random, accuracy AULC (percentage points)")
    figure.colorbar(image, ax=axis, fraction=0.046, label="Percentage points")
    figure.tight_layout()
    figure.savefig(destination / "heatmap_delta_random.png")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    root = Path(args.root)
    style()
    runs = load_runs(root)
    summary = json.loads(
        (root / "results/study_vision_continuous/quadratic_replication/summary.json").read_text()
    )
    destination = root / "results/study_vision_continuous/quadratic_replication/figures"
    assert_writable(str(destination / "learning_curves_masked.png"))
    destination.mkdir(parents=True, exist_ok=True)

    levels = {}
    points = {}
    for dataset in DATASETS:
        levels[dataset] = {}
        points[dataset] = {}
        for head in HEADS:
            levels[dataset][head] = {}
            for method in METHODS:
                levels[dataset][head][method] = pack(level_groups(runs, dataset, head, method))
            points[dataset][head] = {}
            for label in CHECKPOINTS:
                points[dataset][head][str(label)] = {
                    "quadratic_eps0.10": pack(point_groups(runs, dataset, head, PRIMARY_METHOD, label, None)),
                    "random": pack(point_groups(runs, dataset, head, "random", label, None)),
                    "minus_random": pack(point_groups(runs, dataset, head, PRIMARY_METHOD, label, "random")),
                    "minus_ordinary_bootstrap": pack(
                        point_groups(runs, dataset, head, PRIMARY_METHOD, label, "ordinary_bootstrap")
                    ),
                }
    equal_points = {}
    for head in HEADS:
        equal_points[head] = {}
        for label in CHECKPOINTS:
            equal_points[head][str(label)] = {}
            for name in ("minus_random", "minus_ordinary_bootstrap"):
                rows = [points[dataset][head][str(label)][name] for dataset in DATASETS if points[dataset][head][str(label)][name].get("included")]
                combined = combine_datasets(rows)
                if combined.get("mean") is not None:
                    combined["points"] = 100 * combined["mean"]
                    combined["points_ci95_low"] = 100 * combined["ci95_low"]
                    combined["points_ci95_high"] = 100 * combined["ci95_high"]
                equal_points[head][str(label)][name] = combined

    payload = {
        "role": "descriptive tables for figures and checkpoints; the Holm tests live in summary.json",
        "checkpoints": list(CHECKPOINTS),
        "levels": levels,
        "pointwise": points,
        "pointwise_equal_weight": equal_points,
        "primary_epsilon_replaced": False,
    }
    tables = root / "results/study_vision_continuous/quadratic_replication/report_tables.json"
    assert_writable(str(tables))
    tables.write_text(json.dumps(json_ready(payload), indent=2))
    for head in HEADS:
        learning_curves(runs, destination, head)
    forest(summary, destination, "random", "forest_vs_random.png")
    forest(summary, destination, "ordinary_bootstrap", "forest_vs_bootstrap.png")
    epsilon_plot(summary, destination)
    representation_plot(runs, destination)
    heatmaps(levels, destination)
    print(f"wrote {tables}", flush=True)
    print(f"wrote figures in {destination}", flush=True)


if __name__ == "__main__":
    main()
