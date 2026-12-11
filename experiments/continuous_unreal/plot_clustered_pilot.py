"""Figures for the exploratory masked cluster-weighting pilot."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

DISPLAY = {
    "kmnist": "KMNIST",
    "cifar10": "CIFAR-10",
    "imagewoof": "Imagewoof",
    "quadratic_eps0.10": "Quadratic-UNREAL",
    "ordinary_bootstrap": "Ordinary bootstrap",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save(figure: plt.Figure, directory: Path, stem: str) -> None:
    figure.savefig(directory / f"{stem}.pdf", bbox_inches="tight")
    figure.savefig(directory / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def learning_curves(steps: pd.DataFrame, standard_steps: pd.DataFrame, directory: Path) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(9.4, 5.6), sharex=True)
    for row, method in enumerate(("quadratic_eps0.10", "ordinary_bootstrap")):
        for column, dataset in enumerate(("kmnist", "cifar10", "imagewoof")):
            axis = axes[row, column]
            standard = standard_steps[(standard_steps["dataset"] == dataset) & (standard_steps["method"] == method)]
            standard_mean = standard.groupby("labels")["accuracy"].mean()
            axis.plot(standard_mean.index, standard_mean.values, color="#222222", lw=1.5, label="Standard")
            subset = steps[(steps["dataset"] == dataset) & (steps["method"] == method)]
            for delta, color in ((0.05, "#1f4e79"), (0.10, "#c47b2b")):
                block = subset[np.isclose(subset["delta"], delta)]
                grouped = block.groupby("labels")["accuracy"].mean()
                axis.plot(grouped.index, grouped.values, color=color, lw=1.3, label=f"δ = {delta:.2f}")
            axis.set_title(f"{DISPLAY[dataset]}\n{DISPLAY[method]}")
            if row == 1:
                axis.set_xlabel("Labels")
            if column == 0:
                axis.set_ylabel("Test accuracy")
            if row == 0 and column == 2:
                axis.legend(frameon=False, fontsize=7)
    figure.suptitle("Mean of four exploratory trajectories. The standard curve is the locked arm.", fontsize=10)
    figure.tight_layout()
    save(figure, directory, "fig_learning_curves")


def aulc_heatmap(contrasts: pd.DataFrame, directory: Path) -> None:
    datasets = ["kmnist", "cifar10", "imagewoof"]
    columns = [
        ("quadratic_eps0.10", 0.05),
        ("quadratic_eps0.10", 0.10),
        ("ordinary_bootstrap", 0.05),
        ("ordinary_bootstrap", 0.10),
    ]
    values = np.zeros((len(datasets), len(columns)))
    for i, dataset in enumerate(datasets):
        for j, (method, delta) in enumerate(columns):
            block = contrasts[
                (contrasts["dataset"] == dataset)
                & (contrasts["method"] == method)
                & (np.isclose(contrasts["delta"], delta))
            ]
            values[i, j] = 100.0 * float(block["aulc_minus_standard"].mean())
    limit = max(float(np.max(np.abs(values))), 0.05)
    figure, axis = plt.subplots(figsize=(7.2, 3.2))
    image = axis.imshow(values, cmap="RdYlGn", norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit))
    axis.set_xticks(range(len(columns)))
    axis.set_xticklabels(
        ["UNREAL\nδ = 0.05", "UNREAL\nδ = 0.10", "Bootstrap\nδ = 0.05", "Bootstrap\nδ = 0.10"]
    )
    axis.set_yticks(range(len(datasets)))
    axis.set_yticklabels([DISPLAY[name] for name in datasets])
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            axis.text(j, i, f"{values[i, j]:+.2f}", ha="center", va="center", fontsize=8)
    figure.colorbar(image, ax=axis, fraction=0.046, label="Accuracy AULC minus standard (percentage points)")
    axis.set_title("Exploratory. Green is higher than the paired standard method.")
    figure.tight_layout()
    save(figure, directory, "fig_aulc_difference")


def redundancy_curves(steps: pd.DataFrame, directory: Path) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(9.4, 5.4), sharex=True)
    for column, dataset in enumerate(("kmnist", "cifar10", "imagewoof")):
        for method, style in (("quadratic_eps0.10", "-"), ("ordinary_bootstrap", "--")):
            for delta, color in ((0.05, "#1f4e79"), (0.10, "#c47b2b")):
                block = steps[
                    (steps["dataset"] == dataset) & (steps["method"] == method) & (np.isclose(steps["delta"], delta))
                ]
                clusters = block.groupby("labels")["clusters"].mean()
                variation = block.groupby("labels")["total_variation"].mean()
                axes[0, column].plot(
                    clusters.index,
                    clusters.values,
                    color=color,
                    ls=style,
                    lw=1.2,
                    label=f"{DISPLAY[method].split()[0]} δ={delta:.2f}",
                )
                axes[1, column].plot(variation.index, variation.values, color=color, ls=style, lw=1.2)
        axes[0, column].set_title(DISPLAY[dataset])
        axes[0, column].set_ylim(0, 1040)
        axes[1, column].set_xlabel("Labels")
    axes[0, 0].set_ylabel("Clusters")
    axes[1, 0].set_ylabel("Total variation")
    axes[0, 2].legend(frameon=False, fontsize=6)
    figure.suptitle("Equal cluster weight moves the vote only when cluster sizes are unequal.", fontsize=10)
    figure.tight_layout()
    save(figure, directory, "fig_clusters_and_total_variation")


def divergence_plot(trajectories: pd.DataFrame, directory: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), sharey=True)
    rows = [(dataset, delta) for dataset in ("kmnist", "cifar10", "imagewoof") for delta in (0.05, 0.10)]
    for axis, method in zip(axes, ("quadratic_eps0.10", "ordinary_bootstrap")):
        block = trajectories[trajectories["method"] == method]
        for position, (dataset, delta) in enumerate(rows):
            selected = block[(block["dataset"] == dataset) & (np.isclose(block["delta"], delta))]
            color = "#1f4e79" if delta == 0.05 else "#c47b2b"
            for offset, (_, row) in enumerate(selected.iterrows()):
                value = row["first_acquired_divergence_budget"]
                missing = pd.isna(value)
                axis.scatter(
                    200 if missing else float(value),
                    position + (offset - 1.5) * 0.12,
                    c="#9aa0a6" if missing else color,
                    s=18,
                    zorder=3,
                )
        axis.set_yticks(range(len(rows)))
        axis.set_yticklabels([f"{DISPLAY[dataset]} δ={delta:.2f}" for dataset, delta in rows])
        axis.set_xlabel("First label where the acquired row differs")
        axis.set_title(DISPLAY[method])
        axis.set_xlim(35, 208)
        axis.axvline(200, color="#bbbbbb", lw=0.6)
    figure.suptitle("Four trajectories per row. Gray means the acquired row never differed.", fontsize=10)
    figure.tight_layout()
    save(figure, directory, "fig_first_divergence")


def runtime_plot(trajectories: pd.DataFrame, directory: Path) -> None:
    figure, axis = plt.subplots(figsize=(6.4, 3.4))
    grouped = (
        trajectories.groupby(["method", "delta"])[["seconds", "cluster_seconds", "standard_seconds"]].mean().reset_index()
    )
    labels = [f"{DISPLAY[row.method].split()[0]}\nδ={row.delta:.2f}" for row in grouped.itertuples()]
    x = np.arange(len(grouped))
    axis.bar(x - 0.18, grouped["standard_seconds"] / 60.0, width=0.36, color="#888888", label="Standard arm")
    axis.bar(x + 0.18, grouped["seconds"] / 60.0, width=0.36, color="#1f4e79", label="Clustered arm")
    axis.plot(x + 0.18, grouped["cluster_seconds"] / 60.0, "o", color="#c47b2b", label="Clustering portion")
    axis.set_xticks(x)
    axis.set_xticklabels(labels)
    axis.set_ylabel("Minutes")
    axis.legend(frameon=False, fontsize=7)
    axis.set_title("Mean wall time. Clustering is the marked portion of the clustered arm.")
    figure.tight_layout()
    save(figure, directory, "fig_runtime")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    directory = Path(args.output)
    directory.mkdir(parents=True, exist_ok=True)
    summary = Path(args.summary)
    apply_style()
    steps = pd.read_csv(summary / "steps.csv")
    standard_steps = pd.read_csv(summary / "standard_steps.csv")
    trajectories = pd.read_csv(summary / "trajectories.csv")
    contrasts = pd.read_csv(summary / "replicate_contrasts.csv")
    learning_curves(steps, standard_steps, directory)
    aulc_heatmap(contrasts, directory)
    redundancy_curves(steps, directory)
    divergence_plot(trajectories, directory)
    runtime_plot(trajectories, directory)


if __name__ == "__main__":
    main()
