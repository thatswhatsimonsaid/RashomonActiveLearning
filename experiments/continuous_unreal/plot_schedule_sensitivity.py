"""Publication figures for the 40-epoch sensitivity. Values are already aggregated."""

from __future__ import annotations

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
    "masked": "Masked",
    "dense": "Dense",
    "random": "Random",
    "ordinary_bootstrap": "Bootstrap",
    "margin": "Margin",
    "quadratic_eps0.10": "Quadratic-UNREAL",
    "epoch4": "4 epochs",
    "epoch40": "40 epochs",
}
METHOD_COLOR = {
    "random": "#6b6b6b",
    "ordinary_bootstrap": "#1f4e79",
    "margin": "#c47b2b",
    "quadratic_eps0.10": "#2f6b4f",
}
DATASETS = ("kmnist", "cifar10", "imagewoof")
HEADS = ("masked", "dense")
BASELINES = ("random", "ordinary_bootstrap", "margin")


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


def validation_curves(curves: pd.DataFrame, directory: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(9.6, 3.2), sharey=False)
    for axis, dataset in zip(axes, DATASETS):
        block = curves[curves["dataset"] == dataset]
        for replicate, color in ((0, "#1f4e79"), (1, "#c47b2b")):
            one = block[block["replicate"] == replicate].sort_values("epoch")
            axis.plot(one["epoch"], one["validation_accuracy"], color=color, lw=1.2, label=f"Replicate {replicate}")
        for start, end in ((11, 15), (22, 26), (33, 37)):
            axis.axvspan(start - 0.5, end + 0.5, color="#ece7dc", zorder=0)
        for epoch in (10, 21, 32):
            axis.axvline(epoch, color="#333333", lw=0.5, ls=":")
        axis.set_title(DISPLAY[dataset])
        axis.set_xlabel("Epoch")
        axis.set_xlim(-0.5, 39.5)
    axes[0].set_ylabel("ProtoPNet validation accuracy")
    axes[2].legend(frameon=False, fontsize=7)
    figure.suptitle("Shaded bands are last-only epochs. Dotted lines are projections.", fontsize=9)
    figure.tight_layout()
    save(figure, directory, "fig_validation_curves")


def learning_curves(steps: pd.DataFrame, directory: Path) -> None:
    for head in HEADS:
        figure, axes = plt.subplots(1, 3, figsize=(9.6, 3.3), sharex=True)
        for axis, dataset in zip(axes, DATASETS):
            block = steps[(steps["dataset"] == dataset) & (steps["head"] == head)]
            for method in ("random", "ordinary_bootstrap", "margin", "quadratic_eps0.10"):
                for schedule, style in (("epoch4", "--"), ("epoch40", "-")):
                    one = block[(block["method"] == method) & (block["schedule"] == schedule)]
                    mean = one.groupby("labels")["accuracy"].mean()
                    axis.plot(
                        mean.index,
                        mean.values,
                        color=METHOD_COLOR[method],
                        ls=style,
                        lw=1.2,
                        label=f"{DISPLAY[method]}, {DISPLAY[schedule]}",
                    )
            axis.set_title(DISPLAY[dataset])
            axis.set_xlabel("Labels")
        axes[0].set_ylabel("Official-test accuracy")
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=6, bbox_to_anchor=(0.5, -0.08))
        figure.suptitle(f"{DISPLAY[head]} head. Solid is 40 epochs and dashed is the locked 4-epoch control.", fontsize=9)
        figure.tight_layout(rect=(0, 0.08, 1, 0.94))
        save(figure, directory, f"fig_learning_curves_{head}")


def _heatmap(values: np.ndarray, row_labels: list[str], col_labels: list[str], title: str, cbar: str, directory: Path, stem: str) -> None:
    limit = max(float(np.max(np.abs(values))), 1e-6)
    figure, axis = plt.subplots(figsize=(8.2, 3.6))
    image = axis.imshow(values, cmap="RdYlGn", norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit), aspect="auto")
    axis.set_xticks(range(len(col_labels)))
    axis.set_xticklabels(col_labels, fontsize=8)
    axis.set_yticks(range(len(row_labels)))
    axis.set_yticklabels(row_labels)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            axis.text(j, i, f"{values[i, j]:+.2f}", ha="center", va="center", fontsize=7)
    figure.colorbar(image, ax=axis, fraction=0.046, label=cbar)
    axis.set_title(title)
    figure.tight_layout()
    save(figure, directory, stem)


def aulc_heatmaps(summary: pd.DataFrame, directory: Path) -> None:
    rows = [f"{DISPLAY[dataset]}\n{DISPLAY[head]}" for dataset in DATASETS for head in HEADS]
    columns = [DISPLAY[baseline] for baseline in BASELINES]
    values = np.zeros((len(rows), len(columns)))
    levels40 = np.zeros_like(values)
    levels4 = np.zeros_like(values)
    for i, dataset in enumerate(DATASETS):
        for head_index, head in enumerate(HEADS):
            for j, baseline in enumerate(BASELINES):
                block = summary[
                    (summary["dataset"] == dataset)
                    & (summary["head"] == head)
                    & (summary["baseline"] == baseline)
                    & (summary["metric"] == "accuracy")
                ]
                values[i * 2 + head_index, j] = 100.0 * float(block["estimate"].iloc[0])
                levels40[i * 2 + head_index, j] = 100.0 * float(block["gap_epoch40"].iloc[0])
                levels4[i * 2 + head_index, j] = 100.0 * float(block["gap_epoch4"].iloc[0])
    _heatmap(
        values,
        rows,
        columns,
        "Exploratory. (UNREAL − baseline) at 40 epochs minus the same contrast at 4 epochs.",
        "Accuracy AULC, percentage points",
        directory,
        "fig_aulc_schedule_contrast",
    )
    _heatmap(
        levels40,
        rows,
        columns,
        "Exploratory. UNREAL minus the baseline on the 40-epoch representation.",
        "Accuracy AULC, percentage points",
        directory,
        "fig_aulc_epoch40",
    )
    _heatmap(
        levels4,
        rows,
        columns,
        "Locked control. UNREAL minus the baseline on the 4-epoch representation.",
        "Accuracy AULC, percentage points",
        directory,
        "fig_aulc_epoch4",
    )


def representation_quality(quality: pd.DataFrame, directory: Path) -> None:
    metrics = (
        ("filename_validation_accuracy", "Validation accuracy"),
        ("official_test_accuracy", "Official-test accuracy"),
    )
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.3))
    x = np.arange(len(DATASETS))
    width = 0.18
    for axis, (column, title) in zip(axes, metrics):
        for offset, (schedule, color) in enumerate((("epoch4", "#8a8a8a"), ("epoch40", "#1f4e79"))):
            for replicate, hatch in ((0, ""), (1, "//")):
                block = quality[(quality["schedule"] == schedule) & (quality["replicate"] == replicate)]
                ordered = block.set_index("dataset").loc[list(DATASETS), column]
                positions = x + (offset * 2 + replicate - 1.5) * width
                axis.bar(positions, ordered.values, width=width, color=color, hatch=hatch, label=f"{DISPLAY[schedule]}, r{replicate}")
        axis.set_xticks(x)
        axis.set_xticklabels([DISPLAY[name] for name in DATASETS])
        axis.set_ylim(0, 1)
        axis.set_title(title)
    axes[0].set_ylabel("Accuracy")
    axes[1].legend(frameon=False, fontsize=6)
    figure.suptitle("Checkpoint rule uses validation accuracy. Official-test accuracy is recorded afterward.", fontsize=9)
    figure.tight_layout()
    save(figure, directory, "fig_representation_quality")


def diversity_figure(diversity: pd.DataFrame, directory: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(9.6, 3.3), sharey=True)
    budgets = (40, 100, 200)
    x = np.arange(len(budgets))
    for axis, dataset in zip(axes, DATASETS):
        for method, color in (("quadratic_eps0.10", "#2f6b4f"), ("ordinary_bootstrap", "#1f4e79")):
            for head, marker in (("masked", "o"), ("dense", "s")):
                for schedule, style in (("epoch4", "--"), ("epoch40", "-")):
                    block = diversity[
                        (diversity["dataset"] == dataset)
                        & (diversity["method"] == method)
                        & (diversity["head"] == head)
                        & (diversity["schedule"] == schedule)
                    ]
                    mean = [float(block[block["labels"] == budget]["median_pairwise_hamming"].mean()) for budget in budgets]
                    axis.plot(x, mean, color=color, marker=marker, ls=style, lw=1.1, markersize=3.5)
        axis.set_xticks(x)
        axis.set_xticklabels([str(budget) for budget in budgets])
        axis.set_title(DISPLAY[dataset])
        axis.set_xlabel("Labels")
    axes[0].set_ylabel("Median pairwise Hamming distance")
    figure.suptitle("Green is Quadratic-UNREAL and blue is bootstrap. Circles are masked and squares are dense.", fontsize=9)
    figure.tight_layout()
    save(figure, directory, "fig_predictive_diversity")
