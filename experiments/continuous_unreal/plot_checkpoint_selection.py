"""Figures for the checkpoint-selection sensitivity. Values are already aggregated."""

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
    "imagewoof": "Imagewoof",
    "masked": "Masked",
    "dense": "Dense",
    "random": "Random",
    "ordinary_bootstrap": "Bootstrap",
    "margin": "Margin",
    "quadratic_eps0.10": "Quadratic-UNREAL",
}
METHOD_COLOR = {
    "random": "#6b6b6b",
    "ordinary_bootstrap": "#1f4e79",
    "margin": "#c47b2b",
    "quadratic_eps0.10": "#2f6b4f",
}
PANELS = (("kmnist", 0), ("imagewoof", 0), ("imagewoof", 1))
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


def learning_curves(curves: pd.DataFrame, directory: Path) -> None:
    for head in HEADS:
        figure, axes = plt.subplots(1, 3, figsize=(9.6, 3.5), sharex=True)
        block = curves[curves["head"] == head]
        for axis, (dataset, replicate) in zip(axes, PANELS):
            one = block[(block["dataset"] == dataset) & (block["replicate"] == replicate)]
            averaged = one.groupby(["method", "labels"], as_index=False)[["accuracy_inherited", "accuracy_selected"]].mean()
            for method, color in METHOD_COLOR.items():
                series = averaged[averaged["method"] == method].sort_values("labels")
                axis.plot(
                    series["labels"],
                    series["accuracy_selected"],
                    color=color,
                    lw=1.3,
                    label=f"{DISPLAY[method]}, highest validation",
                )
                axis.plot(
                    series["labels"],
                    series["accuracy_inherited"],
                    color=color,
                    lw=1.0,
                    ls="--",
                    label=f"{DISPLAY[method]}, PR #41 rule",
                )
            axis.set_title(f"{DISPLAY[dataset]} replicate {replicate}")
            axis.set_xlabel("Labels")
        axes[0].set_ylabel("Official-test accuracy")
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=7)
        figure.suptitle(f"{DISPLAY[head]} head. Solid is the highest-validation checkpoint. Dashed is the PR #41 rule.", fontsize=9)
        figure.tight_layout(rect=(0, 0.16, 1, 0.94))
        save(figure, directory, f"fig_learning_curves_{head}")


def advantage_heatmap(advantages: pd.DataFrame, directory: Path) -> None:
    grouped = (
        advantages.groupby(["dataset", "replicate", "head", "baseline"], as_index=False)["difference"].mean()
    )
    row_keys = [(dataset, replicate, head) for dataset, replicate in PANELS for head in HEADS]
    values = np.full((len(row_keys), len(BASELINES)), np.nan)
    for row_index, (dataset, replicate, head) in enumerate(row_keys):
        for col_index, baseline in enumerate(BASELINES):
            match = grouped[
                (grouped["dataset"] == dataset)
                & (grouped["replicate"] == replicate)
                & (grouped["head"] == head)
                & (grouped["baseline"] == baseline)
            ]
            values[row_index, col_index] = 100.0 * float(match["difference"].iloc[0])
    limit = max(3.0, float(np.nanmax(np.abs(values))))
    figure, axis = plt.subplots(figsize=(8.2, 3.8))
    image = axis.imshow(values, cmap="RdYlGn", norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit), aspect="auto")
    axis.set_xticks(range(len(BASELINES)))
    axis.set_xticklabels([DISPLAY[name] for name in BASELINES], fontsize=8)
    axis.set_yticks(range(len(row_keys)))
    axis.set_yticklabels(
        [f"{DISPLAY[dataset]} r{replicate}\n{DISPLAY[head]}" for dataset, replicate, head in row_keys]
    )
    for row_index in range(values.shape[0]):
        for col_index in range(values.shape[1]):
            number = values[row_index, col_index]
            axis.text(col_index, row_index, f"{number:+.2f}", ha="center", va="center", fontsize=8, color="black")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04).set_label("Change in UNREAL's AULC gap, percentage points")
    axis.set_title("Highest-validation checkpoint minus the PR #41 checkpoint. Exploratory.")
    figure.tight_layout()
    save(figure, directory, "fig_advantage_change")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", required=True)
    args = parser.parse_args()
    directory = Path(args.tables)
    apply_style()
    learning_curves(pd.read_csv(directory / "learning_curves.csv"), directory)
    advantage_heatmap(pd.read_csv(directory / "unreal_advantage_by_seed.csv"), directory)


if __name__ == "__main__":
    main()
