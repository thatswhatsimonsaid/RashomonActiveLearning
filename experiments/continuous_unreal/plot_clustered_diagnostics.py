"""Figures for the predictive-redundancy diagnostics. Reads summary.csv only."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DISPLAY = {
    "cifar10": "CIFAR-10",
    "kmnist": "KMNIST",
    "imagewoof": "Imagewoof",
    "ordinary_bootstrap": "Ordinary bootstrap",
    "anchored_bootstrap": "Anchored bootstrap",
    "quadratic_eps0.05": "ε = 0.05",
    "quadratic_eps0.10": "ε = 0.10",
    "quadratic_eps0.20": "ε = 0.20",
    "quadratic_eps0.50": "ε = 0.50",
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


def historical(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[(frame["sample"] == "historical") & (frame["reference"] == "full_pool")].copy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    frame = pd.read_csv(args.summary)
    directory = Path(args.output)
    directory.mkdir(parents=True, exist_ok=True)
    apply_style()
    base = historical(frame)
    at_40 = base[base["budget"] == 40]
    unique_rows = at_40[at_40["delta"] == 0.0]

    methods = list(dict.fromkeys(unique_rows["method"]))
    datasets = list(dict.fromkeys(unique_rows["dataset"]))
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
    for axis, head in zip(axes, ("masked", "dense")):
        subset = unique_rows[unique_rows["head"] == head]
        width = 0.25
        for index, dataset in enumerate(datasets):
            values = [
                float(subset[(subset["dataset"] == dataset) & (subset["method"] == method)]["unique_ratio"].iloc[0])
                if not subset[(subset["dataset"] == dataset) & (subset["method"] == method)].empty
                else np.nan
                for method in methods
            ]
            axis.bar(np.arange(len(methods)) + (index - 1) * width, values, width=width, label=DISPLAY.get(dataset, dataset))
        axis.set_xticks(np.arange(len(methods)))
        axis.set_xticklabels([DISPLAY.get(method, method) for method in methods], rotation=30, ha="right")
        axis.set_ylim(0, 1.05)
        axis.set_title(f"{head.capitalize()} head, 40 labels")
        axis.set_ylabel("Unique signatures / members")
    axes[0].legend(frameon=False, fontsize=7)
    figure.suptitle("Exact predictive redundancy at the first historical committee", fontsize=11)
    figure.tight_layout()
    save(figure, directory, "fig_unique_ratio_n40")

    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
    for axis, head in zip(axes, ("masked", "dense")):
        subset = at_40[(at_40["head"] == head) & (at_40["method"] == "quadratic_eps0.10")]
        for dataset in datasets:
            rows = subset[subset["dataset"] == dataset].sort_values("delta")
            if rows.empty:
                continue
            axis.plot(rows["delta"], rows["clusters"] / rows["members"], marker="o", label=DISPLAY.get(dataset, dataset))
        axis.set_xlabel("δ")
        axis.set_title(f"{head.capitalize()} ε = 0.10")
        axis.set_ylabel("Clusters / members")
    axes[0].legend(frameon=False, fontsize=7)
    figure.suptitle("Complete-linkage clusters on the full pool", fontsize=11)
    figure.tight_layout()
    save(figure, directory, "fig_clusters_versus_delta")

    budgets = base[(base["head"] == "masked") & (base["delta"] == 0.0)]
    figure, axes = plt.subplots(1, 3, figsize=(9.4, 3.3), sharey=True)
    for axis, dataset in zip(axes, datasets):
        subset = budgets[budgets["dataset"] == dataset]
        for method in ("ordinary_bootstrap", "anchored_bootstrap", "quadratic_eps0.10"):
            rows = subset[subset["method"] == method].sort_values("budget")
            if rows.empty:
                continue
            axis.plot(rows["budget"], rows["unique_ratio"], marker="o", label=DISPLAY.get(method, method))
        axis.set_title(DISPLAY.get(dataset, dataset))
        axis.set_xlabel("Labeled images")
        axis.set_ylim(0, 1.05)
    axes[0].set_ylabel("Unique signatures / members")
    figure.legend(handles=axes[0].get_legend_handles_labels()[0], labels=axes[0].get_legend_handles_labels()[1], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    figure.suptitle("Masked historical committees. The three methods coincide at 1.", fontsize=11)
    figure.tight_layout(rect=(0, 0.08, 1, 0.94))
    save(figure, directory, "fig_unique_ratio_versus_budget")

    changed = at_40[at_40["delta"] > 0]
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
    for axis, head in zip(axes, ("masked", "dense")):
        subset = changed[(changed["head"] == head) & (changed["method"] == "quadratic_eps0.10")]
        for dataset in datasets:
            rows = subset[subset["dataset"] == dataset].sort_values("delta")
            if rows.empty:
                continue
            axis.plot(rows["delta"], rows["mean_absolute_entropy_change"], marker="o", label=DISPLAY.get(dataset, dataset))
        axis.set_xlabel("δ")
        axis.set_title(f"{head.capitalize()} ε = 0.10")
        axis.set_ylabel("Mean |entropy change| (nats)")
    axes[0].legend(frameon=False, fontsize=7)
    figure.suptitle("Cluster weighting versus uniform member weighting, same committee", fontsize=11)
    figure.tight_layout()
    save(figure, directory, "fig_entropy_change")

    rank = at_40[at_40["method"].isin(["quadratic_eps0.10", "ordinary_bootstrap"])]
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
    for axis, head in zip(axes, ("masked", "dense")):
        subset = rank[rank["head"] == head]
        for dataset in datasets:
            rows = subset[(subset["dataset"] == dataset) & (subset["method"] == "quadratic_eps0.10")].sort_values("delta")
            if rows.empty:
                continue
            axis.plot(rows["delta"], rows["spearman"], marker="o", label=DISPLAY.get(dataset, dataset))
        axis.set_xlabel("δ")
        axis.set_ylim(0.75, 1.01)
        axis.set_title(f"{head.capitalize()} ε = 0.10")
        axis.set_ylabel("Spearman correlation with uniform weights")
    axes[0].legend(frameon=False, fontsize=7)
    figure.suptitle("Acquisition-score rank correlation, same committee, 40 labels", fontsize=11)
    figure.tight_layout()
    save(figure, directory, "fig_rank_correlation")

    hamming = unique_rows.copy()
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
    for axis, head in zip(axes, ("masked", "dense")):
        subset = hamming[hamming["head"] == head]
        width = 0.25
        for index, dataset in enumerate(datasets):
            values = []
            for method in methods:
                rows = subset[(subset["dataset"] == dataset) & (subset["method"] == method)]
                values.append(float(rows["hamming_p50"].iloc[0]) if not rows.empty else np.nan)
            axis.bar(np.arange(len(methods)) + (index - 1) * width, values, width=width, label=DISPLAY.get(dataset, dataset))
        axis.set_xticks(np.arange(len(methods)))
        axis.set_xticklabels([DISPLAY.get(method, method) for method in methods], rotation=30, ha="right")
        axis.set_title(f"{head.capitalize()} head")
        axis.set_ylabel("Median pairwise Hamming distance")
    axes[0].legend(frameon=False, fontsize=7)
    figure.suptitle("Predictive distance inside the historical committee at 40 labels", fontsize=11)
    figure.tight_layout()
    save(figure, directory, "fig_hamming_median")

    sizes = frame[(frame["sample"].astype(str).str.startswith("size")) & (frame["delta"] == 0.0) & (frame["reference"] == "full_pool")]
    if not sizes.empty:
        figure, axis = plt.subplots(figsize=(5.2, 3.3))
        for head in ("masked", "dense"):
            rows = sizes[sizes["head"] == head].sort_values("members")
            if rows.empty:
                continue
            axis.plot(rows["members"], rows["unique_ratio"], marker="o", label=f"{head.capitalize()} head")
        axis.set_xlabel("Committee members")
        axis.set_ylabel("Unique signatures / members")
        axis.set_ylim(0, 1.05)
        axis.legend(frameon=False)
        axis.set_title("CIFAR-10, ε = 0.10, 40 labels, new diagnostic draws")
        figure.tight_layout()
        save(figure, directory, "fig_committee_size")
    print(f"wrote figures to {directory}", flush=True)


if __name__ == "__main__":
    main()
