"""Assemble manuscript figures from completed results. This script does not train or acquire."""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
OVERLEAF = REPO / "experiments/continuous_unreal/overleaf_export"
SCHEDULE = REPO / "experiments/continuous_unreal/schedule_sensitivity_output"
CHECKPOINT = REPO / "experiments/continuous_unreal/checkpoint_selection_output"
CLUSTERED = REPO / "experiments/continuous_unreal/clustered_pilot_output/figures"
DIAGNOSTICS = REPO / "experiments/continuous_unreal/clustered_diagnostics/figures"
MAIN = ROOT / "figures/main"
SUPP = ROOT / "figures/supplement"
DATA = ROOT / "data"

COLOR = {
    "random": "#000000",
    "ordinary_bootstrap": "#0072B2",
    "margin": "#E69F00",
    "quadratic_eps0.10": "#D55E00",
}
LABEL = {
    "random": "Random",
    "ordinary_bootstrap": "Ordinary bootstrap",
    "margin": "Margin",
    "quadratic_eps0.10": "Quadratic ε = 0.10",
    "kmnist": "KMNIST",
    "cifar10": "CIFAR-10",
    "imagewoof": "Imagewoof",
    "masked": "Masked",
    "dense": "Dense",
}
METHOD_ORDER = ("random", "ordinary_bootstrap", "margin", "quadratic_eps0.10")


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "axes.linewidth": 0.6,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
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


def copy_pair(source: Path, destination: Path, stem: str) -> None:
    for suffix in (".pdf", ".png"):
        src = source / f"{stem}{suffix}"
        if not src.is_file():
            raise FileNotFoundError(src)
        shutil.copy2(src, destination / f"{stem}{suffix}")


def primary_gap() -> None:
    table = pd.read_csv(OVERLEAF / "aulc.csv")
    baselines = ("random", "ordinary_bootstrap", "anchored_bootstrap", "margin", "leverage")
    baseline_label = {
        "random": "Random",
        "ordinary_bootstrap": "Bootstrap",
        "anchored_bootstrap": "Anchored",
        "margin": "Margin",
        "leverage": "Leverage",
    }
    datasets = (
        "cifar10",
        "stl10",
        "svhn",
        "fashion_mnist",
        "imagenette",
        "mnist",
        "kmnist",
        "usps",
        "imagewoof",
    )
    display = {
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
    rows = []
    for head in ("masked", "dense"):
        for dataset in datasets:
            block = table[(table["dataset"] == dataset) & (table["head"] == head)]
            primary = float(block.loc[block["method"] == "quadratic_eps0.10", "aulc"].iloc[0])
            for baseline in baselines:
                other = float(block.loc[block["method"] == baseline, "aulc"].iloc[0])
                rows.append(
                    {
                        "dataset": dataset,
                        "head": head,
                        "baseline": baseline,
                        "aulc_unreal": primary,
                        "aulc_baseline": other,
                        "difference_of_means": primary - other,
                    }
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(DATA / "primary_aulc_gap_of_means.csv", index=False)
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 4.6))
    shared = 100.0 * float(frame["difference_of_means"].abs().max())
    shared = max(shared, 1.0)
    for axis, head in zip(axes, ("masked", "dense")):
        values = np.zeros((len(datasets), len(baselines)))
        subset = frame[frame["head"] == head]
        for i, dataset in enumerate(datasets):
            for j, baseline in enumerate(baselines):
                values[i, j] = 100.0 * float(
                    subset.loc[(subset["dataset"] == dataset) & (subset["baseline"] == baseline), "difference_of_means"].iloc[0]
                )
        image = axis.imshow(values, cmap="RdYlGn", norm=TwoSlopeNorm(vmin=-shared, vcenter=0.0, vmax=shared), aspect="auto")
        axis.set_xticks(range(len(baselines)))
        axis.set_xticklabels([baseline_label[name] for name in baselines], fontsize=7, rotation=20, ha="right")
        axis.set_yticks(range(len(datasets)))
        axis.set_yticklabels([display[name] for name in datasets])
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                axis.text(j, i, f"{values[i, j]:+.2f}", ha="center", va="center", fontsize=6)
        axis.set_title("Masked head" if head == "masked" else "Dense head")
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04).set_label("Percentage points")
    figure.suptitle("Descriptive. Difference of mean accuracy AULCs: ε = 0.10 minus the column.", fontsize=9)
    figure.tight_layout()
    save(figure, MAIN, "fig_aulc_gap")


def main() -> None:
    apply_style()
    for directory in (MAIN, SUPP, DATA):
        directory.mkdir(parents=True, exist_ok=True)
    for stem in (
        "fig_accuracy_masked",
        "fig_accuracy_dense",
        "fig_epsilon_masked",
        "fig_epsilon_dense",
        "fig_aulc_heatmap",
        "fig_label_efficiency_masked",
        "fig_label_efficiency_dense",
        "fig_label_savings",
        "fig_disagreement_masked",
        "fig_disagreement_dense",
    ):
        copy_pair(OVERLEAF, MAIN, stem)
    for stem in ("fig_mse_masked", "fig_mse_dense", "fig_example_images"):
        copy_pair(OVERLEAF, SUPP, stem)
    for stem in (
        "fig_aulc_difference",
        "fig_learning_curves",
        "fig_clusters_and_total_variation",
        "fig_first_divergence",
        "fig_runtime",
    ):
        copy_pair(CLUSTERED, SUPP, stem)
        for suffix in (".pdf", ".png"):
            (SUPP / f"{stem}{suffix}").rename(SUPP / f"clustered_{stem}{suffix}")
    for stem in ("fig_hamming_median", "fig_clusters_versus_delta", "fig_entropy_change"):
        copy_pair(DIAGNOSTICS, SUPP, stem)
        for suffix in (".pdf", ".png"):
            (SUPP / f"{stem}{suffix}").rename(SUPP / f"diagnostic_{stem}{suffix}")
    for stem in (
        "fig_validation_curves",
        "fig_aulc_schedule_contrast",
        "fig_predictive_diversity",
        "fig_representation_quality",
        "fig_aulc_epoch40",
        "fig_aulc_epoch4",
    ):
        copy_pair(SCHEDULE, SUPP, stem)
        for suffix in (".pdf", ".png"):
            (SUPP / f"{stem}{suffix}").rename(SUPP / f"schedule_{stem}{suffix}")
    copy_pair(CHECKPOINT, SUPP, "fig_advantage_change")
    for suffix in (".pdf", ".png"):
        (SUPP / f"fig_advantage_change{suffix}").rename(SUPP / f"checkpoint_fig_advantage_change{suffix}")
    primary_gap()
    schedule_curves()
    checkpoint_curves()
    for name in (
        "aulc.csv",
        "label_savings.csv",
        "label_hitting.csv",
        "label_attainment.csv",
        "curves.csv",
    ):
        shutil.copy2(OVERLEAF / name, DATA / name)
    for name in (
        "contrast_summary.csv",
        "contrast_by_seed.csv",
        "validation_curves.csv",
        "representation_quality.csv",
        "diversity.csv",
        "initial_head.csv",
        "half_rise_by_seed.csv",
        "learning_curves.csv",
        "geometry.csv",
    ):
        shutil.copy2(SCHEDULE / name, DATA / f"schedule_{name}")
    for name in (
        "unreal_advantage_by_seed.csv",
        "representation_quality.csv",
        "hamming.csv",
        "initial_head.csv",
        "aulc_by_seed.csv",
        "learning_curves.csv",
    ):
        shutil.copy2(CHECKPOINT / name, DATA / f"checkpoint_{name}")
    shutil.copy2(
        REPO / "experiments/continuous_unreal/clustered_pilot_output/replicate_contrasts.csv",
        DATA / "clustered_replicate_contrasts.csv",
    )
    print("manuscript figures assembled")


def schedule_curves() -> None:
    frame = pd.read_csv(SCHEDULE / "learning_curves.csv")
    for head in ("masked", "dense"):
        figure, axes = plt.subplots(1, 3, figsize=(9.6, 3.5), sharex=True)
        block = frame[frame["head"] == head]
        for axis, dataset in zip(axes, ("kmnist", "cifar10", "imagewoof")):
            one = block[block["dataset"] == dataset]
            averaged = one.groupby(["method", "schedule", "labels"], as_index=False)["accuracy"].mean()
            for method in METHOD_ORDER:
                for schedule, style, suffix in (("epoch40", "-", "40 epochs"), ("epoch4", "--", "4 epochs")):
                    series = averaged[(averaged["method"] == method) & (averaged["schedule"] == schedule)].sort_values("labels")
                    axis.plot(
                        series["labels"],
                        series["accuracy"],
                        color=COLOR[method],
                        ls=style,
                        lw=1.15,
                        label=f"{LABEL[method]}, {suffix}",
                    )
            axis.set_title(LABEL[dataset])
            axis.set_xlabel("Labels")
        axes[0].set_ylabel("Official-test accuracy")
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=6.5)
        figure.suptitle(
            f"{LABEL[head]} head. Solid is 40 epochs. Dashed is the locked 4-epoch control.",
            fontsize=9,
        )
        figure.tight_layout(rect=(0, 0.16, 1, 0.93))
        save(figure, SUPP, f"schedule_fig_learning_curves_{head}")


def checkpoint_curves() -> None:
    frame = pd.read_csv(CHECKPOINT / "learning_curves.csv")
    panels = (("kmnist", 0), ("imagewoof", 0), ("imagewoof", 1))
    for head in ("masked", "dense"):
        figure, axes = plt.subplots(1, 3, figsize=(9.6, 3.5), sharex=True)
        block = frame[frame["head"] == head]
        for axis, (dataset, replicate) in zip(axes, panels):
            one = block[(block["dataset"] == dataset) & (block["replicate"] == replicate)]
            averaged = one.groupby(["method", "labels"], as_index=False)[["accuracy_inherited", "accuracy_selected"]].mean()
            for method in METHOD_ORDER:
                series = averaged[averaged["method"] == method].sort_values("labels")
                axis.plot(series["labels"], series["accuracy_selected"], color=COLOR[method], lw=1.2, label=f"{LABEL[method]}, highest validation")
                axis.plot(series["labels"], series["accuracy_inherited"], color=COLOR[method], lw=1.0, ls="--", label=f"{LABEL[method]}, last-only rule")
            axis.set_title(f"{LABEL[dataset]} replicate {replicate}")
            axis.set_xlabel("Labels")
        axes[0].set_ylabel("Official-test accuracy")
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=6.5)
        figure.suptitle(
            f"{LABEL[head]} head. Solid is the highest-validation checkpoint. Dashed is the last-only rule.",
            fontsize=9,
        )
        figure.tight_layout(rect=(0, 0.16, 1, 0.93))
        save(figure, SUPP, f"checkpoint_fig_learning_curves_{head}")


if __name__ == "__main__":
    main()
