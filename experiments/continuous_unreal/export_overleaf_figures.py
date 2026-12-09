"""Publication figures for the completed nine-dataset replication.

Reads the saved trajectories. It does not train, acquire, or change ε.
Seeds are averaged inside each representation. The four representation
means are then averaged. Ribbons are pointwise 95% Student-t intervals
across those representation means. They are not simultaneous bands over
the label path.
"""

from __future__ import annotations

import argparse
import csv
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy import stats

from experiments.continuous_unreal.replication_plan import (
    AL_SEEDS,
    DATASETS,
    DATA_ROOTS,
    FINAL_LABELS,
    HEADS,
    INITIAL_LABELS,
    METHODS,
    REPLICATES,
    assert_writable,
)
from src.utils.quadratic_acquire import first_crossing, horizon_label, normalized_auc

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
    "quadratic_eps0.05": "Quadratic ε = 0.05",
    "quadratic_eps0.10": "Quadratic ε = 0.10",
    "quadratic_eps0.20": "Quadratic ε = 0.20",
    "quadratic_eps0.50": "Quadratic ε = 0.50",
}
COLOR = {
    "random": "#000000",
    "ordinary_bootstrap": "#0072B2",
    "anchored_bootstrap": "#56B4E9",
    "margin": "#E69F00",
    "leverage": "#009E73",
    "quadratic_eps0.05": "#CC79A7",
    "quadratic_eps0.10": "#D55E00",
    "quadratic_eps0.20": "#882255",
    "quadratic_eps0.50": "#332288",
}
MAIN_METHODS = (
    "random",
    "ordinary_bootstrap",
    "anchored_bootstrap",
    "margin",
    "leverage",
    "quadratic_eps0.10",
)
EPSILON_METHODS = (
    "random",
    "ordinary_bootstrap",
    "quadratic_eps0.05",
    "quadratic_eps0.10",
    "quadratic_eps0.20",
    "quadratic_eps0.50",
)
COMMITTEE_METHODS = (
    "ordinary_bootstrap",
    "anchored_bootstrap",
    "quadratic_eps0.05",
    "quadratic_eps0.10",
    "quadratic_eps0.20",
    "quadratic_eps0.50",
)
RIBBON_METHODS = frozenset({"random", "ordinary_bootstrap", "quadratic_eps0.10"})
SHORT_LABEL = {
    "random": "Random",
    "ordinary_bootstrap": "Bootstrap",
    "anchored_bootstrap": "Anchored",
    "margin": "Margin",
    "leverage": "Leverage",
    "quadratic_eps0.05": "ε = 0.05",
    "quadratic_eps0.10": "ε = 0.10",
    "quadratic_eps0.20": "ε = 0.20",
    "quadratic_eps0.50": "ε = 0.50",
}
LABELS = np.arange(INITIAL_LABELS, FINAL_LABELS + 1)
T_CRIT = float(stats.t.ppf(0.975, REPLICATES - 1))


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


def load_trajectories(root: Path) -> dict:
    base = root / "results/study_vision_continuous/quadratic_replication"
    store = {}
    for dataset in DATASETS:
        for replicate in range(REPLICATES):
            for al_seed in range(AL_SEEDS):
                for head in HEADS:
                    for method in METHODS:
                        path = base / dataset / f"replicate{replicate}" / f"seed{al_seed}_{head}_{method}.json"
                        payload = json.loads(path.read_text())
                        history = payload["history"]
                        labels = [int(row["labels"]) for row in history]
                        if labels != list(LABELS):
                            raise RuntimeError(f"unexpected labels in {path}")
                        disagreement = np.full(LABELS.size, np.nan)
                        for row in history:
                            if "disagreement" in row:
                                disagreement[int(row["labels"]) - INITIAL_LABELS] = float(row["disagreement"])
                        store[(dataset, replicate, al_seed, head, method)] = {
                            "accuracy": np.asarray([float(row["accuracy"]) for row in history], dtype=float),
                            "mse": np.asarray([float(row["mse"]) for row in history], dtype=float),
                            "disagreement": disagreement,
                        }
    return store


def representation_matrix(store: dict, dataset: str, head: str, method: str, key: str) -> np.ndarray:
    rows = []
    for replicate in range(REPLICATES):
        seeds = []
        for al_seed in range(AL_SEEDS):
            series = store[(dataset, replicate, al_seed, head, method)][key]
            if key == "disagreement" and np.isnan(series).all():
                continue
            seeds.append(series)
        if len(seeds) < 3:
            continue
        stacked = np.vstack(seeds)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rows.append(np.nanmean(stacked, axis=0))
    if len(rows) < 2:
        raise RuntimeError(f"too few representations for {dataset} {head} {method} {key}")
    return np.vstack(rows)


def pointwise(reps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(reps, axis=0)
    count = np.sum(np.isfinite(reps), axis=0)
    se = np.full(mean.shape, np.nan)
    lo = np.full(mean.shape, np.nan)
    hi = np.full(mean.shape, np.nan)
    for index in range(mean.size):
        present = reps[:, index]
        present = present[np.isfinite(present)]
        if present.size < 2:
            continue
        deviation = float(present.std(ddof=1) / np.sqrt(present.size))
        critical = float(stats.t.ppf(0.975, present.size - 1))
        se[index] = deviation
        lo[index] = mean[index] - critical * deviation
        hi[index] = mean[index] + critical * deviation
        count[index] = present.size
    return mean, lo, hi, se


def save_both(figure: plt.Figure, directory: Path, stem: str) -> None:
    figure.savefig(directory / f"{stem}.pdf", bbox_inches="tight")
    figure.savefig(directory / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def legend_handles(methods: tuple[str, ...]) -> list[Line2D]:
    return [
        Line2D([0], [0], color=COLOR[method], lw=1.8, label=METHOD_LABEL[method]) for method in methods
    ]


def finish_grid(figure: plt.Figure, methods: tuple[str, ...], title: str) -> None:
    figure.suptitle(title, fontsize=11)
    figure.tight_layout(rect=(0.0, 0.09, 1.0, 0.95))
    figure.legend(
        handles=legend_handles(methods),
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.0),
    )


def trace_grid(
    store: dict,
    directory: Path,
    stem: str,
    head: str,
    methods: tuple[str, ...],
    key: str,
    ylabel: str,
    title: str,
    xmax: int = FINAL_LABELS,
) -> list[dict]:
    figure, axes = plt.subplots(3, 3, figsize=(10.6, 8.4), sharex=True)
    rows = []
    for axis, dataset in zip(axes.ravel(), DATASETS):
        for method in methods:
            reps = representation_matrix(store, dataset, head, method, key)
            mean, lo, hi, se = pointwise(reps)
            finite = np.isfinite(mean) & (LABELS <= xmax)
            if method in RIBBON_METHODS:
                axis.fill_between(LABELS[finite], lo[finite], hi[finite], color=COLOR[method], alpha=0.16, linewidth=0)
            width = 1.8 if method == "quadratic_eps0.10" else 1.05
            axis.plot(LABELS[finite], mean[finite], color=COLOR[method], lw=width)
            for label, value, low, high, deviation in zip(LABELS, mean, lo, hi, se):
                if not np.isfinite(value):
                    continue
                rows.append(
                    {
                        "dataset": dataset,
                        "head": head,
                        "method": method,
                        "metric": key,
                        "labels": int(label),
                        "n_representations": REPLICATES,
                        "mean": float(value),
                        "se": float(deviation) if np.isfinite(deviation) else "",
                        "ci95_low": float(low) if np.isfinite(low) else "",
                        "ci95_high": float(high) if np.isfinite(high) else "",
                        "interval": "pointwise_t_across_representations",
                    }
                )
        axis.set_title(DISPLAY[dataset])
        axis.set_xlim(INITIAL_LABELS, xmax)
        axis.grid(axis="y", color="0.9", lw=0.5)
    for axis in axes[-1, :]:
        axis.set_xlabel("Labeled images")
    for axis in axes[:, 0]:
        axis.set_ylabel(ylabel)
    finish_grid(figure, methods, title)
    save_both(figure, directory, stem)
    return rows


def aulc_table(store: dict) -> list[dict]:
    rows = []
    for dataset in DATASETS:
        for head in HEADS:
            for method in METHODS:
                values = []
                for replicate in range(REPLICATES):
                    seeds = [
                        normalized_auc(
                            store[(dataset, replicate, al_seed, head, method)]["accuracy"],
                            INITIAL_LABELS,
                            FINAL_LABELS,
                        )
                        for al_seed in range(AL_SEEDS)
                    ]
                    values.append(float(np.mean(seeds)))
                reps = np.asarray(values, dtype=float)[:, None]
                mean, lo, hi, se = pointwise(reps)
                rows.append(
                    {
                        "dataset": dataset,
                        "head": head,
                        "method": method,
                        "n_representations": REPLICATES,
                        "aulc": float(mean[0]),
                        "se": float(se[0]),
                        "ci95_low": float(lo[0]),
                        "ci95_high": float(hi[0]),
                        "interval": "pointwise_t_across_representations",
                    }
                )
    return rows


def heatmap(rows: list[dict], directory: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11.6, 5.2))
    image = None
    for axis, head in zip(axes, HEADS):
        matrix = np.asarray(
            [
                [
                    next(
                        row["aulc"]
                        for row in rows
                        if row["dataset"] == dataset and row["head"] == head and row["method"] == method
                    )
                    for method in METHODS
                ]
                for dataset in DATASETS
            ],
            dtype=float,
        )
        image = axis.imshow(matrix, cmap="viridis", aspect="auto", vmin=0.35, vmax=1.0)
        axis.set_xticks(range(len(METHODS)))
        axis.set_xticklabels([SHORT_LABEL[method] for method in METHODS], rotation=40, ha="right")
        axis.set_yticks(range(len(DATASETS)))
        axis.set_yticklabels([DISPLAY[dataset] for dataset in DATASETS])
        midpoint = 0.5 * (0.35 + 1.0)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                color = "white" if matrix[i, j] < midpoint else "black"
                axis.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", color=color, fontsize=6)
        axis.set_title(f"{head.capitalize()} head")
    figure.suptitle("Accuracy AULC, mean of four representation means", fontsize=11)
    figure.tight_layout(rect=(0.0, 0.0, 0.90, 0.95))
    colorbar = figure.add_axes((0.91, 0.18, 0.015, 0.62))
    figure.colorbar(image, cax=colorbar, label="Accuracy AULC")
    save_both(figure, directory, "fig_aulc_heatmap")


def hitting_label(accuracy: np.ndarray, random_accuracy: np.ndarray) -> float:
    start = float(random_accuracy[0])
    end = float(random_accuracy[-1])
    target = start + 0.5 * (end - start) if end > start else end
    return float(horizon_label(first_crossing(accuracy, target)))


def label_tables(store: dict) -> tuple[list[dict], list[dict], list[dict]]:
    hits = []
    attainment_rows = []
    savings_rows = []
    for dataset in DATASETS:
        for head in HEADS:
            for method in MAIN_METHODS:
                rep_hits = []
                rep_attainment = []
                for replicate in range(REPLICATES):
                    seed_hits = []
                    for al_seed in range(AL_SEEDS):
                        accuracy = store[(dataset, replicate, al_seed, head, method)]["accuracy"]
                        random_accuracy = store[(dataset, replicate, al_seed, head, "random")]["accuracy"]
                        seed_hits.append(hitting_label(accuracy, random_accuracy))
                    rep_hits.append(float(np.mean(seed_hits)))
                    reached = np.asarray(seed_hits, dtype=float)[:, None] <= LABELS[None, :]
                    rep_attainment.append(reached.mean(axis=0))
                rep_hits_arr = np.asarray(rep_hits, dtype=float)
                mean, lo, hi, se = pointwise(rep_hits_arr[:, None])
                hits.append(
                    {
                        "dataset": dataset,
                        "head": head,
                        "method": method,
                        "n_representations": REPLICATES,
                        "mean_hitting_label": float(mean[0]),
                        "se": float(se[0]),
                        "ci95_low": float(lo[0]),
                        "ci95_high": float(hi[0]),
                        "interval": "pointwise_t_across_representations",
                        "miss_score": 201,
                    }
                )
                att = np.vstack(rep_attainment)
                att_mean, att_lo, att_hi, att_se = pointwise(att)
                for label, value, low, high, deviation in zip(LABELS, att_mean, att_lo, att_hi, att_se):
                    attainment_rows.append(
                        {
                            "dataset": dataset,
                            "head": head,
                            "method": method,
                            "labels": int(label),
                            "fraction_reached": float(value),
                            "se": float(deviation),
                            "ci95_low": float(low),
                            "ci95_high": float(high),
                            "interval": "pointwise_t_across_representations",
                        }
                    )
            for baseline in ("random", "ordinary_bootstrap", "margin"):
                paired = []
                for replicate in range(REPLICATES):
                    deltas = []
                    for al_seed in range(AL_SEEDS):
                        random_accuracy = store[(dataset, replicate, al_seed, head, "random")]["accuracy"]
                        left = hitting_label(
                            store[(dataset, replicate, al_seed, head, "quadratic_eps0.10")]["accuracy"],
                            random_accuracy,
                        )
                        right = hitting_label(
                            store[(dataset, replicate, al_seed, head, baseline)]["accuracy"],
                            random_accuracy,
                        )
                        deltas.append(right - left)
                    paired.append(float(np.mean(deltas)))
                mean, lo, hi, se = pointwise(np.asarray(paired, dtype=float)[:, None])
                savings_rows.append(
                    {
                        "dataset": dataset,
                        "head": head,
                        "baseline": baseline,
                        "labels_saved": float(mean[0]),
                        "se": float(se[0]),
                        "ci95_low": float(lo[0]),
                        "ci95_high": float(hi[0]),
                        "interval": "pointwise_t_across_representations",
                        "definition": "baseline hitting label minus ε=0.10 hitting label; miss scores 201",
                    }
                )
    return hits, attainment_rows, savings_rows


def attainment_grid(rows: list[dict], directory: Path, head: str) -> None:
    figure, axes = plt.subplots(3, 3, figsize=(10.6, 8.4), sharex=True, sharey=True)
    lookup = {(row["dataset"], row["method"], row["labels"]): row for row in rows if row["head"] == head}
    for axis, dataset in zip(axes.ravel(), DATASETS):
        for method in MAIN_METHODS:
            mean, lo, hi = [], [], []
            for label in LABELS:
                row = lookup[(dataset, method, int(label))]
                mean.append(row["fraction_reached"])
                lo.append(min(1.0, max(0.0, row["ci95_low"])))
                hi.append(min(1.0, max(0.0, row["ci95_high"])))
            if method in RIBBON_METHODS:
                axis.fill_between(LABELS, lo, hi, color=COLOR[method], alpha=0.16, linewidth=0)
            width = 1.8 if method == "quadratic_eps0.10" else 1.05
            axis.plot(LABELS, mean, color=COLOR[method], lw=width)
        axis.set_title(DISPLAY[dataset])
        axis.set_xlim(INITIAL_LABELS, FINAL_LABELS)
        axis.set_ylim(-0.02, 1.02)
        axis.grid(axis="y", color="0.9", lw=0.5)
    for axis in axes[-1, :]:
        axis.set_xlabel("Labeled images")
    for axis in axes[:, 0]:
        axis.set_ylabel("Fraction of seeds at target")
    finish_grid(
        figure,
        MAIN_METHODS,
        f"{head.capitalize()} head: half-rise target. A miss stays unattained at 200.",
    )
    save_both(figure, directory, f"fig_label_efficiency_{head}")


def savings_plot(rows: list[dict], directory: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 5.2), sharex=True)
    for axis, head in zip(axes, HEADS):
        selected = [row for row in rows if row["head"] == head and row["baseline"] == "random"]
        y = np.arange(len(selected))[::-1]
        means = [row["labels_saved"] for row in selected]
        lo = [row["ci95_low"] for row in selected]
        hi = [row["ci95_high"] for row in selected]
        left = np.asarray(means) - np.asarray(lo)
        right = np.asarray(hi) - np.asarray(means)
        axis.errorbar(means, y, xerr=[left, right], fmt="o", color="#D55E00", ecolor="#666666", capsize=2, markersize=4)
        axis.axvline(0, color="0.55", lw=0.7)
        axis.set_yticks(y)
        axis.set_yticklabels([DISPLAY[row["dataset"]] for row in selected])
        axis.set_xlabel("Labels saved versus random")
        axis.set_title(f"{head.capitalize()} head")
        axis.grid(axis="x", color="0.92", lw=0.5)
    figure.suptitle("ε = 0.10 reaches the half-rise target sooner when the value is positive", fontsize=11)
    figure.tight_layout()
    save_both(figure, directory, "fig_label_savings")


def example_images(root: Path, directory: Path, notes: list[str]) -> None:
    try:
        from experiments.continuous_unreal.train_replication import eval_transform, open_split
    except Exception as exc:
        notes.append(f"Example images were not exported: {exc}")
        return
    figure, axes = plt.subplots(len(DATASETS), 10, figsize=(10.2, 9.2))
    for row, dataset in enumerate(DATASETS):
        data_dir = root / DATA_ROOTS[dataset]
        try:
            split = open_split(dataset, str(data_dir), "test", eval_transform(56))
            targets = np.asarray(split.targets if hasattr(split, "targets") else split.labels)
            chosen = []
            for class_index in range(10):
                matches = np.flatnonzero(targets == class_index)
                if matches.size == 0:
                    raise RuntimeError(f"class {class_index} missing")
                image, _label = split[int(matches[0])]
                chosen.append(image.detach().cpu().numpy().transpose(1, 2, 0))
        except Exception as exc:
            notes.append(f"{dataset} example images unavailable: {exc}")
            for column in range(10):
                axes[row, column].axis("off")
            continue
        for column, image in enumerate(chosen):
            axis = axes[row, column]
            axis.imshow(np.clip(image, 0, 1), cmap="gray" if image.shape[-1] == 1 else None)
            axis.set_xticks([])
            axis.set_yticks([])
            if column == 0:
                axis.set_ylabel(DISPLAY[dataset], rotation=0, ha="right", va="center", labelpad=28)
            for spine in axis.spines.values():
                spine.set_visible(False)
    figure.suptitle("One official-test image per class, resized to the 56×56 model input. These are not prototypes.", fontsize=10)
    figure.tight_layout()
    save_both(figure, directory, "fig_example_images")
    notes.append(
        "Learned prototype patches were not saved. Each replicate directory contains the VanillaProtoPNet checkpoint and split.json, and no prototype-img files."
    )


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    seen = set()
    unique = []
    for row in rows:
        key = tuple(row.get(name) for name in ("dataset", "head", "method", "metric", "labels", "baseline"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(unique[0].keys()))
        writer.writeheader()
        writer.writerows(unique)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--output",
        default="results/study_vision_continuous/quadratic_replication/overleaf_export",
    )
    args = parser.parse_args()
    root = Path(args.root)
    directory = root / args.output
    assert_writable(str(directory / "fig_accuracy_masked.pdf"))
    directory.mkdir(parents=True, exist_ok=True)
    apply_style()
    notes = [
        "Ribbons and interval columns are pointwise 95% Student-t intervals across the four representation means (df = 3, critical value {:.3f}).".format(T_CRIT),
        "A simultaneous confidence band over labels 40–200 was not computed. With four representations, a Bonferroni correction over 161 budgets is not informative, and the locked estimand is the scalar AULC.",
        "Aggregation averages the five active-learning seeds inside a representation, then averages the four representations.",
        "Disagreement is the mean pairwise vote disagreement of the committee. It is recorded at labels 40 through 199 for ordinary bootstrap, anchored bootstrap, and the four quadratic tolerances. It is absent at label 200. Random, margin, and ridge leverage have no committee, so they have no disagreement curve.",
        "Drawn ribbons cover random, ordinary bootstrap, and Quadratic ε = 0.10. The other methods are means only, so six overlapping bands do not hide the traces. Every method still has its interval in the CSV.",
        "Attainment ribbons drawn on the figure are truncated to [0, 1]. label_attainment.csv keeps the untruncated pointwise interval.",
    ]
    store = load_trajectories(root)
    curve_rows = []
    curve_rows.extend(
        trace_grid(
            store,
            directory,
            "fig_accuracy_masked",
            "masked",
            MAIN_METHODS,
            "accuracy",
            "Test accuracy",
            "Masked test accuracy. Ribbons: pointwise 95% intervals, not a simultaneous band.",
        )
    )
    curve_rows.extend(
        trace_grid(
            store,
            directory,
            "fig_accuracy_dense",
            "dense",
            MAIN_METHODS,
            "accuracy",
            "Test accuracy",
            "Dense test accuracy. Ribbons: pointwise 95% intervals, not a simultaneous band.",
        )
    )
    curve_rows.extend(
        trace_grid(
            store,
            directory,
            "fig_epsilon_masked",
            "masked",
            EPSILON_METHODS,
            "accuracy",
            "Test accuracy",
            "Masked epsilon sweep, with random and ordinary bootstrap. ε = 0.10 is not selected from this plot.",
        )
    )
    curve_rows.extend(
        trace_grid(
            store,
            directory,
            "fig_epsilon_dense",
            "dense",
            EPSILON_METHODS,
            "accuracy",
            "Test accuracy",
            "Dense epsilon sweep, with random and ordinary bootstrap. ε = 0.10 is not selected from this plot.",
        )
    )
    curve_rows.extend(
        trace_grid(
            store,
            directory,
            "fig_mse_masked",
            "masked",
            MAIN_METHODS,
            "mse",
            "Test squared error",
            "Masked head, mean squared score error. Pointwise intervals across representations.",
        )
    )
    curve_rows.extend(
        trace_grid(
            store,
            directory,
            "fig_mse_dense",
            "dense",
            MAIN_METHODS,
            "mse",
            "Test squared error",
            "Dense head, mean squared score error. Pointwise intervals across representations.",
        )
    )
    curve_rows.extend(
        trace_grid(
            store,
            directory,
            "fig_disagreement_masked",
            "masked",
            COMMITTEE_METHODS,
            "disagreement",
            "Mean pairwise disagreement",
            "Masked committees through label 199. Random, margin, and leverage have no committee.",
            xmax=199,
        )
    )
    curve_rows.extend(
        trace_grid(
            store,
            directory,
            "fig_disagreement_dense",
            "dense",
            COMMITTEE_METHODS,
            "disagreement",
            "Mean pairwise disagreement",
            "Dense committees through label 199. Random, margin, and leverage have no committee.",
            xmax=199,
        )
    )
    aulc_rows = aulc_table(store)
    heatmap(aulc_rows, directory)
    hits, attainment, savings = label_tables(store)
    attainment_grid(attainment, directory, "masked")
    attainment_grid(attainment, directory, "dense")
    savings_plot(savings, directory)
    example_images(root, directory, notes)
    write_csv(directory / "curves.csv", curve_rows)
    write_csv(directory / "aulc.csv", aulc_rows)
    write_csv(directory / "label_hitting.csv", hits)
    write_csv(directory / "label_attainment.csv", attainment)
    write_csv(directory / "label_savings.csv", savings)
    (directory / "NOTES.txt").write_text("\n".join(f"- {note}" for note in notes) + "\n")
    print(f"wrote {directory}", flush=True)


if __name__ == "__main__":
    main()
