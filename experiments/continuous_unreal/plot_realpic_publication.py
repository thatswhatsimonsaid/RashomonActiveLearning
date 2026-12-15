"""Publication figures for the finished REALPIC expansion.

The prespecified contrast tables are read and drawn. They are not recomputed
into a new Holm family. Paired curves and window summaries that the protocol
did not test are written beside them and labeled exploratory.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from scipy import stats

from experiments.continuous_unreal.realpic_expansion_plan import (
    HEADS,
    METHOD_LABELS,
    PRIMARY_METHOD,
    committee_size,
)

# The same two-replicate rule and the same Satterthwaite interval as the
# prespecified summary. Copied here so a figure rebuild does not import the
# training stack.
MIN_REPLICATES_PER_DATASET = 2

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
COLORS = {
    "quadratic_eps0.10": "#D55E00",
    "quadratic_eps0.05": "#E69F00",
    "quadratic_eps0.20": "#CC79A7",
    "quadratic_eps0.50": "#999999",
    "random": "#000000",
    "ordinary_bootstrap": "#0072B2",
    "anchored_bootstrap": "#56B4E9",
    "margin": "#009E73",
    "leverage": "#332288",
    "gaussian_qbc": "#44AA99",
    "gaussian_head_bald": "#882255",
    "rashomon_bald": "#CC6677",
    "breal": "#117733",
    "coreset": "#88CCEE",
}
HEAD_DIMENSION = {"masked": 160, "dense": 1600}
PRINCIPAL = (
    "random",
    "ordinary_bootstrap",
    "anchored_bootstrap",
    "margin",
    "leverage",
    "gaussian_qbc",
    "gaussian_head_bald",
    "rashomon_bald",
    "breal",
    "coreset",
)
EPSILONS = ("quadratic_eps0.05", "quadratic_eps0.10", "quadratic_eps0.20", "quadratic_eps0.50")
INTERACTION = (
    ("uniform", "vote entropy", "quadratic_eps0.10"),
    ("gaussian", "vote entropy", "gaussian_qbc"),
    ("uniform", "BALD", "rashomon_bald"),
    ("gaussian", "BALD", "gaussian_head_bald"),
)


def _t_test(values) -> dict:
    array = np.asarray(list(values), dtype=float)
    count = int(array.size)
    mean = float(array.mean()) if count else float("nan")
    if count < 2:
        return {
            "mean": mean,
            "n": count,
            "variance": None,
            "se": None,
            "df": None,
            "ci95_low": None,
            "ci95_high": None,
            "p_value": None,
        }
    variance = float(array.var(ddof=1))
    se = math.sqrt(variance / count)
    df = count - 1
    if se == 0.0:
        p_value = 0.0 if mean != 0.0 else 1.0
        half = 0.0
    else:
        statistic = mean / se
        p_value = float(2 * stats.t.sf(abs(statistic), df))
        half = float(stats.t.ppf(0.975, df)) * se
    return {
        "mean": mean,
        "n": count,
        "variance": variance,
        "se": se,
        "df": df,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
        "p_value": p_value,
    }


def dataset_from_replicates(replicate_means) -> dict:
    summary = _t_test(replicate_means)
    summary["included"] = summary["n"] >= MIN_REPLICATES_PER_DATASET and summary["variance"] is not None
    return summary


def combine_datasets(rows) -> dict:
    means = [float(row["mean"]) for row in rows]
    variances = []
    for row in rows:
        count = int(row["n"])
        if count < MIN_REPLICATES_PER_DATASET:
            raise ValueError("a dataset entered the equal-weight mean with fewer than two replicates")
        variances.append(float(row["variance"]) / count)
    dataset_count = len(rows)
    mean = float(sum(means) / dataset_count)
    var_mean = float(sum(variances) / (dataset_count ** 2))
    se = math.sqrt(var_mean)
    denominator = sum((variance ** 2) / (int(row["n"]) - 1) for variance, row in zip(variances, rows))
    if se == 0.0 or denominator == 0.0:
        p_value = 0.0 if mean != 0.0 else 1.0
        df = None
        half = 0.0
    else:
        df = float((sum(variances) ** 2) / denominator)
        statistic = mean / se
        p_value = float(2 * stats.t.sf(abs(statistic), df))
        half = float(stats.t.ppf(0.975, df)) * se
    return {
        "datasets": dataset_count,
        "mean": mean,
        "se": se,
        "df": df,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
        "p_value": p_value,
        "included": True,
    }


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


def save_figure(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(figure)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def t_band(replicate_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Student-t 95% band across representation means. ``replicate_rows`` is (replicates, ...)."""
    from scipy import stats

    count = int(replicate_rows.shape[0])
    mean = np.nanmean(replicate_rows, axis=0)
    if count < 2:
        return mean, mean, mean
    deviation = np.nanstd(replicate_rows, axis=0, ddof=1)
    half = float(stats.t.ppf(0.975, count - 1)) * deviation / np.sqrt(count)
    return mean, mean - half, mean + half


def nested_mean(replicate_matrix: np.ndarray) -> dict:
    """Equal-weight Satterthwaite summary. Rows are datasets, columns are representation means."""
    rows = []
    for dataset_row in replicate_matrix:
        present = dataset_row[np.isfinite(dataset_row)]
        summary = dataset_from_replicates(present)
        if not summary["included"]:
            raise RuntimeError("a dataset has fewer than two representation means")
        rows.append(summary)
    return combine_datasets(rows)


class Cache:
    def __init__(self, path: Path):
        store = np.load(path, allow_pickle=False)
        self.datasets = [str(item) for item in store["datasets"]]
        self.heads = [str(item) for item in store["heads"]]
        self.methods = [str(item) for item in store["methods"]]
        self.windows = [str(item) for item in store["windows"]]
        self.milestones = [float(item) for item in store["milestones"]]
        self.diversity_labels = [int(item) for item in store["diversity_labels"]]
        self.labels = store["labels"].astype(int)
        self.curves = {key: store[f"curve_{key}"] for key in (
            "accuracy",
            "mse",
            "reference_agreement",
            "log_volume_change",
            "disagreement",
            "fit_seconds",
            "committee_seconds",
            "score_seconds",
            "evaluate_seconds",
        )}
        self.accuracy_area = store["accuracy_area"]
        self.squared_area = store["squared_area"]
        self.hits = store["hits"]
        self.random_flat = store["random_flat"]
        self.diversity = store["diversity"]
        self.component_sums = store["component_sums"]
        self.outside = store["outside"]
        self.primary = self.methods.index(PRIMARY_METHOD)
        self.window = {name: index for index, name in enumerate(self.windows)}

    def index(self, method: str) -> int:
        return self.methods.index(method)

    def head_index(self, head: str) -> int:
        return self.heads.index(head)


def representation_difference(area: np.ndarray, primary: int) -> np.ndarray:
    """Seed-averaged paired difference, competitor minus ε = 0.10. Shape (dataset, head, method, replicate, window)."""
    return np.mean(area - area[:, :, primary : primary + 1], axis=4)


def representation_ratio(area: np.ndarray, primary: int) -> tuple[np.ndarray, np.ndarray]:
    numerator = area
    denominator = area[:, :, primary : primary + 1]
    valid = np.broadcast_to(denominator != 0.0, numerator.shape)
    ratio = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=valid)
    replicate = np.nanmean(ratio, axis=4)
    undefined = np.sum(~valid, axis=4)
    return replicate, undefined


def curve_rows(cache: Cache, key: str, reference: str | None, scale: float) -> list[dict]:
    rows = []
    series = cache.curves[key]
    for dataset_index, dataset in enumerate(cache.datasets):
        for head_index, head in enumerate(cache.heads):
            for method_index, method in enumerate(cache.methods):
                values = series[dataset_index, head_index, method_index].astype(np.float64)
                if reference is not None:
                    base = series[dataset_index, head_index, cache.index(reference)].astype(np.float64)
                    values = values - base
                mean, low, high = t_band(values)
                for label, center, left, right in zip(cache.labels, mean, low, high):
                    if not np.isfinite(center):
                        continue
                    rows.append({
                        "dataset": dataset,
                        "head": head,
                        "method": method,
                        "reference": "" if reference is None else reference,
                        "labels": int(label),
                        "mean": float(center * scale),
                        "ci95_low": float(left * scale),
                        "ci95_high": float(right * scale),
                        "replicates": int(values.shape[0]),
                        "interval": "Student-t across representation means; pointwise, not simultaneous over labels",
                    })
    return rows


def validate(cache: Cache, locked: Path) -> dict:
    contrasts = read_csv(locked / "expansion_contrasts.csv")
    windows = read_csv(locked / "window_descriptions.csv")
    efficiency = read_csv(locked / "label_efficiency.csv")
    checks = []
    area = cache.accuracy_area
    window_index = cache.window["40-500"]
    for row in contrasts:
        if row["family"] not in {"primary", "new_method", "secondary", "sensitivity", "epsilon_masked", "epsilon_dense", "squared_error_outside_family"}:
            continue
        source = cache.squared_area if row["family"] == "squared_error_outside_family" else area
        head = cache.head_index(row["head"])
        method = cache.index(row["method"])
        baseline = cache.index(row["baseline"])
        keep = [index for index, name in enumerate(cache.datasets) if not (row["family"] == "sensitivity" and name in {"imagenette", "imagewoof"})]
        paired = np.mean(source[keep, head, method, :, :, window_index] - source[keep, head, baseline, :, :, window_index], axis=2)
        estimate = nested_mean(paired)
        gap = abs(float(estimate["mean"]) - float(row["mean"]))
        checks.append({"family": row["family"], "head": row["head"], "baseline": row["baseline"], "method": row["method"], "gap": gap})
        if gap > 1e-8:
            raise RuntimeError(f"prespecified contrast drifted: {checks[-1]}")
    for row in windows:
        head = cache.head_index(row["head"])
        method = cache.primary
        baseline = cache.index(row["baseline"])
        slot = cache.window[row["window"]]
        paired = np.mean(area[:, head, method, :, :, slot] - area[:, head, baseline, :, :, slot], axis=2)
        estimate = nested_mean(paired)
        gap = abs(float(estimate["mean"]) - float(row["mean"]))
        checks.append({"family": "window", "window": row["window"], "head": row["head"], "baseline": row["baseline"], "gap": gap})
        if gap > 1e-8:
            raise RuntimeError(f"prespecified window drifted: {checks[-1]}")
    nonattainment = _nonattainment(cache)
    for row in efficiency:
        if row["method"] == "" or "milestone" not in row:
            continue
        match = next(
            item for item in nonattainment
            if item["head"] == row["head"] and item["method"] == row["method"] and float(item["milestone"]) == float(row["milestone"])
        )
        gap = abs(float(match["nonattainment"]) - float(row["nonattainment"]))
        if gap > 1e-8:
            raise RuntimeError(f"nonattainment drifted for {row['head']} {row['method']} {row['milestone']}: {gap}")
    return {"contrasts_checked": len(checks), "max_gap": max(item["gap"] for item in checks)}


def _nonattainment(cache: Cache) -> list[dict]:
    rows = []
    for head_index, head in enumerate(cache.heads):
        for method_index, method in enumerate(cache.methods):
            for milestone_index, milestone in enumerate(cache.milestones):
                dataset_rates = []
                for dataset_index in range(len(cache.datasets)):
                    replicate_rates = []
                    for replicate in range(cache.hits.shape[3]):
                        flat = cache.random_flat[dataset_index, head_index, replicate]
                        attained = []
                        for seed in range(cache.hits.shape[4]):
                            if flat[seed]:
                                continue
                            hit = int(cache.hits[dataset_index, head_index, method_index, replicate, seed, milestone_index])
                            attained.append(0.0 if hit == 501 else 1.0)
                        if attained:
                            replicate_rates.append(float(np.mean(attained)))
                    if len(replicate_rates) >= 2:
                        dataset_rates.append(float(np.mean(replicate_rates)))
                attainment = float(np.mean(dataset_rates))
                rows.append({
                    "head": head,
                    "method": method,
                    "milestone": milestone,
                    "attainment": attainment,
                    "nonattainment": 1.0 - attainment,
                    "status": "prespecified description; 501 is the restricted-horizon sentinel and is not in this rate",
                })
    return rows


def _efficiency_rows(cache: Cache) -> list[dict]:
    rows = []
    primary = cache.primary
    for dataset_index, dataset in enumerate(cache.datasets):
        for head_index, head in enumerate(cache.heads):
            for method_index, method in enumerate(cache.methods):
                for milestone_index, milestone in enumerate(cache.milestones):
                    for replicate in range(cache.hits.shape[3]):
                        ratios_random = []
                        ratios_realpic = []
                        missed = 0
                        used = 0
                        for seed in range(cache.hits.shape[4]):
                            if cache.random_flat[dataset_index, head_index, replicate, seed]:
                                continue
                            used += 1
                            hit = int(cache.hits[dataset_index, head_index, method_index, replicate, seed, milestone_index])
                            random_hit = int(cache.hits[dataset_index, head_index,  cache.index("random"), replicate, seed, milestone_index])
                            realpic_hit = int(cache.hits[dataset_index, head_index, primary, replicate, seed, milestone_index])
                            if hit == 501:
                                missed += 1
                                continue
                            if random_hit != 501 and random_hit > 0:
                                ratios_random.append(hit / random_hit)
                            if method != PRIMARY_METHOD and realpic_hit != 501 and realpic_hit > 0:
                                ratios_realpic.append(hit / realpic_hit)
                        rows.append({
                            "dataset": dataset,
                            "replicate": replicate,
                            "head": head,
                            "method": method,
                            "milestone": milestone,
                            "seeds_used": used,
                            "seeds_missed": missed,
                            "ratio_vs_random": float(np.mean(ratios_random)) if ratios_random else "",
                            "ratio_vs_realpic": float(np.mean(ratios_realpic)) if ratios_realpic else "",
                            "ratio_vs_random_status": "prespecified relative efficiency among seeds that attained the milestone",
                            "ratio_vs_realpic_status": "exploratory comparative ratio; the milestone is still defined by the paired random curve",
                        })
    return rows


def plot_absolute(cache: Cache, destination: Path, supplementary: Path) -> None:
    labels = cache.labels
    for head_index, head in enumerate(cache.heads):
        figure, axes = plt.subplots(3, 3, figsize=(7.4, 6.6), sharex=True, sharey=True)
        for axis, dataset_index in zip(axes.ravel(), range(len(cache.datasets))):
            for method_index, method in enumerate(cache.methods):
                values = cache.curves["accuracy"][dataset_index, head_index, method_index].astype(np.float64)
                mean, low, high = t_band(values)
                if method == PRIMARY_METHOD:
                    axis.fill_between(labels, low, high, color=COLORS[method], alpha=0.22, linewidth=0)
                axis.plot(labels, mean, color=COLORS[method], linewidth=1.15 if method == PRIMARY_METHOD else 0.8, label=METHOD_LABELS[method])
            axis.set_title(DISPLAY[cache.datasets[dataset_index]])
            axis.set_xlim(40, 500)
        for axis in axes[-1, :]:
            axis.set_xlabel("Labeled pool images")
        for axis in axes[:, 0]:
            axis.set_ylabel("Official-test accuracy")
        legend_handles, legend_labels = axes[0, 0].get_legend_handles_labels()
        figure.tight_layout()
        figure.subplots_adjust(bottom=0.16)
        figure.legend(legend_handles, legend_labels, loc="lower center", ncol=5, frameon=False, fontsize=6, bbox_to_anchor=(0.5, 0.005))
        save_figure(figure, destination / f"fig_accuracy_absolute_{head}")
        groups = (
            ("baselines", ("random", "ordinary_bootstrap", "anchored_bootstrap", "margin", "leverage", "coreset")),
            ("committee", ("gaussian_qbc", "gaussian_head_bald", "rashomon_bald", "breal", "quadratic_eps0.05", "quadratic_eps0.20", "quadratic_eps0.50")),
        )
        for group_name, members in groups:
            figure, axes = plt.subplots(3, 3, figsize=(7.4, 6.6), sharex=True, sharey=True)
            for axis, dataset_index in zip(axes.ravel(), range(len(cache.datasets))):
                reference = cache.curves["accuracy"][dataset_index, head_index, cache.primary].astype(np.float64)
                center, left, right = t_band(reference)
                axis.fill_between(labels, left, right, color=COLORS[PRIMARY_METHOD], alpha=0.15, linewidth=0)
                axis.plot(labels, center, color=COLORS[PRIMARY_METHOD], linewidth=1.0, label=METHOD_LABELS[PRIMARY_METHOD])
                for method in members:
                    values = cache.curves["accuracy"][dataset_index, head_index, cache.index(method)].astype(np.float64)
                    center, left, right = t_band(values)
                    axis.fill_between(labels, left, right, color=COLORS[method], alpha=0.12, linewidth=0)
                    axis.plot(labels, center, color=COLORS[method], linewidth=0.9, label=METHOD_LABELS[method])
                axis.set_title(DISPLAY[cache.datasets[dataset_index]])
            for axis in axes[-1, :]:
                axis.set_xlabel("Labeled pool images")
            for axis in axes[:, 0]:
                axis.set_ylabel("Official-test accuracy")
            legend_handles, legend_labels = axes[0, 0].get_legend_handles_labels()
            figure.tight_layout()
            figure.subplots_adjust(bottom=0.14)
            figure.legend(legend_handles, legend_labels, loc="lower center", ncol=4, frameon=False, fontsize=6, bbox_to_anchor=(0.5, 0.005))
            save_figure(figure, supplementary / f"fig_accuracy_ribbons_{head}_{group_name}")


def plot_relative(cache: Cache, destination: Path, supplementary: Path, members: tuple[str, ...], stem: str) -> None:
    labels = cache.labels
    for head_index, head in enumerate(cache.heads):
        figure, axes = plt.subplots(3, 3, figsize=(7.4, 6.6), sharex=True, sharey=True)
        for axis, dataset_index in zip(axes.ravel(), range(len(cache.datasets))):
            axis.axhline(0.0, color="#000000", linewidth=0.5)
            reference = cache.curves["accuracy"][dataset_index, head_index, cache.primary].astype(np.float64)
            for method in members:
                values = cache.curves["accuracy"][dataset_index, head_index, cache.index(method)].astype(np.float64) - reference
                mean, low, high = t_band(values)
                axis.fill_between(labels, 100 * low, 100 * high, color=COLORS[method], alpha=0.13, linewidth=0)
                axis.plot(labels, 100 * mean, color=COLORS[method], linewidth=0.9, label=METHOD_LABELS[method])
            axis.set_title(DISPLAY[cache.datasets[dataset_index]])
            axis.set_xlim(40, 500)
        for axis in axes[-1, :]:
            axis.set_xlabel("Labeled pool images")
        for axis in axes[:, 0]:
            axis.set_ylabel("Accuracy minus ε = 0.10 (pp)")
        legend_handles, legend_labels = axes[0, 0].get_legend_handles_labels()
        figure.tight_layout()
        figure.subplots_adjust(bottom=0.16)
        figure.legend(legend_handles, legend_labels, loc="lower center", ncol=5, frameon=False, fontsize=6, bbox_to_anchor=(0.5, 0.005))
        target = destination if stem == "fig_accuracy_relative" else supplementary
        save_figure(figure, target / f"{stem}_{head}")


def plot_heatmaps(cache: Cache, destination: Path) -> None:
    difference = representation_difference(cache.accuracy_area, cache.primary)
    ratio, undefined = representation_ratio(cache.accuracy_area, cache.primary)
    window = cache.window["40-500"]
    methods = [method for method in cache.methods if method != PRIMARY_METHOD]
    diff_rows = []
    ratio_rows = []
    for head_index, head in enumerate(cache.heads):
        diff_grid = np.zeros((len(methods), len(cache.datasets)))
        ratio_grid = np.zeros_like(diff_grid)
        for method_index, method in enumerate(methods):
            slot = cache.index(method)
            for dataset_index in range(len(cache.datasets)):
                diff_values = difference[dataset_index, head_index, slot, :, window]
                ratio_values = ratio[dataset_index, head_index, slot, :, window]
                diff_grid[method_index, dataset_index] = 100.0 * float(np.mean(diff_values))
                ratio_grid[method_index, dataset_index] = float(np.mean(ratio_values))
                diff_summary = dataset_from_replicates(diff_values)
                ratio_summary = dataset_from_replicates(ratio_values)
                diff_rows.append({
                    "dataset": cache.datasets[dataset_index],
                    "head": head,
                    "method": method,
                    "window": "40-500",
                    "difference_pp": diff_grid[method_index, dataset_index],
                    "ci95_low_pp": 100.0 * float(diff_summary["ci95_low"]),
                    "ci95_high_pp": 100.0 * float(diff_summary["ci95_high"]),
                    "sign": "competitor minus Quadratic ε = 0.10; positive means the competitor has the larger area",
                    "status": "descriptive per-dataset display of the paired area; not an additional Holm test",
                })
                ratio_rows.append({
                    "dataset": cache.datasets[dataset_index],
                    "head": head,
                    "method": method,
                    "window": "40-500",
                    "ratio": ratio_grid[method_index, dataset_index],
                    "ci95_low": float(ratio_summary["ci95_low"]),
                    "ci95_high": float(ratio_summary["ci95_high"]),
                    "undefined_seed_counts": int(np.sum(undefined[dataset_index, head_index, slot, :, window])),
                    "reading": "below 1 means ε = 0.10 has the larger area",
                    "status": "prespecified ratio, shown per dataset",
                })
        _heatmap(
            diff_grid,
            methods,
            cache.datasets,
            destination / f"fig_aulc_difference_{head}",
            "40–500 accuracy area, competitor minus ε = 0.10 (percentage points)",
            0.0,
        )
        _heatmap(
            ratio_grid,
            methods,
            cache.datasets,
            destination / f"fig_aulc_ratio_{head}",
            "40–500 accuracy-area ratio, competitor / ε = 0.10",
            1.0,
        )
    return diff_rows, ratio_rows


def _heatmap(grid: np.ndarray, methods: list[str], datasets: list[str], path: Path, label: str, center: float) -> None:
    limit = float(np.max(np.abs(grid - center)))
    limit = max(limit, 1e-6)
    figure, axis = plt.subplots(figsize=(7.6, 5.4))
    image = axis.imshow(grid, cmap="RdYlGn", norm=TwoSlopeNorm(vmin=center - limit, vcenter=center, vmax=center + limit), aspect="auto")
    axis.set_xticks(np.arange(len(datasets)))
    axis.set_xticklabels([DISPLAY[name] for name in datasets], rotation=40, ha="right")
    axis.set_yticks(np.arange(len(methods)))
    axis.set_yticklabels([METHOD_LABELS[name] for name in methods])
    decimals = 3 if center == 1.0 else 1
    for row in range(grid.shape[0]):
        for column in range(grid.shape[1]):
            tone = abs(float(grid[row, column]) - center) / limit
            axis.text(
                column,
                row,
                f"{grid[row, column]:.{decimals}f}",
                ha="center",
                va="center",
                fontsize=4.6 if decimals == 3 else 5,
                color="white" if tone > 0.72 else "#111111",
            )
    figure.colorbar(image, ax=axis, fraction=0.03, pad=0.02).set_label(label)
    axis.set_xlabel("Red is worse than Quadratic ε = 0.10. Green is better.")
    figure.tight_layout()
    save_figure(figure, path)


def plot_forests(locked: Path, destination: Path, supplementary: Path) -> None:
    rows = read_csv(locked / "expansion_contrasts.csv")
    families = (
        ("primary", "Confirmatory family"),
        ("new_method", "Added-method family"),
        ("secondary", "Secondary baselines"),
        ("sensitivity", "Seven-dataset sensitivity"),
    )
    figure, axes = plt.subplots(len(families), 1, figsize=(7.3, 8.6))
    for axis, (family, title) in zip(axes, families):
        chosen = [row for row in rows if row["family"] == family]
        _forest_axis(axis, chosen, title, scale=100.0)
    figure.tight_layout()
    save_figure(figure, destination / "fig_forest_prespecified")
    epsilon_rows = [row for row in rows if row["family"] in {"epsilon_masked", "epsilon_dense"}]
    figure, axis = plt.subplots(figsize=(7.2, 3.4))
    _forest_axis(axis, epsilon_rows, "Prespecified ε sweep versus random", scale=100.0)
    figure.tight_layout()
    save_figure(figure, destination / "fig_forest_epsilon_versus_random")
    squared = [row for row in rows if row["family"] == "squared_error_outside_family"]
    figure, axis = plt.subplots(figsize=(7.2, 2.2))
    _forest_axis(axis, squared, "Squared-error area, outside both Holm families", scale=1.0)
    axis.set_xlabel("Squared-error area, ε = 0.10 minus the named rule")
    figure.tight_layout()
    save_figure(figure, supplementary / "fig_forest_squared_error")
    windows = read_csv(locked / "window_descriptions.csv")
    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    positions = np.arange(len(windows))
    means = np.asarray([100.0 * float(row["mean"]) for row in windows])
    low = np.asarray([100.0 * float(row["ci95_low"]) for row in windows])
    high = np.asarray([100.0 * float(row["ci95_high"]) for row in windows])
    axis.errorbar(means, positions, xerr=[means - low, high - means], fmt="o", color="#D55E00", markersize=3.2, linewidth=0.9)
    axis.axvline(0.0, color="#000000", linewidth=0.6)
    axis.set_yticks(positions)
    axis.set_yticklabels([
        f"{row['window']} {row['head']}: ε = 0.10 − {METHOD_LABELS[row['baseline']]}" for row in windows
    ])
    axis.invert_yaxis()
    axis.set_xlabel("Accuracy area difference (percentage points)")
    axis.set_title("Prespecified windows. Early is 40–200 and late is 200–500. These rows are not in the confirmatory family.")
    figure.tight_layout()
    save_figure(figure, destination / "fig_windows_prespecified")


def _forest_axis(axis, rows: list[dict], title: str, scale: float) -> None:
    positions = np.arange(len(rows))
    means = np.asarray([scale * float(row["mean"]) for row in rows])
    low = np.asarray([scale * float(row["ci95_low"]) for row in rows])
    high = np.asarray([scale * float(row["ci95_high"]) for row in rows])
    axis.errorbar(means, positions, xerr=[means - low, high - means], fmt="o", color="#D55E00", markersize=3.2, linewidth=0.9)
    axis.axvline(0.0, color="#000000", linewidth=0.6)
    axis.set_yticks(positions)
    labels = []
    for row in rows:
        holm = row.get("holm") or ""
        holm_text = "no Holm" if holm in {"", "not in the confirmatory family"} else f"Holm {float(holm):.2g}"
        labels.append(f"{row['head']}: {METHOD_LABELS[row['method']]} − {METHOD_LABELS[row['baseline']]} ({holm_text})")
    axis.set_yticklabels(labels, fontsize=6)
    axis.invert_yaxis()
    axis.set_title(title)
    axis.set_xlabel("Estimate on the stored scale" if scale == 1.0 else "Accuracy area difference (percentage points)")
    span = float(np.max(high) - np.min(low)) if len(rows) else 1.0
    for position, row in enumerate(rows):
        axis.text(float(np.max(high)) + 0.03 * span, position, f"p {float(row['p_value']):.2g}", va="center", fontsize=5.5, color="#333333")


def plot_efficiency(cache: Cache, rows: list[dict], nonattainment: list[dict], destination: Path, supplementary: Path) -> None:
    for head in cache.heads:
        figure, axes = plt.subplots(2, 4, figsize=(10.2, 6.4), gridspec_kw={"height_ratios": [2.3, 1.0]})
        for column, milestone in enumerate(cache.milestones):
            methods = list(cache.methods)
            samples = []
            for method in methods:
                values = [
                    float(row["ratio_vs_random"])
                    for row in rows
                    if row["head"] == head and row["method"] == method and float(row["milestone"]) == milestone and row["ratio_vs_random"] != ""
                ]
                samples.append(values)
            axis = axes[0, column]
            shown = axis.boxplot(samples, orientation="horizontal", widths=0.55, patch_artist=True, showfliers=False, medianprops={"color": "#111111"})
            for patch in shown["boxes"]:
                patch.set_facecolor("#F6F6F6")
                patch.set_edgecolor("#444444")
            axis.axvline(1.0, color="#D55E00", linewidth=0.7)
            axis.set_yticks(np.arange(1, len(methods) + 1))
            axis.set_title(f"{int(100 * milestone)}% of random growth")
            axis.set_xlabel("Labels to milestone / random labels")
            if column == 0:
                axis.set_yticklabels([METHOD_LABELS[method] for method in methods], fontsize=5.5)
            else:
                axis.set_yticklabels([])
            axis.invert_yaxis()
            bar = axes[1, column]
            rates = [
                100.0 * next(
                    item["nonattainment"]
                    for item in nonattainment
                    if item["head"] == head and item["method"] == method and float(item["milestone"]) == milestone
                )
                for method in methods
            ]
            bar.barh(np.arange(len(methods)), rates, color="#882255", height=0.7)
            bar.set_xlabel("Nonattainment (%)")
            bar.set_yticks(np.arange(len(methods)))
            if column == 0:
                bar.set_yticklabels([METHOD_LABELS[method] for method in methods], fontsize=5.5)
            else:
                bar.set_yticklabels([])
            bar.invert_yaxis()
        figure.suptitle(f"{head} head. Boxes are representation means among attained seeds. The lower row is nonattainment.")
        figure.tight_layout()
        save_figure(figure, destination / f"fig_label_efficiency_{head}")
        figure, axes = plt.subplots(1, 4, figsize=(10.2, 4.6), sharey=True)
        competitors = [method for method in cache.methods if method != PRIMARY_METHOD]
        for axis, milestone in zip(axes, cache.milestones):
            samples = []
            for method in competitors:
                values = [
                    float(row["ratio_vs_realpic"])
                    for row in rows
                    if row["head"] == head and row["method"] == method and float(row["milestone"]) == milestone and row["ratio_vs_realpic"] != ""
                ]
                samples.append(values)
            shown = axis.boxplot(samples, orientation="horizontal", widths=0.55, patch_artist=True, showfliers=False, medianprops={"color": "#111111"})
            for patch in shown["boxes"]:
                patch.set_facecolor("#F6F6F6")
            axis.axvline(1.0, color="#D55E00", linewidth=0.7)
            axis.set_title(f"{int(100 * milestone)}%")
            axis.set_xlabel("Labels / ε = 0.10 labels")
        axes[0].set_yticks(np.arange(1, len(competitors) + 1))
        axes[0].set_yticklabels([METHOD_LABELS[method] for method in competitors], fontsize=5.5)
        axes[0].invert_yaxis()
        figure.suptitle(f"{head}. Exploratory ratio against ε = 0.10, attained seeds only.")
        figure.tight_layout()
        save_figure(figure, supplementary / f"fig_label_efficiency_versus_realpic_{head}")


def plot_runtime(cache: Cache, destination: Path, supplementary: Path) -> list[dict]:
    rows = []
    totals = cache.component_sums.sum(axis=5)
    for head_index, head in enumerate(cache.heads):
        for method_index, method in enumerate(cache.methods):
            values = totals[:, head_index, method_index].ravel()
            components = cache.component_sums[:, head_index, method_index].reshape(-1, 4)
            size = committee_size(head, method)
            rows.append({
                "head": head,
                "method": method,
                "committee_size": size,
                "cpus": 4,
                "memory_gb": 16,
                "partition": "medium",
                "trajectories": int(values.size),
                "median_total_seconds": float(np.median(values)),
                "q25_total_seconds": float(np.percentile(values, 25)),
                "q75_total_seconds": float(np.percentile(values, 75)),
                "median_fit_seconds": float(np.median(components[:, 0])),
                "median_committee_seconds": float(np.median(components[:, 1])),
                "median_score_seconds": float(np.median(components[:, 2])),
                "median_evaluate_seconds": float(np.median(components[:, 3])),
                "mean_fit_seconds": float(np.mean(components[:, 0])),
                "mean_committee_seconds": float(np.mean(components[:, 1])),
                "mean_score_seconds": float(np.mean(components[:, 2])),
                "mean_evaluate_seconds": float(np.mean(components[:, 3])),
            })
    figure, axes = plt.subplots(1, 2, figsize=(7.6, 4.4))
    methods = list(cache.methods)
    positions = np.arange(len(methods))
    for axis, head, color in zip(axes, ("masked", "dense"), ("#0072B2", "#D55E00")):
        chosen = [next(row for row in rows if row["head"] == head and row["method"] == method) for method in methods]
        median = np.asarray([row["median_total_seconds"] for row in chosen]) / 60.0
        lower = median - np.asarray([row["q25_total_seconds"] for row in chosen]) / 60.0
        upper = np.asarray([row["q75_total_seconds"] for row in chosen]) / 60.0 - median
        axis.barh(positions, median, color=color, xerr=[lower, upper], capsize=1.2, error_kw={"linewidth": 0.5, "ecolor": "#333333"})
        axis.set_yticks(positions)
        axis.set_yticklabels(
            [f"{METHOD_LABELS[method]} ({committee_size(head, method)})" for method in methods],
            fontsize=6,
        )
        axis.invert_yaxis()
        axis.set_xlabel("Median trajectory time (minutes)")
        axis.set_title(f"{head}: 4 cores, 16 GB, medium")
    figure.tight_layout()
    save_figure(figure, destination / "fig_runtime_total")
    figure, axes = plt.subplots(1, 2, figsize=(7.6, 3.8), sharey=False)
    component_names = ("fit", "committee", "score", "evaluate")
    component_colors = ("#0072B2", "#D55E00", "#009E73", "#999999")
    for axis, head in zip(axes, ("masked", "dense")):
        bottoms = np.zeros(len(methods))
        for name, color in zip(component_names, component_colors):
            heights = np.asarray([
                next(row[f"mean_{name}_seconds"] for row in rows if row["head"] == head and row["method"] == method) / 60.0
                for method in methods
            ])
            axis.bar(positions, heights, bottom=bottoms, color=color, label=name, width=0.8)
            bottoms += heights
        axis.set_xticks(positions)
        axis.set_xticklabels([METHOD_LABELS[method] for method in methods], rotation=55, ha="right", fontsize=5.5)
        axis.set_title(head)
    axes[0].set_ylabel("Mean summed time (minutes)")
    axes[0].legend(frameon=False, fontsize=6)
    figure.tight_layout()
    save_figure(figure, supplementary / "fig_runtime_component_means")
    labels = cache.labels
    figure, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=False)
    trace_rows = []
    for axis, head_index, head in zip(axes, range(2), cache.heads):
        for method_index, method in enumerate(cache.methods):
            pieces = [
                cache.curves[name][:, head_index, method_index].astype(np.float64)
                for name in ("fit_seconds", "committee_seconds", "score_seconds", "evaluate_seconds")
            ]
            dataset_means = np.stack([piece.mean(axis=1) for piece in pieces], axis=0).sum(axis=0)
            mean, low, high = t_band(dataset_means)
            axis.fill_between(labels, low, high, color=COLORS[method], alpha=0.08, linewidth=0)
            axis.plot(labels, mean, color=COLORS[method], linewidth=0.9, label=METHOD_LABELS[method])
            for label, center in zip(labels[::20], mean[::20]):
                trace_rows.append({
                    "head": head,
                    "method": method,
                    "committee_size": committee_size(head, method),
                    "labels": int(label),
                    "mean_step_seconds": float(center),
                    "band": "t interval across the nine dataset means of representation-mean step times",
                })
        axis.set_title(f"{head}, committee {committee_size(head, PRIMARY_METHOD)} for ε = 0.10")
        axis.set_xlabel("Labeled pool images")
        axis.set_xlim(40, 500)
    axes[0].set_ylabel("Seconds per recorded step")
    legend_handles, legend_labels = axes[1].get_legend_handles_labels()
    figure.legend(legend_handles, legend_labels, loc="lower center", ncol=5, frameon=False, fontsize=5.5, bbox_to_anchor=(0.5, -0.04))
    figure.tight_layout()
    figure.subplots_adjust(bottom=0.28)
    save_figure(figure, destination / "fig_runtime_per_query")
    figure, axes = plt.subplots(2, 2, figsize=(7.4, 5.2), sharex=True)
    focus = ("quadratic_eps0.10", "ordinary_bootstrap", "gaussian_head_bald", "rashomon_bald")
    for axis, method in zip(axes.ravel(), focus):
        for head_index, head in enumerate(cache.heads):
            for name, color in zip(
                ("fit_seconds", "committee_seconds", "score_seconds", "evaluate_seconds"),
                ("#0072B2", "#D55E00", "#009E73", "#BBBBBB"),
            ):
                dataset_means = cache.curves[name][:, head_index, cache.index(method)].astype(np.float64).mean(axis=1)
                center = dataset_means.mean(axis=0)
                axis.plot(
                    labels,
                    center,
                    color=color,
                    linewidth=0.8,
                    linestyle="-" if head == "masked" else "--",
                    label=name.replace("_seconds", "") if head == "masked" else None,
                )
        axis.set_title(f"{METHOD_LABELS[method]} ({committee_size('masked', method)}/{committee_size('dense', method)})")
        axis.set_xlim(40, 500)
    axes[0, 0].legend(frameon=False, fontsize=6)
    figure.supxlabel("Labeled pool images")
    figure.supylabel("Mean seconds per step. Solid is masked and dashed is dense.")
    figure.tight_layout()
    save_figure(figure, supplementary / "fig_runtime_components")
    return rows, trace_rows


def plot_volume(cache: Cache, destination: Path, supplementary: Path) -> list[dict]:
    labels = cache.labels
    rows = []
    figure, axis = plt.subplots(figsize=(5.2, 3.2))
    for head_index, head in enumerate(cache.heads):
        change = cache.curves["log_volume_change"][:, head_index, cache.primary].astype(np.float64) / HEAD_DIMENSION[head]
        dataset_means = change.mean(axis=1)
        mean, low, high = t_band(dataset_means)
        axis.fill_between(labels, low, high, color="#CC79A7" if head == "masked" else "#D55E00", alpha=0.18, linewidth=0)
        axis.plot(labels, mean, color="#CC79A7" if head == "masked" else "#D55E00", linewidth=1.1, label=f"{head}, d = {HEAD_DIMENSION[head]}")
        for dataset_index, dataset in enumerate(cache.datasets):
            center, left, right = t_band(change[dataset_index])
            for label, value, lower, upper in zip(labels[::20], center[::20], left[::20], right[::20]):
                rows.append({
                    "dataset": dataset,
                    "head": head,
                    "method": PRIMARY_METHOD,
                    "dimension": HEAD_DIMENSION[head],
                    "labels": int(label),
                    "mean_log_volume_change_per_dimension": float(value),
                    "ci95_low": float(lower),
                    "ci95_high": float(upper),
                    "normalization": "display division by the head dimension; the recorded series is log V minus log V at 40 labels",
                })
    axis.axhline(0.0, color="#000000", linewidth=0.5)
    axis.set_xlabel("Labeled pool images")
    axis.set_ylabel("Log-volume change per dimension")
    axis.legend(frameon=False)
    axis.set_title("Quadratic ε = 0.10. Band is the t interval across the nine dataset means.")
    figure.tight_layout()
    save_figure(figure, destination / "fig_log_volume_normalized")
    figure, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True)
    for axis, head_index, head in zip(axes, range(2), cache.heads):
        for method in EPSILONS:
            change = cache.curves["log_volume_change"][:, head_index, cache.index(method)].astype(np.float64) / HEAD_DIMENSION[head]
            axis.plot(labels, change.mean(axis=1).mean(axis=0), color=COLORS[method], linewidth=1.0, label=METHOD_LABELS[method])
        axis.set_title(f"{head}, d = {HEAD_DIMENSION[head]}")
        axis.set_xlabel("Labeled pool images")
        axis.set_xlim(40, 500)
    axes[0].set_ylabel("Log-volume change per dimension")
    axes[0].legend(frameon=False, fontsize=6)
    figure.tight_layout()
    save_figure(figure, supplementary / "fig_log_volume_by_epsilon")
    return rows


def plot_diversity(cache: Cache, destination: Path, supplementary: Path) -> list[dict]:
    rows = []
    committee_methods = [method for method in cache.methods if committee_size("masked", method) > 0]
    labels = np.asarray(cache.diversity_labels)
    metric_names = ("pairwise_hamming", "unique_signatures", "predictive_effective_size")
    for head_index, head in enumerate(cache.heads):
        figure, axes = plt.subplots(1, 3, figsize=(7.6, 3.3))
        for metric_index, (axis, metric) in enumerate(zip(axes, metric_names)):
            for method in committee_methods:
                values = cache.diversity[:, head_index, cache.index(method), :, :, :, metric_index]
                # Mean over seeds, then representations, then datasets. Checkpoints 0-3 share a measurement; 4 does not.
                seed_mean = np.nanmean(values, axis=2)
                dataset_mean = np.nanmean(seed_mean, axis=1)
                center = np.nanmean(dataset_mean, axis=0)
                early = labels[:-1]
                axis.plot(early, center[:-1], color=COLORS[method], linewidth=0.9, marker="o", markersize=2.5, label=METHOD_LABELS[method])
                axis.scatter([labels[-1]], [center[-1]], color=COLORS[method], marker="D", s=12, zorder=3)
                for checkpoint, value in zip(labels, center):
                    rows.append({
                        "head": head,
                        "method": method,
                        "committee_size": committee_size(head, method),
                        "labels": int(checkpoint),
                        "metric": metric,
                        "equal_weight_mean": float(value),
                        "measurement": (
                            "acquisition committee on the unlabeled pool"
                            if int(checkpoint) < 500
                            else "independent side-stream committee on the full pool of 1,000 images"
                        ),
                    })
            axis.set_title(metric.replace("_", " "))
            axis.set_xlabel("Labels")
            axis.set_xticks([40, 100, 200, 350, 500])
        legend_handles, legend_labels = axes[0].get_legend_handles_labels()
        figure.legend(legend_handles, legend_labels, loc="lower center", ncol=4, frameon=False, fontsize=5.5, bbox_to_anchor=(0.5, -0.06))
        figure.suptitle(f"{head}. Circles are the unlabeled-pool committee. Diamonds at 500 are the full-pool side stream.")
        figure.tight_layout()
        figure.subplots_adjust(bottom=0.24)
        save_figure(figure, destination / f"fig_diversity_{head}")
    # Per-query disagreement, only where the vote-entropy score recorded it.
    figure, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True)
    for axis, head_index, head in zip(axes, range(2), cache.heads):
        for method_index, method in enumerate(cache.methods):
            series = cache.curves["disagreement"][:, head_index, method_index].astype(np.float64)
            if not np.isfinite(series).any():
                continue
            with np.errstate(invalid="ignore", divide="ignore"):
                dataset_means = np.nanmean(series, axis=1)
                center = np.nanmean(dataset_means, axis=0)
            axis.plot(cache.labels, center, color=COLORS[method], linewidth=0.9, label=METHOD_LABELS[method])
        axis.set_title(head)
        axis.set_xlim(40, 499)
        axis.set_xlabel("Labeled pool images")
    axes[0].set_ylabel("Mean pairwise disagreement on the unlabeled pool")
    axes[0].legend(frameon=False, fontsize=4.5)
    figure.tight_layout()
    save_figure(figure, supplementary / "fig_disagreement_per_query")
    return rows


def plot_interaction(cache: Cache, destination: Path, supplementary: Path) -> list[dict]:
    window = cache.window["40-500"]
    rows = []
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=False)
    for axis, head_index, head in zip(axes, range(2), cache.heads):
        for score, marker in (("vote entropy", "o"), ("BALD", "D")):
            xs = []
            means = []
            lows = []
            highs = []
            for law, score_name, method in INTERACTION:
                if score_name != score:
                    continue
                replicate = np.mean(cache.accuracy_area[:, head_index, cache.index(method), :, :, window], axis=2)
                estimate = nested_mean(replicate)
                xs.append(0 if law == "uniform" else 1)
                means.append(100.0 * float(estimate["mean"]))
                lows.append(100.0 * float(estimate["ci95_low"]))
                highs.append(100.0 * float(estimate["ci95_high"]))
                rows.append({
                    "head": head,
                    "sampling_law": law,
                    "score": score_name,
                    "method": method,
                    "accuracy_area_pp": means[-1],
                    "ci95_low_pp": lows[-1],
                    "ci95_high_pp": highs[-1],
                    "p_value": "",
                    "cell_check_pp": "",
                    "status": "absolute area of a launched method; the interaction contrast below is exploratory",
                })
            means_array = np.asarray(means)
            axis.errorbar(
                xs,
                means_array,
                yerr=[means_array - np.asarray(lows), np.asarray(highs) - means_array],
                fmt=marker,
                color="#0072B2" if score == "vote entropy" else "#882255",
                linewidth=1.0,
                markersize=4,
                label=score,
            )
            axis.plot(xs, means_array, color="#0072B2" if score == "vote entropy" else "#882255", linewidth=0.8)
        axis.set_xticks([0, 1])
        axis.set_xticklabels(["Uniform Rashomon", "Covariance-matched Gaussian"])
        axis.set_title(head)
        axis.set_ylabel("40–500 accuracy area (percentage points)")
        vote = next(row for row in rows if row["head"] == head and row["method"] == "quadratic_eps0.10")
        bald = next(row for row in rows if row["head"] == head and row["method"] == "rashomon_bald")
        gaussian = next(row for row in rows if row["head"] == head and row["method"] == "gaussian_qbc")
        gaussian_bald = next(row for row in rows if row["head"] == head and row["method"] == "gaussian_head_bald")
        # Exploratory interaction on the paired seed scale, then the nested summary.
        interaction = (
            cache.accuracy_area[:, head_index, cache.index("quadratic_eps0.10"), :, :, window]
            - cache.accuracy_area[:, head_index, cache.index("rashomon_bald"), :, :, window]
            - cache.accuracy_area[:, head_index, cache.index("gaussian_qbc"), :, :, window]
            + cache.accuracy_area[:, head_index, cache.index("gaussian_head_bald"), :, :, window]
        )
        estimate = nested_mean(np.mean(interaction, axis=2))
        rows.append({
            "head": head,
            "sampling_law": "interaction",
            "score": "(uniform−BALD gap) minus (Gaussian−BALD gap)",
            "method": "exploratory_interaction",
            "accuracy_area_pp": 100.0 * float(estimate["mean"]),
            "ci95_low_pp": 100.0 * float(estimate["ci95_low"]),
            "ci95_high_pp": 100.0 * float(estimate["ci95_high"]),
            "p_value": float(estimate["p_value"]),
            "status": "exploratory; not in a Holm family",
            "cell_check_pp": vote["accuracy_area_pp"] - bald["accuracy_area_pp"] - gaussian["accuracy_area_pp"] + gaussian_bald["accuracy_area_pp"],
        })
        axis.legend(frameon=False, fontsize=6)
    figure.tight_layout()
    save_figure(figure, destination / "fig_interaction")
    figure, axes = plt.subplots(3, 3, figsize=(7.4, 6.2), sharey=False)
    for axis, dataset_index in zip(axes.ravel(), range(len(cache.datasets))):
        for head_index, head, linestyle in ((0, "masked", "-"), (1, "dense", "--")):
            for score, color in (("vote entropy", "#0072B2"), ("BALD", "#882255")):
                xs = []
                ys = []
                for law, score_name, method in INTERACTION:
                    if score_name != score:
                        continue
                    replicate = np.mean(
                        cache.accuracy_area[dataset_index, head_index, cache.index(method), :, :, window],
                        axis=1,
                    )
                    xs.append(0 if law == "uniform" else 1)
                    ys.append(100.0 * float(np.mean(replicate)))
                axis.plot(xs, ys, color=color, linestyle=linestyle, marker="o", markersize=2.5, linewidth=0.8)
        axis.set_title(DISPLAY[cache.datasets[dataset_index]])
        axis.set_xticks([0, 1])
        axis.set_xticklabels(["Unif.", "Gauss."], fontsize=6)
    figure.suptitle("Exploratory per-dataset interaction. Solid is masked and dashed is dense. Blue is vote entropy and purple is BALD.")
    figure.tight_layout()
    save_figure(figure, supplementary / "fig_interaction_by_dataset")
    return rows


def plot_scores(cache: Cache, destination: Path, supplementary: Path) -> None:
    for key, stem, ylabel, scale in (
        ("reference_agreement", "fig_reference_agreement", "Agreement with the full-pool reference", 1.0),
        ("mse", "fig_squared_error", "Squared-score error", 1.0),
    ):
        for head_index, head in enumerate(cache.heads):
            figure, axes = plt.subplots(3, 3, figsize=(7.4, 6.4), sharex=True, sharey=True)
            for axis, dataset_index in zip(axes.ravel(), range(len(cache.datasets))):
                for method in (PRIMARY_METHOD,) + PRINCIPAL:
                    values = cache.curves[key][dataset_index, head_index, cache.index(method)].astype(np.float64)
                    mean, low, high = t_band(values)
                    if method == PRIMARY_METHOD:
                        axis.fill_between(cache.labels, scale * low, scale * high, color=COLORS[method], alpha=0.2, linewidth=0)
                    axis.plot(cache.labels, scale * mean, color=COLORS[method], linewidth=0.9 if method != PRIMARY_METHOD else 1.15, label=METHOD_LABELS[method])
                axis.set_title(DISPLAY[cache.datasets[dataset_index]])
                axis.set_xlim(40, 500)
            axes[0, 0].legend(frameon=False, fontsize=4.0, loc="best")
            figure.supxlabel("Labeled pool images")
            figure.supylabel(ylabel)
            figure.tight_layout()
            save_figure(figure, destination / f"{stem}_{head}")
        figure, axes = plt.subplots(3, 3, figsize=(7.4, 6.4), sharex=True)
        for axis, dataset_index in zip(axes.ravel(), range(len(cache.datasets))):
            axis.axhline(0.0, color="#000000", linewidth=0.5)
            for head_index, head, linestyle in ((0, "masked", "-"), (1, "dense", "--")):
                reference = cache.curves[key][dataset_index, head_index, cache.primary].astype(np.float64)
                for method in ("random", "ordinary_bootstrap", "margin", "gaussian_head_bald", "breal", "coreset"):
                    values = cache.curves[key][dataset_index, head_index, cache.index(method)].astype(np.float64) - reference
                    mean, _, _ = t_band(values)
                    axis.plot(cache.labels, mean, color=COLORS[method], linestyle=linestyle, linewidth=0.7)
            axis.set_title(DISPLAY[cache.datasets[dataset_index]])
        figure.supxlabel("Labeled pool images")
        figure.supylabel(f"{ylabel}, competitor minus ε = 0.10")
        figure.tight_layout()
        save_figure(figure, supplementary / f"{stem}_relative")


def plot_epsilon_and_windows(cache: Cache, destination: Path, supplementary: Path) -> list[dict]:
    window = cache.window["40-500"]
    rows = []
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=False)
    for axis, head_index, head in zip(axes, range(2), cache.heads):
        positions = []
        means = []
        lows = []
        highs = []
        for position, method in enumerate(EPSILONS):
            if method == PRIMARY_METHOD:
                continue
            paired = np.mean(
                cache.accuracy_area[:, head_index, cache.index(method), :, :, window]
                - cache.accuracy_area[:, head_index, cache.primary, :, :, window],
                axis=2,
            )
            estimate = nested_mean(paired)
            positions.append(position)
            means.append(100.0 * float(estimate["mean"]))
            lows.append(100.0 * float(estimate["ci95_low"]))
            highs.append(100.0 * float(estimate["ci95_high"]))
            rows.append({
                "head": head,
                "method": method,
                "window": "40-500",
                "difference_pp": means[-1],
                "ci95_low_pp": lows[-1],
                "ci95_high_pp": highs[-1],
                "p_value": float(estimate["p_value"]),
                "status": "exploratory contrast against ε = 0.10; the prespecified ε family compares each radius with random",
            })
        means_array = np.asarray(means)
        axis.errorbar(
            [0, 2, 3],
            means_array,
            yerr=[means_array - np.asarray(lows), np.asarray(highs) - means_array],
            fmt="o",
            color="#D55E00",
            markersize=4,
        )
        axis.axhline(0.0, color="#000000", linewidth=0.6)
        axis.set_xticks([0, 1, 2, 3])
        axis.set_xticklabels(["0.05", "0.10", "0.20", "0.50"])
        axis.set_title(head)
        axis.set_xlabel("ε")
        axis.set_ylabel("Accuracy area minus ε = 0.10 (percentage points)")
    figure.tight_layout()
    save_figure(figure, destination / "fig_epsilon_versus_010")
    exploratory = []
    for window_name in ("40-100", "40-200", "200-500"):
        slot = cache.window[window_name]
        difference = representation_difference(cache.accuracy_area, cache.primary)[:, :, :, :, slot]
        for head_index, head in enumerate(cache.heads):
            grid_methods = [method for method in cache.methods if method != PRIMARY_METHOD]
            grid = np.zeros((len(grid_methods), len(cache.datasets)))
            for method_index, method in enumerate(grid_methods):
                for dataset_index in range(len(cache.datasets)):
                    values = difference[dataset_index, head_index, cache.index(method)]
                    grid[method_index, dataset_index] = 100.0 * float(np.mean(values))
                    estimate = dataset_from_replicates(values)
                    exploratory.append({
                        "window": window_name,
                        "dataset": cache.datasets[dataset_index],
                        "head": head,
                        "method": method,
                        "difference_pp": grid[method_index, dataset_index],
                        "ci95_low_pp": 100.0 * float(estimate["ci95_low"]),
                        "ci95_high_pp": 100.0 * float(estimate["ci95_high"]),
                        "sign": "competitor minus ε = 0.10",
                        "status": "exploratory display on a prespecified window; not added to a Holm family",
                    })
            if window_name in {"40-200", "200-500"}:
                _heatmap(
                    grid,
                    grid_methods,
                    cache.datasets,
                    supplementary / f"fig_window_{window_name.replace('-', '_')}_{head}",
                    f"{window_name} accuracy area, competitor minus ε = 0.10 (percentage points)",
                    0.0,
                )
    return rows, exploratory


def plot_sensitivity_note(locked: Path, destination: Path) -> None:
    """The seven-dataset rows already appear in the prespecified forest. This figure places them beside the nine-dataset rows."""
    rows = read_csv(locked / "expansion_contrasts.csv")
    primary = [row for row in rows if row["family"] == "primary"]
    sensitivity = [row for row in rows if row["family"] == "sensitivity"]
    figure, axis = plt.subplots(figsize=(7.2, 3.2))
    positions = np.arange(len(primary))
    for shift, chosen, color, label in (
        (-0.12, primary, "#D55E00", "Nine datasets"),
        (0.12, sensitivity, "#0072B2", "Seven datasets"),
    ):
        means = np.asarray([100.0 * float(row["mean"]) for row in chosen])
        low = np.asarray([100.0 * float(row["ci95_low"]) for row in chosen])
        high = np.asarray([100.0 * float(row["ci95_high"]) for row in chosen])
        axis.errorbar(
            means,
            positions + shift,
            xerr=[means - low, high - means],
            fmt="o",
            color=color,
            markersize=3.4,
            linewidth=0.9,
            label=label,
        )
    axis.axvline(0.0, color="#000000", linewidth=0.6)
    axis.set_yticks(positions)
    axis.set_yticklabels([
        f"{row['head']}: ε = 0.10 − {METHOD_LABELS[row['baseline']]}" for row in primary
    ])
    axis.invert_yaxis()
    axis.set_xlabel("Accuracy area difference (percentage points)")
    axis.set_title("Prespecified sensitivity drops Imagenette and Imagewoof. It does not replace the nine-dataset family.")
    axis.legend(frameon=False)
    figure.tight_layout()
    save_figure(figure, destination / "fig_sensitivity_seven")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--locked-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    apply_style()
    cache = Cache(args.cache)
    output = args.output
    manuscript = output / "manuscript" / "figures"
    supplementary = output / "supplementary" / "figures"
    data = output / "data"
    report = validate(cache, args.locked_data)
    (output / "data").mkdir(parents=True, exist_ok=True)
    (output / "validation.json").write_text(json.dumps(report, indent=2))
    write_csv(data / "accuracy_absolute.csv", curve_rows(cache, "accuracy", None, 1.0))
    write_csv(data / "accuracy_minus_realpic.csv", curve_rows(cache, "accuracy", PRIMARY_METHOD, 100.0))
    write_csv(data / "squared_error_absolute.csv", curve_rows(cache, "mse", None, 1.0))
    write_csv(data / "agreement_absolute.csv", curve_rows(cache, "reference_agreement", None, 1.0))
    difference_rows, ratio_rows = plot_heatmaps(cache, manuscript)
    write_csv(data / "aulc_difference_by_dataset.csv", difference_rows)
    write_csv(data / "aulc_ratio_by_dataset.csv", ratio_rows)
    plot_absolute(cache, manuscript, supplementary)
    plot_relative(cache, manuscript, supplementary, PRINCIPAL, "fig_accuracy_relative")
    plot_relative(cache, manuscript, supplementary, EPSILONS[0:1] + EPSILONS[2:], "fig_accuracy_relative_epsilon")
    plot_forests(args.locked_data, manuscript, supplementary)
    plot_sensitivity_note(args.locked_data, manuscript)
    efficiency = _efficiency_rows(cache)
    nonattainment = _nonattainment(cache)
    write_csv(data / "label_efficiency_representation.csv", efficiency)
    write_csv(data / "label_efficiency_nonattainment.csv", nonattainment)
    plot_efficiency(cache, efficiency, nonattainment, manuscript, supplementary)
    runtime_rows, trace_rows = plot_runtime(cache, manuscript, supplementary)
    write_csv(data / "runtime_components.csv", runtime_rows)
    write_csv(data / "runtime_step_trace.csv", trace_rows)
    write_csv(data / "log_volume_normalized.csv", plot_volume(cache, manuscript, supplementary))
    write_csv(data / "diversity_checkpoints.csv", plot_diversity(cache, manuscript, supplementary))
    write_csv(data / "interaction.csv", plot_interaction(cache, manuscript, supplementary))
    plot_scores(cache, manuscript, supplementary)
    epsilon_rows, window_rows = plot_epsilon_and_windows(cache, manuscript, supplementary)
    write_csv(data / "epsilon_versus_010.csv", epsilon_rows)
    write_csv(data / "window_exploratory.csv", window_rows)
    flat = int(np.sum(cache.random_flat))
    (output / "extraction_counts.json").write_text(json.dumps({
        "flat_random_seed_head_counts": flat,
        "seed_head_counts": int(cache.random_flat.size),
        "validation": report,
    }, indent=2))
    print(f"REALPIC_FIGURES_OK flat={flat} max_gap={report['max_gap']}", flush=True)


if __name__ == "__main__":
    main()
