"""Regenerate the REALPIC figure package from the finished trajectories.

The prespecified contrast file is read and checked. It is not rewritten.
Endpoint accuracy, epsilon-minus-0.10, and the interaction contrast are
exploratory and are not added to a Holm family.

Regenerate with the cache produced by extract_realpic_figure_data.py:

    python experiments/continuous_unreal/build_realpic_figures.py \\
        --cache results/study_vision_continuous/realpic_expansion/publication_cache/figure_cache.npz \\
        --locked-data experiments/continuous_unreal/realpic_expansion/data \\
        --output experiments/continuous_unreal/realpic_expansion/publication
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from scipy import stats

from experiments.continuous_unreal.realpic_expansion_plan import PRIMARY_METHOD, committee_size
from experiments.continuous_unreal.realpic_figure_style import (
    COMMITTEE_METHODS,
    CONVENTIONAL_METHODS,
    DISPLAY,
    EPSILON_METHODS,
    HEAD_DIMENSION,
    PRIMARY_METHODS,
    STYLES,
    apply_style,
    band_limits,
    legend_below,
    save_figure,
)

MIN_REPLICATES = 2
SENTINEL = 501


def _t_test(values) -> dict:
    array = np.asarray(list(values), dtype=float)
    count = int(array.size)
    mean = float(array.mean()) if count else float("nan")
    if count < 2:
        return {"mean": mean, "n": count, "variance": None, "se": None, "df": None, "ci95_low": None, "ci95_high": None, "p_value": None}
    variance = float(array.var(ddof=1))
    se = math.sqrt(variance / count)
    df = count - 1
    if se == 0.0:
        p_value = 0.0 if mean != 0.0 else 1.0
        half = 0.0
    else:
        half = float(stats.t.ppf(0.975, df)) * se
        p_value = float(2 * stats.t.sf(abs(mean / se), df))
    return {"mean": mean, "n": count, "variance": variance, "se": se, "df": df, "ci95_low": mean - half, "ci95_high": mean + half, "p_value": p_value}


def dataset_from_replicates(replicate_means) -> dict:
    summary = _t_test(replicate_means)
    summary["included"] = summary["n"] >= MIN_REPLICATES and summary["variance"] is not None
    return summary


def combine_datasets(rows) -> dict:
    means = [float(row["mean"]) for row in rows]
    variances = [float(row["variance"]) / int(row["n"]) for row in rows]
    count = len(rows)
    mean = float(sum(means) / count)
    se = math.sqrt(float(sum(variances) / (count ** 2)))
    denominator = sum((variance ** 2) / (int(row["n"]) - 1) for variance, row in zip(variances, rows))
    if se == 0.0 or denominator == 0.0:
        return {"mean": mean, "se": se, "df": None, "ci95_low": mean, "ci95_high": mean, "p_value": 0.0 if mean != 0.0 else 1.0}
    df = float((sum(variances) ** 2) / denominator)
    half = float(stats.t.ppf(0.975, df)) * se
    p_value = float(2 * stats.t.sf(abs(mean / se), df))
    return {"mean": mean, "se": se, "df": df, "ci95_low": mean - half, "ci95_high": mean + half, "p_value": p_value}


def t_band(replicate_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    count = int(replicate_rows.shape[0])
    finite = np.any(np.isfinite(replicate_rows), axis=0)
    mean = np.full(replicate_rows.shape[1], np.nan)
    low = mean.copy()
    high = mean.copy()
    if not np.any(finite):
        return mean, low, high
    present = replicate_rows[:, finite]
    mean[finite] = present.mean(axis=0)
    if count < 2:
        low[finite] = mean[finite]
        high[finite] = mean[finite]
        return mean, low, high
    half = float(stats.t.ppf(0.975, count - 1)) * present.std(axis=0, ddof=1) / np.sqrt(count)
    low[finite] = mean[finite] - half
    high[finite] = mean[finite] + half
    return mean, low, high


def nested_mean(replicate_matrix: np.ndarray) -> dict:
    rows = []
    for dataset_row in replicate_matrix:
        present = dataset_row[np.isfinite(dataset_row)]
        summary = dataset_from_replicates(present)
        if not summary["included"]:
            raise RuntimeError("a dataset has fewer than two representation means")
        rows.append(summary)
    return combine_datasets(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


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
        self.curves = {
            key: store[f"curve_{key}"]
            for key in (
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
        }
        self.accuracy_area = store["accuracy_area"]
        self.squared_area = store["squared_area"]
        self.hits = store["hits"]
        self.random_flat = store["random_flat"]
        self.diversity = store["diversity"]
        self.component_sums = store["component_sums"]
        self.primary = self.methods.index(PRIMARY_METHOD)
        self.window = {name: index for index, name in enumerate(self.windows)}

    def index(self, method: str) -> int:
        return self.methods.index(method)

    def head_index(self, head: str) -> int:
        return self.heads.index(head)


def validate(cache: Cache, locked: Path) -> dict:
    """Recompute prespecified means and intervals. Holm values are read, not replaced."""
    contrasts = read_csv(locked / "expansion_contrasts.csv")
    windows = read_csv(locked / "window_descriptions.csv")
    efficiency = read_csv(locked / "label_efficiency.csv")
    gaps = []
    area = cache.accuracy_area
    full = cache.window["40-500"]
    for row in contrasts:
        source = cache.squared_area if row["family"] == "squared_error_outside_family" else area
        head = cache.head_index(row["head"])
        method = cache.index(row["method"])
        baseline = cache.index(row["baseline"])
        keep = [index for index, name in enumerate(cache.datasets) if not (row["family"] == "sensitivity" and name in {"imagenette", "imagewoof"})]
        paired = np.mean(source[keep, head, method, :, :, full] - source[keep, head, baseline, :, :, full], axis=2)
        estimate = nested_mean(paired)
        for field in ("mean", "ci95_low", "ci95_high", "p_value"):
            gap = abs(float(estimate[field]) - float(row[field]))
            gaps.append(gap)
            if gap > 1e-8:
                raise RuntimeError(f"{row['family']} {row['head']} {row['baseline']} {field} drifted by {gap}")
        if row["family"] != "squared_error_outside_family" and row["holm"] == "":
            raise RuntimeError(f"missing Holm value for {row['family']} {row['head']} {row['baseline']}")
    for row in windows:
        head = cache.head_index(row["head"])
        slot = cache.window[row["window"]]
        paired = np.mean(area[:, head, cache.primary, :, :, slot] - area[:, head, cache.index(row["baseline"]), :, :, slot], axis=2)
        estimate = nested_mean(paired)
        for field in ("mean", "ci95_low", "ci95_high", "p_value"):
            gap = abs(float(estimate[field]) - float(row[field]))
            gaps.append(gap)
            if gap > 1e-8:
                raise RuntimeError(f"window {row['window']} {row['head']} {field} drifted by {gap}")
    nonattainment = nonattainment_rows(cache)
    for row in efficiency:
        match = next(item for item in nonattainment if item["head"] == row["head"] and item["method"] == row["method"] and float(item["milestone"]) == float(row["milestone"]))
        gap = abs(float(match["nonattainment"]) - float(row["nonattainment"]))
        gaps.append(gap)
        if gap > 1e-8:
            raise RuntimeError(f"nonattainment drifted for {row['head']} {row['method']}")
    return {"contrasts_checked": len(contrasts) + len(windows), "max_abs_gap": max(gaps), "holm_source": "stored expansion_contrasts.csv"}


def nonattainment_rows(cache: Cache) -> list[dict]:
    rows = []
    for head_index, head in enumerate(cache.heads):
        for method_index, method in enumerate(cache.methods):
            for milestone_index, milestone in enumerate(cache.milestones):
                dataset_rates = []
                for dataset_index in range(len(cache.datasets)):
                    replicate_rates = []
                    for replicate in range(cache.hits.shape[3]):
                        attained = []
                        for seed in range(cache.hits.shape[4]):
                            if cache.random_flat[dataset_index, head_index, replicate, seed]:
                                continue
                            hit = int(cache.hits[dataset_index, head_index, method_index, replicate, seed, milestone_index])
                            attained.append(0.0 if hit == SENTINEL else 1.0)
                        if attained:
                            replicate_rates.append(float(np.mean(attained)))
                    if len(replicate_rates) >= 2:
                        dataset_rates.append(float(np.mean(replicate_rates)))
                attainment = float(np.mean(dataset_rates))
                rows.append({"head": head, "method": method, "milestone": milestone, "attainment": attainment, "nonattainment": 1.0 - attainment})
    return rows


def make_axes(rows: int, cols: int, mode: str, sharex: bool = True, left: float | None = None):
    if mode == "presentation":
        figure = plt.figure(figsize=(13.333, 7.5))
        grid = figure.add_gridspec(
            rows,
            cols,
            left=0.08 if left is None else left,
            right=0.985,
            top=0.86,
            bottom=0.30,
            hspace=0.55,
            wspace=0.36,
        )
        axes = grid.subplots(sharex=sharex)
    else:
        figure, axes = plt.subplots(rows, cols, figsize=(3.15 * cols + 0.6, 2.15 * rows + 1.45), sharex=sharex)
    axes = np.asarray(axes, dtype=object)
    if axes.ndim == 0:
        axes = axes.reshape(1, 1)
    elif axes.ndim == 1:
        axes = axes.reshape(1, -1) if rows == 1 else axes.reshape(-1, 1)
    return figure, axes


def finish(figure: plt.Figure, axes: np.ndarray, mode: str, columns: int, note: str) -> None:
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    if note:
        figure.suptitle(note, fontsize=15 if mode == "presentation" else 10)
    if mode == "presentation":
        if handles:
            legend_below(figure, handles, labels, mode, columns)
        return
    figure.tight_layout(rect=(0, 0.12, 1, 0.94 if note else 1))
    if handles:
        figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=columns, frameon=False, fontsize=8)


def draw_methods(axis, labels, cache: Cache, dataset: int, head: int, methods: tuple[str, ...], relative: bool, scale: float) -> None:
    reference = cache.curves["accuracy"][dataset, head, cache.primary].astype(np.float64)
    for method in methods:
        if relative and method == PRIMARY_METHOD:
            continue
        series = cache.curves["accuracy"][dataset, head, cache.index(method)].astype(np.float64)
        if relative:
            series = series - reference
        mean, low, high = t_band(series)
        color, linestyle, name = STYLES[method]
        width = 2.5 if method == PRIMARY_METHOD else 1.35
        if plt.rcParams["font.size"] > 11:
            width = 3.4 if method == PRIMARY_METHOD else 2.0
        axis.fill_between(labels, scale * low, scale * high, color=color, alpha=0.14, linewidth=0)
        axis.plot(labels, scale * mean, color=color, linestyle=linestyle, linewidth=width, label=name)


def trace_limits(cache: Cache, head: str, methods: tuple[str, ...], relative: bool) -> dict[str, tuple[float, float]]:
    head_index = cache.head_index(head)
    limits = {}
    for dataset_index, dataset in enumerate(cache.datasets):
        bands = []
        reference = cache.curves["accuracy"][dataset_index, head_index, cache.primary].astype(np.float64)
        for method in methods:
            if relative and method == PRIMARY_METHOD:
                continue
            series = cache.curves["accuracy"][dataset_index, head_index, cache.index(method)].astype(np.float64)
            if relative:
                series = series - reference
            _mean, low, high = t_band(series)
            bands.append((100.0 * low, 100.0 * high))
        limits[dataset] = band_limits(bands, 0.6 if relative else 0.8)
    return limits


def union_limits(*maps: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    keys = maps[0]
    return {key: (min(item[key][0] for item in maps), max(item[key][1] for item in maps)) for key in keys}


class Gallery:
    def __init__(self, output: Path):
        self.output = output
        self.entries: list[dict] = []
        for folder in ("manuscript/figures", "supplementary/figures", "presentation/figures"):
            path = output / folder
            if path.exists():
                shutil.rmtree(path)
            path.mkdir(parents=True)

    def add(self, figure, section: str, stem: str, mode: str, caption: str, interpretation: str) -> None:
        folder = "presentation/figures" if mode == "presentation" else f"{section}/figures"
        save_figure(figure, self.output / folder / stem, mode)
        if mode == "manuscript":
            self.entries.append({"section": section, "stem": stem, "caption": caption, "interpretation": interpretation})


def plot_accuracy(cache: Cache, gallery: Gallery, mode: str, methods: tuple[str, ...], stem: str, section: str, limits: dict, relative: bool, note: str, caption: str, interpretation: str) -> None:
    apply_style(mode)
    figure, axes = make_axes(3, 3, mode)
    head_name = "masked" if stem.endswith("masked") else "dense"
    head = cache.head_index(head_name)
    for axis, dataset_index in zip(axes.ravel(), range(len(cache.datasets))):
        dataset = cache.datasets[dataset_index]
        if relative:
            axis.axhline(
                0.0,
                color=STYLES[PRIMARY_METHOD][0],
                linewidth=2.4,
                label=STYLES[PRIMARY_METHOD][2] if dataset_index == 0 else None,
            )
        draw_methods(axis, cache.labels, cache, dataset_index, head, methods, relative, 100.0)
        axis.set_xlim(40, 500)
        axis.set_ylim(*limits[dataset])
        axis.set_title(DISPLAY[dataset])
    for axis in axes[-1, :]:
        axis.set_xlabel("Labeled pool images")
    ylabel = "Difference (pp)" if relative else "Accuracy (%)"
    for axis in axes[:, 0]:
        axis.set_ylabel(ylabel)
    finish(figure, axes, mode, 3 if len(methods) <= 6 else 5, note)
    gallery.add(figure, section, stem, mode, caption, interpretation)


def plot_heatmap(gallery: Gallery, mode: str, grid: np.ndarray, methods: list[str], datasets: list[str], stem: str, section: str, center: float, label: str, caption: str, interpretation: str, sequential: bool = False) -> None:
    apply_style(mode)
    figure, axis = plt.subplots(figsize=(13.333, 7.5) if mode == "presentation" else (8.1, 5.6))
    if sequential:
        image = axis.imshow(grid, cmap="YlGnBu", aspect="auto")
    else:
        limit = max(float(np.max(np.abs(grid - center))), 1e-6)
        image = axis.imshow(grid, cmap="RdYlGn", norm=TwoSlopeNorm(vmin=center - limit, vcenter=center, vmax=center + limit), aspect="auto")
    axis.set_xticks(np.arange(len(datasets)))
    axis.set_xticklabels([DISPLAY[name] for name in datasets], rotation=55, ha="right")
    axis.set_yticks(np.arange(len(methods)))
    axis.set_yticklabels([STYLES[name][2] for name in methods])
    decimals = 1 if center == 0.0 else 3
    span = float(np.nanmax(grid) - np.nanmin(grid)) or 1.0
    limit = max(float(np.max(np.abs(grid - center))), 1e-6)
    for row in range(grid.shape[0]):
        for column in range(grid.shape[1]):
            value = float(grid[row, column])
            tone = (value - float(np.nanmin(grid))) / span if sequential else abs(value - center) / limit
            text = f"{0:.{decimals}f}" if abs(value) < 0.5 * 10 ** (-decimals) else f"{value:.{decimals}f}"
            axis.text(column, row, text, ha="center", va="center", fontsize=9 if mode == "presentation" else 6.5, color="white" if tone > 0.72 else "#111111")
    figure.colorbar(image, ax=axis, fraction=0.03, pad=0.02).set_label(label)
    if not sequential:
        axis.set_xlabel("Green: the competitor is above REALPIC. Red: it is below REALPIC.")
    figure.tight_layout()
    gallery.add(figure, section, stem, mode, caption, interpretation)


def plot_forest(gallery: Gallery, mode: str, rows: list[dict], stem: str, section: str, title: str, xlabel: str, scale: float, caption: str, interpretation: str) -> None:
    apply_style(mode)
    figure, axis = plt.subplots(figsize=(13.333, 7.5) if mode == "presentation" else (7.6, 0.38 * len(rows) + 1.1))
    positions = np.arange(len(rows))
    means = np.asarray([scale * float(row["mean"]) for row in rows])
    low = np.asarray([scale * float(row["ci95_low"]) for row in rows])
    high = np.asarray([scale * float(row["ci95_high"]) for row in rows])
    axis.errorbar(means, positions, xerr=[means - low, high - means], fmt="o", color="#D55E00", markersize=5, linewidth=1.3, capsize=2)
    axis.axvline(0.0, color="#222222", linewidth=0.7)
    labels = []
    for row in rows:
        holm = row.get("holm") or ""
        holm_text = "no Holm adjustment" if holm in {"", "not in the confirmatory family"} else f"Holm {float(holm):.2g}"
        method_name = row.get("method") or PRIMARY_METHOD
        left = STYLES.get(method_name, (None, None, method_name))[2]
        right = STYLES.get(row["baseline"], (None, None, row["baseline"]))[2]
        window = f"{row['window']}, " if row.get("window") else ""
        labels.append(f"{row['head']}, {window}{left} − {right} ({holm_text})")
    axis.set_yticks(positions)
    axis.set_yticklabels(labels)
    axis.invert_yaxis()
    span = float(np.max(high) - np.min(low)) if len(rows) else 1.0
    axis.set_xlim(float(np.min(low)) - 0.08 * span, float(np.max(high)) + 0.08 * span)
    axis.set_xlabel(xlabel)
    wrapped = "\n".join(textwrap.wrap(title, 58 if mode == "presentation" else 88))
    figure.suptitle(wrapped, fontsize=15 if mode == "presentation" else 10)
    figure.tight_layout(rect=(0, 0, 1, 0.90 if mode == "presentation" else 0.92))
    gallery.add(figure, section, stem, mode, caption, interpretation)


def efficiency_points(cache: Cache, head: str, method: str, milestone: float, joint: bool) -> list[float]:
    head_index = cache.head_index(head)
    method_index = cache.index(method)
    primary = cache.primary
    milestone_index = cache.milestones.index(milestone)
    dataset_values = []
    for dataset_index in range(len(cache.datasets)):
        replicate_values = []
        for replicate in range(cache.hits.shape[3]):
            ratios = []
            for seed in range(cache.hits.shape[4]):
                if cache.random_flat[dataset_index, head_index, replicate, seed]:
                    continue
                left = int(cache.hits[dataset_index, head_index, method_index, replicate, seed, milestone_index])
                right = int(cache.hits[dataset_index, head_index, primary, replicate, seed, milestone_index])
                if left < 0 or right < 0:
                    continue
                if joint and (left == SENTINEL or right == SENTINEL):
                    continue
                if right == 0:
                    continue
                ratios.append(left / right)
            if ratios:
                replicate_values.append(float(np.mean(ratios)))
        if replicate_values:
            dataset_values.append(float(np.mean(replicate_values)))
    return dataset_values


def representation_ratios(cache: Cache, head: str, method: str, milestone: float) -> list[float]:
    head_index = cache.head_index(head)
    method_index = cache.index(method)
    milestone_index = cache.milestones.index(milestone)
    values = []
    for dataset_index in range(len(cache.datasets)):
        for replicate in range(cache.hits.shape[3]):
            ratios = []
            for seed in range(cache.hits.shape[4]):
                if cache.random_flat[dataset_index, head_index, replicate, seed]:
                    continue
                left = int(cache.hits[dataset_index, head_index, method_index, replicate, seed, milestone_index])
                right = int(cache.hits[dataset_index, head_index, cache.primary, replicate, seed, milestone_index])
                if left == SENTINEL or right == SENTINEL or left < 0 or right <= 0:
                    continue
                ratios.append(left / right)
            if ratios:
                values.append(float(np.mean(ratios)))
    return values


def plot_efficiency(cache: Cache, gallery: Gallery, mode: str, methods: tuple[str, ...], head: str, stem: str, caption: str) -> None:
    apply_style(mode)
    competitors = [method for method in methods if method != PRIMARY_METHOD]
    figure, axes = make_axes(2, 4, mode, sharex=False, left=0.20)
    nonattainment = {(row["method"], float(row["milestone"])): row["nonattainment"] for row in nonattainment_rows(cache) if row["head"] == head}
    for column, milestone in enumerate(cache.milestones):
        samples = [efficiency_points(cache, head, method, milestone, joint=True) for method in competitors]
        axis = axes[0, column]
        shown = axis.boxplot(samples, orientation="horizontal", widths=0.55, patch_artist=True, showfliers=False, medianprops={"color": "#111111"})
        for patch in shown["boxes"]:
            patch.set_facecolor("#F4F4F4")
        for position, sample in enumerate(samples, start=1):
            axis.scatter(sample, np.full(len(sample), position), color="#0072B2", s=18 if mode == "presentation" else 12, zorder=3)
        axis.axvline(1.0, color="#D55E00", linewidth=1.0)
        axis.set_yticks(np.arange(1, len(competitors) + 1))
        axis.set_yticklabels([STYLES[method][2] for method in competitors] if column == 0 else [])
        axis.invert_yaxis()
        axis.set_title(f"{int(100 * milestone)}% of random growth")
        axis.set_xlabel("Labels / REALPIC labels")
        bar = axes[1, column]
        rates = [100.0 * nonattainment[(method, milestone)] for method in competitors]
        bar.barh(np.arange(len(competitors)), rates, color="#882255")
        bar.set_yticks(np.arange(len(competitors)))
        bar.set_yticklabels([STYLES[method][2] for method in competitors] if column == 0 else [])
        bar.invert_yaxis()
        bar.set_xlim(0, max(max(rates), 1.0) * 1.12)
        bar.set_xlabel("Nonattainment (%)")
    finish(figure, axes, mode, 1, f"{head}. Boxes use seeds where both the method and REALPIC reached the target.")
    gallery.add(figure, "manuscript", stem, mode, caption, "A ratio below 1 means the method reached the random-defined target with fewer labels than REALPIC. Joint attainment drops seeds that miss, so the box is a selected subset. The lower row is the prespecified nonattainment rate and does not treat 501 as a label count.")


def plot_runtime(cache: Cache, gallery: Gallery, mode: str) -> None:
    apply_style(mode)
    totals = cache.component_sums.sum(axis=5)
    figure, axes = make_axes(1, 2, mode, sharex=False)
    for axis, head, color in zip(axes.ravel(), cache.heads, ("#0072B2", "#D55E00")):
        head_index = cache.head_index(head)
        medians, lower, upper, labels = [], [], [], []
        for method in cache.methods:
            values = totals[:, head_index, cache.index(method)].ravel() / 60.0
            median = float(np.median(values))
            medians.append(median)
            lower.append(median - float(np.percentile(values, 25)))
            upper.append(float(np.percentile(values, 75)) - median)
            labels.append(f"{STYLES[method][2]} ({committee_size(head, method)})")
        positions = np.arange(len(cache.methods))
        axis.barh(positions, medians, color=color, xerr=[lower, upper], capsize=2, error_kw={"linewidth": 0.6, "ecolor": "#333333"})
        axis.set_yticks(positions)
        axis.set_yticklabels(labels)
        axis.invert_yaxis()
        axis.set_xlabel("Median trajectory time (minutes)")
        axis.set_title(f"{head}: 4 cores, 16 GB, medium")
    finish(figure, axes, mode, 1, "")
    gallery.add(figure, "manuscript", "fig_runtime_total", mode, "Median trajectory time with the interquartile range. The parenthetical count is the committee size.", "Pointwise rules and core-set draw no committee. Bootstrap uses 1,024 members on both heads. Other committee rules use 1,024 masked members and 8,192 dense members.")


def plot_step_time(cache: Cache, gallery: Gallery, mode: str) -> None:
    apply_style(mode)
    figure, axes = make_axes(1, 2, mode, sharex=True)
    for axis, head in zip(axes.ravel(), cache.heads):
        head_index = cache.head_index(head)
        for method in cache.methods:
            pieces = [cache.curves[name][:, head_index, cache.index(method)].astype(np.float64).mean(axis=1) for name in ("fit_seconds", "committee_seconds", "score_seconds", "evaluate_seconds")]
            total = np.sum(np.stack(pieces, axis=0), axis=0)
            mean, low, high = t_band(total)
            color, linestyle, name = STYLES[method]
            width = 2.6 if method == PRIMARY_METHOD else 1.4
            axis.plot(cache.labels, mean, color=color, linestyle=linestyle, linewidth=width, label=name)
            axis.fill_between(cache.labels, low, high, color=color, alpha=0.08, linewidth=0)
        axis.set_xlim(40, 500)
        axis.set_title(f"{head}, REALPIC committee {committee_size(head, PRIMARY_METHOD)}")
        axis.set_xlabel("Labeled pool images")
    axes[0, 0].set_ylabel("Seconds per recorded step")
    finish(figure, axes, mode, 5, "Bands are t intervals across the nine dataset means.")
    gallery.add(figure, "manuscript", "fig_runtime_per_query", mode, "Seconds per recorded step as the labeled pool grows. The band is the interval across dataset means.", "The committee size in the title is REALPIC's. Component sizes differ by rule and are printed on the total-time figure.")


def plot_volume(cache: Cache, gallery: Gallery, mode: str) -> None:
    apply_style(mode)
    figure, axis = plt.subplots(figsize=(13.333, 7.5) if mode == "presentation" else (6.4, 3.8))
    for head, color in (("masked", "#CC79A7"), ("dense", "#D55E00")):
        change = cache.curves["log_volume_change"][:, cache.head_index(head), cache.primary].astype(np.float64) / HEAD_DIMENSION[head]
        dataset_means = change.mean(axis=1)
        mean, low, high = t_band(dataset_means)
        axis.fill_between(cache.labels, low, high, color=color, alpha=0.18, linewidth=0)
        axis.plot(cache.labels, mean, color=color, linewidth=2.2, label=f"{head}, d = {HEAD_DIMENSION[head]}")
    axis.set_xlim(40, 500)
    axis.set_xlabel("Labeled pool images")
    axis.set_ylabel("Log-volume change per dimension")
    axis.legend(frameon=False, loc="lower right")
    axis.set_title("REALPIC ε = 0.10. Division by dimension is a display normalization.")
    figure.tight_layout()
    gallery.add(figure, "manuscript", "fig_log_volume_normalized", mode, "Change in log volume from 40 labels, divided by the head dimension. The band is the interval across the nine dataset means.", "The recorded series is the undivided change. Dividing by 160 or 1,600 puts the two heads on one axis and is not a new estimand.")


def plot_diversity(cache: Cache, gallery: Gallery, mode: str, head: str) -> None:
    apply_style(mode)
    methods = [method for method in cache.methods if committee_size(head, method) > 0]
    figure, axes = make_axes(1, 3, mode, sharex=True)
    metric_names = ("Pairwise Hamming", "Unique signatures", "Effective committee size")
    head_index = cache.head_index(head)
    for metric_index, axis in enumerate(axes.ravel()):
        for method in methods:
            values = cache.diversity[:, head_index, cache.index(method), :, :, :, metric_index]
            center = np.nanmean(np.nanmean(np.nanmean(values, axis=2), axis=1), axis=0)
            color, linestyle, name = STYLES[method]
            axis.plot(cache.diversity_labels[:-1], center[:-1], color=color, linestyle=linestyle, marker="o", linewidth=1.5, label=name)
            axis.scatter([cache.diversity_labels[-1]], [center[-1]], color=color, marker="D", s=28, zorder=3)
        axis.set_xlim(0, 640)
        axis.set_xticks(cache.diversity_labels)
        axis.set_title(metric_names[metric_index])
        axis.set_xlabel("Labels")
    finish(figure, axes, mode, 4, f"{head}. Diamonds at 500 use a different measurement.")
    gallery.add(figure, "manuscript", f"fig_diversity_{head}", mode, f"{head} predictive diversity at the recorded checkpoints. Circles use the acquisition committee on the unlabeled pool. Diamonds at 500 use a side-stream committee on all 1,000 pool images.", "Random, margin, leverage, and core-set draw no committee, so they are absent. Gaussian-head BALD and Rashomon-BALD are present here and absent from the every-query disagreement figure. Bootstrap on the dense head uses 1,024 members rather than 8,192.")


def plot_disagreement(cache: Cache, gallery: Gallery, mode: str, head: str) -> None:
    apply_style(mode)
    figure, axes = make_axes(3, 3, mode)
    head_index = cache.head_index(head)
    recorded = [method for method in cache.methods if np.isfinite(cache.curves["disagreement"][:, head_index, cache.index(method)]).any()]
    for axis, dataset_index in zip(axes.ravel(), range(len(cache.datasets))):
        for method in recorded:
            series = cache.curves["disagreement"][dataset_index, head_index, cache.index(method)].astype(np.float64)
            mean, low, high = t_band(series)
            color, linestyle, name = STYLES[method]
            axis.plot(cache.labels, mean, color=color, linestyle=linestyle, linewidth=1.4, label=name)
            axis.fill_between(cache.labels, low, high, color=color, alpha=0.1, linewidth=0)
        axis.set_xlim(40, 499)
        axis.set_title(DISPLAY[cache.datasets[dataset_index]])
    for axis in axes[-1, :]:
        axis.set_xlabel("Labeled pool images")
    for axis in axes[:, 0]:
        axis.set_ylabel("Disagreement")
    finish(figure, axes, mode, 4, f"{head}. Y-axis scales differ. BALD queries are not in this figure.")
    gallery.add(figure, "manuscript", f"fig_disagreement_{head}", mode, f"{head} mean pairwise hard-label disagreement on the unlabeled pool, for vote-entropy scores only.", "Gaussian-head BALD and Rashomon-BALD do not store this field. Their Hamming distance is in the diversity figure at five checkpoints. The series stops at 499 labels because the final evaluation does not score a query. The value is not interpolated.")


def plot_interaction(cache: Cache, gallery: Gallery, mode: str) -> None:
    apply_style(mode)
    window = cache.window["40-500"]
    cells = (("uniform", "vote entropy", "quadratic_eps0.10"), ("gaussian", "vote entropy", "gaussian_qbc"), ("uniform", "BALD", "rashomon_bald"), ("gaussian", "BALD", "gaussian_head_bald"))
    figure, axes = make_axes(1, 2, mode, sharex=True)
    for axis, head in zip(axes.ravel(), cache.heads):
        for score, color, marker in (("vote entropy", "#0072B2", "o"), ("BALD", "#882255", "D")):
            xs, means, lows, highs = [], [], [], []
            for position, (law, score_name, method) in enumerate(cells):
                if score_name != score:
                    continue
                replicate = np.mean(cache.accuracy_area[:, cache.head_index(head), cache.index(method), :, :, window], axis=2)
                estimate = nested_mean(replicate)
                xs.append(0 if law == "uniform" else 1)
                means.append(100.0 * float(estimate["mean"]))
                lows.append(100.0 * float(estimate["ci95_low"]))
                highs.append(100.0 * float(estimate["ci95_high"]))
            means_array = np.asarray(means)
            axis.errorbar(xs, means_array, yerr=[means_array - lows, np.asarray(highs) - means_array], fmt=marker, color=color, linewidth=1.6, markersize=7, capsize=3, label=score)
            axis.plot(xs, means_array, color=color, linewidth=1.4)
        axis.set_xticks([0, 1])
        axis.set_xticklabels(["Uniform\nRashomon", "Covariance-matched\nGaussian"])
        axis.set_title(head)
        axis.set_ylabel("Accuracy area (pp)")
    finish(figure, axes, mode, 2, "Absolute areas. The interaction contrast is exploratory.")
    gallery.add(figure, "manuscript", "fig_interaction", mode, "Launched two-by-two of sampling law and score. Points are absolute 40-to-500 accuracy areas.", "Vote entropy is REALPIC and Gaussian query-by-committee. BALD is Rashomon-BALD and Gaussian-head BALD. The interaction contrast is in interaction.csv and is not in a Holm family.")


def plot_series_grid(cache: Cache, gallery: Gallery, mode: str, key: str, methods: tuple[str, ...], head: str, stem: str, ylabel: str, scale: float, caption: str, interpretation: str, minimum_pad: float = 0.4) -> None:
    apply_style(mode)
    figure, axes = make_axes(3, 3, mode)
    head_index = cache.head_index(head)
    limits = {}
    for dataset_index, dataset in enumerate(cache.datasets):
        bands = []
        for method in methods:
            _mean, low, high = t_band(cache.curves[key][dataset_index, head_index, cache.index(method)].astype(np.float64))
            bands.append((scale * low, scale * high))
        limits[dataset] = band_limits(bands, minimum_pad)
    for axis, dataset_index in zip(axes.ravel(), range(len(cache.datasets))):
        dataset = cache.datasets[dataset_index]
        for method in methods:
            mean, low, high = t_band(cache.curves[key][dataset_index, head_index, cache.index(method)].astype(np.float64))
            color, linestyle, name = STYLES[method]
            width = 2.5 if method == PRIMARY_METHOD else 1.35
            axis.fill_between(cache.labels, scale * low, scale * high, color=color, alpha=0.13, linewidth=0)
            axis.plot(cache.labels, scale * mean, color=color, linestyle=linestyle, linewidth=width, label=name)
        axis.set_xlim(40, 500)
        axis.set_ylim(*limits[dataset])
        axis.set_title(DISPLAY[dataset])
    for axis in axes[-1, :]:
        axis.set_xlabel("Labeled pool images")
    for axis in axes[:, 0]:
        axis.set_ylabel(ylabel)
    finish(figure, axes, mode, 5, "Y-axis scales differ across datasets.")
    gallery.add(figure, "manuscript", stem, mode, caption, interpretation)


def endpoint_grids(cache: Cache) -> tuple[list[dict], list[np.ndarray]]:
    rows = []
    matrices = []
    for label in (100, 200, 500):
        slot = int(label - 40)
        accuracy = cache.curves["accuracy"][:, :, :, :, slot].astype(np.float64)
        for head_index, head in enumerate(cache.heads):
            methods = [method for method in cache.methods if method != PRIMARY_METHOD]
            difference = np.zeros((len(methods), len(cache.datasets)))
            absolute = np.zeros((len(cache.methods), len(cache.datasets)))
            for method_index, method in enumerate(cache.methods):
                for dataset_index in range(len(cache.datasets)):
                    absolute[method_index, dataset_index] = 100.0 * float(np.mean(accuracy[dataset_index, head_index, method_index]))
            for method_index, method in enumerate(methods):
                paired = accuracy[:, head_index, cache.index(method)] - accuracy[:, head_index, cache.primary]
                for dataset_index in range(len(cache.datasets)):
                    difference[method_index, dataset_index] = 100.0 * float(np.mean(paired[dataset_index]))
                estimate = nested_mean(paired)
                rows.append({
                    "labels": label,
                    "head": head,
                    "method": method,
                    "difference_pp": 100.0 * float(estimate["mean"]),
                    "ci95_low_pp": 100.0 * float(estimate["ci95_low"]),
                    "ci95_high_pp": 100.0 * float(estimate["ci95_high"]),
                    "p_value": float(estimate["p_value"]),
                    "status": "exploratory endpoint contrast; it does not replace the 40-to-500 AULC family",
                })
            matrices.append((label, head, methods, difference, cache.methods, absolute))
    return rows, matrices


def aulc_grids(cache: Cache) -> tuple[list[dict], list[dict]]:
    window = cache.window["40-500"]
    difference_rows, ratio_rows = [], []
    methods = [method for method in cache.methods if method != PRIMARY_METHOD]
    diff = np.mean(cache.accuracy_area - cache.accuracy_area[:, :, cache.primary : cache.primary + 1], axis=4)
    denominator = cache.accuracy_area[:, :, cache.primary : cache.primary + 1]
    valid = np.broadcast_to(denominator != 0.0, cache.accuracy_area.shape)
    ratio = np.divide(cache.accuracy_area, denominator, out=np.full_like(cache.accuracy_area, np.nan), where=valid)
    ratio_rep = np.nanmean(ratio, axis=4)
    for head_index, head in enumerate(cache.heads):
        for method in methods:
            for dataset_index, dataset in enumerate(cache.datasets):
                diff_values = diff[dataset_index, head_index, cache.index(method), :, window]
                ratio_values = ratio_rep[dataset_index, head_index, cache.index(method), :, window]
                difference_rows.append({"dataset": dataset, "head": head, "method": method, "window": "40-500", "difference_pp": 100.0 * float(np.mean(diff_values)), "sign": "competitor minus REALPIC", "status": "descriptive per-dataset display; not an additional Holm test"})
                ratio_rows.append({"dataset": dataset, "head": head, "method": method, "window": "40-500", "ratio": float(np.mean(ratio_values)), "reading": "below 1 means REALPIC has the larger area", "status": "prespecified ratio, shown per dataset"})
    return difference_rows, ratio_rows


def restricted_horizon_rows(cache: Cache) -> list[dict]:
    """Ratio of sentinel-coded hitting times. 501 is not an observed label count."""
    rows = []
    for head_index, head in enumerate(cache.heads):
        for method in cache.methods:
            if method == PRIMARY_METHOD:
                continue
            method_index = cache.index(method)
            for milestone_index, milestone in enumerate(cache.milestones):
                dataset_means = []
                method_misses = []
                reference_misses = []
                joint = []
                for dataset_index in range(len(cache.datasets)):
                    replicate_means = []
                    replicate_method_miss = []
                    replicate_reference_miss = []
                    replicate_joint = []
                    for replicate in range(cache.hits.shape[3]):
                        ratios = []
                        method_flags = []
                        reference_flags = []
                        joint_flags = []
                        for seed in range(cache.hits.shape[4]):
                            if cache.random_flat[dataset_index, head_index, replicate, seed]:
                                continue
                            left = int(cache.hits[dataset_index, head_index, method_index, replicate, seed, milestone_index])
                            right = int(cache.hits[dataset_index, head_index, cache.primary, replicate, seed, milestone_index])
                            if left < 0 or right <= 0:
                                continue
                            ratios.append(left / right)
                            method_flags.append(float(left == SENTINEL))
                            reference_flags.append(float(right == SENTINEL))
                            joint_flags.append(float(left != SENTINEL and right != SENTINEL))
                        if ratios:
                            replicate_means.append(float(np.mean(ratios)))
                            replicate_method_miss.append(float(np.mean(method_flags)))
                            replicate_reference_miss.append(float(np.mean(reference_flags)))
                            replicate_joint.append(float(np.mean(joint_flags)))
                    if len(replicate_means) >= 2:
                        dataset_means.append(float(np.mean(replicate_means)))
                        method_misses.append(float(np.mean(replicate_method_miss)))
                        reference_misses.append(float(np.mean(replicate_reference_miss)))
                        joint.append(float(np.mean(replicate_joint)))
                rows.append({
                    "head": head,
                    "method": method,
                    "milestone": milestone,
                    "sentinel_ratio_mean": float(np.mean(dataset_means)),
                    "method_nonattainment": float(np.mean(method_misses)),
                    "realpic_nonattainment": float(np.mean(reference_misses)),
                    "joint_attainment": float(np.mean(joint)),
                    "sentinel": SENTINEL,
                    "reading": "The ratio uses 501 when a curve has not reached the random-defined target by 500 labels. 501 is a restricted-horizon sentinel, not an observed labeling requirement.",
                })
    return rows


def epsilon_versus_realpic(cache: Cache) -> list[dict]:
    window = cache.window["40-500"]
    rows = []
    for head_index, head in enumerate(cache.heads):
        for method in EPSILON_METHODS:
            if method == PRIMARY_METHOD:
                continue
            paired = np.mean(
                cache.accuracy_area[:, head_index, cache.index(method), :, :, window]
                - cache.accuracy_area[:, head_index, cache.primary, :, :, window],
                axis=2,
            )
            estimate = nested_mean(paired)
            rows.append({
                "head": head,
                "method": method,
                "baseline": PRIMARY_METHOD,
                "window": "40-500",
                "mean": float(estimate["mean"]),
                "ci95_low": float(estimate["ci95_low"]),
                "ci95_high": float(estimate["ci95_high"]),
                "p_value": float(estimate["p_value"]),
                "holm": "not in the confirmatory family",
                "status": "exploratory contrast of another radius minus REALPIC; the prespecified epsilon family compares each radius with random",
            })
    return rows


def check_published_exploratory(cache: Cache, output: Path, epsilon_rows: list[dict]) -> None:
    path = output / "data" / "epsilon_versus_010.csv"
    if not path.exists():
        return
    for stored, fresh in zip(read_csv(path), epsilon_rows, strict=True):
        gap = abs(float(stored["difference_pp"]) - 100.0 * float(fresh["mean"]))
        if gap > 1e-6:
            raise RuntimeError(f"epsilon-versus-0.10 changed for {stored['head']} {stored['method']}: {gap}")
    interaction = output / "data" / "interaction.csv"
    if not interaction.exists():
        return
    stored_rows = read_csv(interaction)
    window = cache.window["40-500"]
    for row in stored_rows:
        if row["method"] == "exploratory_interaction":
            continue
        replicate = np.mean(cache.accuracy_area[:, cache.head_index(row["head"]), cache.index(row["method"]), :, :, window], axis=2)
        estimate = nested_mean(replicate)
        gap = abs(100.0 * float(estimate["mean"]) - float(row["accuracy_area_pp"]))
        if gap > 1e-6:
            raise RuntimeError(f"interaction cell changed for {row['head']} {row['method']}: {gap}")


def plot_representation_efficiency(cache: Cache, gallery: Gallery, methods: tuple[str, ...], head: str, stem: str) -> None:
    apply_style("manuscript")
    competitors = [method for method in methods if method != PRIMARY_METHOD]
    figure, axes = make_axes(1, 4, "manuscript", sharex=False)
    for column, milestone in enumerate(cache.milestones):
        samples = [representation_ratios(cache, head, method, milestone) for method in competitors]
        axis = axes[0, column]
        shown = axis.boxplot(
            [sample if sample else [np.nan] for sample in samples],
            orientation="horizontal",
            widths=0.55,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#111111"},
        )
        for patch in shown["boxes"]:
            patch.set_facecolor("#F4F4F4")
        for position, sample in enumerate(samples, start=1):
            if sample:
                axis.scatter(sample, np.full(len(sample), position), color="#0072B2", s=10, alpha=0.7, zorder=3)
        axis.axvline(1.0, color="#D55E00", linewidth=1.0)
        axis.set_yticks(np.arange(1, len(competitors) + 1))
        axis.set_yticklabels([STYLES[method][2] for method in competitors] if column == 0 else [])
        axis.invert_yaxis()
        axis.set_title(f"{int(100 * milestone)}% of random growth")
        axis.set_xlabel("Labels / REALPIC labels")
    finish(figure, axes, "manuscript", 1, f"{head}. Each point is one representation, averaged over jointly attained seeds.")
    gallery.add(
        figure,
        "supplementary",
        stem,
        "manuscript",
        f"{head} representation-level label-efficiency ratios against REALPIC. Points are included only when both curves reached the random-defined target.",
        "This is a selected subset. The nonattainment rate in the manuscript figure is the unrestricted description. A representation with no jointly attained seed is omitted rather than filled in.",
    )


def plot_volume_by_epsilon(cache: Cache, gallery: Gallery) -> None:
    apply_style("manuscript")
    figure, axes = make_axes(1, 2, "manuscript")
    for axis, head in zip(axes.ravel(), cache.heads):
        head_index = cache.head_index(head)
        for method in EPSILON_METHODS:
            change = cache.curves["log_volume_change"][:, head_index, cache.index(method)].astype(np.float64) / HEAD_DIMENSION[head]
            mean, low, high = t_band(change.mean(axis=1))
            color, linestyle, name = STYLES[method]
            width = 2.4 if method == PRIMARY_METHOD else 1.3
            axis.fill_between(cache.labels, low, high, color=color, alpha=0.12, linewidth=0)
            axis.plot(cache.labels, mean, color=color, linestyle=linestyle, linewidth=width, label=name)
        axis.set_xlim(40, 500)
        axis.set_title(f"{head}, d = {HEAD_DIMENSION[head]}")
        axis.set_xlabel("Labeled pool images")
        axis.set_ylabel("Log-volume change per dimension")
    finish(figure, axes, "manuscript", 4, "Each quadratic rule uses its own epsilon. The band is across dataset means.")
    gallery.add(
        figure,
        "supplementary",
        "fig_log_volume_by_epsilon",
        "manuscript",
        "Dimension-normalized log-volume change for the four launched radii. Division by the head dimension is a display choice.",
        "The recorded series is the undivided change from the volume at 40 labels. Rules other than these four use the epsilon 0.10 volume and are on the manuscript figure.",
    )


def plot_runtime_components(cache: Cache, gallery: Gallery) -> None:
    apply_style("manuscript")
    names = ("fit_seconds", "committee_seconds", "score_seconds", "evaluate_seconds")
    pretty = ("Fit", "Committee", "Score", "Evaluate")
    figure, axes = make_axes(1, 2, "manuscript")
    for axis, head in zip(axes.ravel(), cache.heads):
        head_index = cache.head_index(head)
        for name, label, color in zip(names, pretty, ("#0072B2", "#D55E00", "#009E73", "#332288")):
            series = cache.curves[name][:, head_index, cache.primary].astype(np.float64).mean(axis=1)
            mean, low, high = t_band(series)
            axis.fill_between(cache.labels, low, high, color=color, alpha=0.12, linewidth=0)
            axis.plot(cache.labels, mean, color=color, linewidth=1.6, label=label)
        axis.set_xlim(40, 500)
        axis.set_title(f"{head}, REALPIC committee {committee_size(head, PRIMARY_METHOD)}")
        axis.set_xlabel("Labeled pool images")
        axis.set_ylabel("Seconds per recorded step")
    finish(figure, axes, "manuscript", 4, "Bands are t intervals across the nine dataset means.")
    gallery.add(
        figure,
        "supplementary",
        "fig_runtime_components_realpic",
        "manuscript",
        "REALPIC seconds per recorded step, split into fit, committee, score, and evaluate.",
        "The manuscript total adds these four recorded fields. Stacked medians are not the median of the sum, so this figure shows means.",
    )


def write_endpoint_table(path: Path, rows: list[dict]) -> None:
    chosen = [row for row in rows if int(row["labels"]) == 500]
    lines = [
        "% Exploratory final-accuracy contrasts. They do not replace the 40-to-500 AULC analysis.",
        "\\begin{tabular}{llrrr}",
        "\\hline",
        "Head & Method & Difference (pp) & 95\\% low & 95\\% high \\\\",
        "\\hline",
    ]
    for row in chosen:
        name = STYLES[row["method"]][2].replace("ε", "$\\varepsilon$")
        lines.append(
            f"{row['head']} & {name} & {row['difference_pp']:.2f} & {row['ci95_low_pp']:.2f} & {row['ci95_high_pp']:.2f} \\\\"
        )
    lines.extend(["\\hline", "\\end{tabular}", ""])
    path.write_text("\n".join(lines))


def write_documents(gallery: Gallery, output: Path) -> None:
    for section in ("manuscript", "supplementary", "presentation"):
        rows = [item for item in gallery.entries if item["section"] == section or (section == "presentation" and item["section"] == "manuscript")]
        lines = [f"% Captions for the {section} figures. PDF and PNG are both written by the script.", ""]
        folder = "presentation/figures" if section == "presentation" else f"{section}/figures"
        seen = set()
        for item in rows:
            if section == "presentation" and item["stem"] in seen:
                continue
            if section != "presentation" and item["section"] != section:
                continue
            seen.add(item["stem"])
            caption = item["caption"].replace("%", "\\%").replace("&", "\\&")
            lines.extend([
                "\\begin{figure}",
                "\\centering",
                f"\\includegraphics[width=\\textwidth]{{{item['stem']}.pdf}}",
                f"\\caption{{{caption}}}",
                "\\end{figure}",
                "",
            ])
        (output / folder).parent.joinpath("captions.tex").write_text("\n".join(lines))
    inventory = ["# Figure inventory", "", "Every file is written by `build_realpic_figures.py`. PDF and PNG are a pair. Presentation files are 13.333 by 7.5 inches.", ""]
    for item in gallery.entries:
        inventory.extend([f"## {item['section']}/{item['stem']}", "", item["caption"], "", item["interpretation"], ""])
    (output / "inventory.md").write_text("\n".join(inventory))


def build(cache: Cache, locked: Path, output: Path) -> dict:
    report = validate(cache, locked)
    gallery = Gallery(output)
    data = output / "data"
    independent = {head: trace_limits(cache, head, PRIMARY_METHODS, False) for head in cache.heads}
    matched = union_limits(independent["masked"], independent["dense"])
    relative_limits = {head: trace_limits(cache, head, PRIMARY_METHODS, True) for head in cache.heads}
    comprehensive_limits = {head: trace_limits(cache, head, tuple(cache.methods), False) for head in cache.heads}
    notes = {
        "own": "Y-axis scales differ across datasets.",
        "matched": "Each dataset uses the same y-axis for masked and dense. Scales differ across datasets.",
    }
    for mode in ("manuscript", "presentation"):
        for head in cache.heads:
            plot_accuracy(cache, gallery, mode, PRIMARY_METHODS, f"fig_accuracy_primary_{head}", "manuscript", independent[head], False, notes["own"], f"{head} official-test accuracy for the primary comparison, including margin. REALPIC is the thick line. Bands are pointwise 95% intervals across representation means.", "Seeds are averaged inside each representation before the interval is formed. The intervals are not simultaneous over labels. Y-axis limits are chosen from the displayed curves and bands for that dataset.")
            plot_accuracy(cache, gallery, mode, PRIMARY_METHODS, f"fig_accuracy_matched_{head}", "manuscript", matched, False, notes["matched"], f"{head} official-test accuracy with the y-axis matched to the other architecture for each dataset.", "Use this pair to compare architectures. A dataset has one shared range. Datasets still use different ranges.")
            plot_accuracy(cache, gallery, mode, PRIMARY_METHODS, f"fig_accuracy_relative_{head}", "manuscript", relative_limits[head], True, notes["own"], f"{head} accuracy minus REALPIC, in percentage points. The horizontal line is zero. Bands use paired representation-level differences.", "A negative value means the competitor is below REALPIC. This sign is the opposite of the confirmatory forests.")
            plot_series_grid(cache, gallery, mode, "reference_agreement", PRIMARY_METHODS, head, f"fig_reference_agreement_{head}", "Agreement (%)", 100.0, f"{head} agreement with the quadratic head fit on all 1,000 pool labels, measured on the official test set.", "Agreement is recorded after the query is chosen. It is not an acquisition score. The axis is that fraction, shown as a percentage.")
            plot_series_grid(cache, gallery, mode, "mse", PRIMARY_METHODS, head, f"fig_squared_error_{head}", "Squared error", 1.0, f"{head} squared-score error of the ridge minimizer on the labels that rule acquired.", "Squared-error areas stay outside both Holm families. The band is the pointwise representation-level interval.", minimum_pad=0.02)
            plot_diversity(cache, gallery, mode, head)
            plot_disagreement(cache, gallery, mode, head)
            plot_accuracy(cache, gallery, mode, EPSILON_METHODS, f"fig_epsilon_traces_{head}", "manuscript", trace_limits(cache, head, EPSILON_METHODS, False), False, notes["own"], f"{head} epsilon sensitivity traces. REALPIC at 0.10 is the thick line.", "These are the four launched radii. The prespecified epsilon family compares each radius with random. A contrast against 0.10 is exploratory.")
        plot_runtime(cache, gallery, mode)
        plot_step_time(cache, gallery, mode)
        plot_volume(cache, gallery, mode)
        plot_interaction(cache, gallery, mode)
        for group_name, methods in (("conventional", CONVENTIONAL_METHODS), ("committee", COMMITTEE_METHODS), ("epsilon", EPSILON_METHODS)):
            for head in cache.heads:
                plot_efficiency(cache, gallery, mode, methods, head, f"fig_efficiency_{group_name}_{head}", f"{head} {group_name} rules. The denominator is REALPIC. The target is still defined by the paired random curve. Boxes are jointly attained seeds. Points are the nine dataset means.")
    difference_rows, ratio_rows = aulc_grids(cache)
    endpoint_rows, matrices = endpoint_grids(cache)
    for mode in ("manuscript", "presentation"):
        for head in cache.heads:
            methods = [method for method in cache.methods if method != PRIMARY_METHOD]
            diff = np.zeros((len(methods), len(cache.datasets)))
            ratio = np.zeros_like(diff)
            for row in difference_rows:
                if row["head"] == head:
                    diff[methods.index(row["method"]), cache.datasets.index(row["dataset"])] = row["difference_pp"]
            for row in ratio_rows:
                if row["head"] == head:
                    ratio[methods.index(row["method"]), cache.datasets.index(row["dataset"])] = row["ratio"]
            plot_heatmap(gallery, mode, diff, methods, cache.datasets, f"fig_aulc_difference_{head}", "manuscript", 0.0, "40–500 area, competitor minus REALPIC (percentage points)", f"{head} prespecified 40-to-500 accuracy area, competitor minus REALPIC.", "Red means the competitor is below REALPIC. Green means it is above. A cell is a dataset mean, not a new test. The confirmatory analysis remains the equal-weight area contrast.")
            plot_heatmap(gallery, mode, ratio, methods, cache.datasets, f"fig_aulc_ratio_{head}", "manuscript", 1.0, "40–500 area ratio, competitor / REALPIC", f"{head} ratio of 40-to-500 accuracy areas, competitor over REALPIC.", "A ratio below 1 means REALPIC has the larger area. This is the prespecified ratio, drawn per dataset.")
        contrasts = read_csv(locked / "expansion_contrasts.csv")
        forest_calls = (
            ("primary", "fig_forest_primary", "Confirmatory primary family. Positive means REALPIC has the larger 40–500 area.", "The four confirmatory tests. Holm values are the stored family values."),
            ("new_method", "fig_forest_new_methods", "Confirmatory new-method family. Positive means REALPIC has the larger 40–500 area.", "Holm adjustment is within this family only."),
            ("secondary", "fig_forest_secondary", "Prespecified secondary family. Positive means REALPIC has the larger 40–500 area.", "Anchored bootstrap, margin, and leverage. Holm adjustment is within this family only."),
        )
        for family, stem, title, interpretation in forest_calls:
            plot_forest(gallery, mode, [row for row in contrasts if row["family"] == family], stem, "manuscript", title, "REALPIC minus baseline (percentage points)", 100.0, title, interpretation)
        plot_forest(gallery, mode, [row for row in contrasts if row["family"] == "sensitivity"], "fig_sensitivity_seven", "manuscript", "Seven-dataset sensitivity. Positive means REALPIC has the larger area.", "REALPIC minus baseline (percentage points)", 100.0, "Prespecified sensitivity, dropping Imagenette and Imagewoof.", "It does not replace the nine-dataset family.")
        plot_forest(gallery, mode, [row for row in contrasts if row["family"].startswith("epsilon_")], "fig_forest_epsilon_versus_random", "manuscript", "Prespecified epsilon sweep. Positive means that radius has the larger area than random.", "Radius minus random (percentage points)", 100.0, "Each launched radius minus random, Holm-adjusted within the head.", "This family does not replace epsilon 0.10.")
        windows = read_csv(locked / "window_descriptions.csv")
        for baseline, stem, title in (
            ("random", "fig_windows_versus_random", "REALPIC minus random on the prespecified windows. Not in the confirmatory family."),
            ("ordinary_bootstrap", "fig_windows_versus_bootstrap", "REALPIC minus ordinary bootstrap on the prespecified windows. Not in the confirmatory family."),
        ):
            plot_forest(gallery, mode, [row for row in windows if row["baseline"] == baseline], stem, "manuscript", title, "REALPIC minus baseline (percentage points)", 100.0, title, "The stored windows are 40–100, 40–200, and 200–500. The 40–500 contrast is the confirmatory primary family. The late ordinary-bootstrap intervals include zero.")
    for label, head, methods, difference, all_methods, absolute in matrices:
        plot_heatmap(gallery, "manuscript", difference, methods, cache.datasets, f"fig_endpoint_difference_{label}_{head}", "supplementary", 0.0, f"Accuracy at {label} labels, competitor minus REALPIC (percentage points)", f"Exploratory accuracy difference at {label} labels, {head} head.", "This is not the confirmatory area. The 40-to-500 AULC analysis is unchanged.")
        plot_heatmap(gallery, "manuscript", absolute, list(all_methods), cache.datasets, f"fig_endpoint_absolute_{label}_{head}", "supplementary", 0.0, f"Official-test accuracy at {label} labels (%)", f"Exploratory absolute accuracy at {label} labels, {head} head.", "Color shows the accuracy level. It is not a comparison with REALPIC.", sequential=True)
    relative_all = {head: trace_limits(cache, head, tuple(cache.methods), True) for head in cache.heads}
    for head in cache.heads:
        plot_accuracy(cache, gallery, "manuscript", tuple(cache.methods), f"fig_accuracy_comprehensive_{head}", "supplementary", comprehensive_limits[head], False, notes["own"], f"{head} accuracy for every launched rule. Y-axis scales differ across datasets.", "REALPIC remains the thick line. Line style separates rules whose curves lie close together, including Gaussian query-by-committee and continuous BREAL.")
        plot_accuracy(cache, gallery, "manuscript", tuple(cache.methods), f"fig_accuracy_relative_comprehensive_{head}", "supplementary", relative_all[head], True, notes["own"], f"{head} accuracy of every launched rule minus REALPIC, in percentage points. The orange line is zero.", "Bands are paired representation-level differences. Y-axis scales differ across datasets.")
        for group_name, methods in (("conventional", CONVENTIONAL_METHODS), ("committee", COMMITTEE_METHODS), ("epsilon", EPSILON_METHODS)):
            plot_representation_efficiency(cache, gallery, methods, head, f"fig_efficiency_representations_{group_name}_{head}")
    plot_volume_by_epsilon(cache, gallery)
    plot_runtime_components(cache, gallery)
    epsilon_rows = epsilon_versus_realpic(cache)
    check_published_exploratory(cache, output, epsilon_rows)
    plot_forest(
        gallery,
        "manuscript",
        epsilon_rows,
        "fig_forest_epsilon_versus_realpic",
        "supplementary",
        "Exploratory. Positive means that radius has the larger area than REALPIC. No Holm adjustment.",
        "Radius minus REALPIC (percentage points)",
        100.0,
        "Exploratory contrast of the other launched radii against REALPIC at epsilon 0.10.",
        "The prespecified epsilon family compares each radius with random. This figure does not replace that family.",
    )
    write_csv(data / "aulc_difference_by_dataset.csv", difference_rows)
    write_csv(data / "aulc_ratio_by_dataset.csv", ratio_rows)
    write_csv(data / "endpoint_accuracy_contrasts.csv", endpoint_rows)
    write_csv(data / "label_efficiency_nonattainment.csv", nonattainment_rows(cache))
    representation_rows = []
    for head in cache.heads:
        for method in cache.methods:
            if method == PRIMARY_METHOD:
                continue
            for milestone in cache.milestones:
                for value in representation_ratios(cache, head, method, milestone):
                    representation_rows.append({"head": head, "method": method, "milestone": milestone, "representation_mean_ratio_vs_realpic": value, "comparison": "jointly attained", "selection_note": "Seeds are included only when both the method and REALPIC reached the random-defined target."})
    write_csv(data / "label_efficiency_representation_vs_realpic.csv", representation_rows)
    write_csv(data / "label_efficiency_restricted_horizon_vs_realpic.csv", restricted_horizon_rows(cache))
    write_csv(
        data / "epsilon_versus_realpic_exploratory.csv",
        [{**row, "difference_pp": 100.0 * row["mean"], "ci95_low_pp": 100.0 * row["ci95_low"], "ci95_high_pp": 100.0 * row["ci95_high"]} for row in epsilon_rows],
    )
    write_endpoint_table(output / "supplementary" / "final_accuracy_contrasts.tex", endpoint_rows)
    (output / "validation.json").write_text(json.dumps(report, indent=2))
    write_documents(gallery, output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--locked-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = build(Cache(args.cache), args.locked_data, args.output)
    print(f"REALPIC_FIGURES_OK max_abs_gap={report['max_abs_gap']}", flush=True)


if __name__ == "__main__":
    main()
