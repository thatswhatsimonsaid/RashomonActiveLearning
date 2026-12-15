"""Prespecified summary of the REALPIC expansion.

The confirmatory family is four tests on the 40-to-500 accuracy area:
ε = 0.10 minus random, and ε = 0.10 minus ordinary bootstrap, on each head.
The new-method family is the ten contrasts from ``new_method_contrasts``.
A positive accuracy-area estimate means ε = 0.10 is higher. The value 501 in a
hitting-time column means the milestone was not attained by label 500. It is
not an observed labeling requirement. The script reads only the expansion
tree for its estimates and reads locked trajectories only for the overlap
check. It refuses a partial grid.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.continuous_unreal.common import json_ready
from experiments.continuous_unreal.realpic_expansion_plan import (
    AL_SEEDS,
    AULC_WINDOWS,
    DATASETS,
    FINAL_LABELS,
    HEADS,
    HORIZON_SENTINEL,
    HORIZON_SENTINEL_MEANING,
    INITIAL_LABELS,
    LOCKED_AL_SEEDS,
    LOCKED_REPLICATES,
    METHOD_LABELS,
    MILESTONES,
    ORIGINAL_METHODS,
    PRIMARY_EPSILON,
    PRIMARY_METHOD,
    REPLICATES,
    SECONDARY_BASELINES,
    expansion_trajectory_dir,
    launched_methods,
    new_method_contrasts,
)
from experiments.continuous_unreal.replication_plan import (
    SENSITIVITY_EXCLUDED,
    combine_datasets,
    dataset_from_replicates,
    holm,
    sensitivity_datasets,
    usable_seed_count,
    variance_components,
)
from src.utils.quadratic_acquire import first_crossing, horizon_label, normalized_auc

ROOT_NAME = Path("results/study_vision_continuous/realpic_expansion")
LOCKED_NAME = Path("results/study_vision_continuous/quadratic_replication")
CURVE_LENGTH = FINAL_LABELS - INITIAL_LABELS + 1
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
LINE_COLOR = {
    "quadratic_eps0.10": "#D55E00",
    "random": "#000000",
    "ordinary_bootstrap": "#0072B2",
    "gaussian_qbc": "#56B4E9",
    "gaussian_head_bald": "#882255",
    "rashomon_bald": "#AA4499",
    "breal": "#009E73",
    "coreset": "#E69F00",
}
CURVE_METHODS = (
    "quadratic_eps0.10",
    "random",
    "ordinary_bootstrap",
    "gaussian_qbc",
    "gaussian_head_bald",
    "rashomon_bald",
    "breal",
    "coreset",
)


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


def window_key(start: int, end: int, metric: str) -> str:
    return f"{metric}_{start}_{end}"


def latex_label(method: str) -> str:
    return METHOD_LABELS[method].replace("ε", r"$\varepsilon$")


def trajectory_path(root: Path, dataset: str, replicate: int, seed: int, head: str, method: str) -> Path:
    return root / expansion_trajectory_dir(dataset, replicate) / f"seed{seed}_{head}_{method}.json"


def expected_paths(root: Path) -> list[Path]:
    return [
        trajectory_path(root, dataset, replicate, seed, head, method)
        for dataset in DATASETS
        for replicate in range(REPLICATES)
        for seed in range(AL_SEEDS)
        for head in HEADS
        for method in launched_methods()
    ]


def series_from(payload: dict, key: str) -> np.ndarray:
    history = payload["history"]
    labels = [int(row["labels"]) for row in history]
    expected = list(range(INITIAL_LABELS, FINAL_LABELS + 1))
    if labels != expected:
        raise RuntimeError(f"labels run {labels[:2]}..{labels[-1:]} rather than 40..500")
    return np.asarray([float(row[key]) for row in history], dtype=float)


def step_times(payload: dict, key: str) -> np.ndarray:
    values = [float(row[key]) for row in payload["history"] if key in row]
    return np.asarray(values, dtype=float)


def summarize_payload(payload: dict) -> dict:
    accuracy = series_from(payload, "accuracy")
    mse = series_from(payload, "mse")
    record = {
        "initial": [int(index) for index in payload["initial_labeled_positions"]],
        "committee_size": int(payload["runtime_configuration"]["committee_size"]),
        "runtime_configuration": payload["runtime_configuration"],
        "total_seconds": float(sum(step_times(payload, "fit_seconds")) + sum(step_times(payload, "committee_seconds")) + sum(step_times(payload, "score_seconds")) + sum(step_times(payload, "evaluate_seconds"))),
        "median_fit_seconds": float(np.median(step_times(payload, "fit_seconds"))),
        "median_committee_seconds": float(np.median(step_times(payload, "committee_seconds"))),
        "median_score_seconds": float(np.median(step_times(payload, "score_seconds"))),
        "median_evaluate_seconds": float(np.median(step_times(payload, "evaluate_seconds"))),
        "final_agreement": float(payload["history"][-1]["reference_agreement"]),
        "selected_pool_row": [int(row["selected_pool_row"]) for row in payload["history"] if "selected_pool_row" in row],
    }
    outside = [row["outside_ellipsoid_fraction"] for row in payload["history"] if row.get("outside_ellipsoid_fraction") is not None]
    record["outside_mean"] = float(np.mean(outside)) if outside else None
    for start, end in AULC_WINDOWS:
        record[window_key(start, end, "accuracy")] = float(normalized_auc(accuracy, start, end, INITIAL_LABELS))
        record[window_key(start, end, "mse")] = float(normalized_auc(mse, start, end, INITIAL_LABELS))
    record["accuracy_curve"] = accuracy
    record["log_volume_change"] = series_from(payload, "log_volume_change")
    record["agreement_curve"] = series_from(payload, "reference_agreement")
    record["diversity"] = {
        int(row["labels"]): row["diversity"]
        for row in payload["history"]
        if "diversity" in row and row["diversity"] is not None
    }
    return record


def attach_efficiency(cell: dict) -> None:
    """Hitting times relative to the paired random trajectory. 501 is the sentinel."""
    for head in HEADS:
        random_curve = cell[head]["random"]["accuracy_curve"]
        start = float(random_curve[0])
        growth = float(random_curve[-1] - start)
        flat = growth <= 0.0
        for method in launched_methods():
            item = cell[head][method]
            item["random_flat"] = flat
            for milestone in MILESTONES:
                name = f"{milestone:.2f}"
                if flat:
                    item[f"hit_{name}"] = None
                    item[f"attained_{name}"] = None
                    continue
                target = start + milestone * growth
                hit = first_crossing(item["accuracy_curve"], target, INITIAL_LABELS)
                item[f"hit_{name}"] = int(horizon_label(hit, FINAL_LABELS))
                item[f"attained_{name}"] = hit is not None
                if item[f"hit_{name}"] == HORIZON_SENTINEL and hit is not None:
                    raise RuntimeError("an attained milestone was stored as the sentinel")


def load_grid(root: Path) -> tuple[dict, dict]:
    paths = expected_paths(root)
    missing = [str(path.relative_to(root)) for path in paths if not path.is_file()]
    if missing:
        preview = "\n".join(missing[:12])
        raise SystemExit(f"refusing a partial grid: {len(missing)} files missing\n{preview}")
    store: dict = {}
    curve_sum: dict = {}
    configuration = None
    for dataset in DATASETS:
        store[dataset] = {}
        for replicate in range(REPLICATES):
            store[dataset][replicate] = {}
            for seed in range(AL_SEEDS):
                cell: dict = {}
                for head in HEADS:
                    cell[head] = {}
                    for method in launched_methods():
                        path = trajectory_path(root, dataset, replicate, seed, head, method)
                        payload = json.loads(path.read_text())
                        if not payload.get("complete") or int(payload.get("query_count", -1)) != FINAL_LABELS - INITIAL_LABELS:
                            raise SystemExit(f"incomplete trajectory {path}")
                        item = summarize_payload(payload)
                        configuration = item["runtime_configuration"]
                        cell[head][method] = item
                        bucket = curve_sum.setdefault((dataset, head, method, replicate), {
                            "accuracy": np.zeros(CURVE_LENGTH),
                            "log_volume_change": np.zeros(CURVE_LENGTH),
                            "agreement": np.zeros(CURVE_LENGTH),
                            "count": 0,
                        })
                        bucket["accuracy"] += item["accuracy_curve"]
                        bucket["log_volume_change"] += item["log_volume_change"]
                        bucket["agreement"] += item["agreement_curve"]
                        bucket["count"] += 1
                for head in HEADS:
                    initials = [cell[head][method]["initial"] for method in launched_methods()]
                    if any(initial != initials[0] for initial in initials):
                        raise SystemExit(f"paired initial sets differ for {dataset} r{replicate} seed {seed}")
                attach_efficiency(cell)
                for head in HEADS:
                    for method in launched_methods():
                        del cell[head][method]["accuracy_curve"]
                        del cell[head][method]["log_volume_change"]
                        del cell[head][method]["agreement_curve"]
                store[dataset][replicate][seed] = cell
            print(f"loaded {dataset} replicate {replicate}", flush=True)
    return store, {"curves": curve_sum, "runtime_configuration": configuration}


def nested_statistic(store: dict, head: str, method: str, baseline: str, key: str, difference: bool) -> dict:
    dataset_rows = []
    per_dataset = []
    components = []
    undefined = 0
    for dataset in DATASETS:
        replicate_means = []
        seed_groups = []
        for replicate in range(REPLICATES):
            values = []
            for seed in range(AL_SEEDS):
                left = store[dataset][replicate][seed][head][method]
                right = store[dataset][replicate][seed][head][baseline]
                if difference:
                    values.append(float(left[key] - right[key]))
                else:
                    denominator = float(right[key])
                    if denominator == 0.0:
                        undefined += 1
                        continue
                    values.append(float(left[key] / denominator))
            if not usable_seed_count(len(values)):
                continue
            replicate_means.append(float(np.mean(values)))
            seed_groups.append(values)
        summary = dataset_from_replicates(replicate_means)
        if not summary["included"]:
            raise RuntimeError(f"{dataset} {head} {method} vs {baseline} has fewer than two replicates")
        dataset_rows.append(summary)
        per_dataset.append({"dataset": dataset, **summary})
        components.append(variance_components(seed_groups))
    combined = combine_datasets(dataset_rows)
    combined["per_dataset"] = per_dataset
    combined["variance_components"] = components
    combined["undefined_ratios"] = undefined
    return combined


def family_rows(store: dict, specs: list[tuple], key: str) -> list[dict]:
    rows = []
    for head, method, baseline, family in specs:
        estimate = nested_statistic(store, head, method, baseline, key, difference=True)
        rows.append({
            "family": family,
            "head": head,
            "method": method,
            "baseline": baseline,
            "estimate": estimate,
        })
    p_values = [row["estimate"]["p_value"] for row in rows]
    adjusted = holm(p_values)
    for row, value in zip(rows, adjusted):
        row["estimate"]["holm"] = value
    return rows


def contrast_specs() -> dict[str, list[tuple]]:
    primary = [(head, PRIMARY_METHOD, baseline, "primary") for baseline in ("random", "ordinary_bootstrap") for head in HEADS]
    added = [(head, PRIMARY_METHOD, method, "new_method") for head, method in new_method_contrasts()]
    secondary = [(head, PRIMARY_METHOD, baseline, "secondary") for baseline in SECONDARY_BASELINES for head in HEADS]
    epsilon = []
    for head in HEADS:
        for method in ORIGINAL_METHODS:
            if method.startswith("quadratic_eps"):
                epsilon.append((head, method, "random", f"epsilon_{head}"))
    return {"primary": primary, "new_method": added, "secondary": secondary, "epsilon": epsilon}


def efficiency_table(store: dict) -> list[dict]:
    rows = []
    flat_seeds = 0
    total_seeds = 0
    for dataset in DATASETS:
        for replicate in range(REPLICATES):
            for seed in range(AL_SEEDS):
                for head in HEADS:
                    total_seeds += 1
                    if store[dataset][replicate][seed][head]["random"]["random_flat"]:
                        flat_seeds += 1
    for head in HEADS:
        for method in launched_methods():
            for milestone in MILESTONES:
                name = f"{milestone:.2f}"
                attained_rates = []
                sentinel_means = []
                attained_only = []
                for dataset in DATASETS:
                    dataset_attained = []
                    dataset_sentinel = []
                    dataset_only = []
                    for replicate in range(REPLICATES):
                        attained = []
                        sentinel = []
                        only = []
                        for seed in range(AL_SEEDS):
                            item = store[dataset][replicate][seed][head][method]
                            if item["random_flat"]:
                                continue
                            hit = item[f"hit_{name}"]
                            flag = item[f"attained_{name}"]
                            attained.append(1.0 if flag else 0.0)
                            sentinel.append(float(hit))
                            if flag:
                                only.append(float(hit))
                        if attained:
                            dataset_attained.append(float(np.mean(attained)))
                            dataset_sentinel.append(float(np.mean(sentinel)))
                            if only:
                                dataset_only.append(float(np.mean(only)))
                    if len(dataset_attained) >= 2:
                        attained_rates.append(float(np.mean(dataset_attained)))
                        sentinel_means.append(float(np.mean(dataset_sentinel)))
                        if dataset_only:
                            attained_only.append(float(np.mean(dataset_only)))
                rows.append({
                    "head": head,
                    "method": method,
                    "milestone": milestone,
                    "attainment": float(np.mean(attained_rates)) if attained_rates else None,
                    "nonattainment": None if not attained_rates else float(1.0 - np.mean(attained_rates)),
                    "censored_mean_hitting_time": float(np.mean(sentinel_means)) if sentinel_means else None,
                    "censored_mean_uses_sentinel_501": True,
                    "sentinel_meaning": HORIZON_SENTINEL_MEANING,
                    "mean_hitting_time_among_attained": float(np.mean(attained_only)) if attained_only else None,
                })
    rows.append({"flat_random_seed_head_counts": flat_seeds, "seed_head_counts": total_seeds})
    return rows


def runtime_table(store: dict) -> list[dict]:
    rows = []
    for head in HEADS:
        for method in launched_methods():
            totals = []
            committee = []
            score = []
            size = None
            configuration = None
            for dataset in DATASETS:
                for replicate in range(REPLICATES):
                    for seed in range(AL_SEEDS):
                        item = store[dataset][replicate][seed][head][method]
                        totals.append(item["total_seconds"])
                        committee.append(item["median_committee_seconds"])
                        score.append(item["median_score_seconds"])
                        size = item["committee_size"]
                        configuration = item["runtime_configuration"]
            totals_array = np.asarray(totals, dtype=float)
            rows.append({
                "head": head,
                "method": method,
                "method_label": METHOD_LABELS[method],
                "committee_size": size,
                "partition": configuration["partition"],
                "cpus_per_task": configuration["cpus_per_task"],
                "memory_gb": configuration["memory_gb"],
                "torch_threads": configuration["torch_threads"],
                "trajectories": int(totals_array.size),
                "median_seconds": float(np.median(totals_array)),
                "q25_seconds": float(np.percentile(totals_array, 25)),
                "q75_seconds": float(np.percentile(totals_array, 75)),
                "median_committee_seconds": float(np.median(committee)),
                "median_score_seconds": float(np.median(score)),
            })
    return rows


def diversity_table(store: dict) -> list[dict]:
    buckets: dict[tuple, list] = {}
    for dataset in DATASETS:
        for replicate in range(REPLICATES):
            for seed in range(AL_SEEDS):
                for head in HEADS:
                    for method in launched_methods():
                        for label, report in store[dataset][replicate][seed][head][method]["diversity"].items():
                            buckets.setdefault((head, method, int(label)), []).append(report)
    rows = []
    for (head, method, label), reports in sorted(buckets.items()):
        hamming = [float(item["pairwise_hamming"]) for item in reports if item.get("pairwise_hamming") is not None]
        unique = [float(item["unique_signatures"]) for item in reports]
        ecs = [float(item["predictive_effective_size"]) for item in reports]
        rows.append({
            "head": head,
            "method": method,
            "labels": label,
            "mean_pairwise_hamming": float(np.mean(hamming)) if hamming else None,
            "mean_unique_signatures": float(np.mean(unique)) if unique else None,
            "mean_predictive_effective_size": float(np.mean(ecs)) if ecs else None,
            "trajectories": len(reports),
        })
    return rows


def outside_table(store: dict) -> list[dict]:
    rows = []
    for head in HEADS:
        for method in launched_methods():
            values = [
                store[dataset][replicate][seed][head][method]["outside_mean"]
                for dataset in DATASETS
                for replicate in range(REPLICATES)
                for seed in range(AL_SEEDS)
            ]
            present = [float(value) for value in values if value is not None]
            rows.append({
                "head": head,
                "method": method,
                "mean_outside_fraction": float(np.mean(present)) if present else None,
                "trajectories_with_a_draw": len(present),
            })
    return rows


def overlap_check(root: Path, store: dict) -> dict:
    """Compare production selections on the locked 4×5 cells with the locked files."""
    mismatches = []
    compared = 0
    for dataset in DATASETS:
        for replicate in range(LOCKED_REPLICATES):
            for seed in range(LOCKED_AL_SEEDS):
                for head in HEADS:
                    for method in ORIGINAL_METHODS:
                        locked_path = (
                            root / LOCKED_NAME / dataset / f"replicate{replicate}" / f"seed{seed}_{head}_{method}.json"
                        )
                        locked = json.loads(locked_path.read_text())
                        locked_rows = [int(row["selected_pool_row"]) for row in locked["history"] if "selected_pool_row" in row]
                        fresh = store[dataset][replicate][seed][head][method]["selected_pool_row"][: len(locked_rows)]
                        compared += 1
                        if fresh != locked_rows:
                            mismatches.append({
                                "dataset": dataset,
                                "replicate": replicate,
                                "seed": seed,
                                "head": head,
                                "method": method,
                                "compared_queries": len(locked_rows),
                            })
    return {"compared": compared, "mismatches": mismatches}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fields = list(rows[0])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def flat_contrasts(rows: list[dict]) -> list[dict]:
    flat = []
    for row in rows:
        estimate = row["estimate"]
        flat.append({
            "family": row["family"],
            "head": row["head"],
            "method": row["method"],
            "baseline": row["baseline"],
            "mean": estimate["mean"],
            "se": estimate["se"],
            "df": estimate["df"],
            "ci95_low": estimate["ci95_low"],
            "ci95_high": estimate["ci95_high"],
            "p_value": estimate["p_value"],
            "holm": estimate["holm"],
            "datasets": estimate["datasets"],
        })
    return flat


def write_contrast_tex(path: Path, rows: list[dict], title_scale: float) -> None:
    lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Head & Contrast & Estimate & 95\% CI & $p$ & Holm \\",
        r"\midrule",
    ]
    for row in rows:
        estimate = row["estimate"]
        mean = title_scale * float(estimate["mean"])
        low = title_scale * float(estimate["ci95_low"])
        high = title_scale * float(estimate["ci95_high"])
        contrast = f"{latex_label(row['method'])} $-$ {latex_label(row['baseline'])}"
        holm_text = "outside family" if estimate.get("holm") is None else f"{float(estimate['holm']):.3g}"
        lines.append(
            f"{row['head']} & {contrast} & {mean:.3f} & [{low:.3f}, {high:.3f}] & {estimate['p_value']:.3g} & {holm_text} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    path.write_text("\n".join(lines))


def mean_curve(curves: dict, dataset: str, head: str, method: str) -> np.ndarray:
    stacks = []
    for replicate in range(REPLICATES):
        bucket = curves[(dataset, head, method, replicate)]
        stacks.append(bucket["accuracy"] / bucket["count"])
    return np.mean(np.stack(stacks, axis=0), axis=0)


def figure_curves(curves: dict, images: Path, head: str) -> None:
    apply_style()
    figure, axes = plt.subplots(3, 3, figsize=(7.2, 6.4), sharex=True, sharey=True)
    labels = np.arange(INITIAL_LABELS, FINAL_LABELS + 1)
    for axis, dataset in zip(axes.ravel(), DATASETS):
        for method in CURVE_METHODS:
            axis.plot(labels, mean_curve(curves, dataset, head, method), color=LINE_COLOR[method], linewidth=1.0, label=METHOD_LABELS[method])
        axis.set_title(DISPLAY[dataset])
        axis.set_xlim(INITIAL_LABELS, FINAL_LABELS)
    axes[0, 0].legend(frameon=False, fontsize=5, loc="lower right")
    figure.supxlabel("Labeled pool images")
    figure.supylabel("Official-test accuracy")
    figure.tight_layout()
    save_figure(figure, images / f"fig_accuracy_curves_{head}")


def figure_forest(rows: list[dict], images: Path, stem: str) -> None:
    apply_style()
    figure, axis = plt.subplots(figsize=(6.2, 0.38 * len(rows) + 0.8))
    positions = np.arange(len(rows))
    means = np.asarray([100.0 * row["estimate"]["mean"] for row in rows])
    low = np.asarray([100.0 * row["estimate"]["ci95_low"] for row in rows])
    high = np.asarray([100.0 * row["estimate"]["ci95_high"] for row in rows])
    axis.errorbar(means, positions, xerr=[means - low, high - means], fmt="o", color="#D55E00", markersize=3.5, linewidth=1.0)
    axis.axvline(0.0, color="#000000", linewidth=0.6)
    axis.set_yticks(positions)
    axis.set_yticklabels([
        f"{row['head']}: {METHOD_LABELS[row['method']]} − {METHOD_LABELS[row['baseline']]}" for row in rows
    ])
    axis.set_xlabel("Accuracy area difference (percentage points)")
    axis.invert_yaxis()
    figure.tight_layout()
    save_figure(figure, images / stem)


def figure_runtime(rows: list[dict], images: Path) -> None:
    apply_style()
    figure, axis = plt.subplots(figsize=(7.2, 3.2))
    methods = list(launched_methods())
    positions = np.arange(len(methods))
    width = 0.38
    for offset, head, color in ((-width / 2, "masked", "#CC79A7"), (width / 2, "dense", "#D55E00")):
        minutes = [
            next(row["median_seconds"] for row in rows if row["head"] == head and row["method"] == method) / 60.0
            for method in methods
        ]
        axis.bar(positions + offset, minutes, width=width, color=color, label=head)
    axis.set_xticks(positions)
    axis.set_xticklabels([METHOD_LABELS[method] for method in methods], rotation=55, ha="right")
    axis.set_ylabel("Median trajectory time (minutes)")
    axis.legend(frameon=False)
    figure.tight_layout()
    save_figure(figure, images / "fig_runtime")


def figure_volume(curves: dict, images: Path) -> None:
    apply_style()
    figure, axis = plt.subplots(figsize=(4.8, 2.8))
    labels = np.arange(INITIAL_LABELS, FINAL_LABELS + 1)
    for head, color in (("masked", "#CC79A7"), ("dense", "#D55E00")):
        stacks = []
        for dataset in DATASETS:
            replicate_means = []
            for replicate in range(REPLICATES):
                bucket = curves[(dataset, head, PRIMARY_METHOD, replicate)]
                replicate_means.append(bucket["log_volume_change"] / bucket["count"])
            stacks.append(np.mean(np.stack(replicate_means, axis=0), axis=0))
        axis.plot(labels, np.mean(np.stack(stacks, axis=0), axis=0), color=color, linewidth=1.1, label=head)
    axis.set_xlabel("Labeled pool images")
    axis.set_ylabel(r"Change in log volume from 40 labels")
    axis.legend(frameon=False)
    figure.tight_layout()
    save_figure(figure, images / "fig_log_volume")


def ratio_rows(store: dict) -> list[dict]:
    """ρ = area(method) / area(ε = 0.10). A value below 1 means ε = 0.10 has the larger area."""
    rows = []
    key = window_key(40, 500, "accuracy")
    for head in HEADS:
        for method in launched_methods():
            if method == PRIMARY_METHOD:
                continue
            estimate = nested_statistic(store, head, method, PRIMARY_METHOD, key, difference=False)
            rows.append({
                "head": head,
                "method": method,
                "ratio_mean": estimate["mean"],
                "se": estimate["se"],
                "ci95_low": estimate["ci95_low"],
                "ci95_high": estimate["ci95_high"],
                "undefined_because_denominator_was_zero": estimate["undefined_ratios"],
                "reading": "below 1 means ε = 0.10 has the larger 40-to-500 accuracy area",
            })
    return rows


def window_rows(store: dict) -> list[dict]:
    """Other label windows. These estimates are not in the confirmatory Holm family."""
    rows = []
    for start, end in AULC_WINDOWS:
        if (start, end) == (40, 500):
            continue
        key = window_key(start, end, "accuracy")
        for head in HEADS:
            for baseline in ("random", "ordinary_bootstrap"):
                estimate = nested_statistic(store, head, PRIMARY_METHOD, baseline, key, difference=True)
                rows.append({
                    "window": f"{start}-{end}",
                    "head": head,
                    "baseline": baseline,
                    "mean": estimate["mean"],
                    "se": estimate["se"],
                    "ci95_low": estimate["ci95_low"],
                    "ci95_high": estimate["ci95_high"],
                    "p_value": estimate["p_value"],
                    "holm": "not in the confirmatory family",
                })
    return rows


def write_results(root: Path, store: dict, extra: dict, families: dict[str, list[dict]]) -> None:
    out = root / ROOT_NAME
    images = out / "images"
    tables = out / "tables"
    data = out / "data"
    for path in (images, tables, data):
        path.mkdir(parents=True, exist_ok=True)
    flat = []
    for name, rows in families.items():
        if name == "epsilon":
            continue
        flat.extend(flat_contrasts(rows))
        scale = 1.0 if name == "squared_error" else 100.0
        write_contrast_tex(tables / f"{name}_contrasts.tex", rows, scale)
    for head in HEADS:
        head_rows = [row for row in families["epsilon"] if row["head"] == head]
        write_contrast_tex(tables / f"epsilon_{head}.tex", head_rows, 100.0)
        flat.extend(flat_contrasts(head_rows))
    write_csv(data / "expansion_contrasts.csv", flat)
    write_csv(data / "relative_aulc.csv", ratio_rows(store))
    write_csv(data / "window_descriptions.csv", window_rows(store))
    efficiency = efficiency_table(store)
    write_csv(data / "label_efficiency.csv", efficiency[:-1])
    runtime = runtime_table(store)
    write_csv(data / "expansion_runtime.csv", runtime)
    write_csv(data / "expansion_outside_fraction.csv", outside_table(store))
    write_csv(data / "expansion_diversity.csv", diversity_table(store))
    overlap = overlap_check(root, store)
    (data / "overlap_check.json").write_text(json.dumps(json_ready(overlap)))
    variance_rows = []
    for row in families["primary"]:
        for dataset, component in zip(DATASETS, row["estimate"]["variance_components"]):
            variance_rows.append({
                "head": row["head"],
                "baseline": row["baseline"],
                "dataset": dataset,
                "sigma2_seed": component["sigma2_seed"],
                "sigma2_rep": component["sigma2_rep"],
                "replicates": component["replicates"],
            })
    write_csv(data / "expansion_variance_components.csv", variance_rows)
    summary = {
        "horizon_sentinel": HORIZON_SENTINEL,
        "horizon_sentinel_meaning": HORIZON_SENTINEL_MEANING,
        "primary_epsilon": PRIMARY_EPSILON,
        "sign": "accuracy-area contrasts are ε = 0.10 minus the named rule",
        "families": {name: flat_contrasts(rows) for name, rows in families.items()},
        "flat_random_note": efficiency[-1],
        "overlap_mismatches": len(overlap["mismatches"]),
        "overlap_compared": overlap["compared"],
        "runtime_configuration": extra["runtime_configuration"],
        "sensitivity_excluded": list(SENSITIVITY_EXCLUDED),
    }
    (data / "expansion_summary.json").write_text(json.dumps(json_ready(summary)))
    figure_curves(extra["curves"], images, "masked")
    figure_curves(extra["curves"], images, "dense")
    figure_forest(families["primary"], images, "fig_primary_contrasts")
    figure_forest(families["new_method"], images, "fig_new_method_contrasts")
    figure_runtime(runtime, images)
    figure_volume(extra["curves"], images)
    print(f"REALPIC_SUMMARY_OK mismatches={len(overlap['mismatches'])} compared={overlap['compared']}", flush=True)


def sensitivity_family(store: dict) -> list[dict]:
    """The prespecified seven-dataset check. It is not the confirmatory family."""
    kept = set(sensitivity_datasets(DATASETS))
    saved = DATASETS
    del saved
    rows = []
    specs = [(head, PRIMARY_METHOD, baseline, "sensitivity") for baseline in ("random", "ordinary_bootstrap") for head in HEADS]
    # Reuse the nested statistic on a filtered view by temporarily skipping datasets.
    for head, method, baseline, family in specs:
        estimate = nested_statistic_on(store, head, method, baseline, window_key(40, 500, "accuracy"), kept)
        rows.append({"family": family, "head": head, "method": method, "baseline": baseline, "estimate": estimate})
    adjusted = holm([row["estimate"]["p_value"] for row in rows])
    for row, value in zip(rows, adjusted):
        row["estimate"]["holm"] = value
    return rows


def nested_statistic_on(store: dict, head: str, method: str, baseline: str, key: str, datasets: set[str]) -> dict:
    dataset_rows = []
    components = []
    for dataset in DATASETS:
        if dataset not in datasets:
            continue
        replicate_means = []
        seed_groups = []
        for replicate in range(REPLICATES):
            values = [
                float(store[dataset][replicate][seed][head][method][key] - store[dataset][replicate][seed][head][baseline][key])
                for seed in range(AL_SEEDS)
            ]
            if not usable_seed_count(len(values)):
                continue
            replicate_means.append(float(np.mean(values)))
            seed_groups.append(values)
        summary = dataset_from_replicates(replicate_means)
        if not summary["included"]:
            raise RuntimeError(f"sensitivity dataset {dataset} dropped below two replicates")
        dataset_rows.append(summary)
        components.append(variance_components(seed_groups))
    combined = combine_datasets(dataset_rows)
    combined["variance_components"] = components
    combined["per_dataset"] = []
    return combined


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    if not args.require_complete:
        raise SystemExit("pass --require-complete; a partial grid is not a result")
    if len(launched_methods()) != 14 or len(new_method_contrasts()) != 10 or HORIZON_SENTINEL != 501:
        raise SystemExit("the analysis plan does not match the launched design")
    root = Path(args.root)
    store, extra = load_grid(root)
    specs = contrast_specs()
    area = window_key(40, 500, "accuracy")
    families = {
        "primary": family_rows(store, specs["primary"], area),
        "new_method": family_rows(store, specs["new_method"], area),
        "secondary": family_rows(store, specs["secondary"], area),
        "epsilon": [],
        "sensitivity": sensitivity_family(store),
        "squared_error": family_rows(store, specs["primary"], window_key(40, 500, "mse")),
    }
    for head in HEADS:
        head_specs = [spec for spec in specs["epsilon"] if spec[0] == head]
        families["epsilon"].extend(family_rows(store, head_specs, area))
    families["squared_error"] = [
        {**row, "family": "squared_error_outside_family", "estimate": {**row["estimate"], "holm": None}}
        for row in families["squared_error"]
    ]
    write_results(root, store, extra, families)


if __name__ == "__main__":
    main()
