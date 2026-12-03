"""Comparisons on the finished quadratic trajectories.

Nothing here acquires a new label. The primary contrast remains
Quadratic-UNREAL at ε = 0.10 against random. This script adds the
prespecified competitor family, the nine-rule accuracy table, pointwise
paired intervals, horizon-aware label savings, and a refit of the recorded
label sequences that separates squared score error from classification
margins.

The competitor family is ε = 0.10 minus each of ordinary bootstrap, anchored
bootstrap, margin, and ridge leverage, on both datasets and both heads.
Those 16 two-sided tests are Holm-adjusted together. Marginal 95% intervals
are not multiplicity-adjusted. The epsilon sweep is left as the comparison
with random and is not used to replace ε = 0.10.

Absolute accuracy thresholds were taken from the operating range of the
five-seed pilot, before these savings were computed: 0.65, 0.70, and 0.72
on CIFAR-10, and 0.50, 0.55, and 0.56 on STL-10. A seed that never reaches
a threshold stays in the reach table. Its horizon score is one label past
200, which is worse than arriving at 200 and is not a claim about a later
hitting time.

The 25 seeds vary the active-learning path and the nested initial subset
inside one frozen representation, one acquisition pool, and one fresh test
population per dataset. Paired intervals describe that seed uncertainty.
They do not describe a new representation, a new pool, or a new test set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from experiments.continuous_unreal.common import json_ready
from experiments.continuous_unreal.summarize_quadratic_trajectories import (
    DATASETS,
    HEADS,
    METHODS,
    PRIMARY,
    SEEDS,
    auc_reducer,
    curve,
    load_runs,
    mean_std,
    metric_table,
    paired,
    holm,
)
from src.utils.quadratic_acquire import first_crossing, horizon_label

COMPETITORS = ("ordinary_bootstrap", "anchored_bootstrap", "margin", "leverage")
CURVE_STEPS = tuple(range(0, 161, 10))
ABSOLUTE_THRESHOLDS = {
    "cifar10": (0.65, 0.70, 0.72),
    "stl10": (0.50, 0.55, 0.56),
}
SCORE_BUDGETS = (100, 200)
CLASS_NAMES = {
    "cifar10": ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"),
    "stl10": ("airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"),
}


def pointwise(runs: dict, dataset: str, head: str, method: str, baseline: str) -> dict:
    left = []
    right = []
    for seed in SEEDS:
        left.append(curve(runs[dataset][seed][head][method]["history"], "fresh_accuracy"))
        right.append(curve(runs[dataset][seed][head][baseline]["history"], "fresh_accuracy"))
    difference = np.asarray(left) - np.asarray(right)
    rows = []
    for index in CURVE_STEPS:
        summary = paired(difference[:, index].tolist(), [0.0] * len(SEEDS))
        rows.append(
            {
                "labels": 40 + index,
                "mean": summary["mean"],
                "ci95_low": summary["ci95_low"],
                "ci95_high": summary["ci95_high"],
            }
        )
    return {"method": method, "baseline": baseline, "points": rows}


def reach_record(left_curve: list[float], right_curve: list[float], threshold: float) -> dict:
    left_hit = first_crossing(left_curve, threshold)
    right_hit = first_crossing(right_curve, threshold)
    return {
        "left": left_hit,
        "right": right_hit,
        "left_horizon": horizon_label(left_hit),
        "right_horizon": horizon_label(right_hit),
    }


def savings_summary(records: list[dict], threshold: float) -> dict:
    both = [row for row in records if row["left"] is not None and row["right"] is not None]
    only_left = sum(row["left"] is not None and row["right"] is None for row in records)
    only_right = sum(row["left"] is None and row["right"] is not None for row in records)
    neither = sum(row["left"] is None and row["right"] is None for row in records)
    report = {
        "threshold": threshold,
        "n": len(records),
        "both_reached": len(both),
        "only_eps0.10": int(only_left),
        "only_baseline": int(only_right),
        "neither": int(neither),
        "estimable_conditional_mean": len(both) >= 2,
    }
    if len(both) >= 2:
        saved = paired(
            [row["right"] for row in both],
            [row["left"] for row in both],
        )
        report["conditional_labels_saved"] = saved
        report["conditional_note"] = (
            "Mean baseline hitting time minus ε=0.10 hitting time, "
            "on seeds where both curves reach the threshold. "
            "Seeds that miss the threshold are excluded from this mean."
        )
    horizon = paired(
        [row["right_horizon"] for row in records],
        [row["left_horizon"] for row in records],
    )
    report["horizon_labels_saved"] = horizon
    report["horizon_note"] = (
        "A miss is scored as label 201. Positive means ε=0.10 has the smaller "
        "horizon score. This does not estimate a hitting time after 200."
    )
    return report


def label_savings(runs: dict) -> dict:
    report = {}
    for dataset in DATASETS:
        report[dataset] = {}
        for head in HEADS:
            cells = {}
            random_terminal = []
            for seed in SEEDS:
                random_curve = curve(runs[dataset][seed][head]["random"]["history"], "fresh_accuracy")
                random_terminal.append(random_curve[-1])
            for baseline in ("random",) + COMPETITORS:
                absolute = []
                for threshold in ABSOLUTE_THRESHOLDS[dataset]:
                    records = []
                    for seed in SEEDS:
                        left = curve(runs[dataset][seed][head][PRIMARY]["history"], "fresh_accuracy")
                        right = curve(runs[dataset][seed][head][baseline]["history"], "fresh_accuracy")
                        records.append(reach_record(left, right, threshold))
                    absolute.append(savings_summary(records, threshold))
                cells[baseline] = {"absolute": absolute}
            matched = {}
            for method in METHODS:
                hits = []
                random_hits = []
                for seed, target in zip(SEEDS, random_terminal):
                    series = curve(runs[dataset][seed][head][method]["history"], "fresh_accuracy")
                    random_series = curve(runs[dataset][seed][head]["random"]["history"], "fresh_accuracy")
                    hits.append(first_crossing(series, target))
                    random_hits.append(first_crossing(random_series, target))
                finite = [200 - hit for hit in hits if hit is not None]
                horizon = paired(
                    [horizon_label(hit) for hit in random_hits],
                    [horizon_label(hit) for hit in hits],
                )
                matched[method] = {
                    "seeds_that_reach": int(sum(hit is not None for hit in hits)),
                    "seeds": len(SEEDS),
                    "mean_labels_before_200_when_reached": None if len(finite) < 2 else float(np.mean(finite)),
                    "horizon_labels_saved_versus_random": horizon,
                }
            cells["matched_to_random_accuracy_at_200"] = {
                "note": (
                    "Each seed's target is that seed's random accuracy at 200 labels. "
                    "A method that never reaches it is scored as label 201. "
                    "Positive horizon savings mean the method's horizon score is smaller than random's."
                ),
                "methods": matched,
            }
            report[dataset][head] = cells
    return report


def accuracy_table(runs: dict) -> dict:
    table = {}
    for dataset in DATASETS:
        table[dataset] = {}
        for head in HEADS:
            values = metric_table(runs, dataset, head, auc_reducer("fresh_accuracy", 40, 200))
            mse = metric_table(runs, dataset, head, auc_reducer("fresh_mse", 40, 200))
            table[dataset][head] = {
                method: {
                    "accuracy_aulc": mean_std(values[method]),
                    "squared_error_aulc": mean_std(mse[method]),
                }
                for method in METHODS
            }
    return table


def competitor_family(runs: dict) -> list[dict]:
    rows = []
    for dataset in DATASETS:
        for head in HEADS:
            accuracy = metric_table(runs, dataset, head, auc_reducer("fresh_accuracy", 40, 200))
            mse = metric_table(runs, dataset, head, auc_reducer("fresh_mse", 40, 200))
            within = []
            for baseline in COMPETITORS:
                summary = paired(accuracy[PRIMARY], accuracy[baseline])
                error = paired(mse[PRIMARY], mse[baseline])
                summary.update(
                    {
                        "dataset": dataset,
                        "head": head,
                        "method": PRIMARY,
                        "baseline": baseline,
                        "squared_error_aulc": error,
                    }
                )
                rows.append(summary)
                within.append(summary)
            adjusted = holm([row["p"] for row in within])
            for row, p_value in zip(within, adjusted):
                row["p_holm_within_cell"] = p_value
    adjusted = holm([row["p"] for row in rows])
    for row, p_value in zip(rows, adjusted):
        row["p_holm"] = p_value
        row["family"] = "eps0.10_minus_competitor_16"
    return rows


def epsilon_sweep(runs: dict) -> dict:
    """Keep every tolerance against random. Do not rank them into a new primary."""
    report = {}
    for dataset in DATASETS:
        report[dataset] = {}
        for head in HEADS:
            accuracy = metric_table(runs, dataset, head, auc_reducer("fresh_accuracy", 40, 200))
            rows = []
            for method in METHODS:
                if not method.startswith("quadratic_eps"):
                    continue
                summary = paired(accuracy[method], accuracy["random"])
                summary["method"] = method
                rows.append(summary)
            adjusted = holm([row["p"] for row in rows])
            for row, p_value in zip(rows, adjusted):
                row["p_holm"] = p_value
            report[dataset][head] = rows
    return report


def uncertainty_statement() -> dict:
    return {
        "seed_uncertainty": (
            "Twenty-five seeds change the nested initial 40 labels and the "
            "subsequent acquisition randomness. Paired intervals use those seeds."
        ),
        "representation": "One frozen ProtoPNet checkpoint per dataset. Representations were not retrained.",
        "acquisition_pool": "One disjoint pool of 1,000 images per dataset. The pool was not redrawn.",
        "evaluation_population": (
            "One fresh official-test slice per dataset, 9,500 CIFAR-10 images "
            "and 7,500 STL-10 images, fixed before the paired intervals were computed."
        ),
        "datasets": "CIFAR-10 and STL-10 are two fixed cases, not a sample from which a third dataset is inferred.",
        "pointwise_curves": (
            "Pointwise paired intervals at each label count are descriptive. "
            "They are not a simultaneous band across the 160 queries."
        ),
    }


def labeled_positions(payload: dict, budget: int) -> list[int]:
    selected = [
        int(row["selected_pool_row"])
        for row in payload["history"]
        if row["labels"] < budget and "selected_pool_row" in row
    ]
    labeled = [int(index) for index in payload["initial_labeled_positions"]] + selected
    if len(labeled) != budget:
        raise RuntimeError(f"reconstructed {len(labeled)} labels at budget {budget}")
    return labeled


def score_breakdown(scores, labels: np.ndarray) -> dict:
    import torch

    label_tensor = torch.as_tensor(labels, dtype=torch.long)
    count, classes = scores.shape
    true = scores[torch.arange(count), label_tensor]
    others = scores.clone()
    others[torch.arange(count), label_tensor] = float("-inf")
    best_other = others.max(dim=-1).values
    signed_margin = true - best_other
    top_gap = torch.topk(scores, k=2, dim=-1).values
    top_gap = top_gap[:, 0] - top_gap[:, 1]
    predicted = scores.argmax(dim=-1)
    correct = predicted == label_tensor
    one_hot = torch.nn.functional.one_hot(label_tensor, num_classes=classes).to(dtype=scores.dtype)
    residual = scores - one_hot
    true_squared = (true - 1.0) ** 2
    total_squared = (residual * residual).sum(dim=-1)
    other_squared = total_squared - true_squared
    per_class = [(residual[:, index] ** 2).mean().item() for index in range(classes)]
    return {
        "accuracy": float(correct.to(dtype=torch.float64).mean()),
        "mse": float(total_squared.mean()),
        "true_class_squared_error": float(true_squared.mean()),
        "other_class_squared_error": float(other_squared.mean()),
        "mean_true_score": float(true.mean()),
        "mean_best_other_score": float(best_other.mean()),
        "mean_signed_margin": float(signed_margin.mean()),
        "mean_top_gap": float(top_gap.mean()),
        "mean_top_gap_correct": float(top_gap[correct].mean()) if bool(correct.any()) else None,
        "mean_top_gap_incorrect": float(top_gap[~correct].mean()) if bool((~correct).any()) else None,
        "per_class_squared_error": [float(value) for value in per_class],
    }


def reconstruct_scores(root: Path, runs: dict) -> dict:
    import torch

    from experiments.continuous_unreal.run_quadratic_trajectories import fit_head, load_bundle, load_fresh, predict_scores

    torch.set_num_threads(4)
    report = {}
    fields = (
        "accuracy",
        "mse",
        "true_class_squared_error",
        "other_class_squared_error",
        "mean_true_score",
        "mean_best_other_score",
        "mean_signed_margin",
        "mean_top_gap",
        "mean_top_gap_correct",
        "mean_top_gap_incorrect",
    )
    for dataset in DATASETS:
        _bundle, identity, pool_features, pool_labels, _exposed_features, _exposed_labels = load_bundle(root, dataset)
        fresh_features, fresh_labels, _payload = load_fresh(root, dataset)
        report[dataset] = {}
        for head in HEADS:
            by_budget = {}
            for budget in SCORE_BUDGETS:
                collected = {method: [] for method in METHODS}
                for seed in SEEDS:
                    for method in METHODS:
                        payload = runs[dataset][seed][head][method]
                        labeled = np.asarray(labeled_positions(payload, budget), dtype=int)
                        fit = fit_head(head, pool_features[labeled], pool_labels[labeled], identity)
                        breakdown = score_breakdown(predict_scores(head, fit.weights, identity, fresh_features), fresh_labels)
                        stored = next(row for row in payload["history"] if row["labels"] == budget)
                        if abs(breakdown["accuracy"] - stored["fresh_accuracy"]) > 1e-8:
                            raise RuntimeError(f"refit accuracy drifted for {dataset} {head} {method} seed {seed}")
                        if abs(breakdown["mse"] - stored["fresh_mse"]) > 1e-6:
                            raise RuntimeError(f"refit squared error drifted for {dataset} {head} {method} seed {seed}")
                        collected[method].append(breakdown)
                    print(f"scores {dataset} {head} budget {budget} seed {seed}", flush=True)
                contrasts = []
                for baseline in ("random",) + COMPETITORS:
                    row = {"baseline": baseline}
                    for field in fields:
                        summary = paired(
                            [item[field] for item in collected[PRIMARY]],
                            [item[field] for item in collected[baseline]],
                        )
                        row[field] = summary
                    class_rows = []
                    for class_index, name in enumerate(CLASS_NAMES[dataset]):
                        summary = paired(
                            [item["per_class_squared_error"][class_index] for item in collected[PRIMARY]],
                            [item["per_class_squared_error"][class_index] for item in collected[baseline]],
                        )
                        summary["class"] = name
                        class_rows.append(summary)
                    row["per_class_squared_error"] = class_rows
                    contrasts.append(row)
                by_budget[str(budget)] = {
                    "means": {
                        method: {field: mean_std([item[field] for item in collected[method]]) for field in fields}
                        for method in (PRIMARY, "random", "margin")
                    },
                    "eps0.10_minus_baseline": contrasts,
                }
            report[dataset][head] = by_budget
    return report


def write_figures(runs: dict, family: list[dict], destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    budgets = np.arange(40, 201)
    for dataset in DATASETS:
        for head in HEADS:
            figure, axis = plt.subplots(figsize=(7.6, 4.6))
            random_curves = np.asarray(
                [curve(runs[dataset][seed][head]["random"]["history"], "fresh_accuracy") for seed in SEEDS]
            )
            unreal_curves = np.asarray(
                [curve(runs[dataset][seed][head][PRIMARY]["history"], "fresh_accuracy") for seed in SEEDS]
            )
            difference = unreal_curves - random_curves
            mean_difference = difference.mean(axis=0)
            se = difference.std(axis=0, ddof=1) / np.sqrt(len(SEEDS))
            critical = float(stats.t.ppf(0.975, len(SEEDS) - 1))
            low = random_curves.mean(axis=0) + mean_difference - critical * se
            high = random_curves.mean(axis=0) + mean_difference + critical * se
            axis.fill_between(budgets, low, high, alpha=0.25, linewidth=0, label="ε=0.10 pointwise paired 95% interval")
            axis.plot(budgets, random_curves.mean(axis=0), label="random", linewidth=1.4)
            axis.plot(budgets, unreal_curves.mean(axis=0), label="quadratic ε=0.10", linewidth=1.4)
            for method in COMPETITORS:
                curves = np.asarray(
                    [curve(runs[dataset][seed][head][method]["history"], "fresh_accuracy") for seed in SEEDS]
                )
                axis.plot(budgets, curves.mean(axis=0), label=method, linewidth=1.0)
            axis.set_xlabel("Labeled pool images")
            axis.set_ylabel("Fresh official-test accuracy")
            axis.set_title(f"{dataset} {head}: mean accuracy, paired interval for ε=0.10")
            axis.legend(frameon=False, fontsize=7, ncol=2)
            figure.tight_layout()
            figure.savefig(destination / f"{dataset}_{head}_paired_band.png", dpi=150)
            plt.close(figure)
    labels = [f"{row['dataset']} {row['head']}\n{row['baseline']}" for row in family]
    means = [100 * row["mean"] for row in family]
    lows = [100 * (row["mean"] - row["ci95_low"]) for row in family]
    highs = [100 * (row["ci95_high"] - row["mean"]) for row in family]
    figure, axis = plt.subplots(figsize=(10.5, 4.8))
    axis.bar(np.arange(len(labels)), means, yerr=np.vstack([lows, highs]), capsize=3)
    axis.axhline(0.0, color="black", linewidth=0.7)
    axis.set_xticks(np.arange(len(labels)))
    axis.set_xticklabels(labels, rotation=70, ha="right", fontsize=7)
    axis.set_ylabel("ε=0.10 minus competitor, AUC points")
    axis.set_title("Competitor family, marginal 95% intervals")
    figure.tight_layout()
    figure.savefig(destination / "competitor_contrasts.png", dpi=150)
    plt.close(figure)


def opposition(runs: dict) -> list[dict]:
    rows = []
    for dataset in DATASETS:
        for head in HEADS:
            accuracy = metric_table(runs, dataset, head, auc_reducer("fresh_accuracy", 40, 200))
            mse = metric_table(runs, dataset, head, auc_reducer("fresh_mse", 40, 200))
            accuracy_delta = np.asarray(accuracy[PRIMARY]) - np.asarray(accuracy["random"])
            error_delta = np.asarray(mse[PRIMARY]) - np.asarray(mse["random"])
            rows.append(
                {
                    "dataset": dataset,
                    "head": head,
                    "accuracy_aulc": paired(accuracy[PRIMARY], accuracy["random"]),
                    "squared_error_aulc": paired(mse[PRIMARY], mse["random"]),
                    "seed_pearson": float(np.corrcoef(accuracy_delta, error_delta)[0, 1]),
                }
            )
    return rows


def manifest(runs: dict) -> dict:
    sample = runs["cifar10"][25]["dense"][PRIMARY]
    stl = runs["stl10"][25]["dense"][PRIMARY]
    masked = runs["cifar10"][25]["masked"][PRIMARY]
    bootstrap = runs["cifar10"][25]["dense"]["ordinary_bootstrap"]
    return {
        "primary_contrast": "quadratic_eps0.10 minus random, normalized fresh-test accuracy AULC from 40 to 200",
        "competitor_family": "quadratic_eps0.10 minus ordinary bootstrap, anchored bootstrap, margin, and ridge leverage; 4 cells; Holm across 16",
        "epsilon_sweep": "0.05, 0.10, 0.20, 0.50 against random within each cell; ε=0.10 stays primary",
        "lambda": sample["lambda"],
        "seeds": [int(SEEDS[0]), int(SEEDS[-1])],
        "labels": [40, 200],
        "committee_sizes": {
            "masked_unreal": masked["unreal_committee_size"],
            "cifar10_dense_unreal": sample["unreal_committee_size"],
            "stl10_dense_unreal": stl["unreal_committee_size"],
            "bootstrap": bootstrap["bootstrap_committee_size"],
        },
        "thresholds": ABSOLUTE_THRESHOLDS,
        "jobs": {"prepare": 6106935, "trajectories": 6111174},
        "continuous_unreal": "paused",
        "nine_dataset_study": "not launched",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--scores", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    directory = root / "results/study_vision_continuous/quadratic_trajectories"
    runs = load_runs(directory)
    family = competitor_family(runs)
    pointwise_rows = {
        dataset: {
            head: [pointwise(runs, dataset, head, PRIMARY, baseline) for baseline in ("random",) + COMPETITORS]
            for head in HEADS
        }
        for dataset in DATASETS
    }
    report = {
        "uncertainty": uncertainty_statement(),
        "manifest": manifest(runs),
        "accuracy_aulc": accuracy_table(runs),
        "competitor_family": family,
        "epsilon_sweep_vs_random": epsilon_sweep(runs),
        "pointwise_paired_difference": pointwise_rows,
        "label_savings": label_savings(runs),
        "accuracy_versus_squared_error": opposition(runs),
    }
    if args.scores:
        report["score_decomposition"] = reconstruct_scores(root, runs)
    figures = directory / "figures"
    write_figures(runs, family, figures)
    path = directory / "comparison.json"
    path.write_text(json.dumps(json_ready(report)))
    print(f"wrote {path}", flush=True)
    for row in family:
        print(
            f"COMP {row['dataset']} {row['head']} vs {row['baseline']} "
            f"{row['mean']:+.4f} [{row['ci95_low']:+.4f}, {row['ci95_high']:+.4f}] "
            f"p {row['p']:.3f} holm16 {row['p_holm']:.3f} within {row['p_holm_within_cell']:.3f} "
            f"+{row['positive']}/-{row['negative']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
