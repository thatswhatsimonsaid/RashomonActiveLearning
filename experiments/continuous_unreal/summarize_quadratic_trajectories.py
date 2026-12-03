"""Prespecified summary of the quadratic trajectory experiment.

The primary estimand is the paired difference, Quadratic-UNREAL at ε = 0.10
minus random, in the normalized area under the fresh-test accuracy curve from
40 to 200 labels. There are four such estimands: CIFAR-10 and STL-10, each
with the masked head and the dense head. Their four two-sided p-values are
Holm-adjusted. Marginal 95% t intervals are reported for every contrast and
are not themselves multiplicity-adjusted.

The epsilon sweep compares all four tolerances with random inside each
dataset and head, with a separate Holm adjustment across those four. Other
acquisition rules are a third family. None of these comparisons chooses an
epsilon. The previously exposed 500-image test slice is summarized only as a
sensitivity check.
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
from src.utils.quadratic_acquire import normalized_auc

METHODS = (
    "random",
    "ordinary_bootstrap",
    "anchored_bootstrap",
    "margin",
    "leverage",
    "quadratic_eps0.05",
    "quadratic_eps0.10",
    "quadratic_eps0.20",
    "quadratic_eps0.50",
)
PRIMARY = "quadratic_eps0.10"
EPSILONS = METHODS[5:]
OTHER_RULES = METHODS[1:5]
HEADS = ("masked", "dense")
DATASETS = ("cifar10", "stl10")
SEEDS = tuple(range(25, 50))
CHECKPOINTS = (40, 60, 100, 150, 200)


def holm(p_values: list[float]) -> list[float]:
    count = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.ones(count)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (count - rank) * p_values[index])
        adjusted[index] = min(running, 1.0)
    return [float(value) for value in adjusted]


def paired(left: list[float], right: list[float]) -> dict:
    delta = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    count = int(delta.size)
    mean = float(delta.mean())
    std = float(delta.std(ddof=1))
    se = std / np.sqrt(count)
    critical = float(stats.t.ppf(0.975, count - 1))
    statistic = 0.0 if se == 0 else mean / se
    if se == 0:
        p_value = 0.0 if mean != 0 else 1.0
    else:
        p_value = float(2 * stats.t.sf(abs(statistic), count - 1))
    return {
        "mean": mean,
        "std": std,
        "n": count,
        "ci95_low": mean - critical * se,
        "ci95_high": mean + critical * se,
        "p": p_value,
        "positive": int(np.sum(delta > 0)),
        "negative": int(np.sum(delta < 0)),
    }


def curve(history: list, key: str) -> list[float]:
    return [float(row[key]) for row in history]


def checkpoint_value(history: list, labels: int, key: str):
    for row in history:
        if row["labels"] == labels:
            return row[key]
    raise KeyError(f"missing labels {labels}")


def load_runs(directory: Path) -> dict:
    runs = {}
    for dataset in DATASETS:
        runs[dataset] = {}
        for seed in SEEDS:
            runs[dataset][seed] = {}
            for head in HEADS:
                runs[dataset][seed][head] = {}
                for method in METHODS:
                    path = directory / dataset / f"seed{seed}_{head}_{method}.json"
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    payload = json.loads(path.read_text())
                    if payload["history"][-1]["labels"] != 200 or payload["membership_failures"]:
                        raise RuntimeError(f"incomplete or invalid run {path}")
                    runs[dataset][seed][head][method] = payload
    return runs


def metric_table(runs: dict, dataset: str, head: str, reducer) -> dict:
    table = {}
    for method in METHODS:
        table[method] = [reducer(runs[dataset][seed][head][method]) for seed in SEEDS]
    return table


def auc_reducer(key: str, start: int, end: int):
    def reducer(payload):
        return normalized_auc(curve(payload["history"], key), start, end)

    return reducer


def checkpoint_reducer(labels: int, key: str):
    def reducer(payload):
        return float(checkpoint_value(payload["history"], labels, key))

    return reducer


def recall_reducer(labels: int, class_index: int, key: str = "fresh_class_recall"):
    def reducer(payload):
        return float(checkpoint_value(payload["history"], labels, key)[class_index])

    return reducer


def contrasts(table: dict, methods: tuple[str, ...], baseline: str = "random") -> list[dict]:
    rows = []
    for method in methods:
        summary = paired(table[method], table[baseline])
        summary["method"] = method
        summary["baseline"] = baseline
        rows.append(summary)
    adjusted = holm([row["p"] for row in rows])
    for row, p_value in zip(rows, adjusted):
        row["p_holm"] = p_value
    return rows


def mean_std(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if array.size > 1 else None,
        "n": int(array.size),
    }


def summarize(runs: dict) -> dict:
    report = {"primary_family": [], "datasets": {}}
    primary_rows = []
    for dataset in DATASETS:
        block = {"heads": {}}
        for head in HEADS:
            accuracy = metric_table(runs, dataset, head, auc_reducer("fresh_accuracy", 40, 200))
            early = metric_table(runs, dataset, head, auc_reducer("fresh_accuracy", 40, 100))
            mse = metric_table(runs, dataset, head, auc_reducer("fresh_mse", 40, 200))
            exposed = metric_table(runs, dataset, head, auc_reducer("exposed_accuracy", 40, 200))
            primary = paired(accuracy[PRIMARY], accuracy["random"])
            primary.update({"dataset": dataset, "head": head, "method": PRIMARY, "baseline": "random"})
            primary_rows.append(primary)
            family_b = contrasts(accuracy, EPSILONS)
            family_c = contrasts(accuracy, OTHER_RULES)
            checkpoints = {}
            for labels in CHECKPOINTS:
                values = metric_table(runs, dataset, head, checkpoint_reducer(labels, "fresh_accuracy"))
                checkpoints[str(labels)] = {
                    method: mean_std(series) | {"minus_random": paired(series, values["random"])}
                    for method, series in values.items()
                }
            recall = []
            for class_index in range(10):
                values = metric_table(runs, dataset, head, recall_reducer(200, class_index))
                recall.append(
                    {
                        "class": class_index,
                        "random": mean_std(values["random"]),
                        "quadratic_eps0.10": mean_std(values[PRIMARY]),
                        "minus_random": paired(values[PRIMARY], values["random"]),
                    }
                )
            block["heads"][head] = {
                "fresh_auc_40_200": {method: mean_std(series) for method, series in accuracy.items()},
                "fresh_auc_40_100": {method: mean_std(series) for method, series in early.items()},
                "fresh_mse_auc_40_200": {method: mean_std(series) for method, series in mse.items()},
                "epsilon_sweep_vs_random": family_b,
                "other_rules_vs_random": family_c,
                "early_auc_vs_random": contrasts(early, (PRIMARY,)),
                "mse_auc_vs_random": contrasts(mse, (PRIMARY,)),
                "checkpoints": checkpoints,
                "fresh_recall_at_200_primary_vs_random": recall,
                "exposed_auc_40_200_sensitivity": {
                    method: mean_std(series) for method, series in exposed.items()
                },
                "exposed_primary_vs_random": paired(exposed[PRIMARY], exposed["random"]),
            }
        head_rows = []
        for method in ("random", PRIMARY):
            dense = metric_table(runs, dataset, "dense", auc_reducer("fresh_accuracy", 40, 200))[method]
            masked = metric_table(runs, dataset, "masked", auc_reducer("fresh_accuracy", 40, 200))[method]
            row = paired(dense, masked)
            row.update({"dataset": dataset, "method": method, "contrast": "dense_minus_masked"})
            head_rows.append(row)
        block["dense_minus_masked"] = head_rows
        report["datasets"][dataset] = block
    adjusted = holm([row["p"] for row in primary_rows])
    for row, p_value in zip(primary_rows, adjusted):
        row["p_holm"] = p_value
        row["family"] = "A_primary_eps0.10_vs_random"
    report["primary_family"] = primary_rows
    head_family = [row for dataset in DATASETS for row in report["datasets"][dataset]["dense_minus_masked"]]
    for row, p_value in zip(head_family, holm([row["p"] for row in head_family])):
        row["p_holm"] = p_value
    return report


def write_figures(runs: dict, report: dict, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    budgets = list(range(40, 201))
    for dataset in DATASETS:
        for head in HEADS:
            figure, axis = plt.subplots(figsize=(7.6, 4.4))
            for method in METHODS:
                curves = []
                for seed in SEEDS:
                    curves.append(curve(runs[dataset][seed][head][method]["history"], "fresh_accuracy"))
                stacked = np.asarray(curves)
                axis.plot(budgets, stacked.mean(axis=0), label=method, linewidth=1.2)
            axis.set_xlabel("Labeled pool images")
            axis.set_ylabel("Fresh official-test accuracy")
            axis.set_title(f"{dataset} {head}")
            axis.legend(frameon=False, fontsize=7, ncol=2)
            figure.tight_layout()
            figure.savefig(destination / f"{dataset}_{head}_accuracy.png", dpi=150)
            plt.close(figure)
    labels = [f"{row['dataset']} {row['head']}" for row in report["primary_family"]]
    means = [row["mean"] for row in report["primary_family"]]
    lows = [row["mean"] - row["ci95_low"] for row in report["primary_family"]]
    highs = [row["ci95_high"] - row["mean"] for row in report["primary_family"]]
    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    axis.bar(np.arange(len(labels)), means, yerr=np.vstack([lows, highs]), capsize=4)
    axis.axhline(0.0, color="black", linewidth=0.7)
    axis.set_xticks(np.arange(len(labels)))
    axis.set_xticklabels(labels, rotation=15, ha="right")
    axis.set_ylabel("Paired AUC difference, ε=0.10 minus random")
    axis.set_title("Primary fresh-test contrasts")
    figure.tight_layout()
    figure.savefig(destination / "primary_contrasts.png", dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    directory = Path(args.root) / "results/study_vision_continuous/quadratic_trajectories"
    runs = load_runs(directory)
    report = summarize(runs)
    for dataset in DATASETS:
        committee = json.loads((directory / f"committee_{dataset}.json").read_text())
        report["datasets"][dataset]["committee"] = {
            "chosen": committee["chosen"],
            "stable": committee["stable"],
            "sizes": committee["sizes"],
        }
        geometry = json.loads((directory / f"geometry_{dataset}.json").read_text())
        report["datasets"][dataset]["geometry_states"] = geometry["states"]
    destination = directory / "figures"
    write_figures(runs, report, destination)
    path = directory / "summary.json"
    path.write_text(json.dumps(json_ready(report)))
    print(f"wrote {path}", flush=True)
    for row in report["primary_family"]:
        print(
            f"PRIMARY {row['dataset']} {row['head']} {row['mean']:+.4f} "
            f"[{row['ci95_low']:+.4f}, {row['ci95_high']:+.4f}] "
            f"p {row['p']:.3f} holm {row['p_holm']:.3f} "
            f"pos {row['positive']}/25",
            flush=True,
        )


if __name__ == "__main__":
    main()
