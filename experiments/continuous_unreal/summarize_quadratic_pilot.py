"""Summarize the five-seed Quadratic-UNREAL pilot. Exploratory, not a test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.continuous_unreal.common import json_ready

CHECKPOINTS = (40, 60, 100, 150, 200)
METHODS = (
    ("random", None, "Random"),
    ("bootstrap", None, "Bootstrap QBC"),
    ("quadratic", 0.05, "Quadratic-UNREAL 0.05"),
    ("quadratic", 0.10, "Quadratic-UNREAL 0.10"),
    ("quadratic", 0.20, "Quadratic-UNREAL 0.20"),
    ("quadratic", 0.50, "Quadratic-UNREAL 0.50"),
)
COLORS = {
    "Random": "#4c566a",
    "Bootstrap QBC": "#5e81ac",
    "Quadratic-UNREAL 0.05": "#a3be8c",
    "Quadratic-UNREAL 0.10": "#ebcb8b",
    "Quadratic-UNREAL 0.20": "#d08770",
    "Quadratic-UNREAL 0.50": "#bf616a",
}


def suffix(method: str, epsilon: float | None) -> str:
    return method if epsilon is None else f"{method}_eps{epsilon:.2f}"


def normalized_auc(accuracy: np.ndarray, start: int, end: int) -> float:
    """Trapezoid integral of accuracy over labels, divided by the label width."""
    left = start - 40
    right = end - 40
    grid = np.arange(start, end + 1)
    integrate = getattr(np, "trapezoid", None) or np.trapz
    return float(integrate(accuracy[left : right + 1], grid) / (end - start))


def series(history: list[dict], key: str) -> np.ndarray:
    values = []
    for row in history:
        value = row.get(key)
        values.append(np.nan if value is None else float(value))
    return np.asarray(values, dtype=float)


def load_runs(result_dir: Path) -> dict:
    runs = {}
    for dataset_dir in sorted(path for path in result_dir.iterdir() if path.name in {"cifar10", "stl10"}):
        dataset_runs = []
        for method, epsilon, name in METHODS:
            by_seed = {}
            for seed in range(5):
                path = dataset_dir / f"seed{seed}_{suffix(method, epsilon)}.json"
                if not path.exists():
                    raise FileNotFoundError(path)
                payload = json.loads(path.read_text())
                by_seed[seed] = payload
            dataset_runs.append({"name": name, "method": method, "epsilon": epsilon, "seeds": by_seed})
        runs[dataset_dir.name] = dataset_runs
    return runs


def _mean_std(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)),
        "min": float(array.min()),
        "max": float(array.max()),
        "seeds": [float(value) for value in array],
    }


def summarize_dataset(dataset: str, arms: list[dict]) -> dict:
    initial = {}
    for arm in arms:
        for seed, payload in arm["seeds"].items():
            initial.setdefault(seed, payload["initial_labeled_positions"])
            if payload["initial_labeled_positions"] != initial[seed]:
                raise RuntimeError(f"{dataset} seed {seed} initial labeled set differs across methods")
            if payload["history"][0]["labels"] != 40 or payload["final_labels"] != 200:
                raise RuntimeError(f"{dataset} {arm['name']} seed {seed} did not run from 40 to 200")
    random_arm = arms[0]
    bootstrap_arm = arms[1]
    report_arms = []
    for arm in arms:
        accuracies = np.vstack([series(arm["seeds"][seed]["history"], "accuracy") for seed in range(5)])
        totals = [arm["seeds"][seed]["seconds"] for seed in range(5)]
        step_means = []
        for seed in range(5):
            step_means.append(float(np.mean(series(arm["seeds"][seed]["history"], "seconds")[1:])))
        checkpoints = {}
        for label_count in CHECKPOINTS:
            index = label_count - 40
            checkpoints[str(label_count)] = _mean_std(accuracies[:, index].tolist())
        auc = {
            "40-100": _mean_std([normalized_auc(accuracies[seed], 40, 100) for seed in range(5)]),
            "40-200": _mean_std([normalized_auc(accuracies[seed], 40, 200) for seed in range(5)]),
        }
        paired = {}
        for baseline_name, baseline in (("random", random_arm), ("bootstrap", bootstrap_arm)):
            base = np.vstack([series(baseline["seeds"][seed]["history"], "accuracy") for seed in range(5)])
            entry = {}
            for label_count in CHECKPOINTS:
                index = label_count - 40
                entry[str(label_count)] = _mean_std((accuracies[:, index] - base[:, index]).tolist())
            entry["auc_40_100"] = _mean_std(
                [
                    normalized_auc(accuracies[seed], 40, 100) - normalized_auc(base[seed], 40, 100)
                    for seed in range(5)
                ]
            )
            entry["auc_40_200"] = _mean_std(
                [
                    normalized_auc(accuracies[seed], 40, 200) - normalized_auc(base[seed], 40, 200)
                    for seed in range(5)
                ]
            )
            paired[baseline_name] = entry
        diagnostics = None
        if arm["method"] != "random":
            diagnostics = {}
            for key in ("disagreement", "mean_entropy", "unanimous_fraction"):
                values = np.vstack([series(arm["seeds"][seed]["history"], key) for seed in range(5)])
                # The initial row has no committee. Average the acquisition steps.
                diagnostics[key] = {
                    "mean_over_budget": _mean_std(np.nanmean(values[:, 1:], axis=1).tolist()),
                    "at_labels": {
                        str(label_count): _mean_std(values[:, label_count - 40].tolist())
                        for label_count in CHECKPOINTS
                        if label_count != 40
                    },
                }
        acquired = np.vstack([arm["seeds"][seed]["acquired_class_counts"] for seed in range(5)]).astype(float)
        report_arms.append(
            {
                "name": arm["name"],
                "method": arm["method"],
                "epsilon": arm["epsilon"],
                "membership_failures": [arm["seeds"][seed]["membership_failures"] for seed in range(5)],
                "checkpoints": checkpoints,
                "normalized_auc": auc,
                "paired_difference": paired,
                "diagnostics": diagnostics,
                "acquired_class_fraction": {
                    "mean": (acquired.mean(axis=0) / 160.0).tolist(),
                    "seeds": (acquired / 160.0).tolist(),
                },
                "total_seconds": _mean_std(totals),
                "seconds_per_acquisition": _mean_std(step_means),
                "accuracy_by_seed": accuracies.tolist(),
            }
        )
    return {"dataset": dataset, "initial_sets_match_within_seed": True, "arms": report_arms}


def _band(axis, grid, values, color, label):
    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=1)
    axis.plot(grid, mean, color=color, label=label, linewidth=1.8)
    axis.fill_between(grid, mean - std, mean + std, color=color, alpha=0.18, linewidth=0)


def plot_dataset(dataset: str, arms: list[dict], figure_dir: Path) -> None:
    grid = np.arange(40, 201)
    title = "CIFAR-10" if dataset == "cifar10" else "STL-10"
    figure, axis = plt.subplots(figsize=(8.2, 4.8))
    for arm in arms:
        values = np.vstack([series(arm["seeds"][seed]["history"], "accuracy") for seed in range(5)])
        _band(axis, grid, values, COLORS[arm["name"]], arm["name"])
    axis.set_title(f"{title} test accuracy")
    axis.set_xlabel("Labeled images")
    axis.set_ylabel("Test accuracy")
    axis.set_xlim(40, 200)
    axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(figure_dir / f"{dataset}_accuracy.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8.2, 4.8))
    for arm in arms:
        if arm["method"] != "quadratic":
            continue
        values = np.vstack([series(arm["seeds"][seed]["history"], "accuracy") for seed in range(5)])
        _band(axis, grid, values, COLORS[arm["name"]], arm["name"])
    for arm in arms:
        if arm["method"] == "quadratic":
            continue
        values = np.vstack([series(arm["seeds"][seed]["history"], "accuracy") for seed in range(5)])
        axis.plot(grid, values.mean(axis=0), color=COLORS[arm["name"]], linestyle="--", linewidth=1.2, label=arm["name"])
    axis.set_title(f"{title} accuracy across epsilon")
    axis.set_xlabel("Labeled images")
    axis.set_ylabel("Test accuracy")
    axis.set_xlim(40, 200)
    axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(figure_dir / f"{dataset}_epsilon.png", dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(3, 1, figsize=(8.2, 8.4), sharex=True)
    keys = (
        ("disagreement", "Pairwise class disagreement"),
        ("mean_entropy", "Mean vote entropy"),
        ("unanimous_fraction", "Fraction of unanimous candidates"),
    )
    for axis, (key, label) in zip(axes, keys):
        for arm in arms:
            if arm["method"] == "random":
                continue
            values = np.vstack([series(arm["seeds"][seed]["history"], key) for seed in range(5)])
            _band(axis, grid[1:], values[:, 1:], COLORS[arm["name"]], arm["name"])
        axis.set_ylabel(label)
    axes[0].set_title(f"{title} committee diagnostics")
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    axes[-1].set_xlabel("Labeled images")
    figure.tight_layout()
    figure.savefig(figure_dir / f"{dataset}_diagnostics.png", dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    result_dir = Path(args.result_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(result_dir)
    summary = {
        "exploratory": True,
        "confirmatory": False,
        "normalized_auc": "trapezoid integral of test accuracy over the labeled-count axis, divided by the width of that axis",
        "uncertainty": "sample standard deviation across seeds 0-4, with ddof 1",
        "datasets": {dataset: summarize_dataset(dataset, arms) for dataset, arms in runs.items()},
    }
    (output_dir / "summary.json").write_text(json.dumps(json_ready(summary)))
    for dataset, arms in runs.items():
        plot_dataset(dataset, arms, output_dir)
    print(f"wrote {output_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
