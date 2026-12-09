"""Prespecified summary of the nine-dataset Quadratic-UNREAL replication.

The primary family is four equal-weight means, Holm-adjusted together:

* masked, ε = 0.10 minus random
* dense, ε = 0.10 minus random
* masked, ε = 0.10 minus ordinary bootstrap
* dense, ε = 0.10 minus ordinary bootstrap

Each dataset mean averages active-learning seeds inside a representation
replicate, then averages replicates. The equal-weight mean averages datasets.
Seeds are not treated as independent replicates. The epsilon sweep is reported
and does not replace ε = 0.10.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.continuous_unreal.common import json_ready
from experiments.continuous_unreal.replication_plan import (
    AL_SEEDS,
    DATASETS,
    FINAL_LABELS,
    HEADS,
    INITIAL_LABELS,
    METHODS,
    MIN_REPLICATES_PER_DATASET,
    MIN_SEEDS_PER_REPLICATE,
    PRETRAINING,
    PRIMARY_EPSILON,
    PRIMARY_METHOD,
    REPLICATES,
    SENSITIVITY_EXCLUDED,
    assert_writable,
    combine_datasets,
    dataset_from_replicates,
    holm,
    primary_contrasts,
    secondary_contrasts,
    sensitivity_datasets,
    usable_seed_count,
    variance_components,
)
from src.utils.quadratic_acquire import first_crossing, horizon_label, normalized_auc


def check_plan() -> None:
    expected = [
        ("masked", "random"),
        ("dense", "random"),
        ("masked", "ordinary_bootstrap"),
        ("dense", "ordinary_bootstrap"),
    ]
    if primary_contrasts() != expected or PRIMARY_EPSILON != 0.10 or PRIMARY_METHOD != "quadratic_eps0.10":
        raise SystemExit("the primary family does not match the approved plan")
    if set(SENSITIVITY_EXCLUDED) != {"imagenette", "imagewoof"}:
        raise SystemExit("the seven-dataset sensitivity set drifted")
    print("REPLICATION_PLAN_FROZEN", flush=True)


def curve(payload: dict, key: str) -> np.ndarray:
    history = payload["history"]
    labels = [int(row["labels"]) for row in history]
    if labels != list(range(INITIAL_LABELS, FINAL_LABELS + 1)):
        raise RuntimeError(f"trajectory labels are {labels[0]}..{labels[-1]} ({len(labels)} points)")
    return np.asarray([float(row[key]) for row in history], dtype=float)


def load_runs(root: Path) -> dict:
    runs = {}
    base = root / "results/study_vision_continuous/quadratic_replication"
    for dataset in DATASETS:
        runs[dataset] = {}
        for replicate in range(REPLICATES):
            runs[dataset][replicate] = {}
            for al_seed in range(AL_SEEDS):
                cell = {}
                for head in HEADS:
                    for method in METHODS:
                        path = base / dataset / f"replicate{replicate}" / f"seed{al_seed}_{head}_{method}.json"
                        if path.is_file():
                            cell.setdefault(head, {})[method] = json.loads(path.read_text())
                if cell:
                    runs[dataset][replicate][al_seed] = cell
    return runs


def paired_seed_deltas(runs: dict, dataset: str, head: str, baseline: str, key: str) -> list[list[float]]:
    grouped = []
    for replicate in range(REPLICATES):
        deltas = []
        for al_seed in range(AL_SEEDS):
            cell = runs[dataset][replicate].get(al_seed, {}).get(head, {})
            if PRIMARY_METHOD not in cell or baseline not in cell:
                continue
            left = cell[PRIMARY_METHOD]
            right = cell[baseline]
            if left["initial_labeled_positions"] != right["initial_labeled_positions"]:
                continue
            deltas.append(float(normalized_auc(curve(left, key), INITIAL_LABELS, FINAL_LABELS) - normalized_auc(curve(right, key), INITIAL_LABELS, FINAL_LABELS)))
        if usable_seed_count(len(deltas)):
            grouped.append(deltas)
    return grouped


def threshold_deltas(runs: dict, dataset: str, head: str, baseline: str) -> list[list[float]]:
    grouped = []
    for replicate in range(REPLICATES):
        deltas = []
        for al_seed in range(AL_SEEDS):
            cell = runs[dataset][replicate].get(al_seed, {}).get(head, {})
            if PRIMARY_METHOD not in cell or "random" not in cell or baseline not in cell:
                continue
            random_curve = curve(cell["random"], "accuracy")
            start = float(random_curve[0])
            end = float(random_curve[-1])
            target = start + 0.5 * (end - start) if end > start else end
            left_hit = horizon_label(first_crossing(curve(cell[PRIMARY_METHOD], "accuracy"), target))
            right_hit = horizon_label(first_crossing(curve(cell[baseline], "accuracy"), target))
            deltas.append(float(right_hit - left_hit))
        if usable_seed_count(len(deltas)):
            grouped.append(deltas)
    return grouped


def summarize_groups(groups: list[list[float]]) -> dict:
    if len(groups) < MIN_REPLICATES_PER_DATASET:
        return {"included": False, "replicates": len(groups), "mean": None, "n": len(groups), "variance": None}
    means = [float(np.mean(group)) for group in groups]
    summary = dataset_from_replicates(means)
    summary["seed_counts"] = [len(group) for group in groups]
    summary["components"] = variance_components(groups)
    return summary


def family(
    runs: dict,
    contrasts: list[tuple[str, str]],
    datasets: list[str],
    key: str = "accuracy",
    adjust: bool = True,
) -> list[dict]:
    rows = []
    for head, baseline in contrasts:
        per_dataset = []
        details = []
        for dataset in datasets:
            summary = summarize_groups(paired_seed_deltas(runs, dataset, head, baseline, key))
            details.append({"dataset": dataset, **summary})
            if summary.get("included"):
                per_dataset.append(summary)
        combined = combine_datasets(per_dataset)
        rows.append(
            {
                "head": head,
                "baseline": baseline,
                "contrast": f"quadratic ε={PRIMARY_EPSILON:.2f} minus {baseline}",
                "outcome": key,
                "datasets": [row["dataset"] for row in details if row.get("included")],
                "omitted": [row["dataset"] for row in details if not row.get("included")],
                "equal_weight": combined,
                "by_dataset": details,
            }
        )
    if adjust and any(row["equal_weight"]["included"] for row in rows):
        adjusted = holm(
            [row["equal_weight"]["p_value"] if row["equal_weight"]["included"] else 1.0 for row in rows]
        )
    else:
        adjusted = [None] * len(rows)
    for row, value in zip(rows, adjusted):
        row["holm_p_value"] = value
    return rows


def epsilon_sweep(runs: dict, datasets: list[str]) -> dict:
    """Each tolerance versus random, within a head. This sweep does not change ε = 0.10."""
    report = {}
    for head in HEADS:
        rows = []
        for method in METHODS:
            if not method.startswith("quadratic_eps"):
                continue
            per_dataset = []
            for dataset in datasets:
                groups = []
                for replicate in range(REPLICATES):
                    deltas = []
                    for al_seed in range(AL_SEEDS):
                        cell = runs[dataset][replicate].get(al_seed, {}).get(head, {})
                        if method not in cell or "random" not in cell:
                            continue
                        if cell[method]["initial_labeled_positions"] != cell["random"]["initial_labeled_positions"]:
                            continue
                        deltas.append(
                            float(
                                normalized_auc(curve(cell[method], "accuracy"), INITIAL_LABELS, FINAL_LABELS)
                                - normalized_auc(curve(cell["random"], "accuracy"), INITIAL_LABELS, FINAL_LABELS)
                            )
                        )
                    if usable_seed_count(len(deltas)):
                        groups.append(deltas)
                summary = summarize_groups(groups)
                if summary.get("included"):
                    per_dataset.append(summary)
            combined = combine_datasets(per_dataset) if per_dataset else {"included": False, "p_value": None, "mean": None}
            rows.append({"method": method, "equal_weight": combined, "datasets": len(per_dataset)})
        adjusted = holm([row["equal_weight"]["p_value"] if row["equal_weight"].get("included") else 1.0 for row in rows])
        for row, value in zip(rows, adjusted):
            row["holm_p_value"] = value
            row["selected_as_primary"] = False
        report[head] = rows
    return report


def threshold_family(runs: dict, datasets: list[str]) -> list[dict]:
    rows = []
    for head, baseline in primary_contrasts() + secondary_contrasts():
        per_dataset = []
        for dataset in datasets:
            summary = summarize_groups(threshold_deltas(runs, dataset, head, baseline))
            if summary.get("included"):
                per_dataset.append(summary)
        rows.append(
            {
                "head": head,
                "baseline": baseline,
                "meaning": "baseline hitting label minus ε=0.10 hitting label; a miss scores 201",
                "equal_weight": combine_datasets(per_dataset) if per_dataset else {"included": False, "mean": None},
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--check-plan", action="store_true")
    args = parser.parse_args()
    check_plan()
    if args.check_plan:
        return
    root = Path(args.root)
    runs = load_runs(root)
    included = []
    inventory = {}
    for dataset in DATASETS:
        replicates = sum(1 for replicate in range(REPLICATES) if runs[dataset][replicate])
        inventory[dataset] = {
            "replicates_with_any_seed": replicates,
            "pretraining": PRETRAINING[dataset],
            "sensitivity_excluded": dataset in SENSITIVITY_EXCLUDED,
        }
        if replicates >= MIN_REPLICATES_PER_DATASET:
            included.append(dataset)
    primary = family(runs, primary_contrasts(), included)
    secondary = family(runs, secondary_contrasts(), included)
    squared = family(runs, primary_contrasts() + secondary_contrasts(), included, key="mse", adjust=False)
    sensitivity_pool = sensitivity_datasets(included)
    payload = {
        "plan": "vreal-replication-v1",
        "primary_epsilon": PRIMARY_EPSILON,
        "primary_epsilon_replaced": False,
        "aggregation": "seeds nested in representation replicates; datasets equal-weighted",
        "included_datasets": included,
        "inventory": inventory,
        "pretraining": PRETRAINING,
        "primary_family": primary,
        "secondary_family": secondary,
        "squared_error_aulc": squared,
        "epsilon_sweep_versus_random": epsilon_sweep(runs, included),
        "threshold_attainment": threshold_family(runs, included),
        "sensitivity_seven_datasets": {
            "excluded": list(SENSITIVITY_EXCLUDED),
            "included": sensitivity_pool,
            "primary_family": family(runs, primary_contrasts(), sensitivity_pool) if len(sensitivity_pool) >= 2 else None,
        },
        "units": {
            "accuracy_mean": "fraction correct, area-normalized from 40 to 200 labels",
            "points": "percentage points, 100 times the accuracy mean",
            "squared_error": "mean squared score error, same area normalization",
            "threshold": "labels, horizon score 201 when a curve never reaches its target",
        },
    }
    for row in primary:
        estimate = row["equal_weight"]
        if estimate.get("mean") is not None:
            estimate["points"] = 100.0 * estimate["mean"]
            if estimate.get("ci95_low") is not None:
                estimate["points_ci95_low"] = 100.0 * estimate["ci95_low"]
                estimate["points_ci95_high"] = 100.0 * estimate["ci95_high"]
    destination = root / "results/study_vision_continuous/quadratic_replication/summary.json"
    assert_writable(str(destination))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(json_ready(payload), indent=2))
    print(f"wrote {destination}", flush=True)
    for row in primary:
        estimate = row["equal_weight"]
        print(
            f"PRIMARY {row['head']} vs {row['baseline']}: "
            f"points={estimate.get('points')} holm={row['holm_p_value']} datasets={row['datasets']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
