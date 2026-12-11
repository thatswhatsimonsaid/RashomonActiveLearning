"""Aggregate the exploratory 40-epoch sensitivity. No confirmatory adjustment."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.continuous_unreal.plot_schedule_sensitivity import (
    aulc_heatmaps,
    diversity_figure,
    learning_curves,
    representation_quality,
    validation_curves,
)
from experiments.continuous_unreal.replication_plan import (
    model_dir,
    trajectory_dir,
)
from experiments.continuous_unreal.schedule_sensitivity import (
    COMMITTEE_METHODS,
    SENSITIVITY_AL_SEEDS,
    SENSITIVITY_BASELINES,
    SENSITIVITY_DATASETS,
    SENSITIVITY_METHODS,
    SENSITIVITY_REPLICATES,
    nested_schedule_contrast,
    sensitivity_model_dir,
    sensitivity_trajectory_dir,
)
from src.utils.quadratic_acquire import first_crossing, horizon_label, normalized_auc

HEADS = ("masked", "dense")
INITIAL = 40
FINAL = 200


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def curve(payload: dict, key: str) -> np.ndarray:
    ordered = sorted(payload["history"], key=lambda row: int(row["labels"]))
    labels = [int(row["labels"]) for row in ordered]
    if labels != list(range(INITIAL, FINAL + 1)):
        raise ValueError(f"{payload.get('dataset')} history is not one row per label from 40 through 200")
    if any(key not in row for row in ordered):
        raise ValueError(f"history is missing {key}")
    return np.asarray([float(row[key]) for row in ordered], dtype=float)


def trajectory_path(root: Path, schedule: str, dataset: str, replicate: int, al_seed: int, head: str, method: str) -> Path:
    if schedule == "epoch40":
        directory = root / sensitivity_trajectory_dir(dataset, replicate)
    elif schedule == "epoch4":
        directory = root / trajectory_dir(dataset, replicate)
    else:
        raise ValueError(schedule)
    return directory / f"seed{al_seed}_{head}_{method}.json"


def write_table(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError(f"no rows for {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def aulc(payload: dict, key: str) -> float:
    return float(normalized_auc(curve(payload, key), INITIAL, FINAL))


def half_rise_savings(method_payload: dict, random_payload: dict) -> dict:
    random_curve = curve(random_payload, "accuracy")
    start = float(random_curve[0])
    end = float(random_curve[-1])
    target = start + 0.5 * (end - start) if end > start else end
    method_hit = horizon_label(first_crossing(curve(method_payload, "accuracy"), target))
    random_hit = horizon_label(first_crossing(random_curve, target))
    return {
        "target": target,
        "method_horizon": method_hit,
        "random_horizon": random_hit,
        "labels_saved": float(random_hit - method_hit),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    cache: dict[tuple, dict] = {}

    def get(schedule: str, dataset: str, replicate: int, al_seed: int, head: str, method: str) -> dict:
        key = (schedule, dataset, replicate, al_seed, head, method)
        if key not in cache:
            payload = load_json(trajectory_path(root, schedule, dataset, replicate, al_seed, head, method))
            if schedule == "epoch40" and payload.get("schedule") != "epoch40":
                raise RuntimeError(f"40-epoch file is not tagged: {key}")
            if int(payload["query_count"]) != FINAL - INITIAL:
                raise RuntimeError(f"trajectory is not the full budget: {key}")
            cache[key] = payload
        return cache[key]

    seed_rows = []
    summary_rows = []
    for dataset in SENSITIVITY_DATASETS:
        for head in HEADS:
            for baseline in SENSITIVITY_BASELINES:
                for metric in ("accuracy", "mse"):
                    contrast_input = []
                    for replicate in SENSITIVITY_REPLICATES:
                        for al_seed in SENSITIVITY_AL_SEEDS:
                            long_u = get("epoch40", dataset, replicate, al_seed, head, "quadratic_eps0.10")
                            long_b = get("epoch40", dataset, replicate, al_seed, head, baseline)
                            short_u = get("epoch4", dataset, replicate, al_seed, head, "quadratic_eps0.10")
                            short_b = get("epoch4", dataset, replicate, al_seed, head, baseline)
                            if long_u["initial_labeled_positions"] != short_u["initial_labeled_positions"]:
                                raise RuntimeError("paired trajectories do not share the initial labeled set")
                            if long_u["initial_labeled_positions"] != long_b["initial_labeled_positions"]:
                                raise RuntimeError("40-epoch arms do not share the initial labeled set")
                            gap40 = aulc(long_u, metric) - aulc(long_b, metric)
                            gap4 = aulc(short_u, metric) - aulc(short_b, metric)
                            contrast_input.append(
                                {
                                    "replicate": replicate,
                                    "al_seed": al_seed,
                                    "gap_epoch40": gap40,
                                    "gap_epoch4": gap4,
                                }
                            )
                            seed_rows.append(
                                {
                                    "dataset": dataset,
                                    "head": head,
                                    "baseline": baseline,
                                    "metric": metric,
                                    "replicate": replicate,
                                    "al_seed": al_seed,
                                    "aulc_unreal_epoch40": aulc(long_u, metric),
                                    "aulc_baseline_epoch40": aulc(long_b, metric),
                                    "gap_epoch40": gap40,
                                    "aulc_unreal_epoch4": aulc(short_u, metric),
                                    "aulc_baseline_epoch4": aulc(short_b, metric),
                                    "gap_epoch4": gap4,
                                    "difference": gap40 - gap4,
                                }
                            )
                    aggregated = nested_schedule_contrast(contrast_input)
                    summary_rows.append(
                        {
                            "dataset": dataset,
                            "head": head,
                            "baseline": baseline,
                            "metric": metric,
                            "estimate": aggregated["estimate"],
                            "replicate0": aggregated["replicate_means"][0],
                            "replicate1": aggregated["replicate_means"][1],
                            "gap_epoch40": float(np.mean([row["gap_epoch40"] for row in contrast_input])),
                            "gap_epoch4": float(np.mean([row["gap_epoch4"] for row in contrast_input])),
                        }
                    )
    savings_rows = []
    for dataset in SENSITIVITY_DATASETS:
        for head in HEADS:
            for method in ("quadratic_eps0.10", "ordinary_bootstrap", "margin"):
                contrast_input = []
                for replicate in SENSITIVITY_REPLICATES:
                    for al_seed in SENSITIVITY_AL_SEEDS:
                        record = {"replicate": replicate, "al_seed": al_seed}
                        for schedule, field in (("epoch40", "gap_epoch40"), ("epoch4", "gap_epoch4")):
                            method_payload = get(schedule, dataset, replicate, al_seed, head, method)
                            random_payload = get(schedule, dataset, replicate, al_seed, head, "random")
                            saved = half_rise_savings(method_payload, random_payload)
                            record[field] = saved["labels_saved"]
                            savings_rows.append(
                                {
                                    "dataset": dataset,
                                    "head": head,
                                    "method": method,
                                    "schedule": schedule,
                                    "replicate": replicate,
                                    "al_seed": al_seed,
                                    **saved,
                                }
                            )
                        contrast_input.append(record)
                aggregated = nested_schedule_contrast(contrast_input)
                summary_rows.append(
                    {
                        "dataset": dataset,
                        "head": head,
                        "baseline": "random",
                        "metric": f"half_rise_labels_saved_{method}",
                        "estimate": aggregated["estimate"],
                        "replicate0": aggregated["replicate_means"][0],
                        "replicate1": aggregated["replicate_means"][1],
                        "gap_epoch40": float(np.mean([row["gap_epoch40"] for row in contrast_input])),
                        "gap_epoch4": float(np.mean([row["gap_epoch4"] for row in contrast_input])),
                    }
                )

    step_rows = []
    runtime_rows = []
    for dataset in SENSITIVITY_DATASETS:
        for replicate in SENSITIVITY_REPLICATES:
            for al_seed in SENSITIVITY_AL_SEEDS:
                for head in HEADS:
                    for method in SENSITIVITY_METHODS:
                        for schedule in ("epoch4", "epoch40"):
                            payload = get(schedule, dataset, replicate, al_seed, head, method)
                            runtime_rows.append(
                                {
                                    "dataset": dataset,
                                    "replicate": replicate,
                                    "al_seed": al_seed,
                                    "head": head,
                                    "method": method,
                                    "schedule": schedule,
                                    "seconds": float(payload["seconds"]),
                                }
                            )
                            for row in payload["history"]:
                                step_rows.append(
                                    {
                                        "dataset": dataset,
                                        "replicate": replicate,
                                        "al_seed": al_seed,
                                        "head": head,
                                        "method": method,
                                        "schedule": schedule,
                                        "labels": int(row["labels"]),
                                        "accuracy": float(row["accuracy"]),
                                        "mse": float(row["mse"]),
                                        "objective": float(row["objective"]),
                                        "disagreement": float(row["disagreement"]) if "disagreement" in row else "",
                                    }
                                )

    quality_rows = []
    validation_rows = []
    train_runtime = []
    for dataset in SENSITIVITY_DATASETS:
        for replicate in SENSITIVITY_REPLICATES:
            model = root / sensitivity_model_dir(dataset, replicate)
            metrics = load_json(model / "representation_metrics.json")
            curve_payload = load_json(model / "validation_curve.json")
            if int(curve_payload["epochs_recorded"]) != 40:
                raise RuntimeError(f"{dataset} replicate {replicate} did not record 40 epochs")
            if curve_payload.get("official_test_was_not_used") is not True:
                raise RuntimeError("validation curve does not record that the official test was unused")
            train_runtime.append(
                {
                    "dataset": dataset,
                    "replicate": replicate,
                    "seconds": float(curve_payload["seconds"]),
                    "selected_checkpoint": curve_payload["selected_checkpoint"],
                }
            )
            for row in curve_payload["rows"]:
                validation_rows.append(
                    {
                        "dataset": dataset,
                        "replicate": replicate,
                        "epoch": int(row["epoch"]),
                        "phase": row["phase"],
                        "validation_accuracy": float(row["validation_accuracy"]),
                        "updates_representation": bool(row["updates_representation"]),
                        "updates_original_head_only": bool(row["updates_original_head_only"]),
                    }
                )
            for schedule in ("epoch4", "epoch40"):
                item = metrics[schedule]
                quality_rows.append(
                    {
                        "dataset": dataset,
                        "replicate": replicate,
                        "schedule": schedule,
                        "selected_checkpoint": item["selected_checkpoint"],
                        "filename_validation_accuracy": float(item["filename_validation_accuracy"]),
                        "recomputed_validation_accuracy": float(item["recomputed_validation_accuracy"]),
                        "official_test_accuracy": float(item["official_test_accuracy"]),
                        "selection_used_official_test": item["selection_used_official_test"],
                    }
                )
            locked_name = metrics["epoch4"]["selected_checkpoint"]
            locked_dir = root / model_dir(dataset, replicate)
            if not (locked_dir / locked_name).is_file() and not list(locked_dir.glob("*.pth")):
                raise RuntimeError(f"locked checkpoint directory is missing for {dataset} replicate {replicate}")

    initial_rows = []
    for dataset in SENSITIVITY_DATASETS:
        for replicate in SENSITIVITY_REPLICATES:
            for al_seed in SENSITIVITY_AL_SEEDS:
                for head in HEADS:
                    for schedule in ("epoch4", "epoch40"):
                        payload = get(schedule, dataset, replicate, al_seed, head, "random")
                        first = next(row for row in payload["history"] if int(row["labels"]) == 40)
                        initial_rows.append(
                            {
                                "dataset": dataset,
                                "replicate": replicate,
                                "al_seed": al_seed,
                                "head": head,
                                "schedule": schedule,
                                "accuracy_at_40": float(first["accuracy"]),
                                "mse_at_40": float(first["mse"]),
                                "objective_at_40": float(first["objective"]),
                            }
                        )

    diversity_rows = []
    relative_rows = []
    for dataset in SENSITIVITY_DATASETS:
        for replicate in SENSITIVITY_REPLICATES:
            for al_seed in SENSITIVITY_AL_SEEDS:
                payload = load_json(root / sensitivity_trajectory_dir(dataset, replicate) / f"diversity_seed{al_seed}.json")
                diversity_rows.extend(payload["rows"])
    diversity = pd.DataFrame(diversity_rows)
    for dataset in SENSITIVITY_DATASETS:
        for method in COMMITTEE_METHODS:
            for budget in (40, 100, 200):
                contrast_input = []
                for replicate in SENSITIVITY_REPLICATES:
                    for al_seed in SENSITIVITY_AL_SEEDS:
                        gaps = {}
                        for schedule, field in (("epoch40", "gap_epoch40"), ("epoch4", "gap_epoch4")):
                            masked = diversity[
                                (diversity["dataset"] == dataset)
                                & (diversity["replicate"] == replicate)
                                & (diversity["al_seed"] == al_seed)
                                & (diversity["schedule"] == schedule)
                                & (diversity["head"] == "masked")
                                & (diversity["method"] == method)
                                & (diversity["labels"] == budget)
                            ]
                            dense = diversity[
                                (diversity["dataset"] == dataset)
                                & (diversity["replicate"] == replicate)
                                & (diversity["al_seed"] == al_seed)
                                & (diversity["schedule"] == schedule)
                                & (diversity["head"] == "dense")
                                & (diversity["method"] == method)
                                & (diversity["labels"] == budget)
                            ]
                            if len(masked) != 1 or len(dense) != 1:
                                raise RuntimeError(f"diversity row missing for {dataset} {method} {schedule} {budget}")
                            gaps[field] = float(dense["median_pairwise_hamming"].iloc[0] - masked["median_pairwise_hamming"].iloc[0])
                        contrast_input.append({"replicate": replicate, "al_seed": al_seed, **gaps})
                        relative_rows.append(
                            {
                                "dataset": dataset,
                                "method": method,
                                "labels": budget,
                                "replicate": replicate,
                                "al_seed": al_seed,
                                "dense_minus_masked_epoch40": gaps["gap_epoch40"],
                                "dense_minus_masked_epoch4": gaps["gap_epoch4"],
                                "difference": gaps["gap_epoch40"] - gaps["gap_epoch4"],
                            }
                        )
                aggregated = nested_schedule_contrast(contrast_input)
                summary_rows.append(
                    {
                        "dataset": dataset,
                        "head": "dense_minus_masked",
                        "baseline": method,
                        "metric": f"hamming_relative_labels_{budget}",
                        "estimate": aggregated["estimate"],
                        "replicate0": aggregated["replicate_means"][0],
                        "replicate1": aggregated["replicate_means"][1],
                        "gap_epoch40": float(np.mean([row["gap_epoch40"] for row in contrast_input])),
                        "gap_epoch4": float(np.mean([row["gap_epoch4"] for row in contrast_input])),
                    }
                )

    geometry_rows = []
    for dataset in SENSITIVITY_DATASETS:
        for replicate in SENSITIVITY_REPLICATES:
            for schedule in ("epoch4", "epoch40"):
                payload = load_json(root / sensitivity_trajectory_dir(dataset, replicate) / f"geometry_{schedule}.json")
                for state in payload["states"]:
                    energy = state["energy"]
                    variance = state["score_variance"]["0.10"]
                    geometry_rows.append(
                        {
                            "dataset": dataset,
                            "replicate": replicate,
                            "schedule": schedule,
                            "seed": int(state["seed"]),
                            "labels": int(state["labels"]),
                            "head": state["head"],
                            "objective": float(state["objective"]),
                            "dimension": int(state["dimension"]),
                            "score_variance_mean_eps0.10": float(variance["mean"]),
                            "score_variance_max_eps0.10": float(variance["max"]),
                            "quadratic_fraction_labeled_null": float(energy["quadratic_fraction_labeled_null"]),
                            "quadratic_fraction_pool_invisible": float(energy["quadratic_fraction_pool_invisible"]),
                            "labeled_null_directions": int(energy["labeled_null_directions"]),
                            "directions": int(energy["directions"]),
                        }
                    )

    write_table(output / "contrast_by_seed.csv", seed_rows)
    write_table(output / "contrast_summary.csv", summary_rows)
    write_table(output / "half_rise_by_seed.csv", savings_rows)
    write_table(output / "learning_curves.csv", step_rows)
    write_table(output / "active_learning_runtime.csv", runtime_rows)
    write_table(output / "representation_quality.csv", quality_rows)
    write_table(output / "validation_curves.csv", validation_rows)
    write_table(output / "representation_runtime.csv", train_runtime)
    write_table(output / "initial_head.csv", initial_rows)
    write_table(output / "diversity.csv", diversity_rows)
    write_table(output / "diversity_masked_vs_dense.csv", relative_rows)
    write_table(output / "geometry.csv", geometry_rows)

    summary = pd.DataFrame(summary_rows)
    aulc_heatmaps(summary[summary["metric"] == "accuracy"], output)
    learning_curves(pd.DataFrame(step_rows), output)
    validation_curves(pd.DataFrame(validation_rows), output)
    representation_quality(pd.DataFrame(quality_rows), output)
    diversity_figure(pd.DataFrame(diversity_rows), output)
    print(f"wrote sensitivity summary under {output}", flush=True)


if __name__ == "__main__":
    main()
