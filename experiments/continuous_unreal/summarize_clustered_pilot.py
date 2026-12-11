"""Summarize the exploratory masked cluster-weighting pilot.

Reads the pilot trajectories and the locked standard and random trajectories.
It does not rewrite either. The accuracy area is the same trapezoid as
``src.utils.quadratic_acquire.normalized_auc``. The half-rise target is the
one in the replication design: halfway from the paired random curve at 40
labels to its value at 200, or the value at 200 when random does not rise.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.continuous_unreal.replication_plan import trajectory_dir
from experiments.continuous_unreal.run_clustered_pilot import DATASETS, DELTAS, METHODS, PRIMARY_CONTRAST, REPLICATES, SEEDS

INITIAL = 40
FINAL = 200


def normalized_auc(values: np.ndarray, start: int = INITIAL, end: int = FINAL) -> float:
    series = np.asarray(values, dtype=float)
    if series.size != end - start + 1:
        raise ValueError("the learning curve does not cover labels 40 through 200")
    area = float(np.sum(0.5 * (series[:-1] + series[1:])))
    return area / (end - start)


def horizon(values: np.ndarray, threshold: float) -> int:
    hits = np.flatnonzero(np.asarray(values, dtype=float) >= threshold)
    if hits.size == 0:
        return FINAL + 1
    return INITIAL + int(hits[0])


def half_rise_target(random_curve: np.ndarray) -> float:
    start = float(random_curve[0])
    end = float(random_curve[-1])
    if end <= start:
        return end
    return start + 0.5 * (end - start)


def curve(history: list, key: str) -> np.ndarray:
    ordered = sorted(history, key=lambda row: int(row["labels"]))
    labels = [int(row["labels"]) for row in ordered]
    if labels != list(range(INITIAL, FINAL + 1)):
        raise ValueError("history is not one row per label from 40 through 200")
    return np.array([float(row[key]) for row in ordered], dtype=float)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def standard_file(root: Path, dataset: str, replicate: int, al_seed: int, method: str) -> Path:
    return root / trajectory_dir(dataset, replicate) / f"seed{al_seed}_masked_{method}.json"


def write_table(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError(f"no rows for {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} rows {len(rows)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--pilot-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    pilot_dir = Path(args.pilot_dir)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    trajectories = []
    steps = []
    standard_steps = []
    seen_standard = set()
    missing = []
    for dataset in DATASETS:
        for replicate in REPLICATES:
            for al_seed in SEEDS:
                for method in METHODS:
                    for delta in DELTAS:
                        path = pilot_dir / f"{dataset}_r{replicate}_s{al_seed}_masked_{method}_delta{delta:.2f}.json"
                        if not path.is_file():
                            missing.append(str(path))
                            continue
                        payload = load_json(path)
                        standard = load_json(standard_file(root, dataset, replicate, al_seed, method))
                        random_arm = load_json(standard_file(root, dataset, replicate, al_seed, "random"))
                        standard_key = (dataset, replicate, al_seed, method)
                        if standard_key not in seen_standard:
                            seen_standard.add(standard_key)
                            for row in standard["history"]:
                                standard_steps.append(
                                    {
                                        "dataset": dataset,
                                        "replicate": replicate,
                                        "al_seed": al_seed,
                                        "method": method,
                                        "labels": row["labels"],
                                        "accuracy": row["accuracy"],
                                        "mse": row["mse"],
                                    }
                                )
                        accuracy = curve(payload["history"], "accuracy")
                        mse = curve(payload["history"], "mse")
                        standard_accuracy = curve(standard["history"], "accuracy")
                        standard_mse = curve(standard["history"], "mse")
                        random_accuracy = curve(random_arm["history"], "accuracy")
                        target = half_rise_target(random_accuracy)
                        pilot_horizon = horizon(accuracy, target)
                        standard_horizon = horizon(standard_accuracy, target)
                        random_horizon = horizon(random_accuracy, target)
                        queries = [row for row in payload["history"] if "clusters" in row]
                        acquired = [row for row in queries if row["acquired_row_changed_versus_uniform"]]
                        argmax = [row for row in queries if row["argmax_set_changed"]]
                        on_path = [row for row in queries if row["on_standard_path"]]
                        trajectories.append(
                            {
                                "dataset": dataset,
                                "replicate": replicate,
                                "al_seed": al_seed,
                                "method": method,
                                "delta": delta,
                                "accuracy_aulc": normalized_auc(accuracy),
                                "standard_accuracy_aulc": normalized_auc(standard_accuracy),
                                "random_accuracy_aulc": normalized_auc(random_accuracy),
                                "aulc_minus_standard": normalized_auc(accuracy) - normalized_auc(standard_accuracy),
                                "aulc_minus_random": normalized_auc(accuracy) - normalized_auc(random_accuracy),
                                "standard_aulc_minus_random": normalized_auc(standard_accuracy) - normalized_auc(random_accuracy),
                                "mse_aulc": normalized_auc(mse),
                                "standard_mse_aulc": normalized_auc(standard_mse),
                                "mse_aulc_minus_standard": normalized_auc(mse) - normalized_auc(standard_mse),
                                "accuracy_at_40": float(accuracy[0]),
                                "accuracy_at_200": float(accuracy[-1]),
                                "standard_accuracy_at_200": float(standard_accuracy[-1]),
                                "half_rise_target": target,
                                "horizon": pilot_horizon,
                                "standard_horizon": standard_horizon,
                                "random_horizon": random_horizon,
                                "labels_saved_versus_random": random_horizon - pilot_horizon,
                                "standard_labels_saved_versus_random": random_horizon - standard_horizon,
                                "labels_saved_minus_standard": (random_horizon - pilot_horizon)
                                - (random_horizon - standard_horizon),
                                "attained_target": int(pilot_horizon <= FINAL),
                                "standard_attained_target": int(standard_horizon <= FINAL),
                                "first_argmax_divergence_budget": payload["first_argmax_divergence_budget"],
                                "first_acquired_divergence_budget": payload["first_acquired_divergence_budget"],
                                "acquired_changes_on_shared_path": int(
                                    sum(row["acquired_row_changed_versus_uniform"] for row in on_path)
                                ),
                                "argmax_changes_on_shared_path": int(sum(row["argmax_set_changed"] for row in on_path)),
                                "acquired_changes_all_steps": len(acquired),
                                "argmax_changes_all_steps": len(argmax),
                                "steps_where_argmax_changed_but_row_did_not": int(
                                    sum(
                                        row["argmax_set_changed"] and not row["acquired_row_changed_versus_uniform"]
                                        for row in queries
                                    )
                                ),
                                "mean_clusters": float(np.mean([row["clusters"] for row in queries])),
                                "mean_total_variation": float(np.mean([row["total_variation"] for row in queries])),
                                "max_total_variation": float(np.max([row["total_variation"] for row in queries])),
                                "mean_max_cluster_size": float(np.mean([row["max_cluster_size"] for row in queries])),
                                "seconds": payload["seconds"],
                                "cluster_seconds": payload["cluster_seconds"],
                                "standard_seconds": payload["paired_standard_seconds"],
                                "queries": len(queries),
                            }
                        )
                        for row in payload["history"]:
                            steps.append(
                                {
                                    "dataset": dataset,
                                    "replicate": replicate,
                                    "al_seed": al_seed,
                                    "method": method,
                                    "delta": delta,
                                    "labels": row["labels"],
                                    "accuracy": row["accuracy"],
                                    "mse": row["mse"],
                                    "on_standard_path": row.get("on_standard_path"),
                                    "clusters": row.get("clusters"),
                                    "median_cluster_size": row.get("median_cluster_size"),
                                    "max_cluster_size": row.get("max_cluster_size"),
                                    "total_variation": row.get("total_variation"),
                                    "argmax_set_changed": row.get("argmax_set_changed"),
                                    "acquired_row_changed_versus_uniform": row.get("acquired_row_changed_versus_uniform"),
                                    "cluster_seconds": row.get("cluster_seconds"),
                                    "draw_seconds": row.get("draw_seconds"),
                                    "predict_seconds": row.get("predict_seconds"),
                                    "fit_seconds": row.get("fit_seconds"),
                                }
                            )
    if missing:
        raise SystemExit("missing pilot trajectories:\n" + "\n".join(missing))
    write_table(output / "trajectories.csv", trajectories)
    write_table(output / "steps.csv", steps)
    write_table(output / "standard_steps.csv", standard_steps)
    contrasts = []
    for dataset in DATASETS:
        for method in METHODS:
            for delta in DELTAS:
                selected = [
                    row
                    for row in trajectories
                    if row["dataset"] == dataset and row["method"] == method and row["delta"] == delta
                ]
                for replicate in REPLICATES:
                    paired = [row for row in selected if row["replicate"] == replicate]
                    contrasts.append(
                        {
                            "dataset": dataset,
                            "method": method,
                            "delta": delta,
                            "replicate": replicate,
                            "seeds": len(paired),
                            "aulc_minus_standard": float(np.mean([row["aulc_minus_standard"] for row in paired])),
                            "aulc_minus_random": float(np.mean([row["aulc_minus_random"] for row in paired])),
                            "labels_saved_versus_random": float(np.mean([row["labels_saved_versus_random"] for row in paired])),
                            "labels_saved_minus_standard": float(
                                np.mean([row["labels_saved_minus_standard"] for row in paired])
                            ),
                            "mean_total_variation": float(np.mean([row["mean_total_variation"] for row in paired])),
                            "first_acquired_divergence": ";".join(
                                "none" if row["first_acquired_divergence_budget"] is None else str(row["first_acquired_divergence_budget"])
                                for row in paired
                            ),
                        }
                    )
    write_table(output / "replicate_contrasts.csv", contrasts)
    primary_rows = [
        row
        for row in contrasts
        if row["dataset"] == PRIMARY_CONTRAST["dataset"]
        and row["method"] == PRIMARY_CONTRAST["base_method"]
        and float(row["delta"]) == float(PRIMARY_CONTRAST["delta"])
    ]
    primary = {
        "protocol": PRIMARY_CONTRAST,
        "replicate_aulc_differences": [row["aulc_minus_standard"] for row in primary_rows],
        "mean_replicate_aulc_difference": float(np.mean([row["aulc_minus_standard"] for row in primary_rows])),
    }
    (output / "primary_contrast.json").write_text(json.dumps(primary, indent=2))
    print(json.dumps(primary, indent=2), flush=True)


if __name__ == "__main__":
    main()
