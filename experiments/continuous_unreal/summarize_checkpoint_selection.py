"""Summarize the exploratory checkpoint-selection sensitivity.

Cells whose prototype similarities match the PR #41 checkpoint are reported
as an exact zero. Their active-learning trajectories were not recomputed.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.continuous_unreal.checkpoint_selection import (
    AL_SEEDS,
    BASELINES,
    HEADS,
    METHODS,
    SCHEDULE_TAG,
    changed_cells,
    checkpoint_output_root,
    checkpoint_trajectory_dir,
    selected_checkpoint,
    unchanged_cells,
)
from experiments.continuous_unreal.schedule_sensitivity import sensitivity_trajectory_dir
from src.utils.quadratic_acquire import normalized_auc

INITIAL = 40
FINAL = 200


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def accuracy_curve(payload: dict) -> np.ndarray:
    ordered = sorted(payload["history"], key=lambda row: int(row["labels"]))
    labels = [int(row["labels"]) for row in ordered]
    if labels != list(range(INITIAL, FINAL + 1)):
        raise ValueError(f"history labels are {labels[0]}..{labels[-1]} ({len(labels)} rows)")
    return np.asarray([float(row["accuracy"]) for row in ordered], dtype=float)


def aulc(payload: dict) -> float:
    return float(normalized_auc(accuracy_curve(payload), INITIAL, FINAL))


def first_divergence(left: dict, right: dict) -> int | None:
    left_rows = sorted(left["history"], key=lambda row: int(row["labels"]))
    right_rows = sorted(right["history"], key=lambda row: int(row["labels"]))
    for left_row, right_row in zip(left_rows, right_rows):
        if "selected_pool_row" not in left_row:
            continue
        if int(left_row["selected_pool_row"]) != int(right_row["selected_pool_row"]):
            return int(left_row["labels"])
    return None


def write_table(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError(f"no rows for {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    output = Path(args.output)
    inventory = load_json(root / checkpoint_output_root() / "inventory.json")
    by_cell = {(row["dataset"], int(row["replicate"])): row for row in inventory["runs"]}

    quality_rows = []
    for dataset, replicate in list(changed_cells()) + list(unchanged_cells()):
        row = by_cell[(dataset, replicate)]
        quality = {
            "dataset": dataset,
            "replicate": replicate,
            "inherited_checkpoint": row["inherited_checkpoint"],
            "selected_checkpoint": row["selected_checkpoint"],
            "filename_validation_inherited": row["inherited_filename_validation_accuracy"],
            "filename_validation_selected": row["selected_filename_validation_accuracy"],
            "recomputed_validation_inherited": row["inherited_recomputed_validation_accuracy"],
            "official_test_inherited": row["inherited_official_test_accuracy"],
            "representation_max_abs_difference": row["representation_max_abs_difference"],
            "prototype_similarities_change": row["prototype_similarities_change"],
            "representation_group_count": len(row["representation_groups"]),
            "reran_active_learning": False,
        }
        if row["prototype_similarities_change"]:
            metrics = load_json(root / checkpoint_trajectory_dir(dataset, replicate) / "representation_metrics.json")
            if metrics["selected_checkpoint"] != selected_checkpoint(dataset, replicate):
                raise RuntimeError("bundle metrics do not name the validation-selected checkpoint")
            if metrics["selection_used_official_test"] or metrics["selection_used_active_learning"]:
                raise RuntimeError("checkpoint metrics say a disallowed outcome was used for selection")
            quality["recomputed_validation_selected"] = metrics["selected_recomputed_validation_accuracy"]
            quality["official_test_selected"] = metrics["selected_official_test_accuracy"]
            quality["reran_active_learning"] = True
        else:
            quality["recomputed_validation_selected"] = quality["recomputed_validation_inherited"]
            quality["official_test_selected"] = quality["official_test_inherited"]
        quality_rows.append(quality)

    aulc_rows = []
    advantage_rows = []
    curve_rows = []
    initial_rows = []
    for dataset, replicate in changed_cells():
        for al_seed in AL_SEEDS:
            payloads = {}
            for head in HEADS:
                starts = {}
                for method in METHODS:
                    inherited = load_json(
                        root / sensitivity_trajectory_dir(dataset, replicate) / f"seed{al_seed}_{head}_{method}.json"
                    )
                    selected = load_json(
                        root / checkpoint_trajectory_dir(dataset, replicate) / f"seed{al_seed}_{head}_{method}.json"
                    )
                    if inherited.get("schedule") != "epoch40" or selected.get("schedule") != SCHEDULE_TAG:
                        raise RuntimeError(f"trajectory tags drifted for {dataset} r{replicate} {head} {method}")
                    if inherited["initial_labeled_positions"] != selected["initial_labeled_positions"]:
                        raise RuntimeError("the two checkpoint rules do not share the initial labeled set")
                    payloads[(head, method)] = (inherited, selected)
                    starts[method] = (
                        float(inherited["history"][0]["accuracy"]),
                        float(selected["history"][0]["accuracy"]),
                    )
                    aulc_rows.append(
                        {
                            "dataset": dataset,
                            "replicate": replicate,
                            "al_seed": al_seed,
                            "head": head,
                            "method": method,
                            "aulc_inherited": aulc(inherited),
                            "aulc_selected": aulc(selected),
                            "difference": aulc(selected) - aulc(inherited),
                            "first_divergent_label": first_divergence(inherited, selected)
                            if first_divergence(inherited, selected) is not None
                            else "",
                            "seconds_selected": float(selected["seconds"]),
                        }
                    )
                    inherited_curve = accuracy_curve(inherited)
                    selected_curve = accuracy_curve(selected)
                    for offset, labels in enumerate(range(INITIAL, FINAL + 1)):
                        curve_rows.append(
                            {
                                "dataset": dataset,
                                "replicate": replicate,
                                "al_seed": al_seed,
                                "head": head,
                                "method": method,
                                "labels": labels,
                                "accuracy_inherited": float(inherited_curve[offset]),
                                "accuracy_selected": float(selected_curve[offset]),
                            }
                        )
                for head_start in (starts,):
                    inherited_starts = {method: pair[0] for method, pair in head_start.items()}
                    selected_starts = {method: pair[1] for method, pair in head_start.items()}
                    if len(set(np.round(list(inherited_starts.values()), 12))) != 1:
                        raise RuntimeError("inherited methods disagree at 40 labels")
                    if len(set(np.round(list(selected_starts.values()), 12))) != 1:
                        raise RuntimeError("selected methods disagree at 40 labels")
                initial_rows.append(
                    {
                        "dataset": dataset,
                        "replicate": replicate,
                        "al_seed": al_seed,
                        "head": head,
                        "accuracy_inherited": starts["quadratic_eps0.10"][0],
                        "accuracy_selected": starts["quadratic_eps0.10"][1],
                        "difference": starts["quadratic_eps0.10"][1] - starts["quadratic_eps0.10"][0],
                    }
                )
            for head in HEADS:
                for baseline in BASELINES:
                    inherited_gap = aulc(payloads[(head, "quadratic_eps0.10")][0]) - aulc(payloads[(head, baseline)][0])
                    selected_gap = aulc(payloads[(head, "quadratic_eps0.10")][1]) - aulc(payloads[(head, baseline)][1])
                    advantage_rows.append(
                        {
                            "dataset": dataset,
                            "replicate": replicate,
                            "al_seed": al_seed,
                            "head": head,
                            "baseline": baseline,
                            "gap_inherited": inherited_gap,
                            "gap_selected": selected_gap,
                            "difference": selected_gap - inherited_gap,
                        }
                    )

    hamming_rows = []
    for dataset, replicate in changed_cells():
        for al_seed in AL_SEEDS:
            inherited = load_json(root / sensitivity_trajectory_dir(dataset, replicate) / f"diversity_seed{al_seed}.json")
            selected = load_json(root / checkpoint_trajectory_dir(dataset, replicate) / f"diversity_seed{al_seed}.json")
            inherited_index = {
                (row["schedule"], row["head"], row["method"], int(row["labels"])): row
                for row in inherited["rows"]
            }
            selected_index = {
                (row["head"], row["method"], int(row["labels"])): row
                for row in selected["rows"]
            }
            for head in HEADS:
                for method in ("ordinary_bootstrap", "quadratic_eps0.10"):
                    for labels in (40, 100, 200):
                        old = inherited_index[("epoch40", head, method, labels)]
                        new = selected_index[(head, method, labels)]
                        hamming_rows.append(
                            {
                                "dataset": dataset,
                                "replicate": replicate,
                                "al_seed": al_seed,
                                "head": head,
                                "method": method,
                                "labels": labels,
                                "hamming_inherited": float(old["median_pairwise_hamming"]),
                                "hamming_selected": float(new["median_pairwise_hamming"]),
                                "difference": float(new["median_pairwise_hamming"]) - float(old["median_pairwise_hamming"]),
                                "entropy_inherited": float(old["mean_vote_entropy_nats"]),
                                "entropy_selected": float(new["mean_vote_entropy_nats"]),
                            }
                        )

    write_table(output / "representation_quality.csv", quality_rows)
    write_table(output / "aulc_by_seed.csv", aulc_rows)
    write_table(output / "unreal_advantage_by_seed.csv", advantage_rows)
    write_table(output / "learning_curves.csv", curve_rows)
    write_table(output / "initial_head.csv", initial_rows)
    write_table(output / "hamming.csv", hamming_rows)
    print(f"wrote checkpoint-selection tables to {output}", flush=True)


if __name__ == "__main__":
    main()
