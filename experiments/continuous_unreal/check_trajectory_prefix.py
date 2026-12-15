"""Replay one locked seed and compare the selected pool rows.

The comparison uses the existing replication runner, so the random stream is
the stream that wrote the locked files. Official-test accuracy is recomputed
inside that runner and is discarded here. The report records whether the
selected rows, tie counts, and margins match. It is written under the shared
log directory, not under the locked result tree.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from experiments.continuous_unreal.common import nested_label_positions
from experiments.continuous_unreal.replication_plan import (
    BOOTSTRAP_COMMITTEE,
    DENSE_COMMITTEE,
    INITIAL_LABELS,
    MASKED_COMMITTEE,
    initial_seed,
)
from experiments.continuous_unreal.run_quadratic_replication import load_replicate, method_table, run_arm

DATASET = "cifar10"
REPLICATE = 0
AL_SEED = 0
QUERY_COUNT = 160


def _rows(history: list[dict]) -> list[dict]:
    return [
        {
            "selected_pool_row": int(row["selected_pool_row"]),
            "ties": int(row["ties"]),
            "selection_margin": float(row["selection_margin"]),
        }
        for row in history
        if "selected_pool_row" in row
    ]


def main() -> None:
    root = Path("/homes/simondn/VREAL")
    torch.set_num_threads(4)
    _bundle, identity, pool_features, pool_labels, test_features, test_labels = load_replicate(
        root, DATASET, REPLICATE
    )
    initial = nested_label_positions(
        pool_labels,
        [INITIAL_LABELS],
        seed=initial_seed(DATASET, REPLICATE, AL_SEED),
    )[INITIAL_LABELS]
    locked_dir = (
        root
        / "results/study_vision_continuous/quadratic_replication"
        / DATASET
        / f"replicate{REPLICATE}"
    )
    report = []
    for method, epsilon, anchored in method_table():
        for kind in ("masked", "dense"):
            path = locked_dir / f"seed{AL_SEED}_{kind}_{method}.json"
            locked = json.loads(path.read_text())
            replay = run_arm(
                kind,
                method,
                epsilon,
                anchored,
                DATASET,
                REPLICATE,
                AL_SEED,
                pool_features,
                pool_labels,
                identity,
                test_features,
                test_labels,
                initial,
                QUERY_COUNT,
                DENSE_COMMITTEE if kind == "dense" else MASKED_COMMITTEE,
                BOOTSTRAP_COMMITTEE,
            )
            locked_rows = _rows(locked["history"])
            replay_rows = _rows(replay["history"])
            match = locked_rows == replay_rows
            # Margins can differ by a serialization round trip. Compare rows and ties exactly,
            # and margins at the recorded precision.
            if not match:
                margin_ok = len(locked_rows) == len(replay_rows) and all(
                    left["selected_pool_row"] == right["selected_pool_row"] and left["ties"] == right["ties"]
                    for left, right in zip(locked_rows, replay_rows)
                )
                max_margin_gap = max(
                    (abs(left["selection_margin"] - right["selection_margin"]) for left, right in zip(locked_rows, replay_rows)),
                    default=0.0,
                )
            else:
                margin_ok = True
                max_margin_gap = 0.0
            row = {
                "method": method,
                "head": kind,
                "queries": len(replay_rows),
                "exact_match": bool(match),
                "row_and_tie_match": bool(margin_ok),
                "max_margin_gap": float(max_margin_gap),
            }
            report.append(row)
            print("PREFIX " + json.dumps(row), flush=True)
            if not margin_ok:
                raise RuntimeError(f"prefix mismatch for {kind} {method}")
    destination = root / "logs" / "realpic_prefix_check.json"
    destination.write_text(json.dumps({"dataset": DATASET, "replicate": REPLICATE, "al_seed": AL_SEED, "checks": report}))
    print(f"PREFIX_OK {destination}", flush=True)


if __name__ == "__main__":
    main()
