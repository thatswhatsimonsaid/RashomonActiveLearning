"""Featurize a saved 40-epoch checkpoint chosen by validation accuracy.

The ProtoPNet is not retrained. Official-test accuracy is scored after the
file has been chosen. A bundle is written only when the backbone, add-on, and
prototype tensors differ from the checkpoint already used for active learning.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.continuous_unreal.checkpoint_selection import (
    HEAD_PARAMETER,
    INHERITED_CHECKPOINT,
    SAVED_EMBEDDED,
    SELECTION_RULE,
    changed_cells,
    checkpoint_bundle_path,
    checkpoint_output_root,
    checkpoint_trajectory_dir,
    file_changes,
    selected_checkpoint,
)
from experiments.continuous_unreal.prepare_replication_bundle import similarities
from experiments.continuous_unreal.replication_plan import (
    CLASSES,
    DATA_ROOTS,
    PRETRAINING,
    PROTOTYPES_PER_CLASS,
    assert_partition,
    assert_writable,
    bundle_order_seed,
    bundle_path,
)
from experiments.continuous_unreal.schedule_sensitivity import sensitivity_model_dir
from experiments.continuous_unreal.train_replication import _targets, eval_transform, open_split


def representation_bytes(state: dict) -> bytes:
    pieces = []
    for key in sorted(state):
        if key.startswith("prototype_prediction_head"):
            continue
        pieces.append(state[key].detach().cpu().contiguous().numpy().tobytes())
    return b"".join(pieces)


def tensor_hash(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()[:16]


def load_state(path: Path) -> dict:
    model = torch.load(path, map_location="cpu")
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    del model
    return state


def max_abs_difference(left: dict, right: dict) -> float:
    keys = [key for key in left if not key.startswith("prototype_prediction_head")]
    if set(keys) != {key for key in right if not key.startswith("prototype_prediction_head")}:
        raise RuntimeError("the two checkpoints do not have the same representation parameters")
    worst = 0.0
    for key in keys:
        worst = max(worst, float((left[key] - right[key]).abs().max()))
    return worst


def directory_names(model_dir: Path) -> tuple[str, ...]:
    return tuple(sorted(path.name for path in model_dir.glob("*.pth")))


def assert_inventory(dataset: str, replicate: int, model_dir: Path) -> None:
    expected = tuple(sorted(SAVED_EMBEDDED[(dataset, int(replicate))]))
    found = directory_names(model_dir)
    if found != expected:
        raise RuntimeError(f"{dataset} replicate {replicate} saved files {found} do not match the inventory {expected}")
    inherited = INHERITED_CHECKPOINT[(dataset, int(replicate))]
    if inherited not in found:
        raise RuntimeError(f"PR #41 checkpoint {inherited} is not in {model_dir}")


def classification_accuracy(model, dataset, indices: np.ndarray, batch_size: int = 64) -> float:
    device = next(model.parameters()).device
    model.eval()
    correct = 0
    total = 0
    pending_images = []
    pending_labels = []

    def flush() -> None:
        nonlocal correct, total
        if not pending_images:
            return
        batch = torch.stack(pending_images).to(device)
        labels = torch.tensor(pending_labels, dtype=torch.long, device=device)
        with torch.no_grad():
            predicted = model(batch)["logits"].argmax(dim=-1)
        correct += int((predicted == labels).sum())
        total += int(labels.shape[0])
        pending_images.clear()
        pending_labels.clear()

    for index in indices:
        image, label = dataset[int(index)]
        pending_images.append(image)
        pending_labels.append(int(label))
        if len(pending_images) == batch_size:
            flush()
    flush()
    if total != len(indices) or total == 0:
        raise RuntimeError("classification accuracy did not cover the requested images")
    return correct / total


def prototype_groups(model_dir: Path) -> list[dict]:
    groups: dict[str, dict] = {}
    order: list[str] = []
    for path in sorted(model_dir.glob("*.pth"), key=lambda item: int(item.name.split("_", 1)[0])):
        state = load_state(path)
        digest = tensor_hash(representation_bytes(state))
        proto = state["prototype_layer.prototype_tensors"]
        if digest not in groups:
            groups[digest] = {
                "representation_hash": digest,
                "prototype_hash": tensor_hash(proto.contiguous().numpy().tobytes()),
                "prototype_shape": list(proto.shape),
                "checkpoints": [],
            }
            order.append(digest)
        groups[digest]["checkpoints"].append(path.name)
        del state
    return [groups[digest] for digest in order]


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def inventory_one(root: Path, dataset: str, replicate: int) -> dict:
    model_dir = root / sensitivity_model_dir(dataset, replicate)
    assert_inventory(dataset, replicate, model_dir)
    inherited_name = INHERITED_CHECKPOINT[(dataset, replicate)]
    selected_name = selected_checkpoint(dataset, replicate)
    inherited = load_state(model_dir / inherited_name)
    selected = load_state(model_dir / selected_name)
    difference = max_abs_difference(selected, inherited)
    identical = difference == 0.0
    metrics = json.loads((model_dir / "representation_metrics.json").read_text())
    inherited_metrics = metrics["epoch40"]
    if inherited_metrics["selected_checkpoint"] != inherited_name:
        raise RuntimeError(
            f"{dataset} replicate {replicate} metrics name {inherited_metrics['selected_checkpoint']} "
            f"is not the inventoried PR #41 file {inherited_name}"
        )
    return {
        "dataset": dataset,
        "replicate": int(replicate),
        "saved_embedded_checkpoints": list(SAVED_EMBEDDED[(dataset, replicate)]),
        "representation_groups": prototype_groups(model_dir),
        "inherited_checkpoint": inherited_name,
        "inherited_filename_validation_accuracy": float(inherited_metrics["filename_validation_accuracy"]),
        "inherited_recomputed_validation_accuracy": float(inherited_metrics["recomputed_validation_accuracy"]),
        "inherited_official_test_accuracy": float(inherited_metrics["official_test_accuracy"]),
        "selected_checkpoint": selected_name,
        "selected_filename_validation_accuracy": float(selected_name.rsplit("_", 1)[-1].replace(".pth", "")),
        "representation_max_abs_difference": difference,
        "prototype_similarities_change": not identical,
        "selection_rule": SELECTION_RULE,
        "selection_used_official_test": False,
        "selection_used_active_learning": False,
        "head_parameter_excluded_from_similarity_comparison": HEAD_PARAMETER,
    }


def bundle_one(root: Path, dataset: str, replicate: int, data_dir: str) -> None:
    if (dataset, int(replicate)) not in changed_cells():
        raise SystemExit(f"{dataset} replicate {replicate} keeps the PR #41 file; no bundle is built")
    record = inventory_one(root, dataset, replicate)
    if not record["prototype_similarities_change"]:
        raise SystemExit(
            f"{dataset} replicate {replicate} selected {record['selected_checkpoint']}, "
            "but its prototype similarities match the PR #41 checkpoint"
        )
    if not file_changes(dataset, replicate):
        raise SystemExit("refusing to featurize a checkpoint that is already the PR #41 file")
    destination = root / checkpoint_trajectory_dir(dataset, replicate)
    output = root / checkpoint_bundle_path(dataset, replicate)
    assert_writable(str(destination))
    assert_writable(str(output))
    if output.name != Path(bundle_path(dataset, replicate)).name:
        raise SystemExit("bundle filename does not match the replication plan")
    locked_bundle = root / "results/study_vision_continuous/quadratic_replication/bundles" / output.name
    sensitivity_bundle = (
        root / "results/study_vision_continuous/quadratic_replication/schedule_sensitivity/bundles" / output.name
    )
    if output.resolve() in {locked_bundle.resolve(), sensitivity_bundle.resolve()}:
        raise SystemExit(f"refusing to overwrite an existing bundle at {output}")
    model_dir = root / sensitivity_model_dir(dataset, replicate)
    split = json.loads((model_dir / "split.json").read_text())
    train_index = np.asarray(split["representation_train"], dtype=int)
    val_index = np.asarray(split["representation_validation"], dtype=int)
    pool_index = np.asarray(split["acquisition_pool"], dtype=int)
    test_index = np.asarray(split["test"], dtype=int)
    assert_partition(
        {
            "representation_train": train_index,
            "representation_validation": val_index,
            "acquisition_pool": pool_index,
        },
        int(train_index.size + val_index.size + pool_index.size),
        test_index,
        int(test_index.size),
    )
    checkpoint = model_dir / record["selected_checkpoint"]
    model = torch.load(checkpoint, map_location="cpu")
    if torch.cuda.is_available():
        model = model.cuda()
    model.eval()
    identity = model.prototype_layer.prototype_class_identity.detach().cpu().to(dtype=torch.float64)
    per_class = identity.sum(dim=0)
    expected = torch.full((CLASSES,), float(PROTOTYPES_PER_CLASS), dtype=per_class.dtype)
    if identity.shape != (CLASSES * PROTOTYPES_PER_CLASS, CLASSES) or not torch.allclose(per_class, expected):
        raise RuntimeError(f"unexpected prototype mask {tuple(identity.shape)} counts {per_class.tolist()}")
    transform = eval_transform(56)
    train = open_split(dataset, data_dir, "train", transform)
    test = open_split(dataset, data_dir, "test", transform)
    recomputed = classification_accuracy(model, train, val_index)
    filename_accuracy = record["selected_filename_validation_accuracy"]
    if abs(recomputed - filename_accuracy) > 0.0008:
        raise RuntimeError(
            f"recomputed validation accuracy {recomputed:.6f} does not match the filename {filename_accuracy:.4f}"
        )
    official = classification_accuracy(model, test, test_index)
    record["selected_recomputed_validation_accuracy"] = recomputed
    record["selected_official_test_accuracy"] = official
    record["official_test_scored_after_selection"] = True
    order = np.random.default_rng(bundle_order_seed(dataset, replicate)).permutation(pool_index.size)
    pool_source = pool_index[order]
    pool_features = similarities(model, train, pool_source)
    test_features = similarities(model, test, test_index)
    pool_labels = _targets(train)[pool_source]
    test_labels = _targets(test)[test_index]
    payload = {
        "dataset": dataset,
        "replicate": int(replicate),
        "checkpoint": str(checkpoint),
        "checkpoint_rule": SELECTION_RULE,
        "comparison": "exploratory validation-accuracy checkpoint selection; not the PR #41 rule",
        "identity": identity,
        "pool_features": pool_features,
        "pool_labels": torch.tensor(pool_labels.astype(int)),
        "pool_source_index": torch.tensor(pool_source.astype(int)),
        "test_features": test_features,
        "test_labels": torch.tensor(test_labels.astype(int)),
        "test_source_index": torch.tensor(test_index.astype(int)),
        "budget": split["budget"],
        "pretraining": PRETRAINING[dataset],
        "streams": split["streams"],
        "representation_train_index": torch.tensor(train_index.astype(int)),
        "representation_validation_index": torch.tensor(val_index.astype(int)),
        "evaluation": "Full official test split, scored after checkpoint selection and not used to choose the file.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(output)
    write_json(destination / "representation_metrics.json", record)
    print(
        f"CHECKPOINT_BUNDLE_OK {dataset} r{replicate} {checkpoint.name} "
        f"val {recomputed:.4f} test {official:.4f}",
        flush=True,
    )


def write_inventory(root: Path) -> None:
    rows = [
        inventory_one(root, dataset, replicate)
        for dataset in ("kmnist", "cifar10", "imagewoof")
        for replicate in (0, 1)
    ]
    destination = root / checkpoint_output_root()
    assert_writable(str(destination / "inventory.json"))
    write_json(destination / "inventory.json", {"rule": SELECTION_RULE, "runs": rows})
    for row in rows:
        print(
            f"{row['dataset']} r{row['replicate']} {row['inherited_checkpoint']} -> {row['selected_checkpoint']} "
            f"similarities_change {row['prototype_similarities_change']}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--mode", choices=("inventory", "bundle"), required=True)
    parser.add_argument("--dataset")
    parser.add_argument("--replicate", type=int)
    args = parser.parse_args()
    root = Path(args.root)
    if args.mode == "inventory":
        write_inventory(root)
        return
    if args.dataset is None or args.replicate is None:
        raise SystemExit("bundle mode requires --dataset and --replicate")
    data_dir = str(root / DATA_ROOTS[args.dataset])
    bundle_one(root, args.dataset, args.replicate, data_dir)


if __name__ == "__main__":
    main()
