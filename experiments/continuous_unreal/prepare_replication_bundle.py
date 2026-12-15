"""Featurize one replication replicate's pool and full official test split.

Checkpoint selection uses the filename rule in ``replication_plan``. The
acquisition pool is shuffled with its own stream. The test split stays in
official order.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.continuous_unreal.replication_plan import (
    CLASSES,
    PRETRAINING,
    PROTOTYPES_PER_CLASS,
    assert_partition,
    assert_writable,
    bundle_order_seed,
    bundle_path,
)
from experiments.continuous_unreal.train_replication import _targets, eval_transform, open_split


def pick_checkpoint(model_dir: Path) -> Path:
    from experiments.continuous_unreal.replication_plan import checkpoint_sort_key

    paths = [path for path in model_dir.glob("*.pth") if path.is_file()]
    if not paths:
        raise SystemExit(
            f"no checkpoint in {model_dir}. This is a technical failure of the run. "
            "The save threshold is already 0, so a missing file means training did not finish a save."
        )
    return max(paths, key=lambda path: checkpoint_sort_key(path.name))


def similarities(model, dataset, indices: np.ndarray, batch_size: int = 64) -> torch.Tensor:
    rows = []
    pending = []
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        for count, index in enumerate(indices, start=1):
            image, _label = dataset[int(index)]
            pending.append(image)
            if len(pending) == batch_size or count == len(indices):
                batch = torch.stack(pending).to(device)
                output = model(batch, return_similarity_score_to_each_prototype=True)
                rows.append(output["similarity_score_to_each_prototype"].detach().cpu())
                pending = []
                if count % 2048 == 0:
                    print(f"featurized {count}/{len(indices)}", flush=True)
    features = torch.cat(rows, dim=0).to(dtype=torch.float64)
    if features.shape[0] != len(indices) or not torch.isfinite(features).all():
        raise RuntimeError("similarity rows are incomplete or non-finite")
    return features


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--replicate", type=int, required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-size", type=int, default=56)
    args = parser.parse_args()
    output = Path(args.output)
    if "realpic_expansion" in output.parts or "realpic_expansion" in output.resolve().parts:
        from experiments.continuous_unreal.realpic_expansion_plan import assert_expansion_path

        assert_expansion_path(str(output))
    else:
        assert_writable(str(output))
    if output.name != Path(bundle_path(args.dataset, args.replicate)).name:
        raise SystemExit("bundle filename does not match the replication plan")
    model_dir = Path(args.model_dir)
    split = json.loads((model_dir / "split.json").read_text())
    if split["dataset"] != args.dataset or int(split["replicate"]) != int(args.replicate):
        raise SystemExit("split.json does not match the requested replicate")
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
    checkpoint = pick_checkpoint(model_dir)
    print(f"checkpoint {checkpoint}", flush=True)
    model = torch.load(checkpoint, map_location="cpu")
    if torch.cuda.is_available():
        model = model.cuda()
    model.eval()
    identity = model.prototype_layer.prototype_class_identity.detach().cpu().to(dtype=torch.float64)
    per_class = identity.sum(dim=0)
    expected = torch.full((CLASSES,), float(PROTOTYPES_PER_CLASS), dtype=per_class.dtype)
    if identity.shape != (CLASSES * PROTOTYPES_PER_CLASS, CLASSES) or not torch.allclose(per_class, expected):
        raise RuntimeError(f"unexpected prototype mask {tuple(identity.shape)} counts {per_class.tolist()}")
    transform = eval_transform(args.image_size)
    train = open_split(args.dataset, args.data_dir, "train", transform)
    test = open_split(args.dataset, args.data_dir, "test", transform)
    order_rng = np.random.default_rng(bundle_order_seed(args.dataset, args.replicate))
    order = order_rng.permutation(pool_index.size)
    pool_source = pool_index[order]
    pool_features = similarities(model, train, pool_source)
    test_features = similarities(model, test, test_index)
    pool_labels = _targets(train)[pool_source]
    test_labels = _targets(test)[test_index]
    if not np.array_equal(np.sort(pool_source), np.sort(pool_index)):
        raise RuntimeError("pool shuffle dropped or duplicated an index")
    payload = {
        "dataset": args.dataset,
        "replicate": int(args.replicate),
        "checkpoint": str(checkpoint),
        "checkpoint_rule": "last_only phase, then validation accuracy in the filename",
        "identity": identity,
        "pool_features": pool_features,
        "pool_labels": torch.tensor(pool_labels.astype(int)),
        "pool_source_index": torch.tensor(pool_source.astype(int)),
        "test_features": test_features,
        "test_labels": torch.tensor(test_labels.astype(int)),
        "test_source_index": torch.tensor(test_index.astype(int)),
        "budget": split["budget"],
        "pretraining": PRETRAINING[args.dataset],
        "streams": split["streams"],
        "representation_train_index": torch.tensor(train_index.astype(int)),
        "representation_validation_index": torch.tensor(val_index.astype(int)),
        "evaluation": (
            "The full official test split. CIFAR-10 and STL-10 images in this split were scored "
            "under the frozen checkpoints. Those images do not train this replicate."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(output)
    print(
        f"bundle pool={pool_features.shape[0]} test={test_features.shape[0]} "
        f"representation_labels={train_index.size}",
        flush=True,
    )


if __name__ == "__main__":
    main()
