"""Cache prototype similarities for the disjoint pool and test images.

Pool image ids are official training indices. Test image ids are official
test indices shifted by ``TEST_ID_OFFSET`` so the two namespaces cannot
collide in the similarity cache.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchvision import datasets, transforms

from experiments.continuous_unreal.train_disjoint import skip_stl_checksum
from src.vision.reference_protopnet import cache_similarities

TEST_ID_OFFSET = 10_000_000


def pick_checkpoint(model_dir: Path) -> Path:
    paths = sorted(model_dir.glob("*.pth"))
    if not paths:
        raise SystemExit(
            f"no checkpoint in {model_dir}. The historical save threshold is 0.3. "
            "Rerun this dataset only with a documented PPNXT_MIN_SAVE for the new job."
        )

    def sort_key(path: Path):
        phase = 2 if "last_only" in path.name else 1 if "project" in path.name else 0
        accuracy = float(path.stem.split("_")[-1])
        return (phase, accuracy)

    return max(paths, key=sort_key)


def _targets(dataset) -> np.ndarray:
    if hasattr(dataset, "targets"):
        return np.asarray(dataset.targets)
    return np.asarray(dataset.labels)


def _open(dataset: str, data_dir: str, split: str, transform):
    if dataset == "cifar10":
        return datasets.CIFAR10(
            root=data_dir, train=(split == "train"), download=False, transform=transform
        )
    return datasets.STL10(root=data_dir, split=split, download=False, transform=transform)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("cifar10", "stl10"), required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-size", type=int, default=56)
    args = parser.parse_args()
    model_dir = Path(args.model_dir)
    split = json.loads((model_dir / "split.json").read_text())
    checkpoint = pick_checkpoint(model_dir)
    print(f"checkpoint {checkpoint}", flush=True)
    model = torch.load(checkpoint, map_location="cpu")
    if torch.cuda.is_available():
        model = model.cuda()
    model.eval()
    identity = model.prototype_layer.prototype_class_identity.detach().cpu().to(dtype=torch.float64)
    if args.dataset == "stl10":
        skip_stl_checksum(args.data_dir)
    transform = transforms.Compose(
        [
            transforms.Resize((args.image_size, args.image_size)),
            transforms.ToTensor(),
        ]
    )
    train = _open(args.dataset, args.data_dir, "train", transform)
    test = _open(args.dataset, args.data_dir, "test", transform)
    pool_source = np.asarray(split["acquisition_pool"], dtype=int)
    test_source = np.asarray(split["test"], dtype=int)
    order = np.random.default_rng(20260301).permutation(len(pool_source))
    pool_source = pool_source[order]
    images = []
    pool_labels = _targets(train)[pool_source]
    test_labels = _targets(test)[test_source]
    for index in pool_source:
        images.append(train[int(index)][0])
    for index in test_source:
        images.append(test[int(index)][0])
    image_tensor = torch.stack(images)
    pool_ids = pool_source.astype(int)
    test_ids = (test_source + TEST_ID_OFFSET).astype(int)
    image_ids = np.concatenate([pool_ids, test_ids])
    cache = cache_similarities(model, image_ids, image_tensor)
    df_pool = pd.DataFrame({"image_id": pool_ids, "Y": pool_labels.astype(int), "source_index": pool_source})
    df_test = pd.DataFrame({"image_id": test_ids, "Y": test_labels.astype(int), "source_index": test_source})
    df_pool.attrs["task_type"] = "classification"
    df_test.attrs["task_type"] = "classification"
    payload = {
        "dataset": args.dataset,
        "checkpoint": str(checkpoint),
        "identity": identity,
        "df_pool": df_pool,
        "df_test": df_test,
        "similarity_cache": cache,
        "budget": split["budget"],
        "split_notes": split["notes"],
        "pool_row_order": "shuffled with numpy Generator seed 20260301 after the class-wise draw",
        "test_id_offset": TEST_ID_OFFSET,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(
        f"bundle pool={len(df_pool)} test={len(df_test)} cache={len(cache)} "
        f"identity={tuple(identity.shape)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
