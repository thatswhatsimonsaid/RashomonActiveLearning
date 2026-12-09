"""Train a verify-schedule ProtoPNet on a disjoint image split.

Representation training, prototype projection, and the checkpoint validation
slice are three different sets of official training images. The acquisition
pool and the official test images are not opened. ``PPNXT_MIN_SAVE`` is left
at the caller's value. This script does not change the default in
``train_vanilla_cosine.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from protopnet.datasets.cifar10 import CIFARSplitDataloaders
from protopnet.datasets.stl10 import STL10SplitDataloaders
from protopnet.datasets.torch_extensions import (
    DictDataLoader,
    DictDataLoaderWithHashedSampleIds,
)
from protopnet.visualization import KeyReturningDict
import protopnet.datasets.cifar10 as cifar10_module
import protopnet.datasets.stl10 as stl10_module
from protopnet import train_vanilla_cosine

from src.vision.disjoint_split import (
    label_budget,
    split_official_test,
    split_official_train,
)


CIFAR_NAMES = {
    0: "airplane",
    1: "automobile",
    2: "bird",
    3: "cat",
    4: "deer",
    5: "dog",
    6: "frog",
    7: "horse",
    8: "ship",
    9: "truck",
}
STL_NAMES = {
    0: "airplane",
    1: "bird",
    2: "car",
    3: "cat",
    4: "deer",
    5: "dog",
    6: "horse",
    7: "monkey",
    8: "ship",
    9: "truck",
}


def _targets(dataset) -> np.ndarray:
    if hasattr(dataset, "targets"):
        return np.asarray(dataset.targets)
    return np.asarray(dataset.labels)


def _eval_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize(size=(image_size, image_size)),
            transforms.ToTensor(),
        ]
    )


def _train_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.RandomChoice(
                [
                    transforms.RandomRotation(degrees=15),
                    transforms.RandomPerspective(distortion_scale=0.2),
                    transforms.RandomAffine(degrees=0, shear=10),
                ]
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.Resize(size=(image_size, image_size)),
            transforms.ToTensor(),
        ]
    )


def skip_stl_checksum(data_dir: str) -> None:
    """STL-10 verifies a 2.6 GB unlabeled archive that this split never reads.

    The training and test label files are still required to exist. The
    checksum itself is the step that previously dominated STL-10 setup.
    """
    root = Path(data_dir) / "stl10_binary"
    required = ("train_X.bin", "train_y.bin", "test_X.bin", "test_y.bin")
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"STL-10 is missing {missing} under {root}")
    datasets.STL10._check_integrity = lambda self: True


def load_sources(dataset: str, data_dir: str):
    if dataset == "cifar10":
        train = datasets.CIFAR10(root=data_dir, train=True, download=False)
        test = datasets.CIFAR10(root=data_dir, train=False, download=False)
        return train, test, CIFAR_NAMES, CIFARSplitDataloaders
    if dataset == "stl10":
        train = datasets.STL10(root=data_dir, split="train", download=False)
        test = datasets.STL10(root=data_dir, split="test", download=False)
        return train, test, STL_NAMES, STL10SplitDataloaders
    raise ValueError(dataset)


def _open_train(dataset: str, data_dir: str, transform):
    """A separate dataset object so the augmented and plain views do not share a transform."""
    if dataset == "cifar10":
        return datasets.CIFAR10(root=data_dir, train=True, download=False, transform=transform)
    if dataset == "stl10":
        return datasets.STL10(root=data_dir, split="train", download=False, transform=transform)
    raise ValueError(dataset)


def build_loaders(dataset_name: str, data_dir: str, image_size: int, batch_sizes: dict, parts: dict):
    _train, _test, names, container = load_sources(dataset_name, data_dir)
    augmented = _open_train(dataset_name, data_dir, _train_transform(image_size))
    plain = _open_train(dataset_name, data_dir, _eval_transform(image_size))
    train_set = Subset(augmented, parts["representation_train"].tolist())
    project_set = Subset(plain, parts["representation_train"].tolist())
    val_set = Subset(plain, parts["representation_validation"].tolist())
    train_loader = DictDataLoader(
        DataLoader(train_set, batch_size=batch_sizes["train"], shuffle=True, num_workers=2)
    )
    project_loader = DictDataLoaderWithHashedSampleIds(
        DataLoader(project_set, batch_size=batch_sizes["project"], shuffle=False, num_workers=2)
    )
    val_loader = DictDataLoader(
        DataLoader(val_set, batch_size=batch_sizes["val"], shuffle=False, num_workers=2)
    )
    print(
        f"disjoint loaders train={len(train_set)} project={len(project_set)} val={len(val_set)}",
        flush=True,
    )
    if len(project_set) != len(train_set):
        raise RuntimeError("projection and representation training must use the same images")
    return container(
        data_path=data_dir,
        num_classes=10,
        image_size=(image_size, image_size),
        batch_sizes=batch_sizes,
        train_loader=train_loader,
        train_loader_no_aug=project_loader,
        val_dataloader=val_loader,
        val_loader=val_loader,
        project_dataloader=project_loader,
        project_loader=project_loader,
        normalize_mean=[0] * 3,
        normalize_std=[1] * 3,
        class_name_ref_dict=KeyReturningDict(names),
    )


def write_split(path: Path, dataset: str, parts: dict, test_indices: np.ndarray, budget: dict) -> None:
    payload = {
        "dataset": dataset,
        "representation_train": parts["representation_train"].tolist(),
        "representation_validation": parts["representation_validation"].tolist(),
        "acquisition_pool": parts["acquisition_pool"].tolist(),
        "test": test_indices.tolist(),
        "budget": budget,
        "notes": {
            "projection": "representation_train images only",
            "validation": "checkpoint selection only",
            "acquisition_pool": "not read by representation training or projection",
            "test": "official test split, evaluation only",
            "pool_seed": 0,
            "test_seed": 1,
        },
    }
    path.write_text(json.dumps(payload))
    print(f"wrote {path}", flush=True)
    print(json.dumps(budget), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("cifar10", "stl10"), required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--image-size", type=int, default=56)
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.dataset == "stl10":
        skip_stl_checksum(args.data_dir)
    raw_train, raw_test, _names, _container = load_sources(args.dataset, args.data_dir)
    parts = split_official_train(_targets(raw_train), seed=0)
    test_indices = split_official_test(_targets(raw_test), seed=1)
    budget = label_budget(parts, len(test_indices))
    budget["dataset"] = args.dataset
    budget["image_size"] = args.image_size
    write_split(output_dir / "split.json", args.dataset, parts, test_indices, budget)

    def restricted(
        data_path=None,
        train_dir="train",
        val_dir="val",
        image_size=(56, 56),
        batch_sizes=None,
        **_kwargs,
    ):
        del train_dir, val_dir
        size = image_size[0] if isinstance(image_size, tuple) else int(image_size)
        return build_loaders(args.dataset, data_path or args.data_dir, size, batch_sizes, parts)

    if args.dataset == "cifar10":
        cifar10_module.train_dataloaders = restricted
    else:
        stl10_module.train_dataloaders = restricted
    train_vanilla_cosine.run(
        dataset=args.dataset,
        dataset_dir=args.data_dir,
        backbone="squeezenet1_0",
        verify=True,
        class_specific=False,
    )
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
