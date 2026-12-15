"""Train one verify-schedule ProtoPNet for the nine-dataset replication.

The representation-training seed is an argument of this script. It is applied
by replacing the trainer's hardcoded ``SEED = 1234`` at runtime. Omitting this
script leaves the frozen trainer unchanged. Representation training,
checkpoint validation, and the acquisition pool partition the official
training split. The official test split is recorded and not opened here.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import textwrap
from pathlib import Path

# Offline mode still launches the wandb service. That service timed out on
# several replicates and left no checkpoint. Disabled mode keeps the verify
# schedule and the saved weights.
os.environ["WANDB_MODE"] = "disabled"

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from experiments.continuous_unreal.replication_plan import (
    CHECKPOINT_MIN_SAVE,
    DATA_ROOTS,
    DATASETS,
    PRETRAINING,
    assert_partition,
    assert_writable,
    split_seed,
    training_seed,
)
from experiments.continuous_unreal.train_disjoint import skip_stl_checksum
from src.vision.disjoint_split import label_budget, split_official_train
from src.vision.open_datasets import IMAGEWOOF_CLASSES, IMAGENETTE_CLASSES, OPEN_DATASETS


class ToRGB:
    """PIL conversion shared by every dataset, including those that are already RGB."""

    def __call__(self, image):
        return image.convert("RGB")


class FolderClassification(torch.utils.data.Dataset):
    """Class-folder split. Imagenette and Imagewoof use ``val`` as the official test."""

    def __init__(self, root: str, split: str, class_names: tuple, transform):
        self.transform = transform
        samples = []
        targets = []
        split_dir = Path(root) / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"missing {split} images at {split_dir}")
        for class_index, class_name in enumerate(class_names):
            class_dir = split_dir / class_name
            files = sorted(
                path
                for path in class_dir.iterdir()
                if path.is_file() and path.suffix.lower() in {".jpeg", ".jpg", ".png"}
            )
            samples.extend(str(path) for path in files)
            targets.extend([class_index] * len(files))
        self.samples = samples
        self.targets = targets

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        with Image.open(self.samples[index]) as picture:
            image = picture.convert("RGB")
        return self.transform(image), int(self.targets[index])


def install_training_seed(seed: int) -> int:
    """Replace the single hardcoded trainer seed and return the value installed.

    The patched function reads ``VREAL_TRAIN_SEED`` when it is called. A missing
    or ambiguous assignment aborts the job instead of training under seed 1234.
    """
    import protopnet.train_vanilla_cosine as trainer

    source = textwrap.dedent(inspect.getsource(trainer.run))
    needle = (
        "    SEED = 1234\n"
        "    torch.manual_seed(SEED)\n"
        "    np.random.seed(SEED)\n"
        "    random.seed(SEED)"
    )
    if source.count(needle) != 1:
        raise RuntimeError("the trainer seed site is not the expected unique block")
    replacement = (
        '    SEED = int(os.environ["VREAL_TRAIN_SEED"])\n'
        "    torch.manual_seed(SEED)\n"
        "    if torch.cuda.is_available():\n"
        "        torch.cuda.manual_seed_all(SEED)\n"
        "    np.random.seed(SEED)\n"
        "    random.seed(SEED)\n"
        "    torch.backends.cudnn.deterministic = True\n"
        "    torch.backends.cudnn.benchmark = False"
    )
    patched = source.replace(needle, replacement, 1)
    exec(compile(patched, trainer.__file__, "exec"), trainer.__dict__, trainer.__dict__)
    os.environ["VREAL_TRAIN_SEED"] = str(int(seed))
    return int(seed)


def _targets(dataset) -> np.ndarray:
    labels = dataset.labels if hasattr(dataset, "labels") else dataset.targets
    if torch.is_tensor(labels):
        labels = labels.detach().cpu().numpy()
    return np.asarray(labels)


def _class_names(dataset: str) -> dict:
    if dataset == "cifar10":
        names = (
            "airplane",
            "automobile",
            "bird",
            "cat",
            "deer",
            "dog",
            "frog",
            "horse",
            "ship",
            "truck",
        )
    else:
        names = tuple(OPEN_DATASETS[dataset]["class_names"])
    return {index: name for index, name in enumerate(names)}


def eval_transform(image_size: int):
    return transforms.Compose(
        [
            ToRGB(),
            transforms.Resize(size=(image_size, image_size)),
            transforms.ToTensor(),
        ]
    )


def train_transform(image_size: int):
    """The frozen CIFAR-10 and STL-10 augmentation, applied to every dataset."""
    return transforms.Compose(
        [
            ToRGB(),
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


def open_split(dataset: str, data_dir: str, split: str, transform):
    if dataset == "cifar10":
        return datasets.CIFAR10(root=data_dir, train=(split == "train"), download=False, transform=transform)
    if dataset == "stl10":
        skip_stl_checksum(data_dir)
        return datasets.STL10(root=data_dir, split=split, download=False, transform=transform)
    if dataset == "svhn":
        return datasets.SVHN(
            root=data_dir,
            split="train" if split == "train" else "test",
            download=False,
            transform=transform,
        )
    if dataset in {"mnist", "fashion_mnist", "kmnist", "usps"}:
        cls = {
            "mnist": datasets.MNIST,
            "fashion_mnist": datasets.FashionMNIST,
            "kmnist": datasets.KMNIST,
            "usps": datasets.USPS,
        }[dataset]
        return cls(root=data_dir, train=(split == "train"), download=False, transform=transform)
    folder_split = "train" if split == "train" else "val"
    class_names = IMAGENETTE_CLASSES if dataset == "imagenette" else IMAGEWOOF_CLASSES
    return FolderClassification(data_dir, folder_split, class_names, transform)


def write_split(path: Path, payload: dict) -> None:
    text = str(path)
    if "realpic_expansion" in Path(text).resolve().parts:
        from experiments.continuous_unreal.realpic_expansion_plan import assert_expansion_path

        assert_expansion_path(text)
    else:
        assert_writable(text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    print(f"wrote {path}", flush=True)


def configure_hook(builder) -> None:
    import protopnet.datasets as package

    hook_dir = str(Path(__file__).resolve().parent / "dataset_hook")
    if hook_dir not in package.__path__:
        package.__path__.append(hook_dir)
    hook = importlib.import_module("protopnet.datasets.vreal_replication")
    hook.BUILDER = builder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--replicate", type=int, required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--image-size", type=int, default=56)
    args = parser.parse_args()
    if args.replicate < 0 or args.replicate > 9:
        raise SystemExit(f"replicate {args.replicate} is outside 0..9")
    output_dir = Path(args.output_dir)
    if args.replicate > 3:
        from experiments.continuous_unreal.realpic_expansion_plan import assert_expansion_path

        # Replicates 4–9 are the expansion. They cannot be written into the locked tree.
        assert_expansion_path(str(output_dir))
    else:
        assert_writable(str(output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_train = open_split(args.dataset, args.data_dir, "train", transform=None)
    raw_test = open_split(args.dataset, args.data_dir, "test", transform=None)
    train_targets = _targets(raw_train)
    test_targets = _targets(raw_test)
    seed = split_seed(args.dataset, args.replicate)
    parts = split_official_train(train_targets, seed=seed)
    test_indices = np.arange(test_targets.shape[0], dtype=int)
    assert_partition(parts, train_targets.shape[0], test_indices, test_targets.shape[0])
    budget = label_budget(parts, int(test_indices.shape[0]))
    budget["dataset"] = args.dataset
    budget["replicate"] = int(args.replicate)
    budget["image_size"] = int(args.image_size)
    budget["representation_supervision_is_separate_from_active_learning"] = True
    train_stream = training_seed(args.dataset, args.replicate)
    payload = {
        "dataset": args.dataset,
        "replicate": int(args.replicate),
        "representation_train": parts["representation_train"].tolist(),
        "representation_validation": parts["representation_validation"].tolist(),
        "acquisition_pool": parts["acquisition_pool"].tolist(),
        "test": test_indices.tolist(),
        "budget": budget,
        "pretraining": PRETRAINING[args.dataset],
        "streams": {
            "plan": "vreal-replication-v1",
            "split": int(seed),
            "train": int(train_stream),
            "initial": "sha256 stream initial / dataset / replicate / active-learning seed",
            "acquisition": "sha256 stream acquire / dataset / replicate / active-learning seed / head / method",
        },
        "augmentation": "ToRGB, the frozen CIFAR-10 geometric augmentation, horizontal flip, resize 56",
        "notes": {
            "projection": "representation_train images only",
            "validation": "checkpoint selection only",
            "acquisition_pool": "not read by representation training or projection",
            "test": "full official test split, evaluation only, not opened during training",
            "checkpoint_rule": "last_only phase, then the validation accuracy in the filename",
            "min_save": CHECKPOINT_MIN_SAVE,
        },
    }
    write_split(output_dir / "split.json", payload)
    names = _class_names(args.dataset)

    def builder(data_path=None, val_dir="validation", image_size=(56, 56), batch_sizes=None):
        del val_dir
        from protopnet.datasets.cifar10 import CIFARSplitDataloaders
        from protopnet.datasets.torch_extensions import (
            DictDataLoader,
            DictDataLoaderWithHashedSampleIds,
        )
        from protopnet.visualization import KeyReturningDict

        size = int(args.image_size)
        if isinstance(image_size, tuple) and int(image_size[0]) != size:
            raise RuntimeError(f"trainer requested image size {image_size}, replication uses {size}")
        root = data_path or args.data_dir
        augmented = open_split(args.dataset, root, "train", train_transform(size))
        plain = open_split(args.dataset, root, "train", eval_transform(size))
        train_index = parts["representation_train"].tolist()
        val_index = parts["representation_validation"].tolist()
        train_set = Subset(augmented, train_index)
        project_set = Subset(plain, train_index)
        val_set = Subset(plain, val_index)
        train_loader = DictDataLoader(
            DataLoader(train_set, batch_size=batch_sizes["train"], shuffle=True, num_workers=2)
        )
        project_loader = DictDataLoaderWithHashedSampleIds(
            DataLoader(project_set, batch_size=batch_sizes["project"], shuffle=False, num_workers=2)
        )
        val_loader = DictDataLoader(
            DataLoader(val_set, batch_size=batch_sizes["val"], shuffle=False, num_workers=2)
        )
        probe = plain[int(train_index[0])][0]
        if tuple(probe.shape) != (3, size, size):
            raise RuntimeError(f"expected a {(3, size, size)} image, got {tuple(probe.shape)}")
        if float(probe.min()) < -1e-6 or float(probe.max()) > 1 + 1e-6:
            raise RuntimeError("evaluation images are outside [0, 1]")
        print(
            f"replication loaders dataset={args.dataset} replicate={args.replicate} "
            f"train={len(train_set)} val={len(val_set)}",
            flush=True,
        )
        return CIFARSplitDataloaders(
            data_path=root,
            num_classes=10,
            image_size=(size, size),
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

    configure_hook(builder)
    installed = install_training_seed(train_stream)
    if installed != train_stream:
        raise RuntimeError("training seed was not installed")
    print(
        f"TRAIN_SEED dataset={args.dataset} replicate={args.replicate} seed={installed}",
        flush=True,
    )
    from protopnet import train_vanilla_cosine

    os.environ["PPNXT_MIN_SAVE"] = str(CHECKPOINT_MIN_SAVE)
    train_vanilla_cosine.run(
        dataset="vreal_replication",
        dataset_dir=args.data_dir,
        backbone="squeezenet1_0",
        verify=True,
        class_specific=False,
    )
    print("REPLICATION_TRAIN_DONE", flush=True)


if __name__ == "__main__":
    if Path(DATA_ROOTS["cifar10"]).name != "CIFAR10":
        raise RuntimeError("data root table drifted")
    main()
