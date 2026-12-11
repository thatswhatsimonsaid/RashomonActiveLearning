"""Train the approved 40-epoch SqueezeNet ProtoPNet on a locked split.

``verify`` stays off. The architecture arguments that the verify flag would
have forced are passed explicitly. Early stopping is disabled in this process
only. The locked trainer file is not edited. Official-test accuracy is scored
after the checkpoint has been chosen and is not an input to that choice.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import time
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from experiments.continuous_unreal.prepare_replication_bundle import pick_checkpoint
from experiments.continuous_unreal.replication_plan import (
    CHECKPOINT_MIN_SAVE,
    DATA_ROOTS,
    PRETRAINING,
    assert_partition,
    assert_writable,
    checkpoint_sort_key,
    model_dir,
    split_seed,
    training_seed,
)
from experiments.continuous_unreal.schedule_sensitivity import (
    LAYER_EXPECTATION,
    REALIZED_PHASES,
    SENSITIVITY_DATASETS,
    SENSITIVITY_REPLICATES,
    schedule_description,
    sensitivity_model_dir,
    updates_head_only,
    updates_representation,
)
from experiments.continuous_unreal.train_replication import (
    _class_names,
    _targets,
    configure_hook,
    eval_transform,
    open_split,
    train_transform,
)
from src.vision.disjoint_split import split_official_train


def _write_json(path: Path, payload) -> None:
    assert_writable(str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload))
    temporary.replace(path)
    print(f"wrote {path}", flush=True)


def load_locked_split(dataset: str, replicate: int, root: Path) -> dict:
    path = root / model_dir(dataset, replicate) / "split.json"
    if not path.is_file():
        raise FileNotFoundError(f"locked split is missing: {path}")
    payload = json.loads(path.read_text())
    if payload.get("dataset") != dataset or int(payload.get("replicate")) != int(replicate):
        raise RuntimeError(f"locked split identity does not match {dataset} replicate {replicate}")
    if int(payload.get("image_size", 56)) != 56:
        raise RuntimeError("locked split is not the 56-pixel replication split")
    if int(payload["streams"]["train"]) != training_seed(dataset, replicate):
        raise RuntimeError("locked training seed does not match the replication plan")
    if int(payload["streams"]["split"]) != split_seed(dataset, replicate):
        raise RuntimeError("locked split seed does not match the replication plan")
    return payload


def assert_split_matches_plan(dataset: str, replicate: int, payload: dict, data_dir: str) -> None:
    raw_train = open_split(dataset, data_dir, "train", transform=None)
    raw_test = open_split(dataset, data_dir, "test", transform=None)
    train_targets = _targets(raw_train)
    test_targets = _targets(raw_test)
    parts = split_official_train(train_targets, seed=split_seed(dataset, replicate))
    test_indices = np.arange(test_targets.shape[0], dtype=int)
    assert_partition(parts, train_targets.shape[0], test_indices, test_targets.shape[0])
    for key in ("representation_train", "representation_validation", "acquisition_pool"):
        if parts[key].tolist() != payload[key]:
            raise RuntimeError(f"locked {key} does not match the recomputed split")
    if payload["test"] != test_indices.tolist():
        raise RuntimeError("locked test indices are not the official test order")


def install_sensitivity_run(seed: int):
    """Patch the trainer seed and disable early stopping inside this process."""
    import protopnet.train_vanilla_cosine as trainer

    source = inspect.getsource(trainer.run)
    seed_needle = (
        "    SEED = 1234\n"
        "    torch.manual_seed(SEED)\n"
        "    np.random.seed(SEED)\n"
        "    random.seed(SEED)"
    )
    patience_needle = "    project_patience = 2\n"
    if source.count(seed_needle) != 1:
        raise RuntimeError("the trainer seed site is not the expected unique block")
    if source.count(patience_needle) != 1:
        raise RuntimeError("the early-stopping assignment is not the expected unique line")
    source = source.replace(
        seed_needle,
        (
            '    SEED = int(os.environ["VREAL_TRAIN_SEED"])\n'
            "    torch.manual_seed(SEED)\n"
            "    if torch.cuda.is_available():\n"
            "        torch.cuda.manual_seed_all(SEED)\n"
            "    np.random.seed(SEED)\n"
            "    random.seed(SEED)\n"
            "    torch.backends.cudnn.deterministic = True\n"
            "    torch.backends.cudnn.benchmark = False"
        ),
        1,
    )
    source = source.replace(
        patience_needle,
        "    project_patience = None  # sensitivity: complete all 40 epochs\n",
        1,
    )
    exec(compile(source, trainer.__file__, "exec"), trainer.__dict__, trainer.__dict__)
    os.environ["VREAL_TRAIN_SEED"] = str(int(seed))
    return trainer


def install_schedule_guard(trainer_module) -> None:
    from protopnet.train.scheduling import TrainingSchedule

    class CapturingSchedule(TrainingSchedule):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            phases = [epoch.phase for epoch in self.get_epochs()]
            if phases != list(REALIZED_PHASES):
                raise RuntimeError(f"realized schedule drifted from the approved 40-epoch list: {phases}")
            for epoch in self.get_epochs():
                actual = epoch.training_layers()
                expected = LAYER_EXPECTATION[epoch.phase]
                if actual != expected:
                    raise RuntimeError(f"{epoch.phase} layers {actual} do not match {expected}")

    trainer_module.TrainingSchedule = CapturingSchedule


def install_full_validation() -> None:
    """Ask the trainer for a validation accuracy on warm and joint epochs too.

    The embedded-checkpoint best is updated only on prototype-embedded epochs, so
    this does not change which last-only file the checkpoint rule can select.
    """
    from protopnet.train.trainer import ProtoPNetTrainer

    original = ProtoPNetTrainer.__init__

    def __init__(self, *args, **kwargs):
        kwargs["compute_metrics_for_embed_only"] = False
        original(self, *args, **kwargs)

    ProtoPNetTrainer.__init__ = __init__


def install_epoch_log(records: list[dict], started: float, journal: Path) -> None:
    from protopnet.train.trainer import ProtoPNetTrainer

    original = ProtoPNetTrainer.eval_epoch

    def eval_epoch(self, epoch_index, epoch_settings):
        value = original(self, epoch_index, epoch_settings)
        phase = str(epoch_settings.phase)
        learning_rates = {}
        schedulers = getattr(self, "optimizers_with_schedulers", {}) or {}
        for name, pair in schedulers.items():
            optimizer = pair[0] if isinstance(pair, tuple) else pair
            learning_rates[str(name)] = [float(group["lr"]) for group in optimizer.param_groups]
        accuracy = float(value)
        record = {
            "epoch": int(epoch_index),
            "phase": phase,
            "validation_accuracy": accuracy,
            "updates_representation": updates_representation(phase),
            "updates_original_head_only": updates_head_only(phase),
            "learning_rate_after_scheduler_step": learning_rates,
            "seconds_from_start": time.perf_counter() - started,
        }
        records.append(record)
        with journal.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        if phase == "project":
            path = os.path.join(self.save_dir, f"{int(epoch_index)}_project_{accuracy:.4f}.pth")
            torch.save(self.model, path)
            print(f"PRESERVE_PROJECT {path}", flush=True)
        print(
            f"VAL_EPOCH {epoch_index} {phase} accuracy {accuracy:.6f} "
            f"representation {record['updates_representation']} head_only {record['updates_original_head_only']}",
            flush=True,
        )
        return value

    ProtoPNetTrainer.eval_epoch = eval_epoch


def make_builder(dataset: str, data_dir: str, image_size: int, parts: dict):
    names = _class_names(dataset)

    def builder(data_path=None, val_dir="validation", image_size=image_size, batch_sizes=None):
        del val_dir
        from protopnet.datasets.cifar10 import CIFARSplitDataloaders
        from protopnet.datasets.torch_extensions import (
            DictDataLoader,
            DictDataLoaderWithHashedSampleIds,
        )
        from protopnet.visualization import KeyReturningDict

        size = int(image_size[0] if isinstance(image_size, tuple) else image_size)
        if size != 56:
            raise RuntimeError(f"trainer requested image size {size}; the sensitivity uses 56")
        if batch_sizes["train"] != 95 or batch_sizes["project"] != 75 or batch_sizes["val"] != 95:
            raise RuntimeError(f"batch sizes {batch_sizes} do not match the executed replication")
        root = data_path or data_dir
        augmented = open_split(dataset, root, "train", train_transform(size))
        plain = open_split(dataset, root, "train", eval_transform(size))
        train_index = list(parts["representation_train"])
        val_index = list(parts["representation_validation"])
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
        print(
            f"sensitivity loaders dataset={dataset} train={len(train_set)} val={len(val_set)} "
            f"batch {batch_sizes}",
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

    return builder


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
        labels = torch.tensor(pending_labels, dtype=torch.long)
        with torch.no_grad():
            output = model(batch)
            predicted = output["logits"].argmax(dim=-1).detach().cpu()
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


def score_checkpoint(dataset: str, replicate: int, data_dir: str, model_directory: Path, split: dict, schedule: str) -> dict:
    selected = pick_checkpoint(model_directory)
    model = torch.load(selected, map_location="cpu")
    if torch.cuda.is_available():
        model = model.cuda()
    model.eval()
    identity = model.prototype_layer.prototype_class_identity.detach().cpu()
    per_class = identity.sum(dim=0)
    if identity.shape != (160, 10) or not torch.allclose(per_class, torch.full((10,), 16.0)):
        raise RuntimeError(f"selected model does not have 16 prototypes per class: {tuple(identity.shape)}")
    val_index = np.asarray(split["representation_validation"], dtype=int)
    test_index = np.asarray(split["test"], dtype=int)
    plain = open_split(dataset, data_dir, "train", eval_transform(56))
    official = open_split(dataset, data_dir, "test", eval_transform(56))
    recomputed = classification_accuracy(model, plain, val_index)
    official_accuracy = classification_accuracy(model, official, test_index)
    filename_accuracy = checkpoint_sort_key(selected.name)[1]
    return {
        "dataset": dataset,
        "replicate": int(replicate),
        "schedule": schedule,
        "selected_checkpoint": selected.name,
        "filename_validation_accuracy": filename_accuracy,
        "recomputed_validation_accuracy": recomputed,
        "official_test_accuracy": official_accuracy,
        "selection_used_official_test": False,
        "selection_used_active_learning": False,
        "checkpoint_rule": "last_only phase, then validation accuracy in the filename",
        "prototype_shape": list(model.prototype_layer.prototype_tensors().detach().cpu().shape),
        "prototypes_per_class": 16,
        "pretraining": PRETRAINING[dataset],
    }


def train_one(dataset: str, replicate: int, data_dir: str, output_dir: Path, root: Path) -> None:
    if dataset not in SENSITIVITY_DATASETS or replicate not in SENSITIVITY_REPLICATES:
        raise SystemExit(f"{dataset} replicate {replicate} is outside the approved sensitivity grid")
    locked_dir = (root / model_dir(dataset, replicate)).resolve()
    output_dir = output_dir.resolve()
    if output_dir == locked_dir or locked_dir in output_dir.parents or output_dir in locked_dir.parents:
        raise SystemExit(f"refusing to write the sensitivity run into the locked model directory {locked_dir}")
    expected = (root / sensitivity_model_dir(dataset, replicate)).resolve()
    if output_dir != expected:
        raise SystemExit(f"output {output_dir} is not the sensitivity directory {expected}")
    assert_writable(str(output_dir))
    split = load_locked_split(dataset, replicate, root)
    finished = output_dir / "validation_curve.json"
    if finished.is_file():
        existing = json.loads(finished.read_text())
        if int(existing.get("epochs_recorded", 0)) == 40 and list(output_dir.glob("*_last_only_*.pth")):
            if not (output_dir / "representation_metrics.json").is_file():
                metrics = {"epoch40": score_checkpoint(dataset, replicate, data_dir, output_dir, split, "epoch40")}
                metrics["epoch4"] = score_checkpoint(dataset, replicate, data_dir, locked_dir, split, "epoch4")
                _write_json(output_dir / "representation_metrics.json", metrics)
            print(f"keep finished sensitivity model {output_dir}", flush=True)
            return
    assert_split_matches_plan(dataset, replicate, split, data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "split.json", split)
    description = schedule_description()
    _write_json(output_dir / "schedule.json", description)
    os.environ["PPNXT_ARTIFACT_DIR"] = str(output_dir)
    os.environ["PPNXT_BATCH"] = "95"
    os.environ["PPNXT_PROJECT_BATCH"] = "75"
    os.environ["PPNXT_VAL_BATCH"] = "95"
    os.environ["PPNXT_MIN_SAVE"] = str(CHECKPOINT_MIN_SAVE)
    os.environ["WANDB_MODE"] = "disabled"
    seed = training_seed(dataset, replicate)
    trainer = install_sensitivity_run(seed)
    install_schedule_guard(trainer)
    install_full_validation()
    records: list[dict] = []
    started = time.perf_counter()
    journal = output_dir / "validation_epochs.jsonl"
    journal.write_text("")
    install_epoch_log(records, started, journal)
    parts = {
        "representation_train": np.asarray(split["representation_train"], dtype=int),
        "representation_validation": np.asarray(split["representation_validation"], dtype=int),
        "acquisition_pool": np.asarray(split["acquisition_pool"], dtype=int),
    }
    configure_hook(make_builder(dataset, data_dir, 56, parts))
    print(
        f"SENSITIVITY_TRAIN dataset={dataset} replicate={replicate} seed={seed} "
        f"verify=False patience=None epochs=40",
        flush=True,
    )
    trainer.run(
        dataset="vreal_replication",
        dataset_dir=data_dir,
        backbone="squeezenet1_0",
        verify=False,
        class_specific=False,
        num_prototypes_per_class=16,
        num_addon_layers=2,
        latent_dim_multiplier_exp=0,
        pre_project_phase_len=5,
        post_project_phases=3,
        joint_epochs_per_phase=5,
        last_only_epochs_per_phase=5,
        phase_multiplier=1,
        cluster_coef=-0.8,
        separation_coef=0.08,
        l1_coef=1e-4,
        orthogonality_loss=0.01,
        lr_multiplier=1.0,
        joint_lr_step_size=5,
        lr_step_gamma=0.1,
    )
    elapsed = time.perf_counter() - started
    if [row["phase"] for row in records] != list(REALIZED_PHASES):
        raise RuntimeError(
            f"training recorded {len(records)} epochs; early stopping or a schedule change broke the comparison"
        )
    warm_accuracy = [row["validation_accuracy"] for row in records if row["phase"] == "warm"]
    if warm_accuracy and all(value == 0.0 for value in warm_accuracy):
        raise RuntimeError("warm epochs did not record a validation accuracy")
    if any(not 0.0 <= row["validation_accuracy"] <= 1.0 for row in records):
        raise RuntimeError("validation accuracy left the unit interval; the metric scale drifted")
    project_files = sorted(path.name for path in output_dir.glob("*_project_*.pth"))
    project_epochs = sorted({int(name.split("_", 1)[0]) for name in project_files})
    if project_epochs != [10, 21, 32]:
        raise RuntimeError(f"projection checkpoints are {project_epochs}, expected epochs 10, 21, and 32")
    selected = pick_checkpoint(output_dir)
    curve = {
        "dataset": dataset,
        "replicate": int(replicate),
        "schedule": "epoch40",
        "epochs_recorded": len(records),
        "early_stopping_patience": None,
        "seconds": elapsed,
        "selected_checkpoint": selected.name,
        "selected_by": "last_only phase, then validation accuracy in the filename",
        "official_test_was_not_used": True,
        "active_learning_was_not_used": True,
        "project_checkpoints": project_files,
        "rows": records,
    }
    _write_json(output_dir / "validation_curve.json", curve)
    metrics = {"epoch40": score_checkpoint(dataset, replicate, data_dir, output_dir, split, "epoch40")}
    metrics["epoch4"] = score_checkpoint(dataset, replicate, data_dir, locked_dir, split, "epoch4")
    if abs(metrics["epoch40"]["filename_validation_accuracy"] - metrics["epoch40"]["recomputed_validation_accuracy"]) > 0.02:
        print(
            "WARNING recomputed validation accuracy differs from the filename by more than 0.02: "
            f"{metrics['epoch40']}",
            flush=True,
        )
    _write_json(output_dir / "representation_metrics.json", metrics)
    print("SENSITIVITY_TRAIN_DONE", dataset, replicate, f"seconds {elapsed:.1f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=SENSITIVITY_DATASETS, required=True)
    parser.add_argument("--replicate", type=int, required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    train_one(args.dataset, args.replicate, args.data_dir, Path(args.output_dir), Path(args.root))


if __name__ == "__main__":
    if Path(DATA_ROOTS["cifar10"]).name != "CIFAR10":
        raise RuntimeError("data root table drifted")
    description = schedule_description()
    if description["counts"]["project"] != 3 or description["epochs"] != 40:
        raise RuntimeError("schedule description failed its own check")
    main()
