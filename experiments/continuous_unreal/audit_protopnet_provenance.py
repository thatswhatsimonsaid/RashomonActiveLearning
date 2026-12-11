"""Check that the 36 replication checkpoints are ProtoPNet models.

The executed trainer imports ``protopnet`` from the study environment. This
script records that file, the git commit of the tree that contains it, and
the working-tree diff. It then loads each selected checkpoint and compares a
few stored bundle rows with a fresh forward pass of prototype similarities.

Run it with the study environment. It only reads checkpoints, bundles, and
training images.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from experiments.continuous_unreal.prepare_replication_bundle import pick_checkpoint
from experiments.continuous_unreal.replication_plan import DATASETS, DATA_ROOTS, REPLICATES, bundle_path, model_dir
from experiments.continuous_unreal.train_replication import eval_transform, open_split


def git_facts(protopnet_file: Path) -> dict:
    root = protopnet_file.resolve().parents[1]
    def run(*args: str) -> str:
        completed = subprocess.run(args, cwd=root, check=True, capture_output=True, text=True)
        return completed.stdout.strip()

    return {
        "root": str(root),
        "commit": run("git", "rev-parse", "HEAD"),
        "subject": run("git", "log", "-1", "--format=%s"),
        "diff_stat": run("git", "diff", "--stat"),
        "untracked": run("git", "ls-files", "--others", "--exclude-standard"),
    }


def audit_one(root: Path, dataset: str, replicate: int, sample: int) -> dict:
    bundle_file = root / bundle_path(dataset, replicate)
    bundle = torch.load(bundle_file, map_location="cpu")
    checkpoint = Path(bundle["checkpoint"])
    selected = pick_checkpoint(root / model_dir(dataset, replicate))
    model = torch.load(checkpoint, map_location="cpu")
    model.eval()
    identity = model.prototype_layer.prototype_class_identity.detach().cpu().to(dtype=torch.float64)
    stored_identity = bundle["identity"].to(dtype=torch.float64)
    prototype_tensors = model.prototype_layer.prototype_tensors.detach().cpu()
    activation = getattr(model, "activation", None)
    if activation is None:
        activation = getattr(model.prototype_layer, "activation", None)
    indices = np.asarray(bundle["pool_source_index"][:sample], dtype=int)
    transform = eval_transform(56)
    images = open_split(dataset, str(root / DATA_ROOTS[dataset]), "train", transform)
    batch = torch.stack([images[int(index)][0] for index in indices])
    with torch.no_grad():
        output = model(batch, return_similarity_score_to_each_prototype=True)
    fresh = output["similarity_score_to_each_prototype"].detach().cpu().to(dtype=torch.float64)
    stored = bundle["pool_features"][:sample].to(dtype=torch.float64)
    difference = (fresh - stored).abs()
    return {
        "dataset": dataset,
        "replicate": int(replicate),
        "checkpoint": str(checkpoint),
        "selected_by_filename_rule": str(selected),
        "filename_rule_matches_bundle": checkpoint.resolve() == selected.resolve(),
        "class_name": type(model).__name__,
        "class_module": type(model).__module__,
        "backbone_class": type(model.backbone).__name__,
        "activation_class": None if activation is None else type(activation).__name__,
        "activation_module": None if activation is None else type(activation).__module__,
        "prototype_shape": list(prototype_tensors.shape),
        "identity_shape": list(identity.shape),
        "prototypes_per_class": identity.sum(dim=0).to(dtype=torch.float64).tolist(),
        "identity_matches_bundle": bool(torch.allclose(identity, stored_identity)),
        "similarity_max_abs_difference": float(difference.max()),
        "similarity_mean_abs_difference": float(difference.mean()),
        "sample_rows": int(sample),
        "finite_prototypes": bool(torch.isfinite(prototype_tensors).all()),
        "finite_stored_features": bool(torch.isfinite(bundle["pool_features"]).all()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sample", type=int, default=8)
    args = parser.parse_args()
    import protopnet

    facts = git_facts(Path(protopnet.__file__))
    rows = [audit_one(Path(args.root), dataset, replicate, args.sample) for dataset in DATASETS for replicate in range(REPLICATES)]
    payload = {
        "protopnet_file": str(Path(protopnet.__file__).resolve()),
        "git": facts,
        "replicates": rows,
        "models": len(rows),
        "all_vanilla": all(row["class_name"] == "VanillaProtoPNet" for row in rows),
        "all_filename_rules_match": all(row["filename_rule_matches_bundle"] for row in rows),
        "max_similarity_abs_difference": max(row["similarity_max_abs_difference"] for row in rows),
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload))
    print(
        f"AUDIT models={payload['models']} vanilla={payload['all_vanilla']} "
        f"max_abs={payload['max_similarity_abs_difference']:.3e} wrote {destination}",
        flush=True,
    )


if __name__ == "__main__":
    main()
