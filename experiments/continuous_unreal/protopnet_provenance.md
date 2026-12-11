# ProtoPNet provenance

The 36 replication checkpoints are genuine ProtoPNet models, and the features stored for active learning are their prototype similarities. The audit recomputed `similarity_score_to_each_prototype` on eight pool images for every replicate. Across 36 models the largest absolute difference from the stored pool features is **2.92 × 10⁻⁶**. The mean absolute difference never exceeds 3.33 × 10⁻⁷. Every prototype tensor and every stored feature row in that sample is finite.

The import path is the pinned Proto-RSet commit, and it is not the git submodule directory. The training schedule is the repository's one-epoch-per-phase verify schedule. Six of the 36 saved models are the projection-epoch checkpoint, because the following last-only epoch did not improve the validation accuracy enough to be written.

The audit job is Slurm 6146215. It completed in 24 minutes with exit code 0. The machine-readable record is `experiments/continuous_unreal/clustered_pilot_output/protopnet_audit.json`.

## Where the trainer was imported from

`experiments/study_vision/env.sh` sets

```text
PYTHONPATH=/homes/simondn/VREAL:/homes/simondn/VREAL/dependencies/proto_rset
```

Importing `protopnet` in that environment resolves to

```text
/homes/simondn/VREAL/dependencies/proto_rset/protopnet/__init__.py
```

That directory is a git checkout whose HEAD is `5e224c7c688b90012ffed921c93513740b8db749`, subject "Merge pull request #2 from jdonnelly36/debug-protopnet-train". The RashomonActiveLearning submodule `third_party/proto-rset` is pinned to the same commit. The cluster checkout has no `third_party/proto-rset` directory. Training imported the pinned commit from `dependencies/proto_rset`, with the working-tree edits below. The local submodule is recorded in the gitlink and is not checked out in this workspace.

The repository is the official code for Donnelly, Guo, Barnett, and collaborators, "Rashomon Sets for Prototypical-Part Models: Editing Accurate Interpretable Models in Real-Time" (CVPR 2025). Its README describes two stages: train a reference ProtoPNet, then enumerate near-optimal last layers. This study uses the reference network. It does not run the Proto-RSet last-layer enumeration. The active-learning heads are the study's ridge and quadratic heads on frozen prototype similarities.

## Modifications of the pinned tree

`git diff HEAD` in the executed checkout is two files, eleven insertions and three deletions.

`protopnet/datasets/util.py` matches a requested dataset name to the module basename. The pinned code used a substring test, so `"mnist"` could select `fashion_mnist` or `kmnist`. These training jobs do not go through that lookup. `train_replication.py` registers a `vreal_replication` loader, and the successful logs print `replication loaders dataset=... replicate=...`.

`protopnet/train_vanilla_cosine.py` reads three batch sizes and the checkpoint threshold from the environment.

| Setting | Pinned source | Executed value |
| --- | --- | --- |
| Train batch | 95 | 95 (`PPNXT_BATCH`) |
| Project batch | 75 | 75 |
| Validation batch | 100 | 95, because an unset `PPNXT_VAL_BATCH` copies `PPNXT_BATCH` |
| `min_save_threshold` | 0.3 | 0 (`PPNXT_MIN_SAVE`) |

The validation batch is the one numeric change in that block. SqueezeNet 1.0 has no batch-normalization layers in this backbone, so the validation batch size changes the number of evaluation steps and not the per-image forward pass. The lowered save threshold would keep a best embedded accuracy in (0, 0.3]. None of the 36 selected filename accuracies is in that interval. The lowest is Imagewoof replicate 1 at 0.428. The threshold edit did not decide which file was kept.

Nine dataset modules are untracked in the same tree: `_tenclass.py`, `fashion_mnist.py`, `imagenette.py`, `imagewoof.py`, `kmnist.py`, `mnist.py`, `stl10.py`, `svhn.py`, and `usps.py`. The `vreal_replication` hook does not import them.

Two further changes live in `train_replication.py` and rewrite the imported trainer at runtime.

The pinned `run` sets `SEED = 1234` and then seeds PyTorch, NumPy, and the Python random module. `install_training_seed` requires that block to occur once, replaces it with `VREAL_TRAIN_SEED`, and also seeds CUDA and sets `cudnn.deterministic`. The installed values match the current `training_seed` function. Checked against the successful logs: CIFAR-10 replicate 0 is 4245177099, KMNIST replicate 0 is 3404371617, and Imagewoof replicate 3 is 1931260553. An earlier failed job printed a 64-bit seed. The successful jobs did not. Without this patch every replicate would have trained under seed 1234.

The same wrapper calls `train_vanilla_cosine.run` with `dataset="vreal_replication"`, `backbone="squeezenet1_0"`, `verify=True`, and `class_specific=False`, on 56-pixel images.

## What `verify=True` does

The parameter docstring says "Configure a training run for a single epoch of all phases." The branch also overwrites architecture knobs. When `verify` is true the trainer sets

- `pre_project_phase_len = 1`
- `post_project_phases = 1`
- `joint_epochs_per_phase = 1`
- `last_only_epochs_per_phase = 1`
- `phase_multiplier = 1`
- `latent_dim_multiplier_exp = 0`
- `num_prototypes_per_class = 16`
- `num_addon_layers = 2`

and forces Weights & Biases offline. The resulting schedule accounting is one warm epoch, two pre-project epochs in total, `project_epochs = [2]`, one last-only epoch after that projection, and `max_epochs = 4`. Checkpoint names use the epoch index. A completed last-only save is named `3_last_only_<accuracy>.pth`. A projection save is named `2_project_<accuracy>.pth`.

The released function defaults, which `verify=False` leaves in place, are backbone `vgg16`, 10 prototypes per class, warm length 5, 10 post-project phases, 10 joint epochs per phase, 20 last-only epochs per phase, and `max_epochs = 310`, with projections on `range(10, 309, 10)`. Loss coefficients are unchanged by `verify`: cluster −0.8, separation 0.08, L1 0.0001, orthogonality 0.01. The activation is `CosPrototypeActivation` in both settings. `class_specific` defaults to false in this function and is not touched by `verify`.

`training/sweeps/acc_only/protorset.yaml` is a Bayesian search around those defaults. It draws warm length from 3 to 15, prototypes per class from 8 to 16, add-on layers from 0 to 2, and the loss coefficients from distributions centered on −0.8 and 0.08. It fixes post-project phases at 10. It is not a single published architecture. `SETTINGS.md` in the same repository describes an older command-line trainer. It recommends `class_specific` true and says the separation loss is not calculated otherwise. That sentence does not describe `ProtoPNetTrainer` at this commit.

## What `class_specific=False` does

The flag is passed into `ProtoPNetTrainer`, whose own default is true. Two computations consult it.

`ClusterCost` takes the maximum similarity over prototypes of the correct class when the flag is true. When the flag is false it takes the maximum over every prototype. The coefficient is −0.8, so training still pushes each image toward some nearby prototype. The prototype-to-class identity is not removed. Every audited model has `prototype_class_identity` of shape (160, 10) with exactly 16 prototypes assigned to each of the 10 classes, and that matrix matches the bundle.

`update_prototypes_on_batch` searches only images of the prototype's class when the flag is true. When the flag is false it searches every image in the projection loader. The KMNIST replicate 0 log shows one projection over 780 batches, which is the full projection loader.

`SeparationCost` is appended unconditionally, with coefficient 0.08. It still receives incorrect-class prototype activations, which are defined from the class identity. The tensorboard logger skips printing the separation term when the flag is false. The term remains in the objective. That is the gap between `SETTINGS.md` and this trainer.

## The 36 models

The audit loaded each bundle's recorded checkpoint and the file selected by the same filename rule used at featurization. The two paths agree for all 36 replicates. Every model is `VanillaProtoPNet` from `protopnet.models.vanilla_protopnet`. The backbone class is `EmbeddedBackbone`. The activation is `CosPrototypeActivation` from `protopnet.activations`. Prototype tensors have shape (160, 512, 1, 1): 16 prototypes per class, the 512-dimensional SqueezeNet feature, and a 1×1 spatial support.

`construct_backbone("squeezenet1_0", pretrained=True)` loads torchvision's pretrained SqueezeNet. The KMNIST replicate 0 stderr, under torchvision 0.14.1, warns that this call is equivalent to `weights=SqueezeNet1_0_Weights.IMAGENET1K_V1`.

Thirty replicates saved `3_last_only`. Filename accuracies on those files run from 0.428 (Imagewoof replicate 1) to 0.980 (MNIST replicate 0). Six replicates have only a `2_project` file:

| Dataset | Replicate | File |
| --- | ---: | --- |
| CIFAR-10 | 1 | `2_project_0.7480.pth` |
| STL-10 | 2 | `2_project_0.4960.pth` |
| SVHN | 0 | `2_project_0.8400.pth` |
| KMNIST | 0 | `2_project_0.9540.pth` |
| KMNIST | 2 | `2_project_0.9580.pth` |
| Imagewoof | 3 | `2_project_0.4920.pth` |

The trainer writes an embedded checkpoint when the epoch's validation accuracy is at least the best so far and above `min_save_threshold`. Early stopping uses patience 2 and cannot fire after the single verify projection. A last-only epoch that does not improve on the projection accuracy produces no `3_last_only` file. The bundle rule then keeps the projection file, which is the best embedded checkpoint on disk. KMNIST replicate 0's directory contains `2_project_0.9540.pth` and `split.json`. Those six models are still `VanillaProtoPNet` objects, with the same shapes and with fresh similarities matching the stored features. The pilot's KMNIST replicate 0 and CIFAR-10 replicate 1 are two of them. The other four pilot representations are last-only checkpoints.

The feature comparison uses the first eight `pool_source_index` rows of each bundle, the evaluation transform at 56 pixels, and `model(..., return_similarity_score_to_each_prototype=True)`. That is the call `prepare_replication_bundle.py` used to fill `pool_features`. The check covers 8 × 160 × 36 comparisons. It does not recompute all 1,000 pool rows. The largest gap, 2.92 × 10⁻⁶, is numerical disagreement at float32 scale, not a different feature definition.

## What this audit does not establish

The networks are ProtoPNets trained for one epoch of each phase on 56-pixel images with a SqueezeNet 1.0 backbone. They are not the released default, which is a VGG-16 run of up to 310 epochs with 10 prototypes per class. They are not the last-layer Rashomon sets that the CVPR paper edits. Thirty models were saved after the last-only epoch. Six were saved at projection because that epoch remained the best embedded accuracy. The similarity check is an eight-image sample on every replicate, and those samples match.
