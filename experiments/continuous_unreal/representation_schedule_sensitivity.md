# Representation-schedule sensitivity: design, not a run

Standard Quadratic-UNREAL at ε = 0.10 remains the primary method. The clustered-weighting pilot stays an exploratory robustness analysis. This note does not expand clustering, does not retrain a representation, and does not start an active-learning job. It proposes one controlled change: a longer training schedule for the existing SqueezeNet ProtoPNet, on the existing splits, with everything else held fixed.

The question is whether the locked active-learning conclusions depend on the four-epoch verify schedule. Longer training is not assumed to help Quadratic-UNREAL relative to the other arms. A representation can become more accurate while the gap between ε = 0.10 and random shrinks, grows, or stays put. KMNIST is already near the top of the checkpoint metric, so a movement there would not be explained by an obvious accuracy ceiling being lifted. Imagewoof is near the bottom, so a movement there could mean the locked null was a property of an under-trained representation. CIFAR-10 sits in between, and it is the dataset on which the earlier two-dataset result was positive.

Locked outputs stay where they are. New files, if this design is later approved, would go under a new directory. Pull requests #24, #37, and #38 are not the place for that run.

## Why `verify=True` was selected

In the Proto-RSet trainer, `verify=True` means one epoch of each phase. The docstring says "Configure a training run for a single epoch of all phases." The same flag also overwrites `num_prototypes_per_class` to 16 and `num_addon_layers` to 2. The repository's own end-to-end check is this flag: `experiments/study3_vision_classification/run_protopnet_verify.sh` quotes `protopnet`'s test and runs `train-vanilla-cos --verify` on SqueezeNet 1.0. That script is an import and schedule smoke test.

The disjoint CIFAR-10 and STL-10 pilot copied that call into `train_disjoint.py` at commit `ff73a7e` (December 1, 2026). The job script gives the run one GPU and a two-hour limit. The nine-dataset design then froze the same call so the new checkpoints would match those two. The design text says the verify schedule, 16 prototypes per class, 56-pixel images, and `class_specific=False` are "the configuration of the frozen CIFAR-10 and STL-10 checkpoints." The planning table used the two-hour cap because a measured duration was not in the logs the design cited. The jobs themselves finished sooner. On replicate 0, the time from `split.json` to the last checkpoint was 9.9 minutes for CIFAR-10, 6.1 minutes for KMNIST, and 14.4 minutes for Imagewoof. The KMNIST file is the projection checkpoint. The other two include the last-only checkpoint.

Nothing in the CVPR paper or in the design says that four epochs is a scientific estimate of a trained ProtoPNet. The flag was selected so every dataset would use the smoke-test schedule already used for CIFAR-10 and STL-10, inside a two-hour GPU allocation.

## Published configuration and repository defaults

The paper is Donnelly, Guo, Barnett, McTavish, Chen, and Rudin, "Rashomon Sets for Prototypical-Part Networks: Editing Interpretable Models in Real-Time" (CVPR 2025). The reference models are ProtoPNets. Proto-RSet is a second step that edits the last layer of a trained ProtoPNet. This study does not run that second step. The active-learning heads replace it.

Appendix E of the paper, and the matching file `training/sweeps/acc_only/protorset.yaml`, describe one Bayesian sweep per dataset-backbone pair, run for 72 GPU hours. The reference model is the sweep member with the highest validation accuracy after projection. The sweep is not a single architecture. The backbones in the paper are VGG-16, VGG-19, ResNet-34, ResNet-50, DenseNet-121, and DenseNet-161, on CUB-200, Stanford Cars, and Stanford Dogs. SqueezeNet is not one of them. The hardware note says those reference models were trained on an RTX A5000.

Table 2 of the appendix gives the priors. These are the published training distributions:

| Quantity | Published sweep | Function default in `train_vanilla_cosine.run` | What `verify=True` executes |
| --- | --- | --- | --- |
| Backbone | VGG, ResNet, DenseNet, chosen per run | `vgg16` | unchanged by the flag; this study passes `squeezenet1_0` |
| Cosine prototypes | yes | `CosPrototypeActivation` | same |
| `pre_project_phase_len` | integer uniform from 3 to 15 | 5 | 1 |
| `post_project_phases` | fixed at 10 | 10 | 1 |
| `phase_multiplier` | fixed at 1, described as a multiplier on a default of 10 epochs per phase | 1 | 1 |
| `joint_epochs_per_phase` | not given a prior; left at the code default | 10 | 1 |
| `last_only_epochs_per_phase` | not given a prior; the prose says 10 epochs per phase, the code default is 20 | 20 | 1 |
| Prototypes per class | integer uniform from 8 to 16 | 10 | 16 |
| Add-on layers | integer uniform from 0 to 2 | 2 | 2 |
| Latent-dimension exponent | integer uniform from −4 to 1 | 0 | 0 |
| Learning-rate multiplier | normal, mean 1, sd 0.4 | 1 | 1 |
| Joint LR step | integer uniform from 2 to 10; each step multiplies LR by 0.1 | step 5, gamma 0.1 | step 5, but the phases are one epoch long |
| Cluster coefficient | normal, mean −0.8, sd 0.5 | −0.8 | −0.8 |
| Separation coefficient | normal, mean 0.08, sd 0.1 | 0.08 | 0.08 |
| L1 coefficient | log-uniform from 1e-5 to 1e-3 | 1e-4 | 1e-4 |
| Orthogonality coefficient | log-uniform from 1e-5 to 1e-3 | 0.01 | 0.01 |

The paper's cluster loss is the mean, over images, of the maximum similarity among prototypes of the true class. That is `class_specific=True` in `ClusterCost`. This study passes `class_specific=False`, which is the default of `run` and which takes the maximum over every prototype. Projection then searches every image rather than only the prototype's class. `SeparationCost` with coefficient 0.08 remains in the loss either way. The sensitivity experiment keeps `class_specific=False`. Changing it would change the loss and the projection, which this design holds fixed.

The user-study model in the same appendix is one draw from that sweep, not a default: VGG-19, warm length 11, 10 post-project phases, 14 prototypes per class, cluster coefficient −1.2, separation coefficient 0.03. It is not a template for this pilot.

Realized epoch lists, from `TrainingSchedule` at the pinned commit, with the code's own insertion of last-only epochs:

| Schedule | Warm | Joint | Projections | Last-only | Total epochs |
| --- | ---: | ---: | ---: | ---: | ---: |
| `verify=True` | 1 | 1 | 1 | 1 | 4 |
| Proposed sensitivity | 5 | 17 | 3 | 15 | 40 |
| Paper prose, if last-only is 10 and joint is 10, with warm length 5 | 5 | 95 | 10 | 100 | 210 |
| Code default (`verify=False`, arguments omitted) | 5 | 95 | 10 | 200 | 310 |

The code default projects 10 times, which matches the published `post_project_phases = 10`. Its 200 last-only epochs come from the function default of 20 per phase. The appendix's phrase "10 epochs per training phase" matches a 210-epoch schedule, not the 310-epoch function default. Neither published object is the four-epoch verify run.

## How to lengthen training without changing the network

`verify=True` must be off. If it is on, it overwrites the epoch arguments and forces 16 prototypes only as a side effect. With it off, the prototype count has to be passed explicitly, because the function default is 10.

The sensitivity call keeps the executed architecture and the executed loss:

```python
train_vanilla_cosine.run(
    dataset="vreal_replication",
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
```

Held fixed, by reading the existing files rather than regenerating them:

- The split in `models/replication/{dataset}/replicate{r}/split.json`. The new script refuses to draw a new split.
- The training seed already stored for that replicate. The first epoch then sees the same shuffle as the verify run. Later epochs are new.
- Image size 56 and the existing augmentation.
- Train batch 95 and validation batch 95. The pinned source uses a validation batch of 100. The executed replication used 95, and the sensitivity matches the executed run.
- Cosine activation, which the trainer constructs unconditionally.
- The checkpoint rule: a last-only file outranks a project file, and within a phase the higher validation accuracy wins. Official-test accuracy is not an input.

Two behaviors change when the schedule gets longer, and both should be explicit.

The joint learning rate steps down by a factor of 0.1 every 5 joint epochs. On the verify schedule the joint phase is one epoch, so that step does not occur. On the 40-epoch schedule it can. Leaving the step size at 5 is the released optimizer. Turning the decay off would be a second treatment.

Early stopping is hardcoded at patience 2 inside `run`. It counts projections that do not improve on the best pre-project and post-project accuracy, and it stops when that count exceeds 2. One verify projection cannot trip it. Three projections can. Replicates could then run different numbers of epochs, and the treatment would be a mixture of the schedule and the stopper. The sensitivity script should pass a patience that cannot fire, through a new argument whose default remains 2, so the locked `verify=True` calls are unchanged. The validation accuracy of every epoch should still be written to a JSON file. That curve says whether the extra epochs were still moving the checkpoint metric.

Last-only epochs update the ProtoPNet's final linear layer and do not move prototype tensors. The active-learning features are the prototype similarities. They change when a later joint phase and a later projection run. Last-only training still matters because the checkpoint rule can pick the projection whose following linear layer scored highest. The sensitivity run should keep each projection checkpoint, not only the selected file, so the chosen similarities can be traced to a projection.

New weights go under `models/replication_schedule_sensitivity/`. New bundles and trajectories go under `results/study_vision_continuous/quadratic_replication/schedule_sensitivity/`. The directories `models/replication/` and `quadratic_replication/` outside that subdirectory stay read-only.

## Computational requirements

The gpu partition on the cluster has one node with three A6000 GPUs and two nodes with two Tesla GPUs each. The partition time limit is 14 days. The verify jobs ran on that partition. The table below does not identify which GPU model each task received.

Measured training span, replicate 0, from the `split.json` timestamp to the last checkpoint timestamp. This excludes the later test-set featurization. The full job was longer. CIFAR-10 replicate 0's Slurm elapsed time was 24.5 minutes, against a 9.9-minute training span.

| Dataset | Representation-training images | Verify training span |
| --- | ---: | ---: |
| USPS | 5,791 | 2.0 min |
| STL-10 | 3,500 | 3.9 min |
| KMNIST | 58,500 | 6.1 min |
| CIFAR-10 | 48,500 | 9.9 min |
| SVHN | 71,757 | 10.9 min |
| Imagenette | 7,969 | 11.7 min |
| Imagewoof | 7,525 | 14.4 min |

The span does not follow the image count. Imagewoof, with 7,525 images, took longer than CIFAR-10, with 48,500. A cost model that multiplies epochs by images per epoch would understate Imagewoof.

The 40-epoch schedule has ten times as many epochs as verify: 22 warm or joint epochs against the verify run's 2, three projections against one, and 15 last-only epochs against one. Scaling the measured span by ten is the simple planning figure: about 1.0 hour for KMNIST, 1.7 hours for CIFAR-10, and 2.4 hours for Imagewoof, per replicate. A phase-weighted reading of the CIFAR-10 timestamps, giving the backbone epochs most of the 9.9 minutes and the last-only epoch a few seconds, puts that CIFAR-10 run nearer 1.4 hours. The tenfold figure is the one to budget. Six models, two replicates of the three datasets, are about 12 to 18 GPU-hours on that budget, plus about 15 minutes of bundling per model. One A6000 can hold the training overnight. Three GPUs can hold it in an afternoon.

The 310-epoch code default is a different order of cost. Linear scaling of the verify span gives about 8 hours for KMNIST, 13 hours for CIFAR-10, and 19 hours for Imagewoof. Because 200 of those 310 epochs are last-only, the phase-weighted figure is lower, on the order of 6 to 8 hours for a CIFAR-10 model. Six models at that schedule are on the order of 50 to 80 GPU-hours on the tenfold scaling. That is feasible on this partition and too large for the first sensitivity. The 210-epoch reading of the appendix is the same shape of cost. The recommendation is to run the 40-epoch schedule first and to look at the saved validation curve before any 210- or 310-epoch job.

Active learning on the new representations is the smaller part. The proposed grid is 3 datasets, 2 replicates, 2 seeds, 4 methods, and 2 heads: 96 arms, or 12 tasks if a task owns one seed and runs the four methods and both heads. The locked nine-method task was planned at about 30 minutes, and the dense committee of 8,192 is most of that. Twelve such tasks with four methods are a few CPU-hours. Masked-only would be shorter. The dense head is included because the locked dense comparison with random is the smaller of the two primary results. Dropping it would leave that result unchecked.

## Validation accuracies of the 36 verify representations

The number in the checkpoint filename is the trainer's validation accuracy at that epoch, on this study's 500-image checkpoint split, 50 images per class. It is not official-test accuracy. Validation labels chose the checkpoint and are not an evaluation set. Six replicates have no last-only file, because that epoch did not improve on the projection accuracy. The filename rule then kept the projection checkpoint. Those six are marked.

| Dataset | Rep 0 | Rep 1 | Rep 2 | Rep 3 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| MNIST | 0.980 | 0.972 | 0.976 | 0.970 | 0.974 |
| USPS | 0.944 | 0.960 | 0.956 | 0.966 | 0.956 |
| KMNIST | 0.954 project | 0.960 | 0.958 project | 0.950 | 0.956 |
| Fashion-MNIST | 0.892 | 0.872 | 0.878 | 0.904 | 0.886 |
| SVHN | 0.840 project | 0.854 | 0.856 | 0.852 | 0.850 |
| CIFAR-10 | 0.776 | 0.748 project | 0.740 | 0.752 | 0.754 |
| Imagenette | 0.764 | 0.746 | 0.704 | 0.734 | 0.737 |
| STL-10 | 0.552 | 0.582 | 0.496 project | 0.516 | 0.536 |
| Imagewoof | 0.484 | 0.428 | 0.470 | 0.492 project | 0.468 |

The three proposed datasets cover the top, the middle, and the bottom of this table. MNIST has less room above it than KMNIST and is not needed for a first look. STL-10 is the other low dataset and stays on the locked schedule until the Imagewoof result says the low-accuracy case matters.

## Proposed paired pilot

Datasets: KMNIST, CIFAR-10, Imagewoof. Replicates 0 and 1. Active-learning seeds 0 and 1. The other replicates and seeds stay on the locked verify trajectories.

Arms, each on the masked head and the dense head:

- random
- ordinary bootstrap, committee 1,024
- margin on the fitted scores
- Quadratic-UNREAL at ε = 0.10, committee 1,024 masked and 8,192 dense

The ridge objective, λ = 1e-4, the initial 40 labels, the path from 40 to 200, and the acquisition seeds are the locked ones. The verify arm is not retrained and not re-acquired. Its saved trajectories are the control. Anchored bootstrap, ridge leverage, and the ε sweep are not part of this pilot.

Primary metric: normalized accuracy AULC on labels 40 through 200. Secondary: squared-error AULC and the half-rise label horizon, with the same definitions as the locked design.

The contrast is fixed here, before any sensitivity accuracy exists. For each dataset and head, let δ be ε = 0.10 minus random on the accuracy AULC. The sensitivity estimand is δ on the 40-epoch representation minus δ on the paired verify representation. Seeds are averaged inside a replicate, then the two replicates are averaged. The same difference is reported for ε = 0.10 minus ordinary bootstrap and for ε = 0.10 minus margin. These are exploratory paired descriptions. They are not a replacement for the locked four-test Holm family, and they are not pooled with it.

Representation quality, recorded and not used to pick a checkpoint or a dataset:

- Validation accuracy at every epoch of the new run.
- Official-test accuracy of the selected ProtoPNet, computed after selection.
- Mean pairwise committee disagreement at each budget, the scalar the locked trajectories already store.
- The existing geometry diagnostic on the new bundle: objective, perturbation energy, and predictive score variance at ε = 0.10, at 40, 100, and 200 labels, both heads. The output is a new `geometry_{dataset}.json` in the sensitivity directory. The locked geometry files are not rewritten.

A useful result can go either way. If the paired δ values stay within the seed noise already seen on these datasets, the verify schedule is not driving the conclusion, at least between 4 and 40 epochs. If Imagewoof moves and KMNIST does not, representation quality matters where the verify ProtoPNet was weak and does not matter where it was already at 0.95 validation accuracy. If CIFAR-10's advantage over random shrinks as the representation improves, the locked positive result was partly a property of an early checkpoint. If that advantage grows, the four-epoch representation was a conservative setting for Quadratic-UNREAL. The pilot reports the sign it finds.

The 40-epoch schedule is the recommended first run. The 210-epoch appendix reading and the 310-epoch code default are documented above and are not requested by this design. A later extension would be justified by a validation curve that is still rising at epoch 40, or by a paired δ that moves by enough to threaten the locked conclusion. Either of those is a reason to look. Neither is assumed.
