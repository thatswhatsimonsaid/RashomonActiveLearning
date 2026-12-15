# VREAL findings for manuscript preparation

The question is whether the benefit of Rashomon-set active learning extends beyond decision trees. The primary method is standard Quadratic-UNREAL at ε = 0.10, with a ridge head on frozen ProtoPNet similarities. The confirmatory evidence is the locked nine-dataset replication. The clustered-weighting pilot, the 40-epoch representation comparison, and the checkpoint-selection comparison are exploratory. They were not pooled into the Holm family, and their accuracies were not used to retune ε, the committee size, or the checkpoint rule.

## What a manuscript can treat as primary

The locked analysis is in `replication_analysis.md`. It uses all nine datasets, four representation replicates, and five active-learning seeds. The outcome is normalized accuracy AULC on labels 40–200. Representation means are averaged within a dataset, and the datasets are combined with a Satterthwaite t test. Holm adjustment is across the four primary tests.

Masked Quadratic-UNREAL exceeds random by **+1.48 percentage points** of accuracy AULC, interval [+1.20, +1.75], Holm p = 1.6×10⁻⁷. Dense Quadratic-UNREAL exceeds random by **+0.22** percentage points, interval [+0.06, +0.39], Holm p = 0.034. The masked comparison with ordinary bootstrap is +0.19, Holm p = 0.087. The dense comparison with ordinary bootstrap is +0.09, Holm p = 0.19. The two comparisons with random are the ones that survive.

Dataset intervals for masked versus random exclude zero for CIFAR-10, SVHN, MNIST, and KMNIST, all positive. KMNIST is the large cell, +5.22 [+4.63, +5.81], and on that dataset ordinary bootstrap has the same masked accuracy area as UNREAL, 0.849. Imagewoof's masked areas are 0.403 and 0.404. STL-10, USPS, and Imagewoof have masked intervals against random that cover zero.

Dropping Imagenette and Imagewoof, the two datasets whose photographs overlap ImageNet, was specified before these accuracies. Masked versus random remains, at +1.67 [+1.35, +1.99]. Dense versus random does not survive that Holm adjustment (p = 0.085).

The secondary family is a separate Holm adjustment. Masked UNREAL exceeds anchored bootstrap and ridge leverage. Dense UNREAL is behind margin by 0.14 percentage points after that adjustment. Masked versus margin covers zero. On masked CIFAR-10 alone, margin leads UNREAL by 0.78 percentage points on the unadjusted dataset interval.

Squared error was specified with the accuracy area and is outside both Holm families. Against random, UNREAL's squared-error AULC is higher by about 0.02 on both heads. Accuracy and squared error answer different questions, and they do not move together.

The masked lead over random is still present at 200 labels (+1.36 percentage points at that checkpoint, unadjusted). The masked lead over ordinary bootstrap is present at 60 and 100 labels and is gone at 150 and 200.

The prototype similarities used as features match a recomputation from the saved ProtoPNet weights. Across 36 models and eight pool images, the largest absolute difference is 2.92×10⁻⁶. The networks are VanillaProtoPNet models with cosine activation, 16 prototypes per class, and `class_specific=False`. The audit is in `protopnet_provenance.md`.

A manuscript can say that, on this frozen ProtoPNet representation and this label path, masked Quadratic-UNREAL acquires a higher accuracy area than random labeling, including after the prespecified removal of the two ImageNet-overlapping datasets, and that the same statement does not hold for ordinary bootstrap. It can say that the dense gain over random is small, that it is not confirmed by the seven-dataset sensitivity, and that dense UNREAL is behind margin in the secondary family.

## Exploratory results that stay outside that claim

### Cluster weighting

`clustered_pilot.md` reports a masked pilot on KMNIST, CIFAR-10, and Imagewoof, two replicates, two seeds, ε = 0.10, and cuts δ = 0.05 and 0.10. The prespecified contrast, masked KMNIST Quadratic-UNREAL at δ = 0.05, is **+0.17 percentage points**. The four seeds are +0.29, +0.18, −0.29, and +0.52. The seed spread is larger than the mean. Imagewoof does not change a query. CIFAR-10 at δ = 0.05 does not either. CIFAR-10 ordinary bootstrap at δ = 0.10 is harmed, including in a cell whose mean total variation is 0.003. Equal cluster weight can move the acquired image. It does not produce a stable accuracy gain over the standard committee. The pilot was not expanded.

### Representation training

The locked networks use the verify schedule: one warm epoch, one joint epoch, one projection, and one last-only epoch. `schedule_sensitivity_results.md` compares that schedule with a 40-epoch schedule on KMNIST, CIFAR-10, and Imagewoof, replicates 0 and 1, seeds 0 and 1, both heads. Early stopping was off. Official-test accuracy was scored after checkpoint selection.

Every replicate improved on ProtoPNet validation accuracy and on official-test accuracy. The prespecified active-learning contrast, UNREAL minus random at 40 epochs minus the same contrast at 4 epochs, did not have one sign.

| Dataset | Masked | Dense |
| --- | ---: | ---: |
| KMNIST | −3.65 | −0.04 |
| CIFAR-10 | +1.62 | −0.22 |
| Imagewoof | −0.43 | −0.88 |

Masked KMNIST shrank on all four seeds, from about +5.5 percentage points to about +1.8, and the 40-epoch gap stayed positive. Masked CIFAR-10 grew on all four seeds, from +0.35 to +1.97, and UNREAL moved from behind margin to ahead of it. Against ordinary bootstrap on that same cell, the gap shrank. Dense gaps stayed near zero. Imagewoof's replicates disagree. Committee Hamming distance and Rashomon score variance fell. The dense committee remained less diverse than the masked one.

The validation curves are flat after about epoch 20 on KMNIST and Imagewoof. CIFAR-10 is near its best at the final epochs. The 210-epoch and 310-epoch schedules were not started.

The inherited checkpoint rule prefers a last-only file over a projection. On both Imagewoof replicates and on KMNIST replicate 0, the file used for active learning comes from the first projection, even though a later projection has higher validation accuracy. Those later projections were kept on disk.

### Checkpoint selection

`checkpoint_selection_results.md` applies one deterministic alternative to the saved embedded checkpoints: the highest filename validation accuracy, with a later epoch breaking a tie. The phase does not. Official-test accuracy and active-learning outcomes were not inputs.

Each of the six runs has three distinct prototype representations, one per projection. Last-only files share the backbone, the add-on, and the prototypes of the projection that precedes them. The original classification head is the only parameter that moves inside that block, and active learning does not use it.

The alternative rule selects a different representation for KMNIST replicate 0 and both Imagewoof replicates, all of them the second projection. It selects the same file already used for KMNIST replicate 1 and both CIFAR-10 replicates. Those three were not rerun.

Where the file changes, ProtoPNet validation accuracy and official-test accuracy both rise. The active-learning gap does not follow. On masked KMNIST replicate 0, UNREAL's advantage over random shrinks by 1.80 percentage points, on both seeds, from +3.42 to +1.62, and the absolute accuracy area of every method rises. Imagewoof replicate 0 changes sign across its two seeds. Imagewoof replicate 1 increases the gap over random on both heads. The initial quadratic head at 40 labels rises on KMNIST and does not rise on Imagewoof. The KMNIST quadratic committee becomes less diverse. The Imagewoof masked committee becomes slightly more diverse. The dense committee remains the less diverse head.

A higher-validation prototype representation is not evidence that UNREAL's advantage will grow.

## Limitations to carry into a manuscript

The features are frozen prototype similarities from a SqueezeNet ProtoPNet. The study does not train the representation on the actively acquired labels, and it does not claim an end-to-end label saving for a jointly trained network.

The confirmatory representations were trained for four epochs under the verify schedule. The 40-epoch comparison shows that more training changes both the level of accuracy and the size of the UNREAL gap, and that those two changes are not the same change. That comparison has two replicates and two seeds on three datasets. It is a sensitivity, not a second primary analysis.

The checkpoint rule can keep an earlier projection when a later one has higher validation accuracy, because a last-only file outranks a projection. The checkpoint-selection sensitivity shows that this happens, that the similarities then differ, and that replacing the file with the best saved validation checkpoint still does not move the UNREAL gap in one direction. The rule was not rewritten after seeing those outcomes.

Imagenette and Imagewoof use ImageNet training photographs. The seven-dataset sensitivity is the prespecified way that overlap is handled. Imagewoof is also the dataset on which the masked gain over random is absent in the locked analysis.

Committee sizes are 1,024 for the masked head and for bootstrap, and 8,192 for dense Quadratic-UNREAL. A smoke comparison of two committees found Spearman correlations below 0.95 on four cells, so the acquired image on those cells can move. The committee size was not retuned.

Squared error is higher for UNREAL than for random even where accuracy is higher. A manuscript that reports the accuracy gain should report that opposition.

Half-rise label savings in the two-seed sensitivities swing by tens of labels. The locked masked comparison with random saves about 10 labels on a path of 160, under the prespecified half-rise target. The exploratory half-rise numbers are not a second estimate of that saving.

The primary claim is about Quadratic-UNREAL at one prespecified tolerance. Other tolerances also beat random in the within-head sweep. ε = 0.05 has the larger dense point estimate. It was not substituted for ε = 0.10.

## What was deliberately not done

The 210-epoch and 310-epoch schedules were not started. Clustered-UNREAL was not expanded to the nine datasets. The checkpoint rule in the locked replication and in the 40-epoch comparison was not replaced. Pull requests #24, #37, #38, #40, and #41 remain the records of those earlier stages.
