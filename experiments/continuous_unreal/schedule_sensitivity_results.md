# 40-epoch representation sensitivity

This is an exploratory paired comparison. It is not part of the locked Holm family, and it is not a confirmatory test. Standard Quadratic-UNREAL at ε = 0.10 remains the primary method. The question is whether that method's advantage over random, ordinary bootstrap, and margin changes when the SqueezeNet ProtoPNet is trained for 40 epochs instead of the locked four-epoch verify schedule. A more accurate representation was not assumed to help UNREAL.

The grid is KMNIST, CIFAR-10, and Imagewoof; representation replicates 0 and 1; active-learning seeds 0 and 1; masked and dense heads. The arms are random, ordinary bootstrap, margin, and Quadratic-UNREAL at ε = 0.10. Committee sizes, the quadratic objective, labels 40–200, the initial labeled sets, the splits, the training seeds, the 56-pixel images, the ImageNet-initialized SqueezeNet, 16 prototypes per class, the add-on, cosine activation, the loss coefficients, `class_specific=False`, and the batch sizes (train 95, project 75, validation 95) match the locked replication. The four-epoch trajectories were read and not rewritten.

The prespecified summary, for each dataset and head, is the accuracy AULC of UNREAL minus the same AULC for the baseline, at 40 epochs, minus that contrast at 4 epochs. Seeds are averaged inside a replicate, then the two replicates are averaged. The same contrast is reported against ordinary bootstrap and against margin.

## Schedule

`verify` was off. The architecture settings that flag would have forced were passed explicitly, including 16 prototypes per class. Early stopping was disabled in the sensitivity process, and every replicate recorded 40 validation accuracies. The realized schedule is 5 warm epochs, 17 joint epochs, 3 projections, and 15 last-only epochs.

Warm epochs update the add-on and the prototypes, and also the original classification head. They do not update the backbone. Joint epochs update the backbone, the add-on, and the prototypes. They do not update the classification head. Projection copies prototypes onto nearest latent patches and does not train the head. Last-only epochs update only the original classification head. Active learning uses prototype similarities, so a last-only epoch does not move the features except by deciding which projection is kept.

The joint learning rate is Adam, with add-on and prototype rates 0.003 and a backbone rate 0.0001. StepLR multiplies those rates by 0.1 after every fifth joint epoch, so joint epochs 16 and 17 run at 3e-6 and 1e-7. Warm rates stay at 0.003. The last-only rate stays at 1e-4. Epochs 38 and 39 are joint updates after the last projection. They are not prototype-embedded, so the checkpoint rule cannot select them.

The trainer writes an embedded checkpoint when its validation accuracy matches the best embedded accuracy so far. The sensitivity run additionally keeps every projection file. Selection is unchanged: a last-only file outranks every project file, and within a phase the higher validation accuracy in the filename wins. Official-test accuracy and active-learning outcomes were not inputs. Recomputed validation accuracy matched the filename accuracy on all six selected models and on the six locked controls.

## Which checkpoint was used

| Dataset | Replicate | 4-epoch file | 4-epoch validation | 40-epoch file | 40-epoch validation | Best validation anywhere on the 40-epoch curve |
| --- | ---: | --- | ---: | --- | ---: | --- |
| KMNIST | 0 | `2_project_0.9540` | 0.954 | `12_last_only_0.9800` | 0.980 | 0.984 at joint epoch 17 |
| KMNIST | 1 | `3_last_only_0.9600` | 0.960 | `37_last_only_1.0000` | 1.000 | 1.000 at last-only epoch 33 |
| CIFAR-10 | 0 | `3_last_only_0.7760` | 0.776 | `36_last_only_0.8920` | 0.892 | 0.892 at last-only epoch 36 |
| CIFAR-10 | 1 | `2_project_0.7480` | 0.748 | `37_last_only_0.8640` | 0.864 | 0.864 at joint epoch 29 |
| Imagewoof | 0 | `3_last_only_0.4840` | 0.484 | `11_last_only_0.5340` | 0.534 | 0.576 at the second projection |
| Imagewoof | 1 | `3_last_only_0.4280` | 0.428 | `11_last_only_0.5460` | 0.546 | 0.590 at joint epoch 18 |

CIFAR-10 and KMNIST replicate 1 selected a last-only file from the last block, so their active-learning features come from the third projection. Imagewoof, both replicates, and KMNIST replicate 0 selected a last-only file from the first block. Their features come from the first projection, after five warm epochs and five joint epochs. Later projections scored higher on Imagewoof (0.576 and 0.580) and were kept on disk, and the rule did not select them, because an earlier last-only file outranks a project file. The validation curves are flat after about epoch 20 on KMNIST and Imagewoof. CIFAR-10 is still near its maximum at epoch 39.

## Representation quality

Official-test accuracy was scored after selection.

| Dataset | Replicate | Validation, 4 epochs | Test, 4 epochs | Validation, 40 epochs | Test, 40 epochs |
| --- | ---: | ---: | ---: | ---: | ---: |
| KMNIST | 0 | 0.954 | 0.858 | 0.980 | 0.942 |
| KMNIST | 1 | 0.960 | 0.879 | 1.000 | 0.959 |
| CIFAR-10 | 0 | 0.776 | 0.763 | 0.892 | 0.854 |
| CIFAR-10 | 1 | 0.748 | 0.750 | 0.864 | 0.858 |
| Imagewoof | 0 | 0.484 | 0.475 | 0.534 | 0.552 |
| Imagewoof | 1 | 0.428 | 0.458 | 0.546 | 0.550 |

Every replicate improved on both the checkpoint metric and the official test. The initial quadratic head, at 40 labels, also improved. Mean official-test accuracy of that head rose from 0.735 to 0.882 on masked KMNIST, from 0.846 to 0.926 on dense KMNIST, from 0.593 to 0.742 on masked CIFAR-10, from 0.684 to 0.767 on dense CIFAR-10, from 0.357 to 0.422 on masked Imagewoof, and from 0.307 to 0.416 on dense Imagewoof. Those are levels. The active-learning question is about gaps.

## Primary contrast

Accuracy AULC over labels 40–200. The entries are UNREAL minus the named baseline, in percentage points. "Change" is the 40-epoch gap minus the 4-epoch gap. The two replicate columns are that change.

| Dataset | Head | Baseline | Gap at 4 epochs | Gap at 40 epochs | Change | Replicate 0 | Replicate 1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| KMNIST | masked | random | +5.45 | +1.80 | −3.65 | −2.52 | −4.78 |
| KMNIST | dense | random | +0.17 | +0.13 | −0.04 | +0.03 | −0.11 |
| CIFAR-10 | masked | random | +0.35 | +1.97 | +1.62 | +2.38 | +0.86 |
| CIFAR-10 | dense | random | +0.35 | +0.13 | −0.22 | −0.72 | +0.28 |
| Imagewoof | masked | random | +1.17 | +0.74 | −0.43 | +0.70 | −1.57 |
| Imagewoof | dense | random | +0.84 | −0.03 | −0.88 | +0.25 | −2.01 |
| KMNIST | masked | bootstrap | −0.18 | −0.05 | +0.13 | +0.23 | +0.03 |
| KMNIST | dense | bootstrap | −0.06 | −0.12 | −0.06 | −0.05 | −0.07 |
| CIFAR-10 | masked | bootstrap | +0.43 | +0.15 | −0.28 | −0.33 | −0.23 |
| CIFAR-10 | dense | bootstrap | −0.18 | +0.19 | +0.37 | +0.32 | +0.42 |
| Imagewoof | masked | bootstrap | −0.31 | −0.56 | −0.25 | −0.07 | −0.44 |
| Imagewoof | dense | bootstrap | +0.39 | −0.30 | −0.68 | −0.07 | −1.30 |
| KMNIST | masked | margin | +0.12 | −0.19 | −0.31 | −0.44 | −0.19 |
| KMNIST | dense | margin | −0.15 | −0.17 | −0.02 | −0.07 | +0.03 |
| CIFAR-10 | masked | margin | −1.13 | +0.71 | +1.84 | +2.41 | +1.27 |
| CIFAR-10 | dense | margin | −0.06 | −0.09 | −0.03 | −0.44 | +0.37 |
| Imagewoof | masked | margin | −0.45 | −0.54 | −0.09 | +0.24 | −0.41 |
| Imagewoof | dense | margin | −0.00 | −0.54 | −0.54 | −0.88 | −0.20 |

On masked KMNIST, UNREAL's advantage over random shrank on all four seeds, from about +5.5 percentage points of AULC to about +1.8. The 40-epoch gap stayed positive. The curves show why: at four epochs the green UNREAL curve sits above the other masked arms, and at 40 epochs those arms sit on top of each other near 0.93. The representation got better, and the acquisition rule mattered less.

On masked CIFAR-10, the same contrast moved the other way. The gap over random grew on all four seeds, from +0.35 to +1.97 percentage points. The gap over margin changed sign, from −1.13 to +0.71. The gap over ordinary bootstrap shrank, from +0.43 to +0.15, and both replicates agree on that shrinkage. A larger gap versus random is not a larger gap versus every baseline.

On the dense head, the 40-epoch change versus random is −0.04, −0.22, and −0.88 percentage points on KMNIST, CIFAR-10, and Imagewoof. The KMNIST and CIFAR-10 dense gaps were already well under half a percentage point at four epochs. Imagewoof dense is the one cell where the four-epoch gap over random (+0.84) is gone at 40 epochs (−0.03). One of its two replicates moved the other way (+0.25), so that disappearance is not uniform.

Imagewoof masked does not have a stable change. The two replicates are +0.70 and −1.57 percentage points. Three of the four seeds are negative.

Squared-error AULC does not copy the accuracy signs. On masked KMNIST, UNREAL's squared-error excess over random shrank (change −0.52 percentage points of the squared-error AULC). On masked CIFAR-10, UNREAL's accuracy advantage over random grew while its squared-error excess over random also grew, from +0.72 to +1.87 percentage points of squared-error AULC. Accuracy and squared error are answering different questions.

Half-rise label savings are too variable to interpret at this sample size. For masked KMNIST, UNREAL's mean labels saved against random fell from 12 to 2.5. For dense KMNIST the mean rose from −18 to +20, and one seed moved from −62 to +141. Imagewoof masked includes a seed that moved from +38 to −65. Those swings are larger than the AULC changes and they do not agree with each other.

## Predictive diversity

At 40 labels, a fresh committee drawn on the trajectory's labeled set, not a replay of the acquisition generator, gives the median pairwise Hamming distance on the 1,000-image pool. Committees larger than 512 members contribute 512 evenly spaced members to the Hamming median. Vote entropy and mean disagreement use the full committee. Dense Quadratic-UNREAL has 8,192 members, so its Hamming figure is that subsample. Masked committees and both bootstrap committees have 1,024 members.

| Dataset | Head | Hamming, 4 epochs | Hamming, 40 epochs | Entropy (nats), 4 epochs | Entropy, 40 epochs |
| --- | --- | ---: | ---: | ---: | ---: |
| KMNIST | masked | 0.065 | 0.020 | 0.116 | 0.035 |
| KMNIST | dense | 0.006 | 0.003 | 0.011 | 0.005 |
| CIFAR-10 | masked | 0.132 | 0.087 | 0.229 | 0.147 |
| CIFAR-10 | dense | 0.034 | 0.027 | 0.055 | 0.044 |
| Imagewoof | masked | 0.234 | 0.203 | 0.422 | 0.369 |
| Imagewoof | dense | 0.094 | 0.083 | 0.158 | 0.140 |

Longer training reduced the diversity of both Rashomon committees. The masked committee fell more, so the gap between dense and masked Hamming narrowed, and the dense committee remained the less diverse of the two. At 40 labels the dense-minus-masked Hamming distance changed by +0.042 on KMNIST, +0.039 on CIFAR-10, and +0.019 on Imagewoof (a positive change means the dense committee is less far below the masked one). On Imagewoof at 100 and 200 labels that relative gap barely moved. Ordinary bootstrap shows the same pattern on KMNIST and CIFAR-10 and a smaller one on Imagewoof.

The geometry diagnostic uses the stability seeds 25–29, shared by the two schedules, at 40, 100, and 200 labels. It is not the active-learning seed. Mean predictive-score variance at ε = 0.10 and 40 labels fell from 0.0099 to 0.0063 on masked KMNIST, from 0.0177 to 0.0145 on masked CIFAR-10, and from 0.0280 to 0.0261 on masked Imagewoof. The dense variances are an order of magnitude smaller and also fell. The optimal quadratic objective at those same 40-label draws fell with the longer representation on KMNIST and CIFAR-10 (masked KMNIST 0.360 to 0.222; masked CIFAR-10 0.404 to 0.290) and barely moved on Imagewoof (masked 0.603 to 0.540; dense 0.145 to 0.144).

The KMNIST masked result is the clearest separation of representation quality from the UNREAL gap. Validation accuracy, official-test accuracy, initial head accuracy, and the quadratic objective all improved, score variance and committee disagreement fell, and UNREAL's advantage over random shrank. CIFAR-10 masked improved on the same representation measures and the advantage over random grew. The two outcomes are both in this grid.

## Cost

In-process training time, from the first epoch to the written validation curve: KMNIST 22.0 and 22.6 minutes, CIFAR-10 21.4 and 21.9 minutes, Imagewoof 57.9 and 58.2 minutes. That is 3.4 GPU-hours. Slurm elapsed time for those tasks was about 28, 28, 30, 30, 66, and 66 minutes, which includes startup. The tasks exited at a scoring line after the curve, the projections, and the selected checkpoint were already on disk. `prototype_tensors` is a parameter, and the script had called it. Scoring and bundle construction were rerun without retraining: KMNIST 12 minutes, CIFAR-10 26 minutes, Imagewoof 19 minutes per replicate.

Each active-learning task ran the four methods, both heads, the diversity snapshots, and, for seed 0, the geometry diagnostic. Slurm elapsed time was 12 to 16 minutes. Six tasks ran at once. A dense Quadratic-UNREAL trajectory accounted for most of that time, about 3.6 minutes on average in the new runs. The planning range of 12–18 GPU-hours was high. The measured training fit in about 3.4 GPU-hours, and training plus featurization fit in about 6.

## What is not justified next

The 210-epoch and 310-epoch schedules were not started. The validation curves do not show a representation that is still climbing at epoch 39. KMNIST is flat after the first projection. Imagewoof's best validation scores are around epochs 18–21, and the checkpoint rule did not select those later projections. CIFAR-10 is near its best validation accuracy at the final last-only epochs. The active-learning contrast does not have one sign. A longer run under this checkpoint rule is not the next measurement this grid points to.

Pull requests #24, #37, #38, and #40 were not modified. Clustered-UNREAL was not expanded. New weights are in `models/replication_schedule_sensitivity/` on the cluster. New bundles and trajectories are in `results/study_vision_continuous/quadratic_replication/schedule_sensitivity/`. Figures and the tables behind them are in `experiments/continuous_unreal/schedule_sensitivity_output/`.
