# Nine-dataset Quadratic-UNREAL replication

The tests below are the locked protocol in `summarize_quadratic_replication.py`. ε = 0.10 was not replaced. Committee sizes stayed at 1,024 for the masked head and both bootstraps, and 8,192 for the dense head. All 9 datasets, 4 representations, and 5 active-learning seeds entered every contrast, with 5 of 5 paired seeds in every replicate. No accuracy was used to drop a dataset or a tolerance.

The paired difference is normalized accuracy AULC on labels 40 through 200. Each representation contributes the mean of its seeds. Each dataset contributes a t interval on its four representation means. The equal-weight mean is a Satterthwaite t test across the nine dataset estimates. Seeds are not independent replicates.

Regenerate the official tests with

```bash
python -u experiments/continuous_unreal/summarize_quadratic_replication.py --root .
```

and the figures and checkpoint tables with

```bash
python -u experiments/continuous_unreal/report_quadratic_replication.py --root .
```

from `/homes/simondn/VREAL`. The summary, the descriptive tables, and the figures stay under `results/study_vision_continuous/quadratic_replication/`. They are not committed. The failure logs copied earlier were not overwritten.

## Primary family

Holm adjustment is across these four tests. Units are percentage points of accuracy AULC. A positive number means ε = 0.10 is higher than the baseline.

| Contrast | Estimate | 95% interval | p | Holm p | df |
| --- | ---: | --- | ---: | ---: | ---: |
| Masked versus random | +1.48 | [+1.20, +1.75] | 4.0×10⁻⁸ | 1.6×10⁻⁷ | 12.8 |
| Dense versus random | +0.22 | [+0.06, +0.39] | 0.011 | 0.034 | 15.1 |
| Masked versus ordinary bootstrap | +0.19 | [+0.01, +0.37] | 0.043 | 0.087 | 5.5 |
| Dense versus ordinary bootstrap | +0.09 | [−0.06, +0.24] | 0.19 | 0.19 | 11.4 |

The two comparisons with random survive Holm. The two comparisons with ordinary bootstrap do not. The masked comparison with bootstrap has a marginal interval that just excludes zero and a Holm p-value of 0.087.

### Dataset estimates

These t intervals use the four representation means. They are not a second multiplicity gate.

| Dataset | Masked vs random | Dense vs random | Masked vs bootstrap | Dense vs bootstrap |
| --- | --- | --- | --- | --- |
| CIFAR-10 | +0.90 [+0.17, +1.63] | +0.18 [−0.35, +0.71] | +0.17 [−0.29, +0.63] | +0.00 [−0.57, +0.57] |
| STL-10 | +1.23 [−0.49, +2.95] | +0.00 [−1.21, +1.22] | +0.22 [−1.55, +2.00] | +0.51 [−0.73, +1.76] |
| SVHN | +0.94 [+0.31, +1.57] | +0.05 [−0.63, +0.74] | +0.40 [−0.15, +0.95] | +0.01 [−0.42, +0.44] |
| Fashion-MNIST | +1.77 [−0.42, +3.96] | +0.61 [+0.03, +1.18] | +0.30 [+0.07, +0.53] | +0.14 [−0.30, +0.58] |
| Imagenette | +1.48 [−0.26, +3.22] | +0.21 [−0.69, +1.11] | +0.44 [+0.02, +0.87] | +0.01 [−0.66, +0.67] |
| MNIST | +0.96 [+0.70, +1.21] | +0.06 [−0.12, +0.24] | +0.01 [−0.13, +0.16] | −0.08 [−0.19, +0.03] |
| KMNIST | +5.22 [+4.63, +5.81] | +0.30 [−0.15, +0.74] | −0.00 [−0.09, +0.08] | −0.13 [−0.31, +0.05] |
| USPS | +0.65 [−0.28, +1.58] | +0.17 [−0.09, +0.44] | +0.08 [−0.20, +0.35] | −0.09 [−0.29, +0.11] |
| Imagewoof | +0.14 [−0.57, +0.84] | +0.41 [−0.67, +1.50] | +0.09 [−0.47, +0.65] | +0.48 [−0.53, +1.49] |

Absolute accuracy AULC, mean of the four representation means:

| Dataset | Masked random | Masked ε=0.10 | Masked bootstrap | Dense random | Dense ε=0.10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CIFAR-10 | 0.684 | 0.693 | 0.691 | 0.724 | 0.726 |
| STL-10 | 0.483 | 0.495 | 0.493 | 0.510 | 0.510 |
| SVHN | 0.825 | 0.834 | 0.830 | 0.839 | 0.840 |
| Fashion-MNIST | 0.839 | 0.857 | 0.854 | 0.862 | 0.868 |
| Imagenette | 0.679 | 0.694 | 0.689 | 0.695 | 0.697 |
| MNIST | 0.965 | 0.975 | 0.975 | 0.978 | 0.978 |
| KMNIST | 0.797 | 0.849 | 0.849 | 0.869 | 0.872 |
| USPS | 0.913 | 0.919 | 0.919 | 0.923 | 0.925 |
| Imagewoof | 0.403 | 0.404 | 0.403 | 0.373 | 0.377 |

## Secondary family

Holm adjustment is across these six tests. The same aggregation is used.

| Contrast | Estimate | 95% interval | Holm p |
| --- | ---: | --- | ---: |
| Masked versus anchored bootstrap | +0.24 | [+0.15, +0.34] | 0.00064 |
| Dense versus anchored bootstrap | +0.04 | [−0.09, +0.16] | 0.54 |
| Masked versus margin | −0.26 | [−0.59, +0.07] | 0.20 |
| Dense versus margin | −0.14 | [−0.25, −0.04] | 0.048 |
| Masked versus ridge leverage | +1.66 | [+0.92, +2.39] | 0.0013 |
| Dense versus ridge leverage | +0.59 | [+0.38, +0.79] | 0.00032 |

Margin is ahead of dense ε = 0.10 after this adjustment. Masked ε = 0.10 is ahead of anchored bootstrap and of ridge leverage. The masked comparison with margin covers zero. On masked CIFAR-10 alone, margin is ahead by 0.78 points, [−1.12, −0.44] for ε = 0.10 minus margin. That dataset interval is unadjusted.

## Epsilon sweep

Each tolerance minus random, Holm within the head across the four tolerances. `selected_as_primary` is false for every row. ε = 0.10 was not replaced.

| Head | ε=0.05 | ε=0.10 | ε=0.20 | ε=0.50 |
| --- | --- | --- | --- | --- |
| Masked | +1.45 [+1.18, +1.71], Holm 9.4×10⁻⁸ | +1.48 [+1.20, +1.75], Holm 9.4×10⁻⁸ | +1.37 [+1.07, +1.67], Holm 1.0×10⁻⁷ | +1.25 [+1.01, +1.48], Holm 9.7×10⁻⁹ |
| Dense | +0.29 [+0.15, +0.43], Holm 0.0012 | +0.22 [+0.06, +0.39], Holm 0.023 | +0.19 [+0.02, +0.36], Holm 0.033 | +0.25 [+0.09, +0.42], Holm 0.012 |

Every tolerance clears its within-head Holm threshold against random. On the dense head, ε = 0.05 has the larger point estimate. It was not substituted for the primary setting.

## Sensitivity, seven datasets

Imagenette and Imagewoof are removed, as specified before any of these accuracies were observed. Holm is recomputed on the four primary tests.

| Contrast | Estimate | 95% interval | Holm p |
| --- | ---: | --- | ---: |
| Masked versus random | +1.67 | [+1.35, +1.99] | 3.7×10⁻⁶ |
| Dense versus random | +0.20 | [+0.03, +0.37] | 0.085 |
| Masked versus ordinary bootstrap | +0.17 | [−0.07, +0.40] | 0.25 |
| Dense versus ordinary bootstrap | +0.05 | [−0.11, +0.22] | 0.48 |

The masked comparison with random remains. The dense comparison with random does not survive this prespecified Holm adjustment. Its nine-dataset Holm p-value was 0.034.

## Squared error and label efficiency

These two outcomes were specified with the accuracy area. They are not in the Holm families. Squared error is the normalized area of mean squared score error. A positive difference means ε = 0.10 has higher squared error.

| Contrast | Squared-error AULC | Threshold, labels saved |
| --- | --- | --- |
| Masked versus random | +0.023 [+0.020, +0.025] | +9.7 [+7.0, +12.4] |
| Dense versus random | +0.022 [+0.019, +0.026] | +1.1 [−4.0, +6.1] |
| Masked versus ordinary bootstrap | −0.001 [−0.002, −0.000] | +4.1 [+1.0, +7.2] |
| Dense versus ordinary bootstrap | −0.011 [−0.013, −0.008] | −1.2 [−5.3, +2.9] |
| Masked versus anchored bootstrap | −0.002 [−0.003, −0.001] | +3.8 [+0.4, +7.1] |
| Dense versus anchored bootstrap | −0.010 [−0.013, −0.008] | −2.9 [−7.2, +1.4] |
| Masked versus margin | +0.004 [+0.002, +0.005] | −0.2 [−4.1, +3.6] |
| Dense versus margin | +0.004 [+0.002, +0.006] | −4.5 [−7.6, −1.4] |
| Masked versus ridge leverage | +0.016 [+0.013, +0.020] | +9.9 [−0.2, +20.0] |
| Dense versus ridge leverage | +0.024 [+0.021, +0.027] | +6.9 [+0.9, +12.9] |

The threshold target on each seed is the random accuracy at 40 labels plus half of that seed's rise from 40 to 200. A miss scores 201. A positive number means ε = 0.10 reaches the target at a smaller label count.

## Descriptive checkpoints

Accuracy at 40 labels matches across methods because the initial labeled set is shared. The differences below are equal-weight paired differences and are not multiplicity-adjusted.

| Labels | Masked minus random | Masked minus bootstrap | Dense minus random | Dense minus bootstrap |
| --- | --- | --- | --- | --- |
| 40 | 0 | 0 | 0 | 0 |
| 60 | +1.46 [+1.05, +1.87] | +0.46 [+0.03, +0.89] | +0.37 [−0.07, +0.82] | +0.09 [−0.16, +0.34] |
| 100 | +1.66 [+1.31, +2.02] | +0.37 [+0.10, +0.63] | +0.16 [−0.06, +0.38] | +0.15 [−0.10, +0.39] |
| 150 | +1.42 [+1.07, +1.76] | −0.02 [−0.23, +0.18] | +0.25 [+0.05, +0.45] | +0.16 [−0.05, +0.36] |
| 200 | +1.36 [+1.04, +1.69] | −0.12 [−0.36, +0.13] | +0.16 [−0.04, +0.35] | +0.05 [−0.13, +0.24] |

The masked lead over ordinary bootstrap is present at 60 and 100 labels and is gone at 150 and 200. The masked lead over random is still present at 200 labels.

## Interpretation

**Where ε = 0.10 wins.** On the primary family, it wins against random on both heads. The masked gain is the one with practical size: +1.48 points of AULC, with the interval from +1.20 to +1.75. Four dataset intervals exclude zero, all in that direction: CIFAR-10, SVHN, MNIST, and KMNIST. The dense gain is +0.22 points, interval +0.06 to +0.39. Fashion-MNIST is the only dataset whose dense interval excludes zero.

Against the secondary rules, ε = 0.10 wins against anchored bootstrap on the masked head and against ridge leverage on both heads.

**Where it ties.** The primary comparisons with ordinary bootstrap do not survive Holm. On KMNIST, the masked accuracy area is 0.849 for ε = 0.10 and 0.849 for ordinary bootstrap, against 0.797 for random. The dataset that contributes the largest share of the masked average over random does not separate ε = 0.10 from conventional QBC. STL-10, USPS, and Imagewoof have masked intervals against random that cover zero. Imagewoof's masked areas are 0.403 and 0.404.

**Where it loses.** Dense ε = 0.10 is behind margin by 0.14 points after the six-test Holm adjustment. Masked CIFAR-10 is behind margin by 0.78 points on its unadjusted dataset interval. Squared error moves the other way from accuracy against random, by about +0.02 on the area, on both heads. The same opposition appeared in the frozen two-dataset study.

**Practical size.** A gain of 1.5 accuracy points, averaged over the whole 40-to-200 path, is a real shift on CIFAR-10, SVHN, and Fashion-MNIST, and a large one on KMNIST. It is a small change on MNIST, where random is already at 0.965, and it is absent on Imagewoof. The corresponding label saving against random is about 10 labels on the masked head, on a path of 160 labels, under the prespecified half-rise target. The dense accuracy gain of 0.2 points is detectable because the representation-level errors are small. It is not a large change in the fraction correct, and the seven-dataset sensitivity does not keep it after Holm.

**Representations.** Every replicate finished. On masked KMNIST, CIFAR-10, SVHN, and MNIST, the four representation means sit together and above zero. On masked STL-10, Fashion-MNIST, and Imagenette, one representation is near zero or negative while others are near +2 or +3, so the dataset interval covers zero even though the point estimate is positive. Dense representation means change sign inside most datasets. The dense equal-weight effect is a small shift that is not shared by every representation.

**Committee stability.** The smoke test scored two committees at the frozen size on replicate 0, at 40 labels and ε = 0.10. A finite Spearman correlation did not change the size. Four values are below 0.95: SVHN masked 0.947 at 1,024 members, Fashion-MNIST masked 0.944 and dense 0.941, and MNIST dense 0.913 at 8,192 members. A correlation of 0.91 means the two acquisition rankings agree substantially and are not interchangeable, so the selected image can move. KMNIST, where the masked gain is largest, had correlations 0.981 and 0.966. The sub-0.95 values qualify the acquisition rule on those four cells. They were not used to retune the committee.

## What this does and does not establish

The nine-dataset mean says masked Quadratic-UNREAL at ε = 0.10 acquires a higher accuracy area than random labeling, after Holm across the four primary tests, and that this remains after dropping the two datasets with ImageNet photograph overlap. It does not say that the same rule beats ordinary bootstrap QBC. On the dataset with the largest gain over random, bootstrap matches it. Dense Quadratic-UNREAL is slightly ahead of random on the nine-dataset primary test and behind margin on the secondary test. The dense comparison with random is not confirmed by the seven-dataset sensitivity.
