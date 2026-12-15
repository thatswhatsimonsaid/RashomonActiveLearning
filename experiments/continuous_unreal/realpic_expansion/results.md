# REALPIC expansion results

The grid is 10 representations, 10 seeds, nine datasets, both heads, labels 40 through 500, and 14 acquisition rules: 25,200 trajectories. The analysis below is the protocol that was fixed before these accuracies were computed. The locked 40-to-200 analysis on the original four representations and five seeds is a different estimand and is not replaced.

A positive accuracy-area estimate means Quadratic-UNREAL at ε = 0.10 has the larger normalized area. Estimates below are percentage points. The overlap check compared the first 160 selected rows of every original rule on replicates 0–3 and seeds 0–4, both heads, against the locked files: 3,240 of 3,240 sequences matched.

## Confirmatory family

Holm adjustment is across these four tests.

| Head | Contrast | Estimate | 95% interval | Holm |
| --- | --- | --- | --- | --- |
| Masked | ε = 0.10 minus random | +1.42 | [1.24, 1.59] | 8.5e-18 |
| Dense | ε = 0.10 minus random | +0.20 | [0.15, 0.26] | 1.8e-8 |
| Masked | ε = 0.10 minus ordinary bootstrap | +0.09 | [0.06, 0.13] | 2.7e-6 |
| Dense | ε = 0.10 minus ordinary bootstrap | +0.08 | [0.05, 0.12] | 7.3e-5 |

All four intervals exclude zero on this 40-to-500, 10×10 family. On the locked 40-to-200 family, the two bootstrap contrasts did not survive their Holm adjustment. That earlier conclusion stands for that estimand.

The prespecified seven-dataset sensitivity, dropping Imagenette and Imagewoof, is reported separately. Masked minus random is +1.52 [1.31, 1.74], dense minus random is +0.24 [0.19, 0.29], masked minus ordinary bootstrap is +0.08 [0.05, 0.11], and dense minus ordinary bootstrap is +0.04 [0.01, 0.07]. The Holm values within those four tests all fall below 0.05. This sensitivity is not substituted for the nine-dataset family.

## Added rules

Holm adjustment is across these ten tests. Gaussian query-by-committee uses the covariance-matched Gaussian and vote entropy. Gaussian-head BALD uses the same Gaussian and a softmax of the quadratic scores at temperature 1. It is not a posterior from a Bayesian neural network. Rashomon-BALD uses the same softmax with the uniform ellipsoid measure.

| Head | ε = 0.10 minus | Estimate | 95% interval | Holm |
| --- | --- | --- | --- | --- |
| Masked | Gaussian QBC | +0.00 | [−0.02, +0.02] | 1 |
| Dense | Gaussian QBC | −0.00 | [−0.03, +0.03] | 1 |
| Masked | Gaussian-head BALD | +2.59 | [2.17, 3.01] | 1.6e-17 |
| Dense | Gaussian-head BALD | +0.51 | [0.43, 0.60] | 7.7e-14 |
| Masked | Rashomon-BALD | +2.59 | [2.17, 3.00] | 1.6e-17 |
| Dense | Rashomon-BALD | +0.51 | [0.43, 0.60] | 7.7e-14 |
| Masked | Continuous BREAL | −0.03 | [−0.06, +0.01] | 0.37 |
| Dense | Continuous BREAL | +0.02 | [−0.00, +0.05] | 0.37 |
| Masked | Core-set | +2.28 | [1.96, 2.60] | 6.6e-17 |
| Dense | Core-set | +0.80 | [0.69, 0.90] | 6.6e-17 |

Gaussian query-by-committee and continuous BREAL are not separated from ε = 0.10. Both BALD scores and core-set have smaller accuracy areas than ε = 0.10. The mean fraction of Gaussian committee members outside the ellipsoid is 0.441 on the masked head and 0.481 on the dense head. Those members were kept. Uniform and BREAL draws stay inside, up to numerical error on the dense head.

## Secondary baselines and the ε sweep

In their own family of six, ε = 0.10 exceeds anchored bootstrap by +0.09 masked and +0.06 dense, and exceeds leverage by +2.09 masked and +0.52 dense. Margin has the larger area: the contrasts are −0.20 [−0.27, −0.13] masked and −0.09 [−0.12, −0.06] dense. All six Holm values in that family fall below 0.05.

Every ε in {0.05, 0.10, 0.20, 0.50} exceeds random on both heads after a Holm adjustment within the head. ε = 0.10 was not replaced by another radius.

## Squared error, attainment, and runtime

Squared-error areas are outside both Holm families. Against random, ε = 0.10 has the larger squared error, by 0.025 masked and 0.013 dense. Against ordinary bootstrap, ε = 0.10 has the smaller squared error, by 0.001 masked and 0.006 dense.

Label-efficiency targets are fractions of the random trajectory's growth. Twenty-four of 1,800 seed-by-head pairs had a random trajectory that did not rise, and those pairs are excluded from the efficiency summary. A miss by label 500 is stored as 501. That value is a restricted-horizon convention, not an observed labeling requirement. At the 0.80 and 0.90 milestones, masked ε = 0.10, masked continuous BREAL, masked margin, and masked random attain the target on every included seed. Masked Gaussian-head BALD does not: its nonattainment rates are 0.198 at 0.80 and 0.325 at 0.90, and the censored means that use 501 are 220 and 290 labels. Dense ε = 0.10 has nonattainment 0.004 at 0.80 and 0.007 at 0.90. Dense margin has nonattainment 0.003 at 0.90. The full table is `data/label_efficiency.csv`.

Every acquisition job used 4 cores, 16 GB, and the medium partition. Median trajectory times, with the interquartile range, are 81 seconds (79–85) for masked ε = 0.10 at committee size 1,024, and 555 seconds (535–600) for dense ε = 0.10 at committee size 8,192. Dense Gaussian-head BALD takes 944 seconds (905–965) and dense Rashomon-BALD takes 995 seconds (955–1,018), at the same committee size of 8,192. Core-set, random, and margin draw no committee and finish in a few seconds. The full table is `data/expansion_runtime.csv`.
