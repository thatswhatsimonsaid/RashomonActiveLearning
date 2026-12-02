# Regression REAL — Stage 6: Practical Regression and BREAL

Stage 6 asks whether regression REAL is a practical label-efficient method on richer regression problems. It does not search for another finite design on which uniform Rashomon enumeration wins, and it does not relaunch the 25-dataset grid. Stages 2 through 5 stay as written, including every negative cell.

The practical answer on the prespecified pilot is that neither UNREAL nor normalized BREAL meets the advantage rule against randomized bootstrap ERM or against unweighted RF-QBC. The pilot is the whole practical experiment. No further configuration was launched after these risks were computed.

The run finished at 11:53 AM Pacific on December 2, 2026, in 98 seconds. The repository has no GitHub Actions workflows. Machine-readable results are in `experiments/study3_regression/stage6/output/stage6_summary.json`. The learning curves are `experiments/study3_regression/stage6/output/learning_curves.png`.

## 1. Consolidated exact-theory findings

### Objective and enumeration

PySORTD commit `d987ddfa` minimizes

`J(T) = SSE(T) + λ · SST · (number of leaves)`,

with `SST = Σ y² − (Σ y)² / n`. A leaf predicts the training mean of its rows. The Rashomon set is every returned tree with solver objective at most `(1 + ε)` times the optimal objective. `fit_result.score()` is not `J`: a split tree's score is `SSE / n`, and the constant model's score still charges the depth-0 leaf penalty.

`ignore_trivial_extensions` drops a leaf-leaf split whose two means differ by less than `1e-4`. That threshold is absolute. `is_complete_enumaration` follows the solver clock and can be true when `is_exhausted` is false, including when `max_num_trees` stops the set. An exact committee in this stage is one with `is_optimal`, `is_exhausted`, and no cap hit.

### Three bootstrap laws, and two different averages

The exact comparison is Design B, depth 2, `n = 8`, uniform `P = Q`, final tree chosen by lowest `J`, then fewer leaves, then structure order. Acquisition ties break to the smallest atom index.

Law 1, deterministic bootstrap, keeps one tie-broken optimal tree on each resample. At `λ = 1/20` its risk is `401,987,131/754,974,720 = 0.532451`. This is the Stage 4 bootstrap.

Law 2 draws one tree uniformly from the optimal structures on each resample. Its risk is `73,613,267/150,994,944 = 0.487521`. This is the number previously reported as 0.487521, and it equals Stage 4's `bootstrap_mixture_index`. The evaluated predictor is still the tie-broken refit of the chosen atom.

Law 3 scores the variance of the average of the optimal predictions on each resample. Within-draw disagreement is removed before the variance. Its risk is `1,300,944,011/2,642,411,520 = 0.492332`. Law 3 is not a point on the path from law 1 to law 2.

Passive risk is `84,724,752,871/158,544,691,200 = 0.534390`. UNREAL at `ε = 0` is `1,159,871,957/1,761,607,680 = 0.658417`. UNREAL at `ε = 1` is `171,309,889/330,301,440 = 0.518647`.

At `ε = 1` and `λ = 1/20`, UNREAL beats law 1 and passive. UNREAL loses to law 2 and to law 3. The same split holds at `λ ∈ {1/25, 1/20, 3/50}`: UNREAL at `ε = 1` beats law 1 and loses to law 2 and law 3. At `λ = 1/100` there is no joint advantage anywhere in the unit square. `ε = 0` is worse than every baseline at every penalty in the grid.

Averaging the predictions of trees tied for the final optimum is a different estimand. On that Stage 4 block, with acquisition still using the tie-broken tree, UNREAL's risk is `37,820,168,861/63,417,876,480` and the favorable set is the whole of `[0, 1]`. That dominance is a property of the evaluated predictor. It is not the primary comparison, and it is not the average of the risks of the individual tied trees.

### Epsilon, ties, and population robustness

The joint advantage over the interpolated law `Qα = (1−α) Q_law1 + α Q_law2` and over passive, at `λ = 1/20` and `ε = 1`, is six components. The set is not an interval. The longest initial segment on which every smaller randomization remains favorable ends at `4,503,881,723,280/59,510,434,247,537 ≈ 0.0757`. The supremum of the set is about `0.1024`, and the advantage is absent at law 2 (`α = 1`). Certified union length is about `0.088`. Gaps between components are unfavorable. The unit-square joint area at `λ = 1/20` is about `0.012`. It is `0` at `λ = 1/100`.

The Stage 4 advantage over law 1 begins at `ε = 131/201` when `λ = 1/20`. At `λ = 1/100` the corresponding ray begins at `ε = 49/27`, outside `[0, 1]`.

Optimal-tree ties are common. The acquisition-eligible tie probability at `λ = 1/20` is `10,765,429,171/17,138,581,504 ≈ 0.628`. Law 1 and law 2 disagree on about 36% of the population. On some states, randomizing the tie moves bootstrap onto UNREAL's query. On others, law 2 adopts UNREAL's bad query, or both bootstrap laws avoid a query UNREAL makes. No regime-support pattern is favorable against every law.

The Stage 5 noise pilot (`σ ∈ {0, 0.25, 0.75}`, `n ∈ {8, 20}`, 48 replications) does not estimate the exact risk `0.518647`. Structural ties survive `σ = 0.75`. On Design B, `n = 8`, every paired interval of UNREAL against law 2 contains 0. Intervals against law 1 and passive exclude 0. At `n = 20` the paired bootstrap intervals contain 0.

### What the exact results do not say

The positive exact statement is an advantage over deterministic tie-broken bootstrap, on one design, at large `ε` and small tie-randomization, for `λ` near `1/20`. The negative exact statement is the absence of that advantage against a bootstrap that keeps every optimal tree, either by a uniform draw or by scoring the variance of their average. Stage 2 and Stage 3 found no broader four-atom advantage. Stage 3's only prespecified cell with a strict advantage over both of its baselines inside `(0, 1]` is the cell Stage 4 and Stage 5 then took apart.

## 2. Normalized BREAL

Inside an `ε`-Rashomon set, with `SST > 0`,

`normalized_objective(T) = J(T) / SST`,

and the Gibbs weight is proportional to `exp(−β · normalized_objective(T))`. The acquisition score is the weighted predictive variance on the pool. Ties in that score break to the smallest pool index. Weights subtract the minimum objective before the exponential, clip the logit at `−700`, and fall back to the uniform distribution if the sum is not finite.

`β = 0` is the uniform distribution on the same committee. That is UNREAL. The historical regression QBC loss divides `J` by the sample size. Division by `n` and division by `SST` induce the same ranking only at `β = 0`. The tests check that the two scales differ when `SST ≠ n`, and that `β = 0` still reproduces the uniform weights.

When `SST = 0` every label is equal, every tree has `SSE = 0`, and the penalty term is zero, so `J = 0`. The ratio is undefined. The implementation returns uniform weights and records the degeneracy. The pilot had no such query.

Affine invariance is a statement about a fixed eligible set. If `y' = a y + b` with `a ≠ 0` and every tree's predictions transform by the same map, then `SSE` and `SST` both scale by `a²`, so `J / SST` is unchanged, the Gibbs weights are unchanged, and the variance argmax is unchanged because the variance scales by `a²`. The unit test checks that algebra, and a solver test checks it on a committee whose structure set is identical before and after `y → 3y + 7`.

The solver's absolute trivial-split threshold can change the eligible set. On a two-group sample whose means differ by `1e-5`, `ignore_trivial_extensions` returns only the constant tree. After scaling the labels by `1e5`, the split is kept. The test requires those structure sets to differ, and it does not compare queries on that pair. Invariance is claimed only when the eligible structures are unchanged.

`β ∈ {0, 1, 10, 50}` is a sensitivity grid. `ε ∈ {0.05, 0.2, 0.5, 1}` is the same kind of grid. Neither was chosen from held-out risk, and neither was revised after the pilot.

## 3. Prespecified experimental settings

Four synthetic DGPs use the mean from `generate_synthetic_regression`: a tree signal `1` when `X0 > 0` and `X1 > 0` and `−1` otherwise, blended with `0.5 X0 + 0.5 X1` by `α`, plus Gaussian noise of scale `φ`.

| DGP | Features | α | φ | What it is |
| --- | ---: | ---: | ---: | --- |
| piecewise | 2 | 0 | 0 | Realizable piecewise-constant mean |
| irrelevant | 6 | 0 | 0 | The same mean, four noise features |
| gaussian_noise | 2 | 0 | 0.5 | That mean plus continuous Gaussian noise |
| misspecified | 4 | 0.5 | 0.25 | Tree plus linear signal, two noise features |

Depth is 2 on every DGP. The piecewise signal is a depth-2 interaction, and depth 3 was set aside before any pilot risk was computed: a pre-pilot fit of a blended noisy sample at depth 3 and `ε = 1` returned on the order of `10⁴` to `10⁵` trees, and materializing a committee of that size on the pool costs seconds per query. The script's own feasibility probe, seed 1542, piecewise mean, no noise, is smaller than that pre-pilot case: depth 2 with 6 features returned 4 trees in 0.004 seconds and was exhausted; depth 3 with 4 features returned 651 trees in 0.067 seconds and was exhausted. The probe did not change the depth.

Shared design, fixed before the risks:

- Initial labeled sample 20, query budget 20, pool 100, test sample 400.
- 30 paired replications, seed 1542. Every method in a replication sees the same initial rows, the same pool, and the same test features.
- `λ = 0.01`, the historical practical penalty. This is also the exact-study penalty `1/100`, the one with no joint advantage in the unit square. It was not moved to `1/20` after the pilot.
- Three quantile cuts, at 0.25, 0.5, and 0.75, fit on the initial labeled features and the pool only, then frozen. Test features do not enter the cuts, and the cuts are not updated after a query. The solver sees those indicators with `n_thresholds = 1`.
- Rashomon cap 50,000 trees and an 8 second limit. Bootstrap resamples use a cap of 200 because they request `ε = 0`.
- Randomized bootstrap draws 20 resamples and, on each resample, draws one tree uniformly from the structures whose reconstructed `J` lies within absolute `1e-8` plus relative `1e-8` of the minimum. Deterministic bootstrap uses the Stage 4 order on that same tied set: fewest leaves, then structure text.
- Unweighted RF-QBC: 40 trees, `max_features="sqrt"`, variance across trees with no Gibbs weights.
- iGS uses the existing ridge score with penalty 0.01.
- The primary final predictor is one optimal tree under the same tie-break. Averaging the predictions of trees inside the tie band is a second risk, computed on the same labeled set for every method. It does not choose the next query.
- Excess risk is mean squared error against the noise-free mean `m(x)` on the test features. It is not error against a noisy label.
- A committee of size 0 is a failed acquisition and stops that curve. A committee of size 1 has variance 0; the query is then the smallest remaining pool index, and the query is counted as degenerate. Those curves stay in the sample.
- The advantage rule, written before the risks, requires both the terminal and the integrated paired 95% Student-t intervals to lie entirely below zero, on more than one DGP. An interval that contains zero is not equivalence. One DGP is not a practical advantage.

"Realizable" here means the population mean is a depth-2 tree on the raw features. The frozen three-cut grid does not contain the cut at 0 exactly, so the indicator class does not contain `m`. Every method shares that class. Terminal excess risk staying near 0.13 to 0.16 is consistent with approximation error in the cuts.

## 4. Practical learning curves

All 120 replications returned a complete curve for every method. Zero curves failed. The initial excess risk matches across methods inside each replication (maximum gap 0).

Mean excess risk at the initial sample (`n = 20`) and after 20 queries (`n = 40`). Brackets are Student-t 95% intervals for the mean. Integrated risk is the average of the 21 points from `n = 20` through `n = 40`.

| DGP | Method | Initial | Terminal | Integrated |
| --- | --- | ---: | ---: | ---: |
| piecewise | passive | 0.259 | 0.138 [0.113, 0.163] | 0.178 |
| piecewise | RF-QBC | 0.259 | 0.137 [0.111, 0.163] | 0.162 |
| piecewise | bootstrap, deterministic | 0.259 | 0.133 [0.107, 0.160] | 0.181 |
| piecewise | bootstrap, randomized | 0.259 | 0.136 [0.108, 0.163] | 0.161 |
| piecewise | iGS | 0.259 | 0.147 [0.114, 0.179] | 0.176 |
| piecewise | UNREAL `ε = 1` | 0.259 | 0.155 [0.111, 0.198] | 0.186 |
| piecewise | BREAL `ε = 1`, `β = 10` | 0.259 | 0.155 [0.111, 0.199] | 0.188 |
| piecewise | BREAL `ε = 1`, `β = 50` | 0.259 | 0.155 [0.109, 0.202] | 0.189 |
| irrelevant | passive | 0.487 | 0.215 [0.118, 0.313] | 0.316 |
| irrelevant | RF-QBC | 0.487 | 0.181 [0.124, 0.239] | 0.226 |
| irrelevant | bootstrap, deterministic | 0.487 | 0.152 [0.121, 0.184] | 0.235 |
| irrelevant | bootstrap, randomized | 0.487 | 0.154 [0.123, 0.184] | 0.213 |
| irrelevant | iGS | 0.487 | 0.161 [0.126, 0.196] | 0.298 |
| irrelevant | UNREAL `ε = 1` | 0.487 | 0.163 [0.125, 0.201] | 0.238 |
| irrelevant | BREAL `ε = 1`, `β = 10` | 0.487 | 0.164 [0.125, 0.203] | 0.242 |
| irrelevant | BREAL `ε = 1`, `β = 50` | 0.487 | 0.157 [0.120, 0.195] | 0.249 |
| gaussian_noise | passive | 0.388 | 0.192 [0.142, 0.241] | 0.254 |
| gaussian_noise | RF-QBC | 0.388 | 0.167 [0.131, 0.203] | 0.210 |
| gaussian_noise | bootstrap, deterministic | 0.388 | 0.159 [0.123, 0.195] | 0.202 |
| gaussian_noise | bootstrap, randomized | 0.388 | 0.172 [0.135, 0.210] | 0.207 |
| gaussian_noise | iGS | 0.388 | 0.186 [0.144, 0.227] | 0.215 |
| gaussian_noise | UNREAL `ε = 0.5` | 0.388 | 0.150 [0.114, 0.186] | 0.198 |
| gaussian_noise | UNREAL `ε = 1` | 0.388 | 0.176 [0.137, 0.215] | 0.215 |
| gaussian_noise | BREAL `ε = 1`, `β = 50` | 0.388 | 0.164 [0.118, 0.210] | 0.202 |
| misspecified | passive | 0.223 | 0.126 [0.109, 0.143] | 0.162 |
| misspecified | RF-QBC | 0.223 | 0.114 [0.102, 0.126] | 0.145 |
| misspecified | bootstrap, deterministic | 0.223 | 0.128 [0.101, 0.155] | 0.140 |
| misspecified | bootstrap, randomized | 0.223 | 0.123 [0.099, 0.148] | 0.144 |
| misspecified | iGS | 0.223 | 0.130 [0.105, 0.155] | 0.165 |
| misspecified | UNREAL `ε = 1` | 0.223 | 0.128 [0.108, 0.147] | 0.146 |
| misspecified | BREAL `ε = 1`, `β = 10` | 0.223 | 0.128 [0.107, 0.149] | 0.149 |
| misspecified | BREAL `ε = 1`, `β = 50` | 0.223 | 0.131 [0.106, 0.156] | 0.154 |

Small `ε` is the weak end of the grid. On the piecewise DGP the integrated risk of UNREAL at `ε = 0.05` is 0.199, against 0.161 for randomized bootstrap. On the irrelevant-feature DGP those integrated means are 0.307 and 0.213. Raising `ε` to 1 lowers the Rashomon curves and does not put them under the randomized bootstrap or the forest.

The figure shows the same pattern. Randomized bootstrap and RF-QBC drop fastest on the piecewise and irrelevant-feature panels. UNREAL at `ε = 0.2` stays high on those two panels. On the noisy and misspecified panels the curves sit on top of each other after the first few queries.

The secondary predictor, the average of tied optimal trees, was applied to every method's own labeled sets. At `n = 40` the paired difference between that average and the tie-broken tree has a 95% interval containing 0 for every reported method, on every DGP. On the piecewise DGP the terminal difference is 0. This pilot does not reproduce the Stage 4 dominance that came from averaging the final predictor on the eight-atom design.

## 5. Paired comparisons

Differences are focal minus baseline, so a negative number is a lower excess risk for UNREAL or BREAL. Intervals are paired Student-t 95% intervals on the 30 replications. Every comparison below has `n = 30`.

### Against randomized bootstrap and RF-QBC

| DGP | Focal | Baseline | Terminal | Integrated |
| --- | --- | --- | --- | --- |
| piecewise | UNREAL `ε = 1` | randomized bootstrap | +0.019 [−0.014, +0.052] | +0.026 [−0.006, +0.057] |
| piecewise | UNREAL `ε = 1` | RF-QBC | +0.018 [−0.015, +0.051] | +0.025 [−0.007, +0.056] |
| piecewise | BREAL `ε = 1`, `β = 10` | randomized bootstrap | +0.019 [−0.014, +0.053] | +0.027 [−0.005, +0.058] |
| piecewise | BREAL `ε = 1`, `β = 50` | randomized bootstrap | +0.020 [−0.015, +0.055] | +0.028 [−0.005, +0.060] |
| irrelevant | UNREAL `ε = 1` | randomized bootstrap | +0.009 [−0.011, +0.029] | +0.025 [−0.008, +0.058] |
| irrelevant | UNREAL `ε = 1` | RF-QBC | −0.018 [−0.044, +0.007] | +0.011 [−0.021, +0.044] |
| irrelevant | BREAL `ε = 1`, `β = 50` | randomized bootstrap | +0.003 [−0.010, +0.017] | +0.037 [−0.003, +0.076] |
| gaussian_noise | UNREAL `ε = 0.5` | randomized bootstrap | −0.022 [−0.039, −0.005] | −0.010 [−0.030, +0.011] |
| gaussian_noise | UNREAL `ε = 0.5` | RF-QBC | −0.017 [−0.029, −0.005] | −0.012 [−0.034, +0.009] |
| gaussian_noise | UNREAL `ε = 1` | randomized bootstrap | +0.003 [−0.025, +0.032] | +0.008 [−0.008, +0.025] |
| gaussian_noise | BREAL `ε = 1`, `β = 50` | randomized bootstrap | −0.008 [−0.036, +0.020] | −0.005 [−0.033, +0.022] |
| misspecified | UNREAL `ε = 1` | randomized bootstrap | +0.005 [−0.020, +0.029] | +0.003 [−0.011, +0.016] |
| misspecified | UNREAL `ε = 1` | RF-QBC | +0.014 [−0.002, +0.029] | +0.001 [−0.010, +0.012] |
| misspecified | BREAL `ε = 1`, `β = 50` | randomized bootstrap | +0.008 [−0.016, +0.031] | +0.010 [−0.008, +0.029] |

The full grid is in the summary JSON. Two readings are forced by the advantage rule.

First, no method puts both the terminal interval and the integrated interval entirely below zero on more than one DGP. The advantage list produced by that rule is empty. There is no practical label-efficiency advantage for UNREAL or for normalized BREAL over randomized bootstrap ERM or over unweighted RF-QBC on this pilot.

Second, one cell does separate at the terminal budget only. On the Gaussian-noise DGP, UNREAL at `ε = 0.5` has terminal difference −0.022 [−0.039, −0.005] against randomized bootstrap and −0.017 [−0.029, −0.005] against RF-QBC. Both integrated intervals contain 0. The terminal interval against deterministic bootstrap also contains 0. BREAL at the same `ε` with `β = 1` tracks UNREAL. BREAL with `β = 10` loses the terminal separation: its intervals against both baselines contain 0, and its terminal difference against UNREAL is +0.009 [+0.001, +0.017]. One DGP, one budget, and a Gibbs weight that removes the separation, is not the advantage rule.

Where an interval contains 0, the pilot does not establish a difference and does not establish equivalence.

### BREAL against UNREAL

Across the grid, the paired intervals of BREAL minus UNREAL at the same `ε` contain 0, with two exceptions, both in the direction of higher risk for BREAL:

- Gaussian noise, `ε = 0.05`, `β = 50`, terminal +0.0038 [+0.0004, +0.0072].
- Gaussian noise, `ε = 0.5`, `β = 10`, terminal +0.0088 [+0.0005, +0.0171].

No BREAL setting has an interval against UNREAL that lies entirely below zero. On this pilot, Gibbs reweighting does not improve the uniform committee.

### Where the curves do separate from passive learning

On the irrelevant-feature DGP, UNREAL at `ε ∈ {0.5, 1}` and the BREAL settings at those epsilons have integrated-risk intervals against passive learning that lie entirely below zero. The terminal intervals against passive learning contain 0. The same integrated separation from passive learning appears for several larger-`ε` settings on the Gaussian-noise DGP. Beating uniform random querying, on the integrated curve, on some DGPs, is a weaker statement than beating randomized bootstrap or a forest. The advantage rule does not treat it as a practical win, and the terminal intervals do not support it on their own.

Small `ε` separates in the other direction. On the piecewise and irrelevant-feature DGPs, UNREAL and BREAL at `ε ∈ {0.05, 0.2}` have integrated-risk intervals against randomized bootstrap and against RF-QBC that lie entirely above zero. Those committees are a worse acquisition than either baseline over the whole curve.

## 6. Computational feasibility

Every acquisition fit was exact: `is_optimal`, `is_exhausted`, and below the tree cap. That is 0 inexact fits out of 134,400 acquisition fits, and 0 failed replications. Randomized bootstrap is an exact enumeration of each resample's optimal set, followed by a genuine uniform draw among the tied structures. The committee itself is a Monte Carlo of 20 resamples, so the acquisition score is a Monte Carlo estimate. It is not the full multinomial law from Stage 5, and it is not an incomplete enumeration.

| Quantity | piecewise | irrelevant | gaussian_noise | misspecified |
| --- | ---: | ---: | ---: | ---: |
| Bootstrap tie rate, deterministic path | 0.63 | 0.74 | 0.13 | 0.27 |
| Bootstrap tie rate, randomized path | 0.65 | 0.75 | 0.13 | 0.27 |
| Mean UNREAL `ε = 1` committee size | 9.5 | 28 | 65 | 120 |
| Unique pool signatures at that size | 7.5 | 26 | 58 | 115 |
| Mean UNREAL `ε = 0.05` committee size | 2.1 | 2.2 | 4.6 | 2.0 |
| Queries with committee size 1, `ε = 0.05` | 0.24 | 0.33 | 0.30 | 0.64 |
| Mean seconds per replication, randomized bootstrap | 0.28 | 0.46 | 0.27 | 0.35 |
| Mean seconds per replication, UNREAL `ε = 1` | 0.05 | 0.12 | 0.18 | 0.36 |
| Mean seconds per replication, BREAL `ε = 1`, `β = 50` | 0.05 | 0.50 | 0.18 | 0.49 |

Label efficiency and compute tell different stories. The Rashomon fits are cheap at depth 2 with these frozen cuts: the whole 21-method, 4-DGP, 30-replication pilot finished in 98 seconds on four workers. The expensive Rashomon path is a large `ε = 1` committee on the irrelevant-feature and misspecified DGPs, where `β = 50` also walks a larger set because its queries keep more trees alive. Bootstrap's cost is the 20 optimal fits per query, not enumeration failure. None of that compute buys a label-efficiency advantage under the prespecified rule.

`SST = 0` did not occur. Predictor fits that returned more than one optimal tree are common on the noiseless DGPs (about half of predictor fits on the piecewise DGP, about two thirds on the irrelevant-feature DGP) and uncommon once the labels are noisy (about 0.05 on the Gaussian-noise DGP).

## 7. Why BREAL does not help, and where the committees fail

The mechanism records are taken on the initial labeled sample, before any method has diverged, and the one-step check refits the optimal tree after that one query.

High `β` does what the Gibbs weight is designed to do. On the misspecified DGP at `ε = 1`, the initial committee has mean size 106 and mean signature count 100. At `β = 0` the effective size is 106, the weight on the optimal tie is 0.027, and the weight on the worse half of the normalized objectives is 0.49. At `β = 50` the effective size is 15, the optimal-tie weight is 0.34, the worse-half weight is 0.045, and the maximum weight is 0.30. The variance ranking's Spearman correlation with UNREAL falls to 0.57, and the first query changes in 77% of replications. The same concentration appears on the other DGPs whenever `ε` is large enough for the committee to contain poor trees. Signatures stay close to the tree count, so the committee is mostly distinct predictions. The weight is not being spent on duplicate copies of one prediction.

That concentration does not improve the next tree. Every one-step paired interval of BREAL minus UNREAL contains 0. On the misspecified `ε = 1`, `β = 50` cell the one-step point estimate is +0.026 (BREAL higher risk) with interval [−0.007, +0.058]. Changing the query is real. A better post-query ERM update is not supported.

The two full-curve intervals that exclude 0 between BREAL and UNREAL both say BREAL is worse. The hypothesis that survived is the negative one: at `β = 50` the weight suppresses alternatives the uniform committee was using, and the learning curve does not improve. The hypothesis that BREAL helps by downweighting redundant structures has nothing to attach to, because those structures are not redundant on the pool. The hypothesis that it helps by downweighting poor near-optima describes the weights and does not describe the risk.

Small `ε` fails for a different reason. At `ε = 0.05` the mean committee has about two trees, and between a quarter and two thirds of queries have a single tree. A single tree has variance 0, so the rule queries the smallest remaining index. That is a recorded degenerate query, not a dropped run. A committee with no disagreement has no QBC signal, and the fallback is a fixed corner of the pool. Those are the settings whose integrated risk sits above randomized bootstrap and RF-QBC.

## 8. Recommended scope for a regression REAL manuscript

A manuscript can carry three statements, each with its design attached.

1. On Design B, depth 2, `n = 8`, `λ = 1/20`, uniform `P = Q`, uniform Rashomon enumeration at large `ε` beats deterministic tie-broken bootstrap on a non-monotone subset of `(ε, α)` whose longest favorable prefix ends near `α = 0.076`. It does not beat a bootstrap that keeps every optimal tree.

2. That positive statement is sensitive to `ε`, to `λ`, and to the within-resample tie convention. `ε = 0` is unfavorable. `λ = 1/100` has no joint advantage in the unit square. Averaging final predictions is a different estimand from averaging the risks of the tied trees, and from the primary tie-broken retrainer.

3. On the four synthetic DGPs in this pilot, with frozen quantile cuts, depth 2, `λ = 0.01`, and the prespecified grids of `ε` and `β`, normalized BREAL and UNREAL do not improve label efficiency over randomized bootstrap ERM or unweighted RF-QBC under the advantage rule above. Gibbs concentration changes queries and does not improve the subsequent optimal tree. Small Rashomon sets often have no disagreement to score.

The manuscript should not claim a general label-efficiency method, and it should not describe the Stage 4 cell as evidence against randomized bootstrap. The practical next measurement, if one is wanted, is a different model class or a different penalty, chosen before looking at its risks. This stage does not start that measurement. The 25-dataset grid stays unlaunched.
