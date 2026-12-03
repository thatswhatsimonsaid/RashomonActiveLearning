# Regression REAL — Stage 7: Confirmation, structural complexity, and a real-data bridge

This stage answers two questions with the acquisition rules already in the repository. It does not repeat the finite noiseless population calculations, and it does not introduce an acquisition function. Every query is one of the Stage 6 queries: uniform sampling, unweighted RF-QBC, randomized global bootstrap ERM, iGS, uniform UNREAL, or normalized BREAL.

Three blocks are kept separate. The confirmation is an independent sample of the Stage 6 Gaussian-noise cell. The complexity block is a new prespecified depth-3 signal. The bridge is test error on four historical tables chosen by size and a timing cap. None of these samples was pooled with Stage 6, and epsilon and beta were not moved after the risks were seen.

The short answers are:

1. The Stage 6 terminal separation of UNREAL at `ε = 0.5` from randomized bootstrap and from RF-QBC does not reappear in 100 independent replications. The integrated intervals, which already contained zero in Stage 6, contain zero again.
2. A depth-3 learner on a depth-3 piecewise signal does raise Rashomon multiplicity, and on two of the four noise levels it improves UNREAL’s gap against randomized bootstrap. The same depth-3 learner has higher excess risk than the depth-2 learner for every method. On the four real tables, at depth 3, neither UNREAL nor normalized BREAL separates from randomized bootstrap or from RF-QBC on both the terminal and the integrated curve. Deeper trees and real responses do not, by themselves, produce the practical advantage that Stage 6 did not find.

## Shared predictor and objective

The objective and the final predictor are the Stage 6 ones. With `SST = Σ y² − (Σ y)² / n`,

`J(T) = SSE(T) + λ · SST · (number of leaves)`,

`λ = 0.01`. UNREAL puts equal weight on the returned trees with `J(T) ≤ (1 + ε) J(T*)`. Normalized BREAL uses `w_T ∝ exp(−β J(T) / SST)` when `SST > 0`. The query maximizes weighted predictive variance. Ties break to the smallest index. The evaluated predictor is one tree: lowest `J`, then fewer leaves, then structure text. Thresholds are the 0.25, 0.5, and 0.75 quantiles of the initial labeled features and the pool, then frozen. Test rows do not enter the cuts.

A fit is exact only when the solver reports an optimal solution, reports the set exhausted, and did not hit the tree cap of 50,000. The solver time limit is 8 seconds. Incomplete fits are kept and counted. An interval that contains zero is inconclusive. It is not evidence that the methods match.

## A. Independent confirmation of the Gaussian-noise cell

The data-generating process is the Stage 6 Gaussian cell, used by identity: two standard normal features, `α = 0`, `φ = 0.5`, depth-2 learner, 20 initial labels, pool 100, 20 queries, test 400, seed stream `SeedSequence([71542, 0, rep, 0])` for `rep = 0, …, 99`. The Stage 6 stream was `SeedSequence([1542, 2, rep, 0])` for 30 replications. The two streams do not share a seed. The primary method is UNREAL at `ε = 0.5`. The comparators are randomized bootstrap ERM, unweighted RF-QBC, passive learning, and iGS.

A feasibility replication took 0.8 seconds. The 100-replication run was therefore left at the prespecified size. All 100 replications finished every method. Acquisition fits were exact. Initial excess risk matches across methods at 0.437. The mean UNREAL committee has 21.4 trees and 19.2 distinct predictions on the pool, so the committee is not a stack of copies. No query had a one-tree committee. Randomized bootstrap ties on 12.9% of resamples. Solver time is about 0.07 seconds per UNREAL replication and 0.25 seconds per bootstrap replication.

The confirmation rule was stated before these risks existed. The Stage 6 terminal separation is replicated for a baseline only when the new paired interval at 40 labels lies entirely below zero. The Stage 6 integrated non-separation is replicated when the integrated interval contains zero. The samples are not pooled.

| Method | Terminal excess risk | Integrated excess risk |
| --- | ---: | ---: |
| Passive | 0.204 [0.182, 0.226] | 0.290 [0.260, 0.321] |
| RF-QBC | 0.203 [0.183, 0.224] | 0.247 [0.225, 0.270] |
| Randomized bootstrap | 0.194 [0.177, 0.211] | 0.242 [0.220, 0.264] |
| iGS | 0.212 [0.189, 0.236] | 0.264 [0.237, 0.291] |
| UNREAL `ε = 0.5` | 0.194 [0.174, 0.213] | 0.248 [0.223, 0.272] |

Paired differences are UNREAL minus the baseline. Negative favors UNREAL.

| Baseline | Terminal | Integrated |
| --- | ---: | ---: |
| Randomized bootstrap | −0.0002 [−0.0120, 0.0116] | +0.0054 [−0.0047, 0.0155] |
| RF-QBC | −0.0096 [−0.0206, 0.0013] | +0.0003 [−0.0099, 0.0106] |
| Passive | −0.0101 [−0.0258, 0.0055] | −0.0427 [−0.0621, −0.0233] |
| iGS | −0.0185 [−0.0315, −0.0055] | −0.0160 [−0.0299, −0.0020] |

![Gaussian-noise confirmation](experiments/study3_regression/stage7/output/confirmation_curves.png)

Stage 6, on its own 30 replications, had reported a terminal difference of −0.022 [−0.039, −0.006] against randomized bootstrap and −0.017 [−0.029, −0.005] against RF-QBC, with both integrated intervals containing zero. In the new sample the terminal intervals against those two baselines contain zero, and the integrated intervals contain zero. The terminal separation is not replicated. The integrated non-separation is. UNREAL’s integrated curve is below passive learning, and both of its intervals against iGS lie below zero. Those two comparisons were not the Stage 6 separation under test.

The curves sit together after the first few labels. At 40 labels the UNREAL and randomized-bootstrap means differ in the fourth decimal. A larger sample did not sharpen the Stage 6 terminal gap. It moved the point estimate to zero.

## B. A depth-3 piecewise signal

### Terminology

The mean uses the first three coordinates. The eight orthants of the coordinatewise sign patterns take the eight values 0, 1, 2, 3, 4, 5, 6, 7. Features 4 and 5 are irrelevant standard normals. Noise levels are `φ ∈ {0, 0.25, 0.5, 1}`.

**Unrestricted-tree representable.** An axis-aligned regression tree of depth 3, with splits at 0, equals this mean. A tree of depth at most 2 has at most four leaves, and the mean takes eight values on sets of positive probability, so no depth-2 tree equals it.

**Threshold-realizable.** The learner does not split at 0. It splits at the frozen sample quantiles. The mean is threshold-realizable at depth 3 only if those quantiles include the cut at 0 on each signal feature. In this experiment the smallest absolute signal cut, averaged over replications, is between 0.031 and 0.050. No replication had a cut exactly at 0. The finite-sample indicator class does not contain the mean, at either learner depth. The population three-quantile grid of a standard normal does contain 0, as its median. The samples do not.

An oracle diagnostic fits the same penalized objective to the noise-free mean on the initial 120 rows and scores it on the test features. It is not an acquisition method. Its excess risk is about 0.88 to 1.10 at both depths. The depth-3 oracle is not lower than the depth-2 oracle. With `λ = 0.01` and sample quantiles that miss 0, the extra depth does not buy a better penalized approximation on these 120 rows.

### Design

Thirty paired replications, seed `71543`. Each replication is drawn once and scored with a depth-2 learner and a depth-3 learner. Methods are the confirmation set, still with UNREAL at `ε = 0.5` as the primary Rashomon rule. A probe replication at `φ = 0` took 1.1 seconds at depth 2 and 29 seconds at depth 3, so the prespecified 30 replications were kept. The depth-3 replications that followed were slower than that probe, about 77 seconds on average, because some committees were much larger. All 240 replications returned. No method curve failed.

The prespecified multiplicity contrast, on a fixed noise level, is

`(UNREAL − randomized bootstrap at depth 3) − (UNREAL − randomized bootstrap at depth 2)`.

A negative value means the depth-3 learner improved UNREAL’s gap against randomized bootstrap. The contrast uses the same draws at both depths.

### Excess risk

Terminal and integrated means, with paired UNREAL minus randomized bootstrap. A negative difference favors UNREAL.

| φ | Depth | UNREAL terminal | Bootstrap terminal | Difference | UNREAL integrated | Difference |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2 | 1.158 [0.929, 1.388] | 1.177 [0.949, 1.404] | −0.018 [−0.114, 0.078] | 1.355 [1.079, 1.631] | −0.049 [−0.170, 0.072] |
| 0 | 3 | 1.375 [1.049, 1.702] | 1.505 [1.161, 1.849] | −0.130 [−0.337, 0.078] | 1.862 [1.516, 2.209] | −0.086 [−0.260, 0.089] |
| 0.25 | 2 | 1.241 [1.028, 1.455] | 1.183 [0.931, 1.435] | +0.058 [−0.137, 0.254] | 1.480 [1.248, 1.713] | +0.029 [−0.098, 0.157] |
| 0.25 | 3 | 1.310 [1.069, 1.551] | 1.623 [1.199, 2.047] | −0.313 [−0.619, −0.007] | 1.840 [1.540, 2.139] | −0.156 [−0.314, 0.002] |
| 0.5 | 2 | 1.176 [0.887, 1.465] | 1.074 [0.826, 1.323] | +0.101 [−0.022, 0.224] | 1.338 [1.063, 1.612] | +0.012 [−0.084, 0.108] |
| 0.5 | 3 | 1.443 [1.117, 1.769] | 1.406 [1.084, 1.729] | +0.037 [−0.188, 0.261] | 1.773 [1.398, 2.148] | −0.171 [−0.335, −0.007] |
| 1 | 2 | 1.602 [1.330, 1.873] | 1.459 [1.218, 1.700] | +0.143 [−0.073, 0.358] | 1.890 [1.624, 2.156] | +0.073 [−0.064, 0.209] |
| 1 | 3 | 1.868 [1.606, 2.130] | 2.096 [1.820, 2.371] | −0.228 [−0.510, 0.054] | 2.446 [2.151, 2.740] | −0.257 [−0.511, −0.004] |

At depth 2, every paired interval against randomized bootstrap contains zero. Several point estimates favor the bootstrap. At depth 3, one terminal interval lies entirely below zero (`φ = 0.25`) and two integrated intervals do (`φ = 0.5` and `φ = 1`). No noise level has both the terminal and the integrated interval entirely below zero. Passive learning and iGS are higher than UNREAL on several depth-3 integrated curves. Against RF-QBC, both depth-3 budgets lie below zero at `φ = 0`, `φ = 0.25`, and `φ = 1`. At `φ = 0.5` only the integrated interval does.

The depth interaction:

| φ | Terminal interaction | Integrated interaction |
| ---: | ---: | ---: |
| 0 | −0.111 [−0.279, 0.056] | −0.036 [−0.228, 0.156] |
| 0.25 | −0.371 [−0.693, −0.050] | −0.186 [−0.351, −0.020] |
| 0.5 | −0.065 [−0.348, 0.218] | −0.183 [−0.395, 0.029] |
| 1 | −0.371 [−0.666, −0.075] | −0.330 [−0.575, −0.085] |

At `φ = 0.25` and `φ = 1`, both intervals lie below zero: the move from a depth-2 learner to a depth-3 learner improved UNREAL’s gap against randomized bootstrap. At `φ = 0` and `φ = 0.5` the intervals contain zero. The noiseless cell is one of the two that do not separate. The improvement is not a monotone function of the noise, and it is not present at every prespecified noise level.

Absolute excess risk goes up when the learner depth goes from 2 to 3, for UNREAL and for every baseline. The initial excess risk, before any query, is already higher at depth 3 (about 3.0 to 4.0, against about 2.1 to 3.0 at depth 2), and it matches across methods within a depth. The relative gain is a comparison among depth-3 predictors that are themselves worse than the depth-2 predictors. It is not evidence that the depth-3 class is the better estimator at this sample size and penalty.

![Depth-2 and depth-3 learning curves](experiments/study3_regression/stage7/output/complexity_curves.png)

### Multiplicity and enumeration

| φ | Depth | Mean committee | Mean signatures | Zero-disagreement | Inexact acquisition fits | Solver seconds per replication |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2 | 53 | 50 | 0.035 | 0 | 0.16 |
| 0 | 3 | 23,000 | 15,100 | 0.007 | 0.23 | 55 |
| 0.25 | 2 | 59 | 55 | 0.035 | 0 | 0.18 |
| 0.25 | 3 | 26,500 | 18,100 | 0 | 0.33 | 68 |
| 0.5 | 2 | 62 | 58 | 0.020 | 0 | 0.19 |
| 0.5 | 3 | 30,900 | 21,400 | 0 | 0.43 | 79 |
| 1 | 2 | 157 | 149 | 0 | 0 | 0.43 |
| 1 | 3 | 30,700 | 24,500 | 0 | 0.42 | 80 |

Depth 2 committees are exact. Signatures stay close to the tree count, and one-tree queries are rare. Depth 3 committees are three orders of magnitude larger, still mostly distinct predictions, and almost never a single tree. Between 23% and 43% of those acquisition fits are not exact: the solver hit the cap or the time limit. The initial `ε = 1` committee is exact in only 33%, 30%, 17%, and 3% of replications across the four noise levels, with mean sizes from about 40,000 to 49,000. Randomized bootstrap at depth 3 is exact on about 98% of draws and ties on 85% to 89% of them. Its solver time is about 1.3 to 1.7 seconds per replication, against about a minute for UNREAL.

Greater structural multiplicity is present at depth 3, and it is not an artifact of duplicate predictions. Part of it is a truncated enumeration. The relative improvement against bootstrap is real on two noise levels and absent, as a separation, on the other two. It arrives together with a worse predictor class and with a large fraction of inexact Rashomon fits.

## C. Real-data bridge

### Which tables, and why

The candidates are the 16 non-synthetic Study 0 regression tables. Synthetic files were excluded before any file was opened. A table is eligible when it has at least 80 rows and at most 12 columns after the historical encoding. Identical covariate matrices count once. The slump file stores three responses on one design, and the energy file stores two. The alphabetically first response is kept. The response values are not used, and Study 0’s errors are not used.

A table is then kept only if one depth-3 UNREAL query at `ε = 0.5` returns a point within 20 seconds. Randomized bootstrap is included when one acquisition, 20 draws, returns within 40 seconds.

| Table | Rows | Columns | Eligible | Why it is in or out |
| --- | ---: | ---: | --- | --- |
| concrete-cs | 103 | 7 | yes | Smallest distinct design. Kept. |
| concrete-flow | 103 | 7 | duplicate | Same covariates as concrete-cs. |
| concrete-slump | 103 | 7 | duplicate | Same covariates as concrete-cs. |
| airquality | 111 | 16 | no | Above the column cap. |
| servo | 167 | 15 | no | Above the column cap. |
| yacht | 308 | 35 | no | Above the column cap. |
| autompg | 392 | 9 | yes | Kept. |
| real-estate | 414 | 18 | no | Above the column cap. |
| no2 | 500 | 7 | yes | Kept. Different covariates from pm10. |
| pm10 | 500 | 7 | yes | Kept. |
| cps | 534 | 16 | no | Above the column cap. |
| sync | 557 | 12 | yes | Next in line. Not in the four. |
| optical | 640 | 29 | no | Above the column cap. |
| enb-cool | 768 | 27 | no | Above the column cap. |
| enb-heat | 768 | 27 | duplicate | Same covariates as enb-cool, and above the cap. |
| concrete | 1030 | 8 | yes | Larger than the four that were kept. |

All four selected tables passed the query cap, and bootstrap passed on all four. One full Auto MPG replication in the probe took 364 seconds and finished every method. The prespecified 20 paired splits were kept. Depth is 3. The budget is 20 additional labels. The test share is 20%. The pool is at most 100 rows drawn from the remainder. Primary epsilon is 0.5. The historical multiplier `ε = 1` is the second explicit value, not a value chosen after the errors. Normalized BREAL uses `β = 1` at both epsilons. The metric is test mean squared error against the observed response, and the square root of that error. There is no noise-free mean on these tables, so this is not excess risk. Errors are not averaged across tables, because the responses are on different scales.

### What returned

| Table | Launched | Returned with a full curve | Absent from the intervals |
| --- | ---: | ---: | --- |
| concrete-cs | 20 | 20 | none |
| autompg | 20 | 18 | Replication 5 stopped on the first predictor fit with `AttributeError: 'KThresholdBinarizer' object has no attribute '_validate_data'`. Replication 19 was still inside a depth-3 bootstrap fit when that phase had already run for more than an hour, past 8 seconds times the 400 scheduled draws, and the process was stopped. |
| no2 | 20 | 20 | none |
| pm10 | 20 | 18 | Replications 14 and 19 were stopped for the same bootstrap overrun. |

The three stopped replications are not in the intervals. They are not coded as successes or as failures of a finished curve. The Auto MPG attribute error is a finished failure and is counted in the incomplete-curve total. Predictor fits that did finish were exact: the optimal-tree refit at `ε = 0` did not hit the cap. Acquisition fits are a different matter.

### Enumeration

Initial committees, before any query:

| Table | `ε = 0.5` mean size | Exact fraction | `ε = 1` mean size | Exact fraction |
| --- | ---: | ---: | ---: | ---: |
| concrete-cs | 33,000 | 0.70 | 50,100 | 0.00 |
| autompg | 36,400 | 0.47 | 47,400 | 0.00 |
| no2 | 32,200 | 0.60 | 49,100 | 0.05 |
| pm10 | 25,500 | 0.67 | 47,600 | 0.06 |

Along the UNREAL path, the fraction of inexact acquisition fits and the mean solver seconds per returned replication are:

| Table | `ε = 0.5` inexact | Seconds | `ε = 1` inexact | Seconds | Bootstrap inexact draws | Bootstrap tie rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| concrete-cs | 0.36 | 66 | 1.00 | 114 | 0.043 | 0.95 |
| autompg | 0.67 | 100 | 1.00 | 124 | 0.016 | 0.92 |
| no2 | 0.46 | 90 | 0.98 | 138 | 0.023 | 0.91 |
| pm10 | 0.46 | 92 | 0.99 | 144 | 0.035 | 0.92 |

`ε = 1` is a capped committee on essentially every query. `ε = 0.5` is exact on between one third and two thirds of queries. Signatures remain a large fraction of the tree count, and no Rashomon query had a one-tree committee. Normalized BREAL at `β = 1` has almost the same effective size as UNREAL, because `β = 1` barely concentrates these committees. On pm10 the `ε = 1` BREAL and UNREAL paths produced the same test error on every returned replication. The paired difference is 0. Randomized bootstrap remains cheap relative to materializing the capped Rashomon set, about 2 to 3 solver seconds per replication, with a high rate of optimal-tree ties.

### Test error

Terminal test MSE, returned replications only.

| Method | concrete-cs (n=20) | autompg (n=18) | no2 (n=20) | pm10 (n=18) |
| --- | ---: | ---: | ---: | ---: |
| Passive | 31.2 [21.7, 40.7] | 22.0 [19.1, 24.9] | 0.662 [0.577, 0.748] | 1.266 [1.152, 1.380] |
| RF-QBC | 27.0 [21.3, 32.8] | 20.6 [17.4, 23.8] | 0.557 [0.478, 0.636] | 1.033 [0.937, 1.128] |
| iGS | 30.1 [25.0, 35.1] | 23.3 [19.7, 26.9] | 0.607 [0.534, 0.681] | 1.062 [0.944, 1.180] |
| UNREAL `ε = 0.5` | 22.6 [20.0, 25.2] | 18.7 [16.3, 21.0] | 0.560 [0.502, 0.618] | 1.017 [0.925, 1.108] |
| BREAL `ε = 0.5`, `β = 1` | 23.3 [20.5, 26.0] | 18.7 [16.4, 21.0] | 0.541 [0.499, 0.582] | 1.000 [0.906, 1.094] |
| UNREAL `ε = 1` | 24.7 [20.0, 29.4] | 19.4 [16.7, 22.1] | 0.539 [0.493, 0.586] | 1.040 [0.924, 1.156] |
| BREAL `ε = 1`, `β = 1` | 24.3 [19.7, 29.0] | 18.9 [16.3, 21.5] | 0.534 [0.486, 0.582] | 1.040 [0.924, 1.156] |
| Randomized bootstrap | 26.1 [20.8, 31.3] | 19.8 [17.0, 22.6] | 0.556 [0.501, 0.610] | 1.029 [0.964, 1.094] |

Paired terminal MSE, method minus randomized bootstrap. Negative favors the row method.

| Method | concrete-cs | autompg | no2 | pm10 |
| --- | ---: | ---: | ---: | ---: |
| UNREAL `ε = 0.5` | −3.44 [−8.84, 1.95] | −1.13 [−3.49, 1.22] | +0.004 [−0.063, 0.072] | −0.012 [−0.114, 0.089] |
| BREAL `ε = 0.5` | −2.76 [−8.39, 2.87] | −1.11 [−3.47, 1.25] | −0.015 [−0.073, 0.044] | −0.029 [−0.128, 0.071] |
| UNREAL `ε = 1` | −1.33 [−5.46, 2.79] | −0.43 [−2.74, 1.88] | −0.016 [−0.087, 0.055] | +0.011 [−0.118, 0.141] |
| BREAL `ε = 1` | −1.71 [−5.36, 1.94] | −0.90 [−3.03, 1.22] | −0.022 [−0.093, 0.049] | +0.011 [−0.118, 0.141] |

Every one of those intervals contains zero. The same is true of the integrated differences against randomized bootstrap, and of the terminal and integrated differences against RF-QBC. No Rashomon rule separates from either of those two baselines on either budget, on any of the four tables.

Against passive learning, UNREAL at `ε = 0.5` has both the terminal and the integrated interval below zero on autompg, no2, and pm10. On concrete-cs the integrated interval is below zero and the terminal interval contains zero. The same pattern holds for BREAL at `ε = 0.5`. Against iGS, both budgets lie below zero for UNREAL at `ε = 0.5` on concrete-cs and autompg. On no2 only the integrated interval does. On pm10 both contain zero.

BREAL at `β = 1` does not separate from UNREAL at the same epsilon. The intervals contain zero, except that on concrete-cs the integrated error of UNREAL at `ε = 1` is higher than UNREAL at `ε = 0.5`: the paired difference for `ε = 1` minus `ε = 0.5` is +2.63 [+0.22, +5.04]. The historical multiplier is the worse of the two on that integrated curve, and its committee is the one that never exhausted.

![Real-data test MSE](experiments/study3_regression/stage7/output/bridge_curves.png)

## What the two questions can support

**The Gaussian terminal result does not replicate.** The Stage 6 intervals that excluded zero were a 30-replication terminal comparison against randomized bootstrap and against RF-QBC. An independent 100-replication sample of the same cell, the same predictor, the same penalty, and the same budget puts both of those differences at a point estimate near zero, with intervals that contain zero. The integrated conclusion of Stage 6, an interval containing zero, does replicate. UNREAL still beats passive learning on the integrated curve and beats iGS on both budgets in this sample. That is a narrower claim than the one Stage 6 had isolated and then declined to call a practical advantage.

**Depth and real responses do not supply the missing advantage over bootstrap or a forest.** The depth-3 signal does what the question asked about multiplicity. The unrestricted mean needs depth 3. The depth-3 learner’s Rashomon sets are huge and predictively diverse, and the gap against randomized bootstrap moves in UNREAL’s favor on two of four noise levels. Those sets are often truncated, the sample quantiles do not realize the true cuts, and every method’s excess risk is higher at depth 3 than at depth 2. On the real tables the same depth, with `ε = 1` almost never exact, leaves UNREAL and normalized BREAL inside the noise of randomized bootstrap and of RF-QBC. The comparison that does separate is the one against passive learning, on three of the four tables at the terminal budget and on all four along the integrated curve. That is the direction of Study 0’s comparison with uniform random querying. It is not a comparison with a forest or with bootstrap ERM, which Study 0 did not run in the reanalysis and which this bridge does run.

The designs still differ from Study 0 in ways this stage did not close. Study 0 recut thresholds after every query, chose depth in `{3, 5}` and `λ` in `{0.01, 0.001}` by leave-one-out on the initial 20 rows, and reported available-case RMSE, with unfinished UNREAL runs absent. This bridge freezes the cuts, uses one penalty and depth 3, and keeps incomplete enumeration visible. A remaining Study 0 gap can still be any of those choices. This stage shows that depth 3 and a real response, under the controlled Stage 6 rules, are not sufficient.

## Limitations

The confirmation is one cell. A replication that returns a point estimate of zero does not erase the original interval. It says the original terminal separation is not a stable feature of this data-generating process at 100 draws.

The complexity design is one eight-level tree, five features, three frozen quantiles, and `λ = 0.01`. Depth-3 UNREAL spends about a minute of solver time per replication and discards exactness on a quarter to a half of its queries. The interaction that favors UNREAL is estimated from those truncated committees.

The bridge is four tables, not 25. Three responses that share the slump covariates were reduced to one before any error was computed. Servo, yacht, airquality, and the energy tables were excluded by the column cap, not by their Study 0 results. Three replications were stopped inside bootstrap enumeration, and one Auto MPG replication died on a scikit-learn compatibility error in a worker. Intervals that contain zero remain inconclusive.

No further configuration was searched after these runs.
