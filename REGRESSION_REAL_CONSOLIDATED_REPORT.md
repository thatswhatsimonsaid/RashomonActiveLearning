# Regression REAL — Consolidated research summary, Stages 0–6

This note collects the regression REAL program from the historical Study 0 through the Stage 6 pilot. It does not contain a new simulation, a new acquisition rule, or a search over hyperparameters. Every number below is taken from a report or a saved result that already existed: Study 0’s reanalysis in `experiments/study3_regression/stage2/output/study0_reanalysis.json`, the exact populations in Stages 2–5, and the Stage 6 pilot in `experiments/study3_regression/stage6/output/stage6_summary.json`. The figures linked below were redrawn from that Stage 6 file by `experiments/study3_regression/consolidated/render_figures.py`.

The short version is that two different claims have to be kept apart. On one eight-atom design, uniform Rashomon enumeration beats a bootstrap that keeps only the tie-broken optimal tree, and only on a thin set of penalties and tolerances. It does not beat a bootstrap that keeps every optimal tree. On the four Stage 6 problems, neither UNREAL nor normalized BREAL meets the prespecified rule for a practical advantage over randomized bootstrap ERM or over unweighted RF-QBC.

## 1. Regression UNREAL and normalized BREAL

Let the labeled sample be `(x_i, y_i)` for `i = 1, …, n`, and write

`SST = Σ_i y_i² − (Σ_i y_i)² / n`.

A tree `T` predicts the training mean in each leaf. Its residual sum of squares is `SSE(T) = Σ_i (y_i − T(x_i))²`. The verified PySORTD cost-complex objective, commit `d987ddfa`, is

`J(T) = SSE(T) + λ · SST · (number of leaves of T)`.

The solver returns trees from a depth-limited class on a fixed set of binary indicators. The `ε`-Rashomon set is the returned trees with

`J(T) ≤ (1 + ε) · J(T*)`,

where `T*` minimizes `J` in that class. A returned set is treated as exact only when the solver reports an optimal solution, reports the set exhausted, and did not hit the tree cap. `fit_result.score()` is not `J`.

**Regression UNREAL** puts the uniform distribution on that set:

`w_T = 1 / |R_ε|`.

**Normalized BREAL** uses the same set and, when `SST > 0`,

`w_T ∝ exp(−β · J(T) / SST)`.

The weights subtract the smallest normalized objective before the exponential. If `SST = 0`, every legal tree has `J = 0`, the ratio is undefined, and the weights are uniform. That case is recorded. It did not occur in the pilot. `β = 0` is exactly UNREAL on the same set. The historical regression code divides `J` by `n` instead of by `SST`. Those two scales rank trees the same way only at `β = 0`, so Study 0’s uniform committee is UNREAL, and it is not normalized BREAL.

The acquisition score at an unlabeled point `x` is the weighted predictive variance

`s(x) = Σ_T w_T (T(x) − μ(x))²`, `μ(x) = Σ_T w_T T(x)`.

The query is the unlabeled point with the largest score. Ties break to the smallest index. If the committee has one tree, the score is identically zero and the same index rule fires. Those queries are counted as zero-disagreement queries.

The evaluated predictor is not the Gibbs mixture. It is one tree: lowest `J`, then fewer leaves, then structure text. Averaging the predictions of trees tied for that optimum is a separate estimand. It is not the average of those trees’ risks.

Under `y' = a y + b` with `a ≠ 0`, `SSE` and `SST` both scale by `a²` when the leaf partitions stay fixed, so `J / SST` and the query are unchanged. The solver’s absolute trivial-split threshold, `1e-4` on leaf means, can change which partitions are eligible. Invariance is claimed only when the eligible structures are the same before and after the transformation.

## 2. Stage 6 data-generating processes and protocol

The noise-free mean is the one in `generate_synthetic_regression`. The tree piece equals `1` when `X0 > 0` and `X1 > 0`, and equals `−1` otherwise. The linear piece is `0.5 X0 + 0.5 X1`. Features are independent standard normal. The observed label is

`Y = (1 − α) · tree(X) + α · linear(X) + φ Z`,

with `Z` standard normal. Excess risk is mean squared error of the prediction against the noise-free mean on a fresh test sample of 400 feature vectors. Test labels are not used.

| | Piecewise constant | Irrelevant features | Gaussian noise | Tree plus linear |
| --- | --- | --- | --- | --- |
| Features | 2 | 6 | 2 | 4 |
| α | 0 | 0 | 0 | 0.5 |
| φ | 0 | 0 | 0.5 | 0.25 |
| Depth | 2 | 2 | 2 | 2 |
| What the mean is | The tree piece alone | The same tree, four noise features | The tree plus continuous noise | Tree blended with the linear piece, two noise features |

Shared protocol, fixed before any of these risks were computed:

| Choice | Value |
| --- | --- |
| Initial labeled sample | 20 |
| Query budget | 20 additional labels, so the curves run from 20 to 40 labels |
| Candidate pool | 100 |
| Test sample | 400, used only for excess risk against `m(x)` |
| Replications | 30, paired across methods, seed 1542 |
| Penalty | `λ = 0.01` |
| Epsilon grid | `{0.05, 0.2, 0.5, 1}` |
| Beta grid | `{0, 1, 10, 50}`, with `β = 0` equal to UNREAL. Not tuned on the evaluation |
| Split thresholds | Quantiles 0.25, 0.5, 0.75 of the initial features and the pool, frozen. Test features do not enter the cuts, and the cuts are not refit after a query |
| Rashomon cap and time limit | 50,000 trees, 8 seconds. Every acquisition fit in the pilot exhausted under that cap |
| Randomized bootstrap | 20 resamples. On each resample, one tree drawn uniformly from the structures whose reconstructed `J` is within absolute `1e-8` plus relative `1e-8` of the minimum. The optimal set on each resample was exhausted. The score is a 20-draw Monte Carlo, not the full multinomial law |
| Deterministic bootstrap | The same resamples, keeping the tree with fewest leaves and then the structure text |
| RF-QBC | 40 trees, `max_features = sqrt`, unweighted variance |
| iGS | Ridge penalty 0.01, the existing improved-greedy score |
| Final predictor | One optimal tree, same tie-break for every method |
| Secondary predictor | Unweighted average of the predictions of trees inside the optimal tie band, on the same labeled set. It does not choose the next query |
| Advantage rule | Both the terminal and the integrated paired 95% Student-t intervals lie entirely below zero, on more than one DGP. An interval that contains zero is not equivalence |

“Realizable” means the population mean is a depth-2 tree on the raw features. The three frozen cuts do not contain the cut at 0, so the indicator class does not contain `m`. Every method shares that class. A terminal excess risk near 0.13 to 0.16 is consistent with approximation error in the cuts.

Depth 2 was chosen before the risks because a depth-3 committee at `ε = 1` on a blended noisy sample had already returned on the order of `10⁴` to `10⁵` trees. The script’s own feasibility probe, on the piecewise mean with no noise, was smaller: 4 trees at depth 2 and 651 trees at depth 3, both exhausted. The probe did not change the depth.

## 3. Terminal and integrated excess risk

Each mean is over the 30 complete replications. The bracket is a Student-t 95% interval for that mean. Integrated risk is the average of the 21 points from 20 through 40 labels. A paired difference is the row method minus the named baseline, so a negative value is a lower excess risk for the row method. All 120 replications finished every method. Within a replication the initial excess risk matches across methods exactly. The initial means are 0.259, 0.487, 0.388, and 0.223 on the four DGPs in the order of the tables.

### Piecewise constant

| Method | Terminal excess risk | Integrated excess risk |
| --- | ---: | ---: |
| Passive | 0.138 [0.113, 0.163] | 0.178 [0.138, 0.217] |
| RF-QBC | 0.137 [0.111, 0.163] | 0.162 [0.129, 0.195] |
| Bootstrap, deterministic | 0.133 [0.107, 0.160] | 0.181 [0.141, 0.221] |
| Bootstrap, randomized | 0.136 [0.108, 0.163] | 0.161 [0.125, 0.196] |
| iGS | 0.147 [0.114, 0.179] | 0.176 [0.136, 0.217] |
| UNREAL ε=0.05 | 0.185 [0.124, 0.245] | 0.199 [0.146, 0.253] |
| BREAL ε=0.05, β=1 | 0.185 [0.124, 0.245] | 0.199 [0.146, 0.253] |
| BREAL ε=0.05, β=10 | 0.185 [0.124, 0.245] | 0.199 [0.146, 0.253] |
| BREAL ε=0.05, β=50 | 0.185 [0.124, 0.245] | 0.199 [0.146, 0.253] |
| UNREAL ε=0.2 | 0.181 [0.125, 0.237] | 0.201 [0.144, 0.258] |
| BREAL ε=0.2, β=1 | 0.181 [0.125, 0.237] | 0.201 [0.144, 0.258] |
| BREAL ε=0.2, β=10 | 0.181 [0.125, 0.237] | 0.201 [0.144, 0.258] |
| BREAL ε=0.2, β=50 | 0.178 [0.123, 0.233] | 0.201 [0.144, 0.258] |
| UNREAL ε=0.5 | 0.171 [0.116, 0.226] | 0.201 [0.140, 0.262] |
| BREAL ε=0.5, β=1 | 0.171 [0.116, 0.226] | 0.201 [0.140, 0.262] |
| BREAL ε=0.5, β=10 | 0.167 [0.114, 0.220] | 0.201 [0.140, 0.262] |
| BREAL ε=0.5, β=50 | 0.163 [0.111, 0.216] | 0.201 [0.140, 0.262] |
| UNREAL ε=1 | 0.155 [0.111, 0.198] | 0.186 [0.136, 0.237] |
| BREAL ε=1, β=1 | 0.154 [0.110, 0.198] | 0.189 [0.137, 0.241] |
| BREAL ε=1, β=10 | 0.155 [0.111, 0.199] | 0.188 [0.136, 0.240] |
| BREAL ε=1, β=50 | 0.155 [0.109, 0.202] | 0.189 [0.135, 0.242] |

| Method | Terminal minus randomized bootstrap | Integrated minus randomized bootstrap | Terminal minus RF-QBC | Integrated minus RF-QBC |
| --- | ---: | ---: | ---: | ---: |
| Passive | +0.002 [-0.008, +0.013] | +0.017 [+0.001, +0.033] | +0.001 [-0.010, +0.013] | +0.016 [+0.003, +0.029] |
| RF-QBC | +0.001 [-0.004, +0.006] | +0.001 [-0.008, +0.010] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| Bootstrap, deterministic | -0.002 [-0.006, +0.001] | +0.020 [+0.001, +0.039] | -0.003 [-0.008, +0.002] | +0.019 [+0.002, +0.036] |
| Bootstrap, randomized | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | -0.001 [-0.006, +0.004] | -0.001 [-0.010, +0.008] |
| iGS | +0.011 [-0.010, +0.032] | +0.016 [+0.003, +0.029] | +0.010 [-0.011, +0.031] | +0.014 [-0.001, +0.030] |
| UNREAL ε=0.05 | +0.049 [-0.002, +0.100] | +0.039 [+0.014, +0.063] | +0.048 [-0.003, +0.099] | +0.037 [+0.009, +0.066] |
| BREAL ε=0.05, β=1 | +0.049 [-0.002, +0.100] | +0.039 [+0.014, +0.063] | +0.048 [-0.003, +0.099] | +0.037 [+0.009, +0.066] |
| BREAL ε=0.05, β=10 | +0.049 [-0.002, +0.100] | +0.038 [+0.014, +0.063] | +0.048 [-0.003, +0.099] | +0.037 [+0.009, +0.066] |
| BREAL ε=0.05, β=50 | +0.049 [-0.002, +0.100] | +0.039 [+0.015, +0.063] | +0.048 [-0.003, +0.099] | +0.038 [+0.009, +0.066] |
| UNREAL ε=0.2 | +0.045 [+0.001, +0.090] | +0.040 [+0.011, +0.069] | +0.044 [+0.000, +0.089] | +0.039 [+0.010, +0.068] |
| BREAL ε=0.2, β=1 | +0.045 [+0.001, +0.090] | +0.040 [+0.011, +0.069] | +0.044 [+0.000, +0.089] | +0.039 [+0.010, +0.068] |
| BREAL ε=0.2, β=10 | +0.045 [+0.001, +0.090] | +0.040 [+0.011, +0.069] | +0.044 [-0.000, +0.089] | +0.039 [+0.010, +0.068] |
| BREAL ε=0.2, β=50 | +0.042 [-0.002, +0.087] | +0.040 [+0.011, +0.070] | +0.041 [-0.003, +0.086] | +0.039 [+0.010, +0.069] |
| UNREAL ε=0.5 | +0.035 [-0.007, +0.078] | +0.041 [+0.003, +0.078] | +0.034 [-0.008, +0.077] | +0.040 [+0.002, +0.077] |
| BREAL ε=0.5, β=1 | +0.035 [-0.007, +0.078] | +0.041 [+0.003, +0.078] | +0.034 [-0.008, +0.077] | +0.040 [+0.002, +0.077] |
| BREAL ε=0.5, β=10 | +0.031 [-0.010, +0.073] | +0.040 [+0.003, +0.077] | +0.030 [-0.011, +0.072] | +0.039 [+0.001, +0.077] |
| BREAL ε=0.5, β=50 | +0.028 [-0.014, +0.069] | +0.040 [+0.003, +0.078] | +0.027 [-0.015, +0.069] | +0.039 [+0.002, +0.077] |
| UNREAL ε=1 | +0.019 [-0.014, +0.052] | +0.026 [-0.005, +0.057] | +0.018 [-0.015, +0.051] | +0.025 [-0.007, +0.056] |
| BREAL ε=1, β=1 | +0.018 [-0.015, +0.051] | +0.028 [-0.003, +0.060] | +0.017 [-0.016, +0.051] | +0.027 [-0.005, +0.059] |
| BREAL ε=1, β=10 | +0.019 [-0.014, +0.053] | +0.027 [-0.004, +0.058] | +0.018 [-0.015, +0.052] | +0.026 [-0.006, +0.058] |
| BREAL ε=1, β=50 | +0.020 [-0.015, +0.055] | +0.028 [-0.005, +0.060] | +0.019 [-0.017, +0.054] | +0.027 [-0.006, +0.060] |

| BREAL | Same-ε UNREAL, terminal | Same-ε UNREAL, integrated |
| --- | ---: | ---: |
| BREAL ε=0.05, β=1 | +0.000 [-0.000, +0.000] | +0.000 [-0.000, +0.000] |
| BREAL ε=0.05, β=10 | +0.000 [-0.000, +0.000] | -0.000 [-0.000, +0.000] |
| BREAL ε=0.05, β=50 | +0.000 [-0.000, +0.000] | +0.000 [-0.000, +0.000] |
| BREAL ε=0.2, β=1 | +0.000 [+0.000, +0.000] | -0.000 [-0.000, +0.000] |
| BREAL ε=0.2, β=10 | -0.000 [-0.000, +0.000] | -0.000 [-0.000, +0.000] |
| BREAL ε=0.2, β=50 | -0.003 [-0.009, +0.003] | +0.000 [-0.000, +0.001] |
| BREAL ε=0.5, β=1 | +0.000 [+0.000, +0.000] | -0.000 [-0.000, +0.000] |
| BREAL ε=0.5, β=10 | -0.004 [-0.012, +0.004] | -0.001 [-0.001, +0.000] |
| BREAL ε=0.5, β=50 | -0.008 [-0.022, +0.006] | -0.000 [-0.002, +0.001] |
| BREAL ε=1, β=1 | -0.001 [-0.002, +0.001] | +0.003 [-0.003, +0.008] |
| BREAL ε=1, β=10 | +0.001 [-0.001, +0.002] | +0.001 [-0.004, +0.007] |
| BREAL ε=1, β=50 | +0.001 [-0.008, +0.010] | +0.002 [-0.007, +0.012] |

### Irrelevant features

| Method | Terminal excess risk | Integrated excess risk |
| --- | ---: | ---: |
| Passive | 0.215 [0.118, 0.313] | 0.316 [0.208, 0.424] |
| RF-QBC | 0.181 [0.124, 0.239] | 0.226 [0.171, 0.282] |
| Bootstrap, deterministic | 0.152 [0.121, 0.184] | 0.235 [0.166, 0.304] |
| Bootstrap, randomized | 0.154 [0.123, 0.184] | 0.213 [0.164, 0.261] |
| iGS | 0.161 [0.126, 0.196] | 0.298 [0.209, 0.387] |
| UNREAL ε=0.05 | 0.203 [0.137, 0.269] | 0.307 [0.207, 0.408] |
| BREAL ε=0.05, β=1 | 0.203 [0.137, 0.269] | 0.307 [0.207, 0.408] |
| BREAL ε=0.05, β=10 | 0.220 [0.146, 0.294] | 0.311 [0.208, 0.413] |
| BREAL ε=0.05, β=50 | 0.203 [0.137, 0.269] | 0.308 [0.208, 0.409] |
| UNREAL ε=0.2 | 0.200 [0.132, 0.268] | 0.305 [0.201, 0.409] |
| BREAL ε=0.2, β=1 | 0.200 [0.132, 0.268] | 0.305 [0.201, 0.409] |
| BREAL ε=0.2, β=10 | 0.199 [0.131, 0.267] | 0.297 [0.196, 0.399] |
| BREAL ε=0.2, β=50 | 0.192 [0.127, 0.256] | 0.303 [0.202, 0.404] |
| UNREAL ε=0.5 | 0.155 [0.121, 0.189] | 0.248 [0.178, 0.317] |
| BREAL ε=0.5, β=1 | 0.156 [0.121, 0.190] | 0.247 [0.177, 0.317] |
| BREAL ε=0.5, β=10 | 0.152 [0.120, 0.184] | 0.243 [0.175, 0.312] |
| BREAL ε=0.5, β=50 | 0.148 [0.118, 0.179] | 0.252 [0.177, 0.327] |
| UNREAL ε=1 | 0.163 [0.125, 0.201] | 0.238 [0.170, 0.306] |
| BREAL ε=1, β=1 | 0.156 [0.122, 0.189] | 0.236 [0.168, 0.304] |
| BREAL ε=1, β=10 | 0.164 [0.125, 0.203] | 0.242 [0.172, 0.312] |
| BREAL ε=1, β=50 | 0.157 [0.120, 0.195] | 0.249 [0.176, 0.323] |

| Method | Terminal minus randomized bootstrap | Integrated minus randomized bootstrap | Terminal minus RF-QBC | Integrated minus RF-QBC |
| --- | ---: | ---: | ---: | ---: |
| Passive | +0.062 [-0.020, +0.143] | +0.103 [+0.033, +0.173] | +0.034 [-0.024, +0.091] | +0.090 [+0.025, +0.154] |
| RF-QBC | +0.028 [-0.013, +0.068] | +0.014 [-0.005, +0.032] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| Bootstrap, deterministic | -0.001 [-0.013, +0.010] | +0.022 [-0.018, +0.063] | -0.029 [-0.075, +0.017] | +0.009 [-0.036, +0.053] |
| Bootstrap, randomized | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | -0.028 [-0.068, +0.013] | -0.014 [-0.032, +0.005] |
| iGS | +0.007 [-0.008, +0.022] | +0.085 [+0.028, +0.143] | -0.021 [-0.068, +0.027] | +0.072 [+0.015, +0.128] |
| UNREAL ε=0.05 | +0.049 [-0.006, +0.105] | +0.094 [+0.030, +0.159] | +0.022 [-0.047, +0.090] | +0.081 [+0.018, +0.144] |
| BREAL ε=0.05, β=1 | +0.049 [-0.006, +0.105] | +0.094 [+0.030, +0.159] | +0.021 [-0.047, +0.090] | +0.081 [+0.018, +0.144] |
| BREAL ε=0.05, β=10 | +0.066 [+0.003, +0.129] | +0.098 [+0.033, +0.163] | +0.038 [-0.016, +0.093] | +0.084 [+0.020, +0.148] |
| BREAL ε=0.05, β=50 | +0.050 [-0.006, +0.105] | +0.095 [+0.031, +0.160] | +0.022 [-0.047, +0.091] | +0.082 [+0.019, +0.145] |
| UNREAL ε=0.2 | +0.046 [-0.013, +0.105] | +0.092 [+0.022, +0.163] | +0.018 [-0.056, +0.093] | +0.079 [+0.013, +0.145] |
| BREAL ε=0.2, β=1 | +0.046 [-0.013, +0.105] | +0.092 [+0.022, +0.163] | +0.018 [-0.056, +0.093] | +0.079 [+0.012, +0.145] |
| BREAL ε=0.2, β=10 | +0.045 [-0.014, +0.104] | +0.085 [+0.013, +0.157] | +0.017 [-0.058, +0.093] | +0.071 [+0.003, +0.139] |
| BREAL ε=0.2, β=50 | +0.038 [-0.017, +0.093] | +0.090 [+0.018, +0.162] | +0.010 [-0.060, +0.080] | +0.076 [+0.007, +0.145] |
| UNREAL ε=0.5 | +0.001 [-0.015, +0.017] | +0.035 [-0.002, +0.071] | -0.026 [-0.060, +0.007] | +0.021 [-0.015, +0.057] |
| BREAL ε=0.5, β=1 | +0.002 [-0.014, +0.018] | +0.034 [-0.003, +0.071] | -0.026 [-0.059, +0.008] | +0.020 [-0.016, +0.057] |
| BREAL ε=0.5, β=10 | -0.002 [-0.009, +0.005] | +0.031 [-0.006, +0.068] | -0.030 [-0.071, +0.012] | +0.017 [-0.020, +0.054] |
| BREAL ε=0.5, β=50 | -0.006 [-0.014, +0.003] | +0.039 [-0.006, +0.085] | -0.033 [-0.077, +0.011] | +0.026 [-0.018, +0.069] |
| UNREAL ε=1 | +0.009 [-0.011, +0.029] | +0.025 [-0.008, +0.058] | -0.018 [-0.044, +0.007] | +0.012 [-0.021, +0.044] |
| BREAL ε=1, β=1 | +0.002 [-0.009, +0.013] | +0.024 [-0.010, +0.057] | -0.026 [-0.069, +0.018] | +0.010 [-0.022, +0.042] |
| BREAL ε=1, β=10 | +0.011 [-0.007, +0.028] | +0.029 [-0.003, +0.062] | -0.017 [-0.046, +0.012] | +0.015 [-0.015, +0.046] |
| BREAL ε=1, β=50 | +0.003 [-0.010, +0.017] | +0.037 [-0.003, +0.076] | -0.024 [-0.065, +0.016] | +0.023 [-0.012, +0.058] |

| BREAL | Same-ε UNREAL, terminal | Same-ε UNREAL, integrated |
| --- | ---: | ---: |
| BREAL ε=0.05, β=1 | -0.000 [-0.000, +0.000] | -0.000 [-0.000, +0.000] |
| BREAL ε=0.05, β=10 | +0.017 [-0.017, +0.051] | +0.004 [-0.004, +0.011] |
| BREAL ε=0.05, β=50 | +0.000 [-0.000, +0.001] | +0.001 [-0.001, +0.003] |
| BREAL ε=0.2, β=1 | +0.000 [+0.000, +0.000] | -0.000 [-0.000, +0.000] |
| BREAL ε=0.2, β=10 | -0.001 [-0.004, +0.002] | -0.008 [-0.023, +0.008] |
| BREAL ε=0.2, β=50 | -0.008 [-0.034, +0.017] | -0.002 [-0.025, +0.020] |
| BREAL ε=0.5, β=1 | +0.001 [-0.001, +0.002] | -0.001 [-0.004, +0.002] |
| BREAL ε=0.5, β=10 | -0.003 [-0.018, +0.012] | -0.004 [-0.009, +0.001] |
| BREAL ε=0.5, β=50 | -0.007 [-0.021, +0.007] | +0.005 [-0.013, +0.022] |
| BREAL ε=1, β=1 | -0.007 [-0.029, +0.014] | -0.002 [-0.006, +0.002] |
| BREAL ε=1, β=10 | +0.001 [-0.007, +0.009] | +0.004 [-0.007, +0.015] |
| BREAL ε=1, β=50 | -0.006 [-0.030, +0.018] | +0.011 [-0.006, +0.029] |

### Gaussian noise

| Method | Terminal excess risk | Integrated excess risk |
| --- | ---: | ---: |
| Passive | 0.192 [0.142, 0.241] | 0.254 [0.195, 0.313] |
| RF-QBC | 0.167 [0.131, 0.203] | 0.210 [0.172, 0.248] |
| Bootstrap, deterministic | 0.159 [0.123, 0.195] | 0.202 [0.161, 0.243] |
| Bootstrap, randomized | 0.172 [0.135, 0.210] | 0.207 [0.170, 0.245] |
| iGS | 0.186 [0.144, 0.227] | 0.215 [0.170, 0.260] |
| UNREAL ε=0.05 | 0.195 [0.144, 0.246] | 0.232 [0.175, 0.289] |
| BREAL ε=0.05, β=1 | 0.196 [0.146, 0.247] | 0.232 [0.176, 0.289] |
| BREAL ε=0.05, β=10 | 0.203 [0.152, 0.253] | 0.234 [0.177, 0.291] |
| BREAL ε=0.05, β=50 | 0.199 [0.149, 0.249] | 0.233 [0.176, 0.290] |
| UNREAL ε=0.2 | 0.165 [0.119, 0.210] | 0.198 [0.148, 0.247] |
| BREAL ε=0.2, β=1 | 0.180 [0.129, 0.231] | 0.209 [0.156, 0.261] |
| BREAL ε=0.2, β=10 | 0.164 [0.120, 0.209] | 0.203 [0.153, 0.252] |
| BREAL ε=0.2, β=50 | 0.162 [0.118, 0.207] | 0.209 [0.158, 0.260] |
| UNREAL ε=0.5 | 0.150 [0.114, 0.186] | 0.198 [0.156, 0.239] |
| BREAL ε=0.5, β=1 | 0.150 [0.114, 0.185] | 0.197 [0.156, 0.239] |
| BREAL ε=0.5, β=10 | 0.159 [0.120, 0.198] | 0.195 [0.154, 0.237] |
| BREAL ε=0.5, β=50 | 0.167 [0.118, 0.217] | 0.205 [0.154, 0.255] |
| UNREAL ε=1 | 0.176 [0.137, 0.215] | 0.215 [0.173, 0.258] |
| BREAL ε=1, β=1 | 0.170 [0.131, 0.208] | 0.213 [0.171, 0.255] |
| BREAL ε=1, β=10 | 0.171 [0.132, 0.210] | 0.214 [0.172, 0.255] |
| BREAL ε=1, β=50 | 0.164 [0.118, 0.210] | 0.202 [0.155, 0.249] |

| Method | Terminal minus randomized bootstrap | Integrated minus randomized bootstrap | Terminal minus RF-QBC | Integrated minus RF-QBC |
| --- | ---: | ---: | ---: | ---: |
| Passive | +0.020 [-0.021, +0.060] | +0.047 [+0.008, +0.086] | +0.025 [-0.013, +0.064] | +0.044 [+0.008, +0.080] |
| RF-QBC | -0.005 [-0.023, +0.013] | +0.003 [-0.010, +0.015] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| Bootstrap, deterministic | -0.013 [-0.031, +0.004] | -0.005 [-0.018, +0.008] | -0.008 [-0.029, +0.013] | -0.008 [-0.027, +0.011] |
| Bootstrap, randomized | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.005 [-0.013, +0.023] | -0.003 [-0.015, +0.010] |
| iGS | +0.014 [-0.021, +0.048] | +0.008 [-0.012, +0.028] | +0.019 [-0.013, +0.051] | +0.005 [-0.018, +0.029] |
| UNREAL ε=0.05 | +0.023 [-0.025, +0.071] | +0.025 [-0.017, +0.066] | +0.028 [-0.016, +0.073] | +0.022 [-0.022, +0.066] |
| BREAL ε=0.05, β=1 | +0.024 [-0.024, +0.072] | +0.025 [-0.016, +0.067] | +0.029 [-0.015, +0.074] | +0.023 [-0.021, +0.067] |
| BREAL ε=0.05, β=10 | +0.030 [-0.018, +0.079] | +0.027 [-0.014, +0.068] | +0.036 [-0.008, +0.080] | +0.024 [-0.020, +0.068] |
| BREAL ε=0.05, β=50 | +0.027 [-0.021, +0.074] | +0.026 [-0.015, +0.067] | +0.032 [-0.011, +0.076] | +0.023 [-0.021, +0.067] |
| UNREAL ε=0.2 | -0.007 [-0.043, +0.028] | -0.009 [-0.044, +0.025] | -0.002 [-0.035, +0.031] | -0.012 [-0.046, +0.021] |
| BREAL ε=0.2, β=1 | +0.008 [-0.039, +0.055] | +0.001 [-0.038, +0.041] | +0.013 [-0.030, +0.057] | -0.001 [-0.041, +0.039] |
| BREAL ε=0.2, β=10 | -0.008 [-0.043, +0.027] | -0.005 [-0.039, +0.030] | -0.003 [-0.035, +0.029] | -0.007 [-0.042, +0.027] |
| BREAL ε=0.2, β=50 | -0.010 [-0.045, +0.026] | +0.002 [-0.032, +0.035] | -0.005 [-0.037, +0.028] | -0.001 [-0.035, +0.033] |
| UNREAL ε=0.5 | -0.022 [-0.039, -0.005] | -0.010 [-0.030, +0.011] | -0.017 [-0.029, -0.005] | -0.012 [-0.034, +0.009] |
| BREAL ε=0.5, β=1 | -0.022 [-0.039, -0.006] | -0.010 [-0.030, +0.010] | -0.017 [-0.029, -0.006] | -0.013 [-0.034, +0.009] |
| BREAL ε=0.5, β=10 | -0.013 [-0.032, +0.005] | -0.012 [-0.029, +0.005] | -0.008 [-0.022, +0.006] | -0.015 [-0.034, +0.005] |
| BREAL ε=0.5, β=50 | -0.005 [-0.046, +0.036] | -0.003 [-0.037, +0.032] | +0.000 [-0.038, +0.039] | -0.005 [-0.039, +0.029] |
| UNREAL ε=1 | +0.004 [-0.025, +0.032] | +0.008 [-0.008, +0.025] | +0.009 [-0.013, +0.031] | +0.005 [-0.014, +0.025] |
| BREAL ε=1, β=1 | -0.002 [-0.031, +0.026] | +0.006 [-0.010, +0.022] | +0.003 [-0.020, +0.026] | +0.003 [-0.016, +0.022] |
| BREAL ε=1, β=10 | -0.001 [-0.022, +0.019] | +0.007 [-0.008, +0.021] | +0.004 [-0.009, +0.017] | +0.004 [-0.011, +0.019] |
| BREAL ε=1, β=50 | -0.008 [-0.036, +0.020] | -0.005 [-0.033, +0.022] | -0.003 [-0.025, +0.019] | -0.008 [-0.035, +0.019] |

| BREAL | Same-ε UNREAL, terminal | Same-ε UNREAL, integrated |
| --- | ---: | ---: |
| BREAL ε=0.05, β=1 | +0.001 [-0.001, +0.003] | +0.001 [-0.000, +0.002] |
| BREAL ε=0.05, β=10 | +0.007 [-0.002, +0.017] | +0.002 [-0.001, +0.005] |
| BREAL ε=0.05, β=50 | +0.004 [+0.000, +0.007] | +0.001 [-0.000, +0.003] |
| BREAL ε=0.2, β=1 | +0.015 [-0.014, +0.045] | +0.011 [-0.014, +0.035] |
| BREAL ε=0.2, β=10 | -0.001 [-0.008, +0.007] | +0.005 [-0.006, +0.016] |
| BREAL ε=0.2, β=50 | -0.002 [-0.009, +0.005] | +0.011 [-0.001, +0.023] |
| BREAL ε=0.5, β=1 | -0.000 [-0.003, +0.002] | -0.000 [-0.003, +0.002] |
| BREAL ε=0.5, β=10 | +0.009 [+0.001, +0.017] | -0.002 [-0.009, +0.005] |
| BREAL ε=0.5, β=50 | +0.017 [-0.017, +0.052] | +0.007 [-0.012, +0.025] |
| BREAL ε=1, β=1 | -0.006 [-0.014, +0.002] | -0.002 [-0.005, +0.000] |
| BREAL ε=1, β=10 | -0.005 [-0.025, +0.015] | -0.001 [-0.019, +0.016] |
| BREAL ε=1, β=50 | -0.012 [-0.039, +0.015] | -0.013 [-0.036, +0.009] |

### Tree plus linear

| Method | Terminal excess risk | Integrated excess risk |
| --- | ---: | ---: |
| Passive | 0.126 [0.109, 0.143] | 0.162 [0.134, 0.190] |
| RF-QBC | 0.114 [0.102, 0.126] | 0.145 [0.121, 0.169] |
| Bootstrap, deterministic | 0.128 [0.101, 0.155] | 0.140 [0.116, 0.164] |
| Bootstrap, randomized | 0.123 [0.099, 0.148] | 0.144 [0.119, 0.168] |
| iGS | 0.130 [0.105, 0.155] | 0.165 [0.132, 0.197] |
| UNREAL ε=0.05 | 0.136 [0.114, 0.159] | 0.161 [0.132, 0.189] |
| BREAL ε=0.05, β=1 | 0.137 [0.114, 0.159] | 0.161 [0.132, 0.189] |
| BREAL ε=0.05, β=10 | 0.137 [0.114, 0.159] | 0.161 [0.132, 0.189] |
| BREAL ε=0.05, β=50 | 0.136 [0.114, 0.159] | 0.161 [0.132, 0.189] |
| UNREAL ε=0.2 | 0.125 [0.108, 0.143] | 0.153 [0.126, 0.180] |
| BREAL ε=0.2, β=1 | 0.126 [0.108, 0.144] | 0.153 [0.126, 0.180] |
| BREAL ε=0.2, β=10 | 0.135 [0.110, 0.161] | 0.154 [0.126, 0.183] |
| BREAL ε=0.2, β=50 | 0.142 [0.115, 0.169] | 0.157 [0.128, 0.186] |
| UNREAL ε=0.5 | 0.127 [0.110, 0.144] | 0.152 [0.127, 0.178] |
| BREAL ε=0.5, β=1 | 0.132 [0.113, 0.151] | 0.152 [0.126, 0.177] |
| BREAL ε=0.5, β=10 | 0.129 [0.108, 0.150] | 0.151 [0.125, 0.176] |
| BREAL ε=0.5, β=50 | 0.135 [0.110, 0.160] | 0.151 [0.123, 0.179] |
| UNREAL ε=1 | 0.128 [0.108, 0.147] | 0.146 [0.124, 0.168] |
| BREAL ε=1, β=1 | 0.127 [0.108, 0.145] | 0.146 [0.124, 0.168] |
| BREAL ε=1, β=10 | 0.128 [0.107, 0.149] | 0.149 [0.124, 0.173] |
| BREAL ε=1, β=50 | 0.131 [0.106, 0.156] | 0.154 [0.126, 0.182] |

| Method | Terminal minus randomized bootstrap | Integrated minus randomized bootstrap | Terminal minus RF-QBC | Integrated minus RF-QBC |
| --- | ---: | ---: | ---: | ---: |
| Passive | +0.003 [-0.011, +0.017] | +0.018 [-0.003, +0.039] | +0.012 [-0.001, +0.025] | +0.017 [-0.002, +0.036] |
| RF-QBC | -0.009 [-0.030, +0.012] | +0.001 [-0.013, +0.016] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| Bootstrap, deterministic | +0.005 [-0.004, +0.014] | -0.004 [-0.012, +0.004] | +0.014 [-0.009, +0.037] | -0.005 [-0.015, +0.005] |
| Bootstrap, randomized | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.009 [-0.012, +0.030] | -0.001 [-0.016, +0.013] |
| iGS | +0.006 [-0.004, +0.017] | +0.021 [+0.004, +0.038] | +0.015 [-0.006, +0.037] | +0.020 [+0.003, +0.036] |
| UNREAL ε=0.05 | +0.013 [-0.006, +0.033] | +0.017 [+0.002, +0.033] | +0.022 [+0.002, +0.042] | +0.016 [-0.004, +0.035] |
| BREAL ε=0.05, β=1 | +0.013 [-0.006, +0.033] | +0.017 [+0.002, +0.033] | +0.022 [+0.002, +0.043] | +0.016 [-0.004, +0.035] |
| BREAL ε=0.05, β=10 | +0.013 [-0.006, +0.033] | +0.017 [+0.002, +0.033] | +0.022 [+0.002, +0.043] | +0.016 [-0.004, +0.035] |
| BREAL ε=0.05, β=50 | +0.013 [-0.006, +0.033] | +0.017 [+0.002, +0.033] | +0.022 [+0.002, +0.042] | +0.016 [-0.004, +0.035] |
| UNREAL ε=0.2 | +0.002 [-0.023, +0.028] | +0.010 [-0.005, +0.024] | +0.011 [-0.005, +0.027] | +0.008 [-0.010, +0.026] |
| BREAL ε=0.2, β=1 | +0.003 [-0.023, +0.028] | +0.010 [-0.005, +0.024] | +0.012 [-0.004, +0.027] | +0.008 [-0.010, +0.026] |
| BREAL ε=0.2, β=10 | +0.012 [-0.005, +0.030] | +0.011 [-0.004, +0.025] | +0.021 [-0.001, +0.044] | +0.009 [-0.010, +0.028] |
| BREAL ε=0.2, β=50 | +0.019 [-0.001, +0.038] | +0.013 [-0.002, +0.028] | +0.028 [+0.003, +0.052] | +0.012 [-0.006, +0.030] |
| UNREAL ε=0.5 | +0.004 [-0.020, +0.027] | +0.009 [-0.004, +0.021] | +0.013 [+0.000, +0.025] | +0.007 [-0.003, +0.017] |
| BREAL ε=0.5, β=1 | +0.009 [-0.009, +0.027] | +0.008 [-0.004, +0.020] | +0.018 [+0.004, +0.032] | +0.007 [-0.003, +0.017] |
| BREAL ε=0.5, β=10 | +0.006 [-0.022, +0.033] | +0.007 [-0.007, +0.022] | +0.015 [-0.003, +0.033] | +0.006 [-0.005, +0.016] |
| BREAL ε=0.5, β=50 | +0.012 [-0.011, +0.035] | +0.007 [-0.009, +0.023] | +0.021 [+0.001, +0.041] | +0.006 [-0.003, +0.015] |
| UNREAL ε=1 | +0.005 [-0.020, +0.029] | +0.003 [-0.011, +0.016] | +0.014 [-0.002, +0.029] | +0.001 [-0.010, +0.012] |
| BREAL ε=1, β=1 | +0.004 [-0.020, +0.028] | +0.003 [-0.011, +0.016] | +0.013 [-0.003, +0.028] | +0.001 [-0.011, +0.013] |
| BREAL ε=1, β=10 | +0.005 [-0.009, +0.018] | +0.005 [-0.005, +0.016] | +0.014 [-0.004, +0.032] | +0.004 [-0.007, +0.015] |
| BREAL ε=1, β=50 | +0.008 [-0.016, +0.031] | +0.010 [-0.008, +0.029] | +0.017 [-0.004, +0.037] | +0.009 [-0.005, +0.023] |

| BREAL | Same-ε UNREAL, terminal | Same-ε UNREAL, integrated |
| --- | ---: | ---: |
| BREAL ε=0.05, β=1 | +0.000 [-0.001, +0.001] | -0.000 [-0.000, +0.000] |
| BREAL ε=0.05, β=10 | +0.000 [-0.001, +0.001] | -0.000 [-0.000, +0.000] |
| BREAL ε=0.05, β=50 | +0.000 [-0.000, +0.000] | -0.000 [-0.000, +0.000] |
| BREAL ε=0.2, β=1 | +0.001 [-0.001, +0.002] | +0.000 [-0.000, +0.001] |
| BREAL ε=0.2, β=10 | +0.010 [-0.006, +0.027] | +0.001 [-0.002, +0.004] |
| BREAL ε=0.2, β=50 | +0.016 [-0.003, +0.036] | +0.003 [-0.003, +0.010] |
| BREAL ε=0.5, β=1 | +0.005 [-0.003, +0.014] | -0.000 [-0.002, +0.001] |
| BREAL ε=0.5, β=10 | +0.002 [-0.013, +0.017] | -0.002 [-0.006, +0.003] |
| BREAL ε=0.5, β=50 | +0.008 [-0.009, +0.026] | -0.001 [-0.010, +0.007] |
| BREAL ε=1, β=1 | -0.001 [-0.007, +0.005] | -0.000 [-0.002, +0.002] |
| BREAL ε=1, β=10 | +0.000 [-0.018, +0.018] | +0.003 [-0.006, +0.011] |
| BREAL ε=1, β=50 | +0.003 [-0.017, +0.022] | +0.008 [-0.008, +0.024] |


A negative difference favors the row method. Three-decimal rounding can print a bound of `+0.0004` as `+0.000`. The two BREAL-versus-UNREAL intervals that exclude zero before rounding are both higher risk for BREAL, both on the Gaussian-noise DGP: `β = 50` at `ε = 0.05`, terminal `+0.0038 [+0.0004, +0.0072]`, and `β = 10` at `ε = 0.5`, terminal `+0.0088 [+0.0005, +0.0171]`. No BREAL interval against the matching UNREAL lies entirely below zero.

The advantage rule is empty. The one terminal separation in favor of a Rashomon rule is UNREAL at `ε = 0.5` on the Gaussian-noise DGP: `−0.022 [−0.039, −0.005]` against randomized bootstrap and `−0.017 [−0.029, −0.005]` against RF-QBC. Both integrated intervals contain zero, the comparison with deterministic bootstrap contains zero, and `β = 10` removes the terminal separation. One DGP and one budget is not the rule.

Where an interval contains zero, the pilot does not establish a difference and does not establish equivalence. Several integrated intervals against passive learning lie entirely below zero at larger `ε`. Beating uniform random querying on the integrated curve is a weaker statement than beating randomized bootstrap or a forest, and the matching terminal intervals against passive learning contain zero.

## 4. Learning curves

The top row is the five non-Rashomon rules together with UNREAL at each prespecified `ε`. The bottom row is the same five rules, UNREAL at `ε = 1`, and normalized BREAL at `ε = 1` for `β ∈ {1, 10, 50}`. Means only. The intervals are in the tables above.

![Learning curves on the four Stage 6 problems](experiments/study3_regression/consolidated/learning_curves.png)

On the piecewise and irrelevant-feature panels, randomized bootstrap and RF-QBC drop first. UNREAL at `ε = 0.05` and `ε = 0.2` stays above them for the whole budget. Raising `ε` to 1 pulls the Rashomon curve down and leaves it overlapping the baselines, with the point estimates still a little higher. On the noisy and misspecified panels the curves sit together after the first few queries. Changing `β` at `ε = 1` does not separate BREAL from UNREAL on the plot.

The secondary predictor, the average of tied optimal trees, was scored on every method’s own labeled sets. At 40 labels, the paired difference between that average and the tie-broken tree has an interval containing zero for every method on every DGP. On the piecewise problem the terminal difference is zero. This pilot does not reproduce the Stage 4 result in which averaging the final predictor, on the eight-atom design, dominated the tie-broken tree.

## 5. Sensitivity to epsilon and beta

Each cell is one `(ε, β)` pair. `β = 0` is UNREAL. The risk heatmaps use a shared color scale within a figure, with lower risk in yellow. The difference heatmaps use a diverging scale: blue is a lower excess risk than randomized bootstrap, red is a higher one. The color is the point estimate. It is not a statement that the interval excludes zero. Those intervals are in Section 3.

![Terminal excess risk](experiments/study3_regression/consolidated/heatmap_terminal_risk.png)

![Integrated excess risk](experiments/study3_regression/consolidated/heatmap_integrated_risk.png)

![Terminal difference against randomized bootstrap](experiments/study3_regression/consolidated/heatmap_terminal_vs_randomized.png)

![Integrated difference against randomized bootstrap](experiments/study3_regression/consolidated/heatmap_integrated_vs_randomized.png)

Reading across a row shows `β`. On the piecewise problem the row is almost constant: `β` does not move the risk. On the irrelevant-feature problem the `ε = 0.05` row is red against randomized bootstrap at every `β`, and the `ε = 1` row is close to white. Reading down a column shows `ε`. Larger `ε` lowers Rashomon risk on the piecewise and irrelevant-feature problems and does not produce a blue block against randomized bootstrap. The only blue terminal cells are the Gaussian-noise row at `ε = 0.5`, and the integrated figure does not keep that row blue enough for the interval to exclude zero.

## 6. Committee size, effective size, zero disagreement, and runtime

Zero-disagreement frequency is the fraction of the 600 acquisition steps, 30 replications times 20 queries, on which the Rashomon set had one tree, so the variance score was zero and the index rule fired. Effective size is `exp` of the Shannon entropy of the Gibbs weights, averaged over queries that had a committee. Solver seconds are the recorded PySORTD time per replication, including the optimal-tree refit and the committee or bootstrap fits. They do not include the scikit-learn time inside RF-QBC or iGS. Those two methods still pay for the same optimal-tree refit; their plotted seconds are that refit only when the row is a Rashomon method’s comparator, and the diagnostic figure below is restricted to the Rashomon grid.

![Committee diagnostics on the epsilon-beta grid](experiments/study3_regression/consolidated/diagnostics.png)

| DGP | ε | Mean committee size | Mean signatures on the pool | Zero-disagreement frequency | Solver seconds per replication |
| --- | ---: | ---: | ---: | ---: | ---: |
| Piecewise | 0.05 | 2.1 | 1.4 | 0.24 | 0.03 |
| Piecewise | 0.2 | 3.5 | 2.5 | 0.11 | 0.04 |
| Piecewise | 0.5 | 4.4 | 3.4 | 0.06 | 0.04 |
| Piecewise | 1 | 9.5 | 7.5 | 0.04 | 0.05 |
| Irrelevant | 0.05 | 2.2 | 1.6 | 0.33 | 0.05 |
| Irrelevant | 0.2 | 5.0 | 4.2 | 0.22 | 0.06 |
| Irrelevant | 0.5 | 11.8 | 10.6 | 0.07 | 0.08 |
| Irrelevant | 1 | 28.1 | 25.8 | 0.03 | 0.12 |
| Gaussian noise | 0.05 | 4.6 | 4.1 | 0.30 | 0.04 |
| Gaussian noise | 0.2 | 10.6 | 9.5 | 0.02 | 0.05 |
| Gaussian noise | 0.5 | 18.2 | 16.4 | 0.00 | 0.07 |
| Gaussian noise | 1 | 64.7 | 58.0 | 0.00 | 0.18 |
| Tree plus linear | 0.05 | 2.0 | 1.8 | 0.64 | 0.04 |
| Tree plus linear | 0.2 | 9.0 | 8.2 | 0.17 | 0.06 |
| Tree plus linear | 0.5 | 30.7 | 29.0 | 0.00 | 0.12 |
| Tree plus linear | 1 | 120.5 | 114.7 | 0.00 | 0.36 |

The signature column is the UNREAL path (`β = 0`). Signatures stay close to the tree count once `ε` is large, so the committee is mostly distinct predictions rather than copies of one prediction. Raising `β` to 50 leaves the tree count large and collapses the effective size. On the tree-plus-linear problem at `ε = 1`, the effective size goes from about 120 at `β = 0` to about 12 at `β = 50`. On the irrelevant-feature problem the same corner grows the tree count to about 179, because the queries themselves change, and the effective size falls to about 6. That corner also costs about half a second of solver time per replication. The rest of the grid is a few hundredths of a second.

Bootstrap tie rates, the fraction of resamples with more than one optimal structure, are about 0.63 to 0.75 on the two noiseless problems, about 0.13 under Gaussian noise, and about 0.27 on the tree-plus-linear problem. Randomized and deterministic bootstrap agree on a resample whenever the optimum is unique, and they differ when it is not. Enumeration failures were zero out of 134,400 acquisition fits.

`SST = 0` did not occur. Predictor fits with more than one optimal tree are common on the noiseless problems, about half to two thirds of refits, and uncommon under Gaussian noise, about one refit in twenty.

## 7. Study 0 and Stage 6

Study 0 is the 25-dataset, 25-seed feasibility run. Its encouraging summary, from the available-case reanalysis, is about test RMSE after 20 additional labels. A paired difference is UNREAL minus the baseline, so negative favors UNREAL. Of 25 datasets, 14 have a 95% interval entirely below zero against uniform random querying, and none have an interval entirely above zero. Against RF-QBC with `max_features = sqrt`, 5 intervals favor UNREAL and 2 favor the forest (`servo`, `yacht`). Against RF-QBC using every feature, 2 intervals favor UNREAL and none favor the forest. The remaining intervals contain zero. UNREAL files are missing or short more often than the baselines: 480 of 625 UNREAL curves reach 50 labels, against about 590 for random and for the forests. The averages are conditional on both curves reaching the horizon.

The synthetic cells that favor UNREAL against random at 20 labels include `Phi_05` (`−0.218 [−0.330, −0.106]`, 25 pairs), `Phi_10`, `Phi_25`, `Phi_45`, and `Alpha_25`, `Alpha_50`, `Alpha_75`. `Phi_05` and `Alpha_50` and `Alpha_75` also have intervals against the sqrt forest that exclude zero in UNREAL’s favor. Those files are test RMSE on a fixed pickle, not excess risk against `m`.

The two experiments do not measure the same thing.

| | Study 0 | Stage 6 |
| --- | --- | --- |
| Problems | 25 datasets, real and synthetic, one fixed pickle each | 4 synthetic processes, redrawn each replication |
| Synthetic design | 400 rows, 8 features. `α ∈ {0, 0.25, 0.5, 0.75, 1}` at `φ = 0`, or `φ ∈ {0.05, 0.10, 0.25, 0.45}` at `α = 0` | 2, 4, or 6 features. The noisy cell is `φ = 0.5`. The misspecified cell is `α = 0.5`, `φ = 0.25` |
| Metric | RMSE against the held-out observed `Y` | Excess squared error against the noise-free mean |
| Labels at the horizon used here | 20 initial plus 20 queries, inside a run that continues until the pool ends or the job stops | 20 initial plus 20 queries, and then stop |
| Depth and `λ` | Leave-one-out on the initial 20 rows, depth in `{3, 5}`, `λ` in `{0.01, 0.001}` | Depth 2 and `λ = 0.01` for every DGP, chosen before the risks |
| Epsilon | Configured adder 0, passed through `(L + 0) / L = 1`, which the solver reads as `ε = 1` in `(1 + ε) J*` | The grid `{0.05, 0.2, 0.5, 1}` |
| Beta | `β = 0` for the UNREAL method that was reanalyzed. Other Study 0 selectors request a calibrated `β` and were not the M5 comparison | The grid `{0, 1, 10, 50}`, not fit to held-out risk |
| Thresholds | The solver recuts continuous features on the current labeled sample at every query | Three quantiles of the initial sample and the pool, then frozen |
| Committee certificate | Pickles do not store optimality or exhaustion. Caps and timeouts occurred | Every acquisition fit was optimal and exhausted |
| Baselines in the reanalysis | Uniform random, two random forests | Passive, iGS, unweighted RF-QBC, deterministic bootstrap ERM, randomized bootstrap ERM |
| Missing runs | UNREAL drops out more often. Pairs that finish are the ones in the average | No dropped replications |

Study 0 therefore asks whether uniform Rashomon QBC, at a twice-optimal bound, with a per-dataset depth and penalty, and with thresholds that move after every query, has lower test RMSE than random querying and than a forest, on the runs that finish. The answer in that file is often yes against random querying, and only sometimes against a forest. Stage 6 asks whether UNREAL or normalized BREAL, at a prespecified depth, penalty, and frozen cut, has lower excess risk than randomized bootstrap ERM and than a smaller unweighted forest, on every replication. The answer under the advantage rule is no.

The designs are close enough that the contrast is informative, and different enough that a Study 0 win does not contradict a Stage 6 interval. The noise level, the feature count, the metric, the depth, the moving thresholds, and the missing randomized-bootstrap baseline can each move a comparison. Stage 6 did not rerun the 25-dataset grid, and this summary does not relabel those RMSE numbers.

## 8. Where the weakness sits

Four explanations are on the table. The pilot separates some of them and leaves others unresolved.

**Committee construction.** At `ε = 0.05` the mean committee has about two trees, and between a quarter and two thirds of queries have one tree. A one-tree committee has nothing to disagree about. Those are the settings whose integrated risk sits above randomized bootstrap and RF-QBC, with intervals that exclude zero on the piecewise and irrelevant-feature problems. That failure is the construction of the set: the `ε`-ball around the optimum does not contain a second prediction. At `ε = 1` the set is large and the predictions are mostly distinct, so “the committee is only duplicate structures” does not describe the large-`ε` cells. The frozen three-cut, depth-2 class is shared by every method, including the bootstrap and the forest, so it cannot by itself explain a gap between them. It does explain why nobody’s excess risk goes to zero on the piecewise problem.

**Acquisition scoring.** Given a committee with more than one prediction, the score is weighted variance, and `β` changes the weights. On the initial sample of the tree-plus-linear problem at `ε = 1`, `β = 50` moves the effective size from about 106 to about 15, cuts the weight on the worse half of the objectives from about 0.49 to about 0.05, changes the first query in 77% of replications, and drops the Spearman correlation of the variance ranking with UNREAL to about 0.57. Every one-step interval for the optimal tree after that query contains zero. The full-curve intervals of BREAL against UNREAL contain zero except the two Gaussian cells where BREAL is worse. So the score does change, and the evidence that the change helps is absent. The evidence that it hurts is two cells, not a grid-wide pattern.

**Final retraining.** Every method refits the same kind of tree to the labels it collected. The initial risk matches exactly, before any query. Replacing the tie-broken tree by the average of tied optimal predictions, on the same labels, does not move terminal risk by an amount the intervals can separate from zero. The gaps between methods are in which points were labeled. They are not in the retrainer applied to a fixed labeled set. The Stage 4 dominance of an averaged final predictor was a different design, with the acquisition still using the tie-broken tree, and it is not what Stage 6 measured as a win.

**What is not identified.** The bootstrap committee and the Rashomon committee differ in which trees they contain and in how those trees are scored. The pilot does not cross those factors. It does not score a Rashomon set with bootstrap resampling, and it does not score bootstrap trees with a Gibbs weight. The one-step check holds the labeled set fixed and changes only the first query, and those intervals contain zero, so a changed score is not shown to change the next tree. Many paired intervals in Section 3 contain zero. Those cells are inconclusive. They are not evidence that the methods are equivalent, and they are not evidence for one of the three mechanisms.

The part that is identified is the small-`ε` failure: the committee is too small to have a variance, and the index rule then spends the query. The part that is identified at large `ε` and large `β` is that Gibbs concentration changes the ranking and does not improve the curve. The part that is identified about the retrainer is that sharing it, and averaging its ties, does not account for the gaps. The part that remains open is whether a different committee, built at the same `ε` and `β`, would have scored a better query.

## 9. Established results, negative findings, limitations, and open questions

### Established results

On Design B, depth 2, `n = 8`, uniform feature distribution, and `λ = 1/20`, with the final tree chosen by lowest `J`, then fewer leaves, then structure order:

- Deterministic bootstrap, one tie-broken tree per resample, has risk `401,987,131 / 754,974,720 = 0.532451`.
- Uniform draw among optimal structures has risk `73,613,267 / 150,994,944 = 0.487521`.
- Variance of the averaged optimal prediction has risk `1,300,944,011 / 2,642,411,520 = 0.492332`. This law is not on the path between the first two.
- Passive risk is `0.534390`. UNREAL at `ε = 0` is `0.658417`. UNREAL at `ε = 1` is `0.518647`.

UNREAL at `ε = 1` beats the deterministic law and passive learning. It loses to both laws that keep every optimal tree. The same split holds at `λ ∈ {1/25, 1/20, 3/50}`. The joint advantage over a mixture that puts weight `α` on the uniform-within-resample law is six components at `λ = 1/20`, not an interval. The longest initial segment ends near `α = 0.076`. There is no joint advantage at `α = 1`. At `λ = 1/100` the joint area of the unit square is zero. `ε = 0` is worse than every baseline at every penalty in that grid.

Averaging the predictions of tied final trees, while the acquisition still uses the tie-broken tree, is a different estimand. On that Stage 4 block the favorable set is the whole of `[0, 1]`. That statement is about the evaluated predictor.

Optimal-tree ties are common on that design: the acquisition-eligible tie probability at `λ = 1/20` is about 0.628. The two bootstrap laws disagree on about 36% of the population. No partition by which response regimes are present is favorable against every law.

### Negative findings

Stages 2 and 3, on the four-atom family, do not show a broader one-step advantage. Enlarging `ε` grows committees and, on those designs, does not change the selected query. The only prespecified cell with a strict advantage over both of its baselines inside `(0, 1]` is the cell Stages 4 and 5 then decomposed, and that advantage is against the deterministic law.

The Stage 5 noise pilot does not estimate the exact risk 0.518647. Structural ties survive `σ = 0.75`. On Design B at `n = 8`, the paired intervals against the uniform-within-resample law contain zero. At `n = 20` the paired bootstrap intervals contain zero.

Stage 6, under the rule in Section 2, does not show a practical excess-risk advantage for UNREAL or normalized BREAL over randomized bootstrap ERM or unweighted RF-QBC. Small Rashomon sets often have no disagreement. Large `β` concentrates a diverse committee, changes queries, and does not improve the next optimal tree. The two intervals that separate BREAL from UNREAL favor UNREAL.

Study 0’s RMSE advantages against random querying stand as available-case test-error results. They are not a certificate against randomized bootstrap, and they are not excess-risk results.

### Limitations

The exact population is one design, eight atoms, depth 2, and four penalties. The noise pilot is 48 replications of one query on that same support. Stage 6 is four synthetic processes, depth 2, three frozen cuts, `λ = 0.01`, and a 20-draw bootstrap. `λ = 0.01` is the historical practical penalty and also the exact-study penalty with no joint advantage in the unit square. The pilot did not move it to `1/20` after seeing the risks. The indicator class does not contain the true cut at 0. Bootstrap scores are Monte Carlo even though each resample’s optimal set was exhausted. Study 0 fits are uncertified, and unfinished UNREAL runs are absent from its averages. Intervals that contain zero are inconclusive.

### Open questions

These are questions. They are not a decision to run the corresponding experiment.

1. Does any committee built at fixed `ε` and `β` score a better query than weighted variance, once the set has more than one distinct prediction?
2. How much of the gap between Rashomon QBC and randomized bootstrap is the set of trees, and how much is the score applied to a shared set?
3. Does the exact advantage over deterministic bootstrap survive a feature distribution and a penalty that were stated before the design was inspected, outside Design B?
4. Can frozen cuts be chosen so that a realizable depth-2 mean is in the model class, without using test labels and without recutting after every query, and does the comparison change when the approximation error is removed?
5. Which part of the Study 0 RMSE gap against random querying remains after the metric is excess risk, the unfinished runs are counted, and the baseline is randomized bootstrap?

Until those are separated, the accurate claim is the narrow exact advantage over deterministic tie-broken bootstrap, together with the absence of that advantage against a bootstrap that keeps every optimal tree, and the absence of a practical excess-risk advantage on the Stage 6 pilot.
