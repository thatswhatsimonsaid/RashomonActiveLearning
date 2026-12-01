# Regression REAL — Stage 3 report

Study 0 and the Stage 2 report are unchanged. This report continues from Stage 2 commit `c427457759e0f6961df6d3c792221366dad7865b` on `cursor/regression-stage2-verify-1542` (PR #26). PR #26 has no GitHub Actions workflows and no check runs, so there was no CI result to wait for. No new cluster job was submitted, and the depth-4 solver probe from Stage 2 was not repeated.

The question is when structural uncertainty in the regression Rashomon set carries one-step acquisition information beyond the variability of bootstrap empirical risk minimization, and when it does not. On the exact four-atom problem it does not. On the two prespecified three-feature problems it does not at epsilon 0. One prespecified cell, Design B at n = 8 and λ = 0.05, has a strict unconditional advantage over both baselines on a fragmented subset of (0.65, 1]. That advantage is absent at epsilon 0, absent at λ = 0.01, and absent from Design A inside [0, 1].

Primary rules, kept common:

- Uniform structural Rashomon QBC (UNREAL). The committee is every legal depth-at-most-2 tree with objective at most `(1 + ε) · optimal`, plus `1e-7`. The score is the variance of the fitted leaf predictions. The primary tie-break is the smallest atom index, tolerance `1e-12`.
- Exact global bootstrap ERM QBC. Each multinomial draw contributes its penalized ERM, with that draw’s own SST in the penalty. The same index tie-break is primary.
- Uniform passive querying among unseen atoms.

The final predictor is the same ERM for every method: lowest objective within `1e-8`, then fewer leaves, then structure order. Uniform acquisition tie-breaking is a sensitivity analysis applied to both UNREAL and bootstrap. The oracle post-query risk is an information-value diagnostic. Two bootstrap ablations are labeled as diagnostics and are not the primary comparator: bootstrap conditional on retaining every originally observed atom, and bootstrap that uses the original sample’s SST in the penalty.

Risk is population squared error after one query. A state with no unseen atom keeps the initial ERM for every method. The unconditional risk difference therefore equals the conditional difference times the probability that a query exists. The largest identity gap in the saved grid is on the order of `1e-16`.

## 1. Corrected Stage 2 interpretation

Stage 2 reported conditional risk, given that at least one atom is still unseen. The summary that depth-two UNREAL has the highest risk in every design is wrong. Depth-two UNREAL is never the best of the three primary rules. It beats passive on `mass_on_11` at every recorded sample size, and it loses to bootstrap there by a small margin. On the other four depth-two populations the order is passive, then bootstrap, then UNREAL.

The conditional numbers below match Stage 2. They are depth 2, λ = 0.05, ε = 0.

| Population | n | P(query) | UNREAL | Bootstrap | Passive |
|---|---:|---:|---:|---:|---:|
| uniform | 4 | 0.90625 | 0.383620689655 | 0.314655172414 | 0.241379310345 |
| uniform | 6 | 0.619140625 | 0.129731861199 | 0.096608832808 | 0.078864353312 |
| uniform | 8 | 0.3770751953 | 0.052160893493 | 0.037269342829 | 0.031401748139 |
| mass_on_11 | 4 | 0.9832 | 0.251505288853 | 0.246948738812 | 0.418836452400 |
| mass_on_11 | 6 | 0.92608 | 0.176243089150 | 0.175444885971 | 0.240580079475 |
| mass_on_11 | 8 | 0.84579112 | 0.131451188563 | 0.131249909552 | 0.147516587784 |

Unconditional risk puts the no-query states back in, with the shared initial predictor. On the uniform design the initial risk on those states is 0, so unconditional risk equals conditional risk times P(query).

| Population | n | UNREAL | Bootstrap | Passive | Oracle |
|---|---:|---:|---:|---:|---:|
| uniform | 4 | 0.34765625 | 0.28515625 | 0.21875 | 0.0703125 |
| uniform | 6 | 0.080322265625 | 0.059814453125 | 0.048828125 | 0.01611328125 |
| uniform | 8 | 0.019668579102 | 0.014053344727 | 0.011840820313 | 0.003936767578 |
| mass_on_11 | 4 | 0.24728 | 0.24280 | 0.41180 | 0.09696 |
| mass_on_11 | 6 | 0.163215 | 0.162476 | 0.222796 | 0.047088 |
| mass_on_11 | 8 | 0.111180 | 0.111010 | 0.124768 | 0.023060 |

Check on the uniform n = 4 cell: the conditional UNREAL–passive gap is 0.142241379310, times 0.90625 is 0.12890625, which is the unconditional gap. The same identity holds for bootstrap and for every other saved cell. λ = 0.01 reproduces these uniform acquisition risks exactly. Section 8 lists every population.

The `mass_on_11` win over passive is a tie-break, not a variance ranking. Under uniform acquisition ties, UNREAL’s unconditional risk equals passive on every four-atom population and sample size. Section 2 records that comparison.

## 2. Tie-breaking and failure decomposition

Eligible atoms are the atoms with count 0. Each initial count state falls in one category:

- `no_eligible`: every atom has been seen. All methods keep the initial predictor.
- `exactly_one`: one unseen atom, so every rule queries it.
- `zero_variance`: two or more unseen atoms and every UNREAL score is at most `1e-12`.
- `tied_positive`: the largest UNREAL score is positive and at least two atoms attain it.
- `unique_maximizer`: two or more unseen atoms and one of them uniquely maximizes the score.

The category probabilities below are for the uniform four-atom design, λ = 0.05, ε = 0. They sum to 1. The gaps are probability-weighted contributions to the unconditional risk difference. A positive gap means UNREAL has higher risk.

| n | Category | Probability | Gap vs passive | Gap vs bootstrap |
|---:|---|---:|---:|---:|
| 4 | exactly one | 0.5625 | 0 | 0 |
| 4 | no eligible query | 0.09375 | 0 | 0 |
| 4 | zero variance | 0.234375 | 0.07421875 | 0.03125 |
| 4 | positive tie | 0.109375 | 0.0546875 | 0.03125 |
| 4 | unique maximizer | 0 | 0 | 0 |
| 6 | exactly one | 0.52734375 | 0 | 0 |
| 6 | no eligible query | 0.380859375 | 0 | 0 |
| 6 | zero variance | 0.0615234375 | 0.0163574219 | 0.0102539063 |
| 6 | positive tie | 0.0302734375 | 0.0151367188 | 0.0102539063 |
| 6 | unique maximizer | 0 | 0 | 0 |
| 8 | exactly one | 0.3537597656 | 0 | 0 |
| 8 | no eligible query | 0.6229248047 | 0 | 0 |
| 8 | zero variance | 0.0155639648 | 0.0039520264 | 0.0028076172 |
| 8 | positive tie | 0.0077514648 | 0.0038757324 | 0.0028076172 |
| 8 | unique maximizer | 0 | 0 | 0 |

The whole UNREAL–passive gap on this design is the two tie categories. There is no unique maximizer at any grid epsilon, so the disadvantage is not a unique-score phenomenon here. The same category probabilities appear at ε = 1. The other four-atom populations also have unique-maximizer probability 0 at ε = 0.

For a tied UNREAL score the table in each example records four post-query risks: the smallest-index rule, the uniform average over the tied atoms, and the minimum and maximum among those atoms. On `(4, 0, 0, 0)` the three tied risks are 1.0, 3.5, and 8.5. The index rule returns 8.5 and the uniform rule returns 3.5, which equals passive. On `(0, 2, 2, 0)` the tied risks are 0 and 1. The index rule returns 1.

Uniform acquisition ties, unconditional risk, uniform four-atom design, ε = 0:

| n | UNREAL index | UNREAL uniform | Bootstrap index | Bootstrap uniform | Passive |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.34765625 | 0.21875 | 0.28515625 | 0.21875 | 0.21875 |
| 6 | 0.080322265625 | 0.048828125 | 0.059814453125 | 0.048828125 | 0.048828125 |
| 8 | 0.019668579102 | 0.011840820313 | 0.014053344727 | 0.011840820313 | 0.011840820313 |

Once both active rules draw uniformly inside their argmax sets, they match passive. The smallest-index rule is the entire gap versus passive. Bootstrap’s remaining advantage under the index rule is that its argmax is hurt less by that rule. The final ERM tie-break was not changed.

On `mass_on_11` the index rule is lucky. At n = 4 the unconditional risks are UNREAL 0.24728, bootstrap 0.24280, passive 0.41180. The uniform-tie versions are UNREAL 0.41180 and bootstrap 0.46556. UNREAL’s advantage over passive disappears, and uniform-tie bootstrap becomes worse than passive. The same pattern holds at n = 6 and n = 8. Section 7 gives the state that produces the luck.

## 3. Bootstrap variance decomposition

For each eligible atom the bootstrap winner is a discrete law on canonical trees. The group key is the structure text together with the prediction vector. The law of total variance splits the predictive variance:

`total = between-structure variance + within-structure variance`.

The numerical gap is below `1e-14` on every saved cell, and the runner rejects a gap above `1e-6`. Shares below are weighted by probability times total variance, uniform design, λ = 0.05, ε = 0.

| Design | n | Between | Within | P(a draw drops an observed atom) |
|---|---:|---:|---:|---:|
| four-atom | 4 | 0.907 | 0.093 | 0.514 |
| four-atom | 6 | 0.980 | 0.020 | 0.507 |
| four-atom | 8 | 0.995 | 0.005 | 0.452 |
| Design A | 4 | 0.874 | 0.126 | 0.702 |
| Design A | 6 | 0.930 | 0.070 | 0.773 |
| Design A | 8 | 0.928 | 0.072 | 0.796 |
| Design B | 4 | 0.857 | 0.143 | 0.702 |
| Design B | 6 | 0.888 | 0.112 | 0.773 |
| Design B | 8 | 0.888 | 0.112 | 0.796 |

Most of the bootstrap score is variation across structures. Variation of leaf means inside one structure is the smaller share, and it shrinks with n on the four-atom problem.

Two diagnostics separate the remaining mechanisms. Both keep the index tie-break. “Support” renormalizes the bootstrap law onto draws that still contain every originally observed atom. “Fixed SST” uses the original sample’s SST in every draw’s complexity penalty. Standard global bootstrap remains the primary comparator.

On the uniform four-atom design and on Design A, at every n and at ε = 0, the support-conditional bootstrap has the same unconditional risk as index UNREAL, and the fixed-SST bootstrap has the same unconditional risk as standard bootstrap. The bootstrap–UNREAL gap on those designs is the omission of observed atoms. Dropping an observed atom changes which structure wins. Rescaling the penalty by the resampled SST does not move the acquisition risk. Within-structure leaf noise is present and is not the source of the risk gap.

Design B is different in degree, not in direction. At n = 4, λ = 0.05, support-conditional risk is 2.4058 against index UNREAL 2.2288 and standard bootstrap 2.0034. Forbidding omission makes bootstrap worse than UNREAL. Fixed SST still matches standard bootstrap at n = 4. At n = 6, λ = 0.05, fixed SST is 0.90205 against standard 0.90273. At n = 8, λ = 0.05, fixed SST is 0.52439 against standard 0.53245, a shift of about 0.008, while support-conditional risk is 0.6824, worse than UNREAL’s 0.6584. Data-dependent SST is a small effect on that one cell. Omission remains the reason standard bootstrap beats UNREAL.

## 4. Zero-SST analysis

SST is `Σ y² − (Σ y)² / n` on the observed rows. When every observed row has the same label, SST is 0, the optimal objective is 0, and the multiplicative bound `(1 + ε) · optimal` stays 0 at every epsilon. A tree with positive objective never enters. The primary Rashomon definition was not changed to remove this.

On the uniform four-atom design the zero-SST probability equals the zero-objective probability.

| n | P(SST = 0) | Risk gap vs passive | Risk gap vs bootstrap |
|---:|---:|---:|---:|
| 4 | 0.0703125 | 0.01953125 | 0 |
| 6 | 0.0161132813 | 0.0012207031 | 0 |
| 8 | 0.0039367676 | 0.0000762939 | 0 |

Counts `(4, 0, 0, 0)` and `(2, 2, 0, 0)` have SST 0. The committee is the constant model at ε = 0 and at ε = 1. The first extra structure, the first disagreement, and any change in the query or the risk are absent. On `(4, 0, 0, 0)` the index rule still selects the worst tied atom, so the state contributes to the passive gap. On `(2, 2, 0, 0)` both eligible atoms have post-query risk 1, so the tie is harmless. Bootstrap matches UNREAL on these states because its score is also flat; the gap versus bootstrap in the table is 0.

Positive SST with a single prediction signature is a separate and larger silent committee. The bound can grow, but at ε = 0 there is nothing to disagree about.

| Design | n | Probability | Gap vs passive | Gap vs bootstrap |
|---|---:|---:|---:|---:|
| four-atom uniform | 4 | 0.5390625 | 0.0546875 | 0.03125 |
| four-atom uniform | 6 | 0.6899414063 | 0.0151367188 | 0.0102539063 |
| four-atom uniform | 8 | 0.8114318848 | 0.0038757324 | 0.0028076172 |
| Design A | 4 | 0.4248046875 | 0.0719075521 | 0.095703125 |
| Design B | 4 | 0.250000 | 0.2588216146 | −0.0063476563 |

On Design B at n = 4 this class already favors UNREAL over bootstrap by a small amount and still loses to passive. The zero-SST class is not the main failure. Committees with one prediction are.

## 5. Exact epsilon transitions

For every count state the audit records the entry tolerance of every legal tree, `max(0, objective / optimal − 1)`, with optimal 0 handled separately: a positive-objective tree never enters, and a zero-objective tree is present at 0. Thresholds within `1e-10` are merged. Five first-passage values are stored. `None` means the event never occurs in the finite model class.

Representative four-atom states, λ = 0.05:

| Counts | SST | Optimal | First extra structure | First disagreement | First new maximizer set | First new query | First new risk |
|---|---:|---:|---:|---:|---:|---:|---:|
| (1, 1, 1, 1) | 18 | 2.7 | 1/3 | 11/27 | never | never | never |
| (4, 0, 0, 0) | 0 | 0 | never | never | never | never | never |
| (2, 2, 0, 0) | 0 | 0 | never | never | never | never | never |
| (0, 2, 2, 0) | 9 | 0.9 | 9.5 | 0 | never | never | never |
| (3, 0, 1, 0) | 6.75 | 0.675 | 9.5 | 9.5 | 9.5 | 9.5 | 9.5 |
| (0, 3, 1, 0) | 6.75 | 0.675 | 9.5 | 0 | never | never | never |

`(1, 1, 1, 1)` has no unseen atom. The saturated four-leaf tree enters at 1/3 and the depth-1 split on X1, objective 3.8, is the first new prediction, at 11/27 ≈ 0.4074. Neither event can change a query. `(0, 2, 2, 0)` already disagrees at ε = 0, and widening the bound out to 9.5 does not change the argmax. `(3, 0, 1, 0)` is silent until 9.5, where the structure, the disagreement, the argmax, the query, and the risk all move together. Values above 1 are mechanism diagnostics. They are not a proposed operating point.

Population mass of the first passage, uniform four-atom design, λ = 0.05, n = 4. The “never” column for an extra structure equals the zero-objective mass.

| Event | At 0 | In (0, 1] | Above 1 | Never |
|---|---:|---:|---:|---:|
| Extra structure | 0 | 0.5625 | 0.3671875 | 0.0703125 |
| Nonzero disagreement | 0.390625 | 0.375 | 0.1640625 | 0.0703125 |
| Maximizer set changes | 0 | 0 | 0.09375 | 0.90625 |
| Selected query changes | 0 | 0 | 0.046875 | 0.953125 |
| Population risk changes | 0 | 0 | 0.03125 | 0.96875 |

At n = 6 and n = 8 the risk-change mass inside (0, 1] is still 0. The in-unit mass of an extra structure rises to 0.835 and 0.935. Epsilon in [0, 1] adds trees and, on a large fraction of states, adds disagreement. It does not change the selected query or the population risk on this design. The two, four, and six aggregate risk events at n = 4, 6, and 8 all sit above 1, and none of them puts UNREAL strictly below both baselines. The advantage set is empty at every epsilon, including the diagnostic range above 1. λ = 0.01 moves some structure entries from (0, 1] into the range above 1 and leaves the query and risk buckets unchanged.

## 6. Results for both three-feature DGPs

X1, X2, and X3 are independent Bernoulli(0.5). Both responses are noiseless and realizable by a depth-2 tree. The one-each sample of all eight atoms has SSE 0 and predicts the response exactly. Atoms are ordered with X3 changing fastest.

Design A keeps the four-atom response and ignores X3:

- −2 if X1 = 0
- 1 if X1 = 1 and X2 = 0
- 3 if X1 = 1 and X2 = 1

Design B uses all three features:

- −3 if X1 = X2 = 0
- −1 if X1 = 0 and X2 = 1
- 1 if X1 = 1 and X3 = 0
- 4 if X1 = 1 and X3 = 1

Sampling and evaluation are uniform. Depth is 2. Sample sizes are 4, 6, and 8. Lambda is 0.01 and 0.05. The seven-point grid is the same as Stage 2, and every model-entry threshold is swept as well. n = 4 was completed and checked before n = 6 and n = 8. Every prespecified cell is reported, including the unfavorable ones.

Unconditional risk at ε = 0, λ = 0.05. P(query) is 1 at n = 4 and n = 6, and 0.9975967407 at n = 8.

| Design | n | UNREAL | UNREAL uniform | Bootstrap | Bootstrap uniform | Fixed SST | Support | Passive | Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 4 | 0.995117 | 0.590353 | 0.870117 | 0.575753 | 0.870117 | 0.995117 | 0.583566 | 0.070313 |
| A | 6 | 0.393661 | 0.203023 | 0.278122 | 0.178964 | 0.278122 | 0.393661 | 0.202844 | 0.016113 |
| A | 8 | 0.169515 | 0.079705 | 0.099870 | 0.064553 | 0.099870 | 0.169515 | 0.079736 | 0.003937 |
| B | 4 | 2.228760 | 1.897457 | 2.003418 | 1.849549 | 2.003418 | 2.405762 | 1.804106 | 0.556396 |
| B | 6 | 1.199797 | 1.013413 | 0.902733 | 0.881660 | 0.902047 | 1.347354 | 0.970577 | 0.227975 |
| B | 8 | 0.658417 | 0.556619 | 0.532451 | 0.528625 | 0.524387 | 0.682401 | 0.534390 | 0.127897 |

λ = 0.01 matches the Design A row exactly. Design B moves. At λ = 0.01 and ε = 0 the unconditional index risks are:

| n | UNREAL | Bootstrap | Passive | Support |
|---:|---:|---:|---:|---:|
| 4 | 2.217529 | 1.995605 | 1.795773 | 2.397949 |
| 6 | 1.055073 | 0.799656 | 0.834016 | 1.240425 |
| 8 | 0.506277 | 0.379546 | 0.379342 | 0.620376 |

At ε = 0, index UNREAL is worse than both baselines in every three-feature cell. Uniform tie-breaking removes most of the Design A gap and does not remove the Design B gap. On Design A the uniform-tie differences versus passive are +0.006787 at n = 4, +0.000179 at n = 6, and −0.000031 at n = 8. Uniform-tie bootstrap beats passive on Design A at every n. On Design B, uniform-tie UNREAL remains above passive: 1.897 against 1.804 at n = 4, 1.013 against 0.971 at n = 6, and 0.557 against 0.534 at n = 8.

Unique maximizers at ε = 0, λ = 0.05. The mean gap is the risk difference conditional on that category. A positive mean says UNREAL is worse.

| Design | n | Probability | Mean gap vs passive | Mean gap vs bootstrap |
|---|---:|---:|---:|---:|
| A | 4 | 0.087891 | 0 | 0 |
| A | 6 | 0.020599 | 0 | 0 |
| A | 8 | 0.003455 | 0 | 0 |
| B | 4 | 0.216797 | 0.247973 | 0.402027 |
| B | 6 | 0.136070 | 0.242961 | 0.528875 |
| B | 8 | 0.071877 | 0.241181 | 0.539968 |

On Design A, a unique UNREAL maximizer matches both baselines. The population loss is entirely ties, mostly zero-variance ties. On Design B the disadvantage survives a unique maximizer, at every n and at both lambda values. The λ = 0.01 mean gaps at n = 4 are 0.241 versus passive and 0.389 versus bootstrap.

An advantage interval is a range of epsilon on which the unconditional index-UNREAL risk is strictly below both baselines by more than `1e-9`. Risk is constant on each piece. Pieces do not overlap. Bootstrap and passive do not depend on epsilon, so a crossing is a drop in the UNREAL risk. The saved key `unit_interval` lists pieces whose left endpoint is below 1. `diagnostic_above_one` lists the rest. A missing right endpoint means no later entry threshold leaves the region; the model class is finite, so the risk stays at the recorded value for every larger epsilon.

| Design | n | λ | Pieces inside [0, 1) | Length inside [0, 1) | First diagnostic epsilon |
|---|---:|---:|---:|---:|---:|
| A | 4, 6 | 0.01 and 0.05 | 0 | 0 | none |
| A | 8 | 0.05 | 0 | 0 | 6.667 |
| A | 8 | 0.01 | 0 | 0 | 33.333 |
| B | 4 | 0.01 and 0.05 | 0 | 0 | none |
| B | 6 | 0.05 | 0 | 0 | none |
| B | 6 | 0.01 | 0 | 0 | 29.667 |
| B | 8 | 0.05 | 100 | 0.285127 | 0.651741, then continues above 1 |
| B | 8 | 0.01 | 0 | 0 | 1.814815 |

Design B, n = 8, λ = 0.05 is the one prespecified cell with a nonempty advantage set inside (0, 1]. The first piece is (0.651741, 0.653951), with UNREAL risk 0.532352 against bootstrap 0.532451 and passive 0.534390. The set is 100 separate pieces. The widest is (0.895095, 0.907801), length 0.0127. The length on which the margin against the closer baseline is at least 0.001 is 0.259. The length with margin at least 0.01 is 0.080. The smallest margin against bootstrap is 2.8e-5.

The seven-point grid misses every piece except the right endpoint. At ε = 0.5 the unconditional risks are UNREAL 0.545543, bootstrap 0.532451, passive 0.534390. At ε = 1 they are 0.518647, 0.532451, and 0.534390. The grid therefore shows a strict advantage only at ε = 1.

The category contributions explain the crossing. Gaps are probability-weighted.

| ε | Unique probability | Unique gap vs passive | Tie and zero-variance gap vs passive | Net vs passive |
|---:|---:|---:|---:|---:|
| 0 | 0.071877 | +0.017335 | +0.106691 | +0.124026 |
| 0.5 | 0.648483 | −0.020785 | +0.031937 | +0.011152 |
| 1 | 0.750553 | −0.024536 | +0.008793 | −0.015743 |

At ε = 0.5 the unique-maximizer states already favor UNREAL, and the remaining ties outweigh them. At ε = 1 the unique-maximizer contribution is large enough to put the average below both baselines. The same cell at λ = 0.01 is still worse than both baselines at ε = 1: UNREAL 0.414300, bootstrap 0.379546, passive 0.379342. Its first advantage is at 1.815, which is a mechanism diagnostic.

Design A at n = 8 and λ = 0.05 drops at ε = 0.5 from 0.169515 to 0.082337 and stays there at ε = 1. That beats bootstrap (0.099870) and loses to passive (0.079736). The first time it undercuts both is ε = 6.667. No Design A cell has an advantage interval inside [0, 1].

The richer response in Design B does create strict unconditional advantages on a nonempty subset of (0, 1], in one of the twelve three-feature cells. It does not create them at the prespecified epsilon-0 comparison, and it does not create them on Design A. The data-generating process was not altered after seeing these results.

## 7. Examples of successful and unsuccessful acquisition

Atoms of the four-atom design are `(0,0), (0,1), (1,0), (1,1)` with labels −2, −2, 1, 3. Design B atoms, X3 fastest, have labels −3, −3, −1, −1, 1, 4, 1, 4.

**Index tie selects the worst atom.** Counts `(4, 0, 0, 0)`, uniform evaluation, probability 1/256. SST is 0 and the committee is the constant model. The three unseen atoms tie at score 0. Their post-query risks are 1.0, 3.5, and 8.5. The index rule returns 8.5, the uniform rule returns 3.5, and the oracle is 1.0. Passive equals the uniform rule. Bootstrap makes the same choice. This state, and its symmetric copy `(0, 4, 0, 0)`, are the largest single contributions to the uniform four-atom gap.

**Positive variance, and the index rule still selects the worse atom.** Counts `(0, 2, 2, 0)`. Two trees already disagree at ε = 0. The tied post-query risks are 0 and 1. Index UNREAL and index bootstrap both return 1. Uniform ties return 0.5, which equals passive, and the oracle is 0. The first extra structure enters at 9.5 and the query never changes.

**A silent Rashomon committee, and bootstrap is not silent.** Counts `(3, 0, 1, 0)`. UNREAL’s score is 0 on both unseen atoms, so the index rule queries atom 1 and the post-query risk is 1. Passive averages to 0.5. Bootstrap’s score is positive because some resamples drop an observed atom and crown a different tree; its index query has risk 0, which is the oracle. All five epsilon events for this state occur at 9.5.

**Unique structural disagreement selects a duplicate label.** Design B counts `(0, 0, 1, 0, 1, 2, 0, 0)`. The observed labels are one −1, one 1, and two 4s. SST is 18 and four trees share the optimal objective 2.7. Their predictions on the missing atom `(0,1,1)` are −1, −1, 4, 4, variance 6.25. On the missing atom `(0,0,1)` they are −1, 4, 4, 4, variance 4.6875. UNREAL’s unique maximizer is `(0,1,1)`, whose true label −1 repeats a label already in the sample. The post-query risk is 1.0. Bootstrap ties `(0,0,1)` and `(0,1,1)`. The index rule takes `(0,0,1)`, true label −3, and the risk is 0. Uniform bootstrap averages those two queries to 0.5. Passive is 0.6 and the oracle is 0. The maximizer is unique, so uniform tie-breaking does not move UNREAL. The structural score prefers the atom where the current perfect fits disagree, and that atom is the less informative one.

A second unique-maximizer failure is Design B counts `(0, 1, 1, 0, 0, 0, 0, 2)`. Six optimal signatures, eligible atoms `{0, 3, 4, 5, 6}`. Index and uniform UNREAL both have risk 2.75. Bootstrap’s maximizer has risk 2.25 under either tie-break. Passive is 1.9 and the oracle is 0. Both active rules miss the oracle, and the unique UNREAL query misses by more.

**The mass_on_11 improvement is the same tie-break running in the other direction.** Counts `(0, 0, 0, 4)` have probability 0.2401 under `mass_on_11`. SST is 0. The three unseen atoms tie. The smallest index has post-query risk 0.4, which equals the oracle. The uniform average and passive are 1.4. The maximum tied risk is 3.4. Bootstrap selects the same atom. This one state contributes −0.2401 to the UNREAL–passive gap and outweighs states such as `(0, 1, 0, 3)`, where the same index rule returns 0.4 against a passive risk of 0.2. Under uniform evaluation the same count state is only one draw in 256, and the symmetric all-mass states on `(0,0)` and `(0,1)` dominate with the harmful tie.

**Design A agrees with the baselines when the score is unique.** At n = 4, λ = 0.05, ε = 0, the unique-maximizer probability is 0.0879 and both mean gaps are 0. The population loss is the zero-variance and positive-tie mass.

**The late Design B advantage.** At n = 8, λ = 0.05, ε = 1, the unique-maximizer probability is 0.751 and its mean gap is −0.0327 versus passive and −0.0363 versus bootstrap. That contribution exceeds the remaining tie damage, and the unconditional risks are 0.5186, 0.5325, and 0.5344. The same comparison at ε = 0 has unique-maximizer probability 0.072 and a positive mean gap. Widening the committee is what creates the advantage, and it creates it only after ε passes about 0.65, only at λ = 0.05, and only as a union of short intervals.

## 8. Exact conditional and unconditional risk comparisons

Section 1 gives the depth-two four-atom conditional risks that Stage 2 reported, and the matching unconditional risks for the uniform design and `mass_on_11`. The identity `unconditional gap = conditional gap × P(query)` holds for passive and for index bootstrap on every cell, with a numerical gap below `1e-15`.

Unconditional index risks at ε = 0, λ = 0.05, every four-atom population. Uniform-tie UNREAL equals passive in each row.

| Population | n | UNREAL | Bootstrap | Passive | Oracle |
|---|---:|---:|---:|---:|---:|
| uniform | 4 | 0.347656 | 0.285156 | 0.218750 | 0.070312 |
| uniform | 6 | 0.080322 | 0.059814 | 0.048828 | 0.016113 |
| uniform | 8 | 0.019669 | 0.014053 | 0.011841 | 0.003937 |
| mass_on_00 | 4 | 1.021160 | 0.911080 | 0.473000 | 0.163920 |
| mass_on_00 | 6 | 0.573453 | 0.463951 | 0.280336 | 0.104858 |
| mass_on_00 | 8 | 0.328154 | 0.241564 | 0.168808 | 0.067109 |
| mass_on_11 | 4 | 0.247280 | 0.242800 | 0.411800 | 0.096960 |
| mass_on_11 | 6 | 0.163215 | 0.162476 | 0.222796 | 0.047088 |
| mass_on_11 | 8 | 0.111180 | 0.111010 | 0.124768 | 0.023060 |
| mass_on_x1_0 | 4 | 0.376400 | 0.335440 | 0.245440 | 0.163920 |
| mass_on_x1_0 | 6 | 0.147879 | 0.131905 | 0.122282 | 0.104858 |
| mass_on_x1_0 | 8 | 0.076242 | 0.071393 | 0.071020 | 0.067109 |
| mass_on_x1_1 | 4 | 0.327119 | 0.300659 | 0.225482 | 0.053357 |
| mass_on_x1_1 | 6 | 0.083549 | 0.077447 | 0.049353 | 0.006168 |
| mass_on_x1_1 | 8 | 0.021340 | 0.020074 | 0.011586 | 0.000722 |

Uniform-tie bootstrap is not equal to passive except on the uniform population. At n = 4 it is 0.4192 on `mass_on_00` (better than passive), 0.4656 on `mass_on_11` (worse), 0.2262 on `mass_on_x1_0` (better), and 0.2843 on `mass_on_x1_1` (worse). The index rule and the population interact. The uniform population is the one on which uniform tie-breaking makes the two active rules and passive agree.

The three-feature unconditional table is in Section 6. Conditional risk equals unconditional risk at n = 4 and n = 6 because a query always exists. At n = 8, P(query) = 0.9975967407 and the conditional values are the unconditional values divided by that probability, up to the shared initial risk on the no-query states. For Design B, λ = 0.05, n = 8, the conditional index risks are UNREAL 0.660003, bootstrap 0.533734, and passive 0.535678.

Across the seven-point grid the four-atom unconditional risks do not move. Design A at λ = 0.05 moves only at n = 8, and only between ε = 0.2 and ε = 0.5: index UNREAL goes from 0.169515 to 0.082337, which is below bootstrap and above passive. Design B at n = 8, λ = 0.05, is above both baselines through ε = 0.5 and below both at ε = 1. Design B at n = 6, λ = 0.05, stays above both through ε = 1 (UNREAL 0.9993, bootstrap 0.9027, passive 0.9706). Design B at λ = 0.01 stays above both through ε = 1 at n = 6 and n = 8.

## 9. Runtime, tests, and reproduction commands

The exact run enumerates every composition of n into 4 or 8 atoms, caches fitted trees by count state, and never calls PySORTD. Completeness is the independent enumeration, which matches the Stage 2 enumerator on the audited counts `(1,1,1,1)`, `(3,0,1,0)`, `(4,0,0,0)`, `(2,2,0,0)`, `(2,1,1,0)`, and `(0,3,1,0)`. `is_exhausted` is read from `ConstructRashomonSet` in `experiments/study3_regression/stage3/solver_flags.py`: it starts true, stays true when a bundle exceeds the bound, and becomes false when a bundle meets the tree cap or the clock is already outside the limit. The size is incremented by the whole bundle before the cap is tested. `is_complete_enumaration` is the one-second clock and is not used as a certificate. The unit tests cover a bound stop, a bundle that jumps a cap of 5 with reported size 8, and a clock failure. No solver call in this stage can return the millions of trees seen in the Stage 2 depth-4 probe.

The saved run finished at 2:34 PM Pacific on December 1, 2026. Summed cell time is 176.4 seconds. Four-atom cells take 0.01 to 0.16 seconds. Design A and Design B take about 0.3 to 0.8 seconds at n = 4, 3 to 6 seconds at n = 6, and 30 to 49 seconds at n = 8. The runner checks that category probabilities sum to 1, that the variance decomposition gap is below `1e-6`, and that every identity gap is below `1e-7`.

```bash
python3 -m pytest src/tests/test_stage2.py src/tests/test_stage3.py
python3 -m experiments.study3_regression.stage3.run_stage3
```

`src/tests/test_stage3.py` has nine tests: enumerator agreement, the zero-SST bound, realizability of both three-feature responses, the unconditional identity and the Stage 2 conditional values, the `mass_on_11` comparison, the four acquisition categories, the variance decomposition, non-overlapping advantage pieces, and the Rashomon exit flag. Together with the ten Stage 2 tests, the suite is 19 tests. Outputs are `experiments/study3_regression/stage3/output/stage3_summary.json`, `four_atom_risk.png`, and `three_feature_risk.png`. The four-atom figure shows conditional and unconditional risk at ε = 0 on the uniform design. The three-feature figure shows index UNREAL against the seven-point grid; its horizontal lines are the n = 4 passive and bootstrap risks only.

## 10. Recommended next steps

These findings should be reviewed before any calibration, noise model, real-data run, or multi-round simulation.

Structural disagreement is a useful one-step signal, beyond bootstrap fitting variability, in one examined place: Design B, n = 8, λ = 0.05, on a fragmented subset of (0.65, 1] with total length 0.285, and at the grid point ε = 1. Everywhere else in the prespecified grid, index UNREAL is worse than at least one baseline, and at ε = 0 it is worse than both. The four-atom loss to passive is the smallest-index tie-break on flat or tied scores. The loss to bootstrap is resampling that drops observed atoms and changes the winning structure. Leaf-mean noise inside a structure, and data-dependent SST, do not account for that gap. On Design B the same unique-maximizer comparison is already unfavorable at ε = 0, so the failure is not only ties.

A next experiment that would still be exact, if one is requested, is a common acquisition tie-break other than the smallest index, scored on these same states. Uniform ties are already computed. They erase the four-atom gap versus passive and leave the Design B gap in place. Changing the Rashomon multiplier so that a zero objective has a positive absolute tolerance would be a different method; this stage keeps the multiplicative definition. Gibbs weighting, Gaussian noise, continuous features, multi-round querying, and the 25-dataset grid are outside this stage.
