# Regression REAL — Final research report

December 8, 2026. This note closes the regression investigation. It adds no experiment and no acquisition function. Stages 0–9, their code, and their numerical records are unchanged. Full tables stay in the stage reports named in the reproducibility index.

The defensible conclusion is narrow. The formulations we investigated have not demonstrated a reliable advantage over strong bootstrap-based competitors. That is not a theorem that regression REAL can never outperform bootstrap.

## Advisor-facing summary

The program asked whether enumerating near-optimal cost-complex regression trees, and querying where those trees disagree, reduces excess risk faster than bootstrap empirical risk minimization. The answer, for the committees and scores we actually built, is that it does not do so reliably.

One exact result is favorable and fragile. On Design B, eight binary atoms, depth 2, eight observations, and penalty `λ = 1/20`, uniform UNREAL at `ε = 1` has one-step population risk `171,309,889 / 330,301,440 ≈ 0.518647`. Deterministic tie-broken bootstrap has `0.532451` and passive querying has `0.534390`. The favorable tolerances are a fragmented subset of `(0, 1]`, beginning at `131/201`. At `ε = 0` the same cell has UNREAL risk `0.658417`, worse than both baselines. Replacing the bootstrap tie-break by a uniform draw among optimal structures on each resample drops the bootstrap risk to `0.487521`, below UNREAL. Scoring the variance of the averaged optimal prediction drops it to `0.492332`, also below UNREAL. The apparent win was a comparison with a bootstrap that throws tied trees away.

On continuous problems the practical rules do not separate from randomized bootstrap or from an unweighted random forest in the way a methods paper would need. The Stage 6 advantage rule — both the terminal and the integrated paired intervals entirely below zero, on more than one data-generating process — is empty. The one Stage 6 terminal separation, UNREAL at `ε = 0.5` on Gaussian noise, does not reappear in an independent 100-replication sample. Integrated variance reduction does not repair the score. Leaf-parameter uncertainty, either as the objective ellipsoid or as `σ² / n_l`, does not repair the committee. On a jump that sits outside the frozen quantile grid, Rashomon disagreement raises excess risk relative to randomized bootstrap.

Study 0’s available-case RMSE advantages against uniform random querying stand as a feasibility result. They are not excess-risk results, the unfinished UNREAL runs are absent, and the reanalysis did not include randomized bootstrap.

What should be kept is the verified objective, the three bootstrap laws, the Design B arithmetic, and the negative cross of committee against score. What should not be claimed is a practical regression REAL method.

## How to read the evidence

Four kinds of statement appear below. They are not interchangeable.

| Kind | What it is | Where it lives |
| --- | --- | --- |
| Mathematical | An identity, a rational population risk, or a closed-form moment. No sampling error. | Stages 2–5 on binary atoms; the Stage 8 rank-1 reduction; the Stage 9 ellipsoid |
| Exploratory simulation | A prespecified Monte Carlo whose result was not then confirmed on a fresh seed stream | Study 0; the Stage 5 noise pilot; Stage 6; the Stage 7 depth-3 and real-data blocks; Stage 8 |
| Independent confirmation | The same cell, a new seed stream, a rule stated before the new risks were seen | Stage 7, Gaussian noise, 100 replications |
| Unresolved | A question the records do not answer | The last section of this note |

An interval that contains zero is inconclusive. It is not evidence that two methods match.

## Original hypothesis and motivation

Classification REAL builds a committee by enumerating the Rashomon set of near-optimal sparse trees, then queries a point where those trees disagree. The regression program asked whether the same idea works for cost-complex regression trees.

The motivating hope had three parts. Near-optimal regression trees would disagree on inputs whose labels change the fit. That disagreement would be a better acquisition signal than the variability of bootstrap empirical risk minimization, and better than a random forest. A Gibbs weighting of the same set, normalized BREAL, might improve on the uniform committee when many trees are only barely tolerable.

Study 0 was the exploratory version of that hope: 25 datasets, 25 seeds, depth and penalty chosen by leave-one-out, thresholds recut after every query, and test RMSE on the runs that finished. Later stages replaced that design with a verified objective, exact one-step populations, and then controlled learning curves with a shared final tree. Each stage kept the earlier negative cells. None of them searched for a data-generating process after seeing a loss.

## The verified objective and the Rashomon set

PySORTD commit `d987ddfa9b0e019a7995d1b1613c22da32410d75` minimizes cost-complex squared error. With the leaf penalty on,

```
SST = Σ_i y_i² − (Σ_i y_i)² / n,
J(T) = SSE(T) + λ · SST · |leaves of T|.
```

Each leaf predicts the weighted training mean of the rows that reach it. Alternative leaf constants are not enumerated by the solver. Equal feature rows are merged and their weights are summed, so a bootstrap weight changes both the residual sum of squares and the penalty scale.

The `ε`-Rashomon set is the set of trees the solver returns with

```
J(T) ≤ (1 + ε) J(T*).
```

`T*` minimizes `J` in the depth-limited class on a fixed set of binary indicators. A returned set is treated as exact only when the solver reports an optimum, reports the set exhausted, and did not hit the tree cap. `fit_result.score()` is not `J`. For a split tree that stored score is `SSE / n`. The constant model’s stored score still includes the depth-0 penalty. On the balanced four-point sample the optimal objective is `2.7` and the stored score is `0`.

Two implementation facts matter for any later user of these fits.

The completeness flag `is_complete_enumaration` is assigned from a one-second clock check. It does not read `is_exhausted`. A capped fit can report a complete enumeration while the set is not exhausted. Study 0 pickles store neither flag, so those fits are uncertified.

The historical adder `0` is passed through `(L + 0) / L = 1` and the solver reads that `1` as `ε` in `(1 + ε) J*`. Study 0’s uniform committee is therefore the twice-optimal set. Classification outputs were not edited and are not declared wrong. The mapping is verified.

When every observed label is equal, `SST = 0`, every legal tree has objective `0`, and the multiplicative bound stays `0` at every `ε`. No positive-objective tree ever enters. On the uniform four-atom design this event is uncommon (`0.070` at `n = 4`, `0.004` at `n = 8`) and it is not the main failure. Committees with one prediction are. At `n = 8` that class has probability about `0.81`.

**Regression UNREAL** puts uniform weight on the returned set and queries the unlabeled point of largest predictive variance. Ties break to the smallest index. A one-tree committee has variance identically zero, and the index rule then spends the query.

**Normalized BREAL** uses the same set and, when `SST > 0`,

```
w_T ∝ exp(−β · J(T) / SST).
```

`β = 0` is UNREAL. If `SST = 0` the ratio is undefined and the weights are uniform. Study 0’s historical Gibbs weights divide `J` by `n` rather than by `SST`. Those two scales agree at `β = 0` only. Dividing by `SST` makes the weights invariant to scaling the response, provided the eligible structures do not change. The solver’s absolute trivial-split tolerance, `10⁻⁴` on leaf means, can change the eligible structures, so the invariance is conditional on that set.

The evaluated predictor is not the committee. It is one tree: lowest `J`, then fewer leaves, then structure text. Averaging the predictions of trees tied for that optimum is a different estimand. Stage 6 measured it as a secondary predictor and the intervals against the tie-broken tree contained zero. Stage 4’s dominance under an averaged final predictor is the other estimand, and it is not an acquisition result.

## Principal exact mathematical results

These statements are identities or exact population risks on finite binary designs. The enumerators do not call PySORTD on each state. Stage 2 matched the four-atom enumerator to the solver on the audited samples, with zero signature mismatches in the committed audit.

**Conditional and unconditional risk.** Stage 2 reported risk given that a query still exists. Stage 3 puts the no-query states back in. The unconditional gap equals the conditional gap times the probability that a query exists. The largest discrepancy in the saved grid is on the order of `10⁻¹⁶`. On the uniform four-atom design the no-query states already have risk `0`, so unconditional risk is the conditional risk times that probability. Depth-2 UNREAL is never the best of UNREAL, bootstrap, and passive on those populations. It beats passive on `mass_on_11` and loses to bootstrap there by a small margin. Under a uniform acquisition tie-break, UNREAL’s unconditional risk equals passive on every four-atom population and sample size. The `mass_on_11` win over passive is the index rule.

**Epsilon does not move the four-atom query.** On every Stage 2 population, both depths, and `n ∈ {4, 6, 8}`, raising `ε` grows committees and does not change the UNREAL query or its one-step risk. Unique-signature variance never selects a different atom from multiplicity-weighted variance.

**Design B at one cell.** Design B is eight atoms on three binary features. The mean is `−3, −1, 1, 4` on the four regimes, and the realizable depth-2 tree is `[0 [1 leaf | leaf] | [2 leaf | leaf]]`. At `n = 8`, uniform sampling, `λ = 1/20`, and `ε = 1`, index UNREAL, deterministic bootstrap, and passive have the three fractions above. The gaps are about `0.014` against bootstrap and `0.016` against passive. The same ordering holds at `λ ∈ {1/25, 3/50}`. At `λ = 1/100` there is no joint advantage anywhere in `[0, 1]`. At `ε = 0` UNREAL is worse than every baseline at every penalty in that grid.

The favorable set at `λ = 1/20` is five components inside `[0, 1]`, not an interval, with total length about `0.285`. The earliest point is `131/201`. No elementary piece beats bootstrap and loses to passive, so the joint set equals the set on which UNREAL beats deterministic bootstrap. The population sign is a cancellation across query classes. No support event examined in Stage 4 meets a sufficient condition that explains the sign. Predictive disagreement at `ε = 1` has probability about `0.973` and a mean certificate, and its worst state has advantage `−185/16`, so the certificate does not explain the acquisition.

The within-draw bootstrap mixture, which keeps every tied prediction, has risk about `0.4875` and sits below UNREAL. That comparison is Stage 4’s warning. Stage 5 makes it exact.

**Population polynomial.** The Design B risk is a degree-9 polynomial in the atom probabilities. At the uniform distribution it returns the three fractions. Doubling every coordinate multiplies the UNREAL risk by `2⁹`.

**Fixed partition, one more label.** If the partition stays fixed, leaf `l` has count `n_l` and population mass `p_l`, and noise is homoskedastic with variance `σ²`, the expected integrated excess-risk reduction from one more label in that leaf is

```
p_l σ² / (n_l (n_l + 1)).
```

The leaf of largest `σ² / n_l` is not this maximizer. Sizes `(1, 5)` and masses `(0.02, 0.98)` give reductions `0.010` and `0.0327`. The formula is the wrong target once the optimal partition can change. On the Stage 9 missing-atom state, updating the current leaf recovers `0.444` of the excess risk and the refit, which changes the tree, recovers `1`.

**Rank-one integrated variance reduction.** For a committee predictive covariance `K` and a homoskedastic residual variance `σ²`, Cohn, Ghahramani, and Jordan’s integrated reduction is

```
A(x) = E_z[K(x, z)²] / (K(x, x) + σ²).
```

When the centered committee is a single direction, `K(x, z) = d(x) d(z)`, and `σ² > 0`, `A(x)` is strictly increasing in the local variance `K(x, x)` wherever that variance is positive. The two scores then select the same point, up to ties. A committee of two distinct prediction vectors is this case. When `σ² = 0`, `A(x)` is constant on the support of `d` and the argmax falls through to the smallest index. Integrated variance reduction can select a different point only when the committee covariance has rank greater than one, or when the residual variance is treated as zero.

## Deterministic and randomized bootstrap

A bootstrap draw induces one of three distributions on the trees that minimize `J`. Stage 5 checks the algebra on every eligible atom of every Design B count state.

**Law 1, deterministic.** The draw contributes the single tie-broken optimal tree. The score is the variance of that prediction across draws. This is the Stage 4 bootstrap.

**Law 2, uniform over optimal structures.** The draw contributes one tree drawn uniformly from the optimal structures. Duplicate predictions count separately when the structures differ. This is the law whose Design B risk is `0.487521`.

**Law 3, variance of the averaged prediction.** The draw is replaced by the average of its optimal predictions before the variance is computed. Within-draw disagreement is removed. Law 3 is not a point on the path between law 1 and law 2. Its Design B risk is `0.492332`.

The interpolated law is the mixture of the marginals, `Q_α = (1 − α) Q_1 + α Q_2`. Its variance is the quadratic

```
V_α(x) = (1 − α) V_1(x) + α V_2(x) + α(1 − α) (μ_1(x) − μ_2(x))².
```

At `λ = 1/20`, a little more than half of the law-2 score is disagreement among trees the resample itself declares optimal. Law 1 and law 2 select different atoms on `36.3%` of the population. The acquisition-eligible probability of a bootstrap tie is `10,765,429,171 / 17,138,581,504 ≈ 0.628`.

UNREAL at `ε = 1` beats `Q_α` and passive only for small `α`. At `λ = 1/20` the longest initial segment ends at

```
4,503,881,723,280 / 59,510,434,247,537 ≈ 0.0757.
```

The favorable set is six components, not an interval, and it ends near `α ≈ 0.102`. There is no joint advantage at `α = 1`. At `λ = 1/100` the joint area of the unit square is zero. The area at `λ = 1/20` is about `0.012`.

Individual states run in both directions. On counts `(3, 0, 2, 0, 0, 2, 1, 0)`, randomizing the tie moves bootstrap onto UNREAL’s query and both still miss the zero-risk atom. On `(2, 0, 1, 2, 0, 2, 1, 0)`, law 2 avoids a mistake that UNREAL makes. On `(1, 0, 3, 0, 0, 0, 1, 3)`, law 2 adopts UNREAL’s bad query. No regime-support pattern is favorable against every law.

The practical Stage 6–8 “randomized bootstrap” is a Monte Carlo cousin of law 2: 20 resamples, and on each resample one tree drawn uniformly from the optimal tie band. It is not the full multinomial law, and it is not law 1. Deterministic bootstrap in those pilots is law 1 on the same resamples. They agree whenever the optimum is unique. On the Stage 6 noiseless problems the tie rate is about `0.63` to `0.75`. Under Gaussian noise it is about `0.13`.

## The continuous leaf-parameter ellipsoid

The solver stores one mean per leaf. The objective, once leaf values `θ` are freed, is larger by an exact amount:

```
SSE(T, θ) = SSE(T, θ̂) + Σ_l n_l (θ_l − θ̂_l)².
```

The penalty does not depend on `θ`. The set of leaf values with `J(T, θ) ≤ (1 + ε) J*` is the ellipsoid

```
Σ_l n_l (θ_l − θ̂_l)² ≤ Δ_T,    Δ_T = (1 + ε) J* − J(T, θ̂).
```

The optimal fitted tree has slack `ε J*`. The slack is zero when `ε = 0` or `J* = 0`. A perfect fit with a positive penalty still has slack `ε λ SST |leaves|`. That budget is objective tolerance, not a sampling variance. A worse structure in the same set has less slack, because part of the tolerance was already spent on its fitted objective. An empty leaf has no term and no mean.

In coordinates `u_l = √n_l (θ_l − θ̂_l)` the set is a Euclidean ball of squared radius `Δ_T` in `d = |leaves|` dimensions. The uniform distribution on that ball is centered at `θ̂`, has uncorrelated coordinates, and has

```
Var(θ_l) = Δ_T / (n_l (d + 2)).
```

This is a second-moment calculation. It is not a posterior and not a confidence set. Chipman, George, and McCulloch’s Bayesian CART prior gives the different rate `σ² / n_l` in the flat-prior limit. The Stage 9 calibrated score uses that rate, with `σ²` the mean squared residual of the tree. The plug-in equals the noise variance only under a correct partition and homoskedastic noise. Pooled residual variance ties two equal-sized leaves whose true noise variances are `1` and `4`.

Uniform weight on structures is not uniform on the union of ellipsoids. The volume in a structure’s own dimension is proportional to `Δ_T^{d/2} / √(Π_l n_l)`. Structures with different numbers of leaves are ellipsoids of different dimension, so there is no single Lebesgue measure that makes the union uniform. The Stage 9 tolerance committee is uniform on structures, then uniform in each ellipsoid. Those are different measures even when the dimension is shared.

The acquisition score is the law of total variance,

```
Var(f(x)) = Var_T(θ̂_leaf(T, x)) + E_T[Var(θ_leaf(T, x) | T)].
```

The first term is UNREAL. The second term is the leaf contribution. The retrainer still returns `θ̂` of the optimal tree.

On the prespecified Stage 9 catalog, neither the tolerance score nor the calibrated score selects a one-step refit with lower population excess risk than structural variance alone. The frozen rule therefore runs no learning curve. Where the true tree is already fitted, every extra label leaves excess risk unchanged while the ellipsoid slack can be large: on Design B with unequal counts the slack is `7.57` against `J* = 15.14`, and every refit reduction is zero. Inside one leaf every parameter score is constant, so it cannot tell which label in that leaf helps. On the constant fit of counts `(5, 1, 4, 2)`, every score selects a label that increases excess risk.

One missing-atom state does separate the Rashomon set from bootstrap, and the leaf term is not why. Counts `(4, 2, 2, 0)`, `λ = 0.01`, `ε = 0.5`. A second tree sits on the boundary `0.405 / 0.27 − 1 = 0.5` and routes the unseen atom into a different observed leaf. Structural variance is `(0, 0, 0, 2.25)` and selects that atom. The refit reduction is `1`. The tolerance correction is about `0.01`. The calibrated within-leaf term is zero because every fitted SSE is zero. The single optimal tree has score zero and regret `1`. Bootstrap variance ties the missing atom with its sibling, and the index rule selects the sibling, also regret `1`. At `ε = 0` the second tree is absent and every Rashomon score is zero. The leaf layer does not create the gap, and the gap sits on one tolerance boundary.

## Strongest positive findings, and their limits

**Study 0 against random querying.** At 20 additional labels, 14 of 25 datasets have an available-case 95% interval for UNREAL minus uniform random RMSE entirely below zero, and none have an interval entirely above zero. Against an RF-QBC with `max_features = sqrt`, 5 intervals favor UNREAL and 2 favor the forest. Against a forest that uses every feature, 2 favor UNREAL and none favor the forest. UNREAL reaches 50 labels in 480 of 625 files, against about 590 for random and for the forests. The metric is RMSE against held-out `Y`, not excess risk against the mean. Thresholds move after every query. Depth is in `{3, 5}` and `λ` is in `{0.01, 0.001}`, chosen on the initial 20 rows. The solver certificate is absent. This is a feasibility result against weak and moderate baselines on the runs that finished.

**Design B against law 1.** The exact advantage over deterministic bootstrap and over passive, at `ε = 1` and `λ ∈ {1/25, 1/20, 3/50}`, is real under the tie-broken final tree. It survives uniform, reversed, bit-reversed, and feature-major acquisition ties. It does not survive law 2 or law 3. It is one query on one eight-atom design. An open neighborhood of the uniform population was not certified. Transfers of size `1/50` already lose to passive in six directions.

**Averaged final predictor.** If the evaluated predictor averages every tree tied for the optimum, while acquisition still uses the tie-broken tree, the Design B favorable set at `λ = 1/20` is the whole of `[0, 1]`. That is a statement about the deployed predictor. It does not say the Rashomon committee saw something the bootstrap committee did not.

**Stage 5 noise pilot.** On Design B, `n = 8`, `ε = 1`, and `σ ∈ {0, 0.25, 0.75}`, the paired intervals separate UNREAL from law 1, from law 3, and from passive. Every interval against law 2 contains zero. At `n = 20` the paired bootstrap intervals contain zero. The pilot is 48 replications of one query. It is not an estimate of the exact risk `0.518647`. Structural ties survive noise: on Design B at `n = 8` the exact-tie rate goes from `0.671` at `σ = 0` to `0.586` at `σ = 0.75`. Most of the acquisition signal remains a change of structure.

**Stage 6 and Stage 7 against passive and iGS.** These are real and narrower than a win over bootstrap. In the Stage 7 confirmation, UNREAL’s integrated curve is below passive learning, and both budgets are below iGS. On the four real tables, UNREAL at `ε = 0.5` has both budgets below passive on autompg, no2, and pm10. On concrete-cs the integrated interval is below zero and the terminal interval contains zero. The same pattern holds for normalized BREAL at `β = 1`. These comparisons were not the advantage rule.

**Depth 3 moves a gap and worsens the fit.** On the eight-level piecewise signal, moving from a depth-2 learner to a depth-3 learner improves UNREAL’s gap against randomized bootstrap at `φ = 0.25` and `φ = 1`, on both budgets. No noise level has both the terminal and the integrated interval entirely below zero for the depth-3 difference itself. Absolute excess risk is higher at depth 3 for every method, including before any query. Between 23% and 43% of the depth-3 acquisition fits are not exact.

**The missing atom in Stage 9.** Structural disagreement at one tolerance finds a label that bootstrap’s tie-break misses. The leaf-parameter correction is negligible, and `ε = 0` misses the label. It is an exact illustration, not a learning curve.

## Major negative findings and counterexamples

**Four-atom UNREAL does not beat bootstrap or passive as a population rule.** At depth 2, `λ = 0.05`, `ε = 0`, and conditional risk, passive is best in 12 of 15 designs and bootstrap in the other 3. UNREAL is best in none. Counting seven values of `ε` does not change the ranking, because the risks do not move. The depth-1 `mass_on_11` edge over bootstrap is about `4 × 10⁻⁷` at `n = 8`.

**Zero variance spends the query on a duplicate.** Counts `(3, 0, 1, 0)`. The only legal optimum until `ε = 9.5` predicts `(−2, −2, 1, 1)`. UNREAL variance is zero on both missing atoms, the index rule queries another copy of `−2`, and the risk stays `1`. Bootstrap queries the missing `X1 = 1` atom and the risk falls to `0`.

**Symmetric disagreement plus the index rule keeps the useless atom.** Counts `(0, 3, 1, 0)`. Two optimal trees disagree on atoms 0 and 3, each with variance `2.25`. The index rule queries atom 0 and the risk stays `1`. Bootstrap queries atom 3 and recovers the mean. At `n = 8`, depth 2, `ε = 0`, and uniform sampling, 14 count vectors have positive UNREAL variance on the chosen atom and still miss the oracle.

**Design A has no joint advantage inside `[0, 1]`.** The Stage 3 three-feature designs do not show an `ε = 0` advantage. Design A does not show one at any recorded tolerance.

**Normalized BREAL does not improve on UNREAL.** On the Stage 6 grid, raising `β` changes queries. On the tree-plus-linear problem at `ε = 1`, `β = 50` cuts the effective committee size from about 106 to about 15 and changes the first query in 77% of replications. The one-step intervals for the next optimal tree contain zero. The two BREAL-versus-UNREAL intervals that exclude zero are both higher risk for BREAL, both on Gaussian noise. No BREAL interval against the matching UNREAL lies entirely below zero.

**The Stage 6 advantage rule is empty.** The only terminal separation in favor of a Rashomon rule is UNREAL at `ε = 0.5` on Gaussian noise: `−0.022 [−0.039, −0.005]` against randomized bootstrap and `−0.017 [−0.029, −0.005]` against RF-QBC. Both integrated intervals contain zero. One process and one budget is not the rule. Small-`ε` committees are often singletons. At `ε = 0.05` the mean committee has about two trees, and between a quarter and two thirds of queries have one tree. On the piecewise and irrelevant-feature problems the integrated intervals against randomized bootstrap and RF-QBC lie above zero.

**That Gaussian terminal separation does not replicate.** Stage 7 redraws the same cell with 100 replications and a disjoint seed stream. The paired terminal difference against randomized bootstrap is `−0.0002 [−0.0120, 0.0116]`. The integrated interval contains zero. The point estimate moved to zero. The original interval is not erased. It is not a stable feature of this process at this sample size.

**The real-data bridge does not separate from bootstrap or from a forest.** On concrete-cs, autompg, no2, and pm10, at depth 3, every terminal and integrated interval for UNREAL or normalized BREAL against randomized bootstrap or RF-QBC contains zero. At `ε = 1` the enumeration almost never exhausts. On concrete-cs the integrated error at `ε = 1` is higher than at `ε = 0.5`: `+2.63 [+0.22, +5.04]`.

**Integrated variance reduction does not help.** On four Stage 8 processes, every paired interval for Rashomon integrated variance reduction minus UNREAL variance contains zero, on both budgets. Bootstrap integrated variance reduction is worse than bootstrap variance on the tail-jump terminal comparison: `+0.232 [+0.053, +0.412]`. On one tail-jump draw, UNREAL variance and the bootstrap committee both hit the oracle reduction (`4.12`) and Rashomon integrated variance reduction selected a label whose reduction was `0.01`. Unique-signature weights match UNREAL. Rank correlation with the refit tree’s risk reduction is weak for every score.

**Disagreement in a misspecified class can hurt.** The tail jump is `10` when `X0 > 1.5` and `0` otherwise. The frozen quartile cuts sit near `−0.67`, `0`, and `0.67`, so no legal tree isolates the jump. UNREAL minus randomized bootstrap is `+0.653 [+0.053, +1.253]` at the terminal budget and `+0.657 [+0.141, +1.174]` on the integrated curve. The Rashomon set is large, about 86 trees during the curves. Following it is the wrong direction.

**The leaf-parameter repair does not help.** Stage 9’s catalog, 30 exact states, contains no case in which a parameter-aware mixture beats both structural variance and the single-tree calibrated score. A perfect fit can still carry a large objective ellipsoid while every query has refit reduction zero. Heteroskedastic leaves of equal size are tied by a pooled residual variance.

**The committee is a weak proxy for the refit.** Acquisition sees a set of current trees. Evaluation sees one refit tree. A label can be a site of disagreement and leave the optimal tree’s excess risk unchanged, and a label the committee treats as ordinary can move that tree a great deal. Stages 8 and 9 both measure that gap. Reweighting the current committee does not close it.

## Computational limitations

Depth 2 on a three-quantile grid is the regime in which every Stage 6 and Stage 8 acquisition fit was optimal and exhausted. The Stage 6 pilot had 134,400 acquisition fits and zero enumeration failures. Solver time for UNREAL at depth 2 is a fraction of a second per replication.

Depth 3 is a different computation. On the eight-level signal, mean committees are on the order of `2 × 10⁴` to `3 × 10⁴` trees, solver time is about a minute per replication, and 23% to 43% of acquisition fits hit the cap of 50,000 trees or the 8-second limit. The initial `ε = 1` committee is exact in as few as 3% of replications at the highest noise level. Those relative comparisons are comparisons of truncated sets. The Stage 2 depth-4 probe returned 6,860,928 trees in 0.79 seconds and was not exhausted. It was not repeated.

The clock that sets the completeness flag has a resolution of one second. A time limit below that resolution does not bind. `ConstructRashomonSet` can jump past `max_num_trees` by accepting a whole bundle, after which `is_exhausted` is false.

Exact population risks are available for two and three binary features at depth 2 and for sample sizes up to 8. They are not available for continuous features. The Stage 6–8 bootstrap scores are 20-draw Monte Carlo approximations even when each resample’s optimal set was exhausted. The Stage 5 noise pilot uses 64 draws and, on one check, moves by about a tenth when the draw count changes.

The indicator class in every continuous experiment is three frozen quantiles of the initial sample and the pool. The population median of a standard normal is `0`, which would contain the piecewise cut. The sample quantiles do not. No replication in the depth-3 block had a cut exactly at `0`. Every method shares that class, so it cannot explain a gap between them. It does explain why excess risk on the piecewise problem levels off near `0.13` to `0.16`.

Study 0 UNREAL jobs died of time and memory more often than the baselines. The published reanalysis is conditional on both curves reaching the horizon.

Stage 9 did not call PySORTD. The catalog is the binary enumerator. The environment in which Stage 9 was written did not have the solver installed, and the frozen curve rule would have refused a learning curve anyway.

## Lessons for classification UNREAL

These are cautions about what the regression record does and does not transfer. They are not a reanalysis of the classification experiments, and they do not say that classification REAL fails.

The deployed predictor and the committee are different functionals. If a classification method also queries a committee and then deploys one refit tree, disagreement among near-optimal trees is a proxy for the value of a label to that tree. In regression the proxy is weak, and on a misspecified partition it points the wrong way. Whether the classification proxy is strong is a question for the classification experiments. It is not settled by squared error.

A bootstrap baseline that keeps one tie-broken tree per resample is law 1. On Design B, that baseline makes uniform enumeration look helpful, and a bootstrap that keeps the tied trees reverses the comparison. A classification comparison with the same tie convention is a comparison with law 1. It is not a comparison with a bootstrap that represents its own optimal set.

Multiplicative `ε` is inert when the optimal loss is zero. Regression hits this whenever the observed labels are constant. Classification hits the same algebra whenever a tree has zero training loss and the bound is `(1 + ε)` times that loss. A wider `ε` then adds nothing.

A one-model committee has nothing to disagree about. The index tie-break then spends the query. In regression this is the main four-atom failure and a large fraction of the small-`ε` continuous queries. Any UNREAL implementation that breaks variance ties by index inherits the same rule.

The solver’s stored score is not the penalized objective, and the completeness flag is not exhaustion. Classification fits that rank by `score()`, or that trust `is_complete_enumaration` without `is_exhausted`, are not certified by those fields. The regression audit is the evidence for that sentence. It does not by itself invalidate a published classification number.

Continuous leaf parameters are a regression object. Classification leaves are not an ellipsoid of real-valued means. The Stage 9 negative result does not remove a degree of freedom that classification UNREAL was using. It does say that, in regression, freeing those means and scoring their variance does not repair the structural committee.

The result that should travel is methodological. State the tie law of the bootstrap, state whether the deployed predictor is the committee or a refit, and do not read a multiplicative tolerance as a confidence set. The result that should not travel is the claim that enumeration is useless. Design B is a case where enumeration beats law 1, and the missing-atom state is a case where it beats a tie-broken bootstrap. Both wins are narrow. Neither was made reliable by a new score.

## Unresolved hypotheses

These questions are open. This note does not propose to run them.

1. A feature class that contains the true continuous cuts, built without test labels and without recutting after every query, might change the continuous comparison. Every Stage 6–8 curve uses quantiles that miss the cut at `0`.
2. An acquisition rule that scores the change in the refit tree, without using the true mean as a hypothetical label, was not built. Expected error reduction that draws the hypothetical label from the committee is the proxy Stage 8 already measured. Drawing it from the true noise law leaks the regression function.
3. Study 0’s RMSE gaps against random querying have not been recomputed as excess risk, with unfinished runs counted, against randomized bootstrap.
4. The Design B advantage is certified at the uniform distribution and on short rational segments of nearby distributions. An open neighborhood was not certified.
5. Some committee other than the ones in Stages 6–9, at a fixed `ε` and `β`, might score a better query. The records do not exhibit one, and they do not exhaust the set of committees.
6. Depth 3 with an exact enumeration, rather than a truncated one, might change the relative gap. The absolute depth-3 fits in Stage 7 were worse, and the enumeration was often incomplete.

None of these is a reason to treat the investigated formulations as having shown a reliable advantage.

## Conclusion

Stop the regression acquisition search.

The objective is verified. The Rashomon set is the multiplicative sublevel set of that objective, and the solver does not vary leaf means inside it. Exact population arithmetic isolates one advantage of uniform enumeration over deterministic tie-broken bootstrap, on Design B, at large `ε` and a few penalties, and shows that the advantage disappears when the bootstrap keeps its tied trees. Controlled learning curves, an independent confirmation, an integrated-covariance score, and a leaf-parameter score do not produce a reliable excess-risk advantage over randomized bootstrap or over unweighted RF-QBC. On a jump outside the model class, Rashomon disagreement is harmful relative to randomized bootstrap.

The formulations we investigated have not demonstrated a reliable advantage over strong bootstrap-based competitors. A different formulation could. The records do not contain one, and another functional of the current committee is not a promising place to look. A mathematically useful next step, if the subject is reopened, is a model of how a new label changes the optimal regression tree. That model was not part of this investigation.

## Reproducibility index

Pull requests are open. They were not merged. The stack below is the regression line. Each pull request’s base is the previous line’s head, except `#15`, whose base is `main`.

| PR | Branch | What it adds |
| --- | --- | --- |
| [#15](https://github.com/thatswhatsimonsaid/RashomonActiveLearning/pull/15) | `cursor/regression-ral-1542` | Regression Rashomon active learning implementation |
| [#17](https://github.com/thatswhatsimonsaid/RashomonActiveLearning/pull/17) | `cursor/regression-figures-1542` | Trace plots, area under the curve, label efficiency |
| [#18](https://github.com/thatswhatsimonsaid/RashomonActiveLearning/pull/18) | `cursor/alr-datasets-1542` | Standard active-learning regression datasets |
| [#19](https://github.com/thatswhatsimonsaid/RashomonActiveLearning/pull/19) | `cursor/regression-retry-1542` | Retry of unfinished regression seeds |
| [#20](https://github.com/thatswhatsimonsaid/RashomonActiveLearning/pull/20) | `cursor/regression-epsilon-study1-1542` | Epsilon matched to Study 1; Study 0 code at `db11bf65` |
| [#26](https://github.com/thatswhatsimonsaid/RashomonActiveLearning/pull/26) | `cursor/regression-stage2-verify-1542` | Exact four-atom verification |
| [#28](https://github.com/thatswhatsimonsaid/RashomonActiveLearning/pull/28) | `cursor/regression-stage3-failure-1542` | Failure decomposition |
| [#29](https://github.com/thatswhatsimonsaid/RashomonActiveLearning/pull/29) | `cursor/regression-stage4-verify-1542` | Design B exact advantage |
| [#30](https://github.com/thatswhatsimonsaid/RashomonActiveLearning/pull/30) | `cursor/regression-stage5-bootstrap-1542` | Three bootstrap laws |
| [#31](https://github.com/thatswhatsimonsaid/RashomonActiveLearning/pull/31) | `cursor/regression-stage6-breal-1542` | Normalized BREAL and the practical pilot |
| [#32](https://github.com/thatswhatsimonsaid/RashomonActiveLearning/pull/32) | `cursor/regression-consolidated-1542` | Stages 0–6 consolidated summary |
| [#33](https://github.com/thatswhatsimonsaid/RashomonActiveLearning/pull/33) | `cursor/regression-stage7-bridge-1542` | Confirmation, depth 3, real-data bridge |
| [#34](https://github.com/thatswhatsimonsaid/RashomonActiveLearning/pull/34) | `cursor/regression-stage8-acquisition-1542` | Integrated variance reduction |
| [#35](https://github.com/thatswhatsimonsaid/RashomonActiveLearning/pull/35) | `cursor/regression-stage9-parameters-1542` | Leaf-parameter ellipsoid |

The repository had no GitHub Actions workflows during these stages. A green check was never the certificate. The certificate is the committed JSON, the unit tests, and, for the solver audit, the machine on which PySORTD `d987ddfa` is installed.

| Stage | Evidence | Report | Entry point | Tests | Principal output |
| --- | --- | --- | --- | --- | --- |
| 0 | Exploratory, available-case | Reanalysis inside the Stage 2 report, and `REGRESSION_REAL_CONSOLIDATED_REPORT.md` | Cluster pickles under `results/study3_regression/regression_predictor`. Not in this git tree | None on the pickles. The reanalysis script reads them | `experiments/study3_regression/stage2/output/study0_reanalysis.json` |
| 1 | Implementation audit, not a new risk | Stage 2, sections 1–3 | `experiments/study3_regression/stage2/pysortd_audit.py` | `src/tests/test_stage2.py` covers the objective and the epsilon mapping | `experiments/study3_regression/stage2/output/pysortd_audit.json` |
| 2 | Exact | `REGRESSION_REAL_STAGE2_REPORT.md` | `python3 -m experiments.study3_regression.stage2.run_exact` | `src/tests/test_stage2.py` (10 passed when that report was written) | `experiments/study3_regression/stage2/output/exact_summary.json` |
| 3 | Exact | `REGRESSION_REAL_STAGE3_REPORT.md` | `python3 -m experiments.study3_regression.stage3.run_stage3` | `src/tests/test_stage3.py` | `experiments/study3_regression/stage3/output/` |
| 4 | Exact, rational arithmetic | `REGRESSION_REAL_STAGE4_REPORT.md` | `python3 -m experiments.study3_regression.stage4.run_stage4` | `src/tests/test_stage4.py` | `experiments/study3_regression/stage4/output/` |
| 5 | Exact laws, plus an exploratory noise pilot | `REGRESSION_REAL_STAGE5_REPORT.md` | `PYTHONPATH=. python3 -u experiments/study3_regression/stage5/run_stage5.py` | `src/tests/test_stage5.py`. Stages 2–5 together were 28 passed | `experiments/study3_regression/stage5/output/stage5_summary.json` |
| 6 | Exploratory pilot, rules frozen first | `REGRESSION_REAL_STAGE6_REPORT.md` | `python3 -m experiments.study3_regression.stage6.run_stage6` | `src/tests/test_stage6.py` | `experiments/study3_regression/stage6/output/stage6_summary.json` |
| 0–6 note | Consolidation, no new run | `REGRESSION_REAL_CONSOLIDATED_REPORT.md` | `experiments/study3_regression/consolidated/render_figures.py` redraws Stage 6 | No new tests | Figures under `experiments/study3_regression/consolidated/` |
| 7 | Independent confirmation, plus two exploratory blocks | `REGRESSION_REAL_STAGE7_REPORT.md` | `python3 -m experiments.study3_regression.stage7.run_stage7` | `src/tests/test_stage7.py` | `experiments/study3_regression/stage7/output/` |
| 8 | Exploratory, rules frozen first | `REGRESSION_REAL_STAGE8_RESEARCH_REPORT.md` | `python3 -m experiments.study3_regression.stage8.run_stage8` | `src/tests/test_stage8.py` | `experiments/study3_regression/stage8/output/` |
| 9 | Exact. No curve, by a frozen rule | `REGRESSION_REAL_STAGE9_REPORT.md` | `python3 -m experiments.study3_regression.stage9.run_stage9` | `src/tests/test_stage9.py` (8 passed on December 8, 2026) | `experiments/study3_regression/stage9/output/catalog.json` |

Stage 9 was run in an environment without SciPy, scikit-learn, or PySORTD, so the Stage 2–8 suites were not re-executed there. Those modules were not modified in Stage 9. Re-running a stage rewrites its output directory. The committed JSON is the record cited above.

The final documentation pull request is the only new artifact. It does not merge the stack.
