# Regression REAL — Stage 8 Research Report

The Stage 8 runs finished at 11:18 PM Pacific on December 2, 2026. Depth is 2 throughout. Every acquisition fit in the learning curves was exact. No Stage 2–7 file was edited.

## 1. Executive summary

Integrated variance reduction does not repair regression REAL.

The criterion studied here is the Gaussian integrated predictive-variance reduction of Cohn, Ghahramani, and Jordan (Journal of Artificial Intelligence Research, 1996):

`A(x) = E_z[K(x, z)^2] / (K(x, x) + σ²)`,

with `K` the predictive covariance of a fixed committee and `σ²` the mean squared residual of the current optimal tree. The reference points `z` are the unlabeled pool. Test labels and test features are not inputs. This is an established V-optimal / Active-Learning-Cohn score. Putting it on a Rashomon committee is an application of that score, not a new acquisition function.

Two extensions were frozen before the confirmation curves: the same formula on the ε = 0.5 uniform Rashomon committee, and the same formula on the 20-draw randomized bootstrap committee. The final predictor is the tie-broken optimal tree for every method. Normalized BREAL at β = 1 and ordinary UNREAL variance were kept as defined in Stage 6.

On the one-step oracle, Rashomon IVR and UNREAL variance select labels with almost the same excess-risk regret. The paired difference in Spearman correlation with realized risk reduction is +0.019 [−0.047, +0.085] on the Gaussian cell and +0.002 [−0.037, +0.042] on the tail-jump cell (n = 10). On the noiseless piecewise problem the two scores selected the same pool index in every replication. A concrete counterexample goes the other way: on tail-jump replication 6, UNREAL variance and the bootstrap committee both selected a label that achieved the oracle reduction (4.12), and Rashomon IVR selected a label whose reduction was 0.01.

On the learning curves (20 paired replications, budget 20), every paired interval for Rashomon IVR minus UNREAL contains 0, on both the terminal excess risk and the integrated curve, on all four data-generating processes. Every paired interval for bootstrap IVR minus randomized bootstrap variance contains 0 except the tail-jump terminal comparison, where IVR is worse: +0.232 [+0.053, +0.412]. Where a separation from randomized bootstrap appears, it favors the bootstrap committee. On the tail jump, UNREAL and Rashomon IVR are worse than randomized bootstrap on both budgets.

Uniform weighting of unique predictive signatures matched UNREAL. The paired regret difference is 0 on three of the four diagnostic problems. That comparator was not promoted to a learning curve.

Regression REAL has not been improved. The Rashomon committee remains a weak proxy for the value of a label to the retrained tree, and an integrated-covariance score does not supply the missing link.

## 2. Why the existing regression REAL methods struggle

Stages 2–7 already separated three pieces: the committee, the score, and the final tree. Stage 8 asks which piece is binding. The diagnostic says the score is not the binding piece, and the curves say the Rashomon committee is not helping the final tree.

The final predictor in every Stage 6–8 comparison is one cost-complex tree: lowest `J`, then fewer leaves, then structure text. `J = SSE + λ · SST · (number of leaves)`, with λ = 0.01. Acquisition sees a committee. Evaluation sees a refit of that single tree. Those are different functionals. A label can be a site of committee disagreement and still leave the optimal tree's population excess risk unchanged, and a label the committee treats as ordinary can move the optimal tree a great deal.

Three mechanisms from the earlier stages still show up in the Stage 8 numbers.

**The committee is often too small to score.** On the piecewise diagnostic the mean Rashomon set at ε = 0.5 has 3.0 trees and 1.9 predictive signatures. The plug-in residual variance is 0 on half of those replications, because the optimal tree interpolates. Variance is then identically zero, IVR is defined to fall back to variance, and `argmax` returns the smallest pool index. Replication 1 is the clean case: committee size 1, initial excess risk 1.080, the selected label reduces excess risk by 0, and the best pool label reduces it by 0.773. Bootstrap variance also missed that label on this draw (selected reduction 0). Replication 9 is the case the bootstrap score does catch: committee size 2, UNREAL and IVR reduce excess risk by 0, bootstrap variance reduces it by 0.464, and the oracle reduction is 0.485.

**Reweighting the same trees does not change the next tree's risk.** Stage 6 found that raising the Gibbs concentration changes queries without lowering excess risk. Stage 8 keeps β = 1, the Stage 7 value, and does not retune it. BREAL minus UNREAL contains 0 on both budgets on every learning-curve problem. Signature-uniform weights, which give each distinct prediction vector equal mass, produce the same selected index as uniform UNREAL on the piecewise, Gaussian, and heteroskedastic diagnostics (paired regret difference 0). Signatures are close to the committee size once the set is larger than a handful of trees (38 of 43 on the Gaussian diagnostic, 69 of 77 on the tail jump), so the reweighting has little to change.

**Disagreement inside a misspecified partition class is the wrong direction.** The tail jump has conditional mean 10 when `X0 > 1.5` and 0 otherwise, with N(0, 0.5²) noise. The frozen cuts are the 0.25, 0.50, and 0.75 quantiles of the initial sample and the pool. Those quantiles sit near −0.67, 0, and 0.67 for standard normal features, so no legal tree isolates the jump. Near-optimal trees still disagree, and the Rashomon set is large (mean size 77 on the diagnostic, about 86 during the curves). Following that disagreement raises excess risk relative to randomized bootstrap ERM: UNREAL minus bootstrap, terminal +0.653 [+0.053, +1.253] and integrated +0.657 [+0.141, +1.174]. Rashomon IVR is at least as far away: terminal +0.803 [+0.211, +1.395] and integrated +0.675 [+0.147, +1.203].

The Stage 6 Gaussian terminal separation against randomized bootstrap did not replicate in Stage 7. Stage 8, on a third seed stream, also has a terminal interval for UNREAL minus randomized bootstrap that contains 0: +0.028 [−0.008, +0.064]. The integrated curve still favors UNREAL over passive learning on that cell (−0.074 [−0.131, −0.017]) and does not separate UNREAL from the forest or from bootstrap. That pattern is the one Stage 7 confirmed.

## 3. Literature and methodological positioning

The formula is already a standard acquisition rule.

Cohn, Ghahramani, and Jordan (JAIR, 1996, volume 4, pages 129–145) select the query that minimizes the expected integrated variance of the learner after the observation. For a model whose predictive covariance is `K`, the variance removed at a reference point `z` by a noisy observation at `x` is `K(z, x)² / (K(x, x) + σ²)`. Averaging over reference points drawn from the input distribution is their Monte Carlo implementation. Later Gaussian-process papers call the same update Active Learning Cohn or integrated variance reduction. It is the sequential form of V-optimal design, which minimizes integrated prediction variance. A-optimal design minimizes a summary of the parameter covariance. A regression tree does not have a parameter dimension that stays fixed across partitions, so Stage 8 does not implement an A-criterion.

Query-by-committee for regression scores the variance of the members' predictions at `x`. That is UNREAL when the members are the uniform Rashomon set, and it is the bootstrap and forest baselines when the members come from those ensembles. A Bayesian query-by-committee that uses the variance of posterior mean functions is the same functional. Local variance and integrated variance reduction answer different questions only when `K` has rank greater than one. Section 4 records the rank-one case, in which they share an argmax.

Expected error reduction (Roy and McCallum, ICML 2001) refits the learner on hypothetical labels and scores the resulting error. Direction B in the Stage 8 brief was a committee-reweighting proxy for that calculation. Under the Gaussian model the expected reduction in predictive variance is exactly `A(x)`, so the proxy collapses to Direction A. Reweighting a frozen set of trees does not refit leaf means or change the partition. The quantity that matches Roy and McCallum is the oracle in Section 5: refit the optimal tree, then measure population excess risk. That oracle is an evaluation tool. It uses the true regression function. It is not an acquisition rule.

Classification REAL (Nguyen, McTavish, Hoffman, McCormick, and Rudin) builds the committee by enumerating the Rashomon set of sparse decision trees and down-weights redundant members with a Gibbs posterior. The unique-Rashomon active-learning line scores distinct classification patterns rather than duplicate trees. Signature weighting is that idea carried to regression. On these designs it reproduces UNREAL, because either the set is tiny or almost every tree already has its own prediction vector.

What would have been a distinct contribution is empirical: a Rashomon covariance, inside this known score, identifying labels that reduce the refit tree's excess risk beyond the same score on a bootstrap committee. The experiments do not show that. The report does not claim a new acquisition function.

## 4. Mathematical derivation

Let `F` be a random member of a committee with weights `w_t` summing to 1, and write `f_t` for the member's prediction function. The committee mean and covariance are

```
μ(x) = Σ_t w_t f_t(x),
K(x, z) = Σ_t w_t (f_t(x) − μ(x)) (f_t(z) − μ(z)).
```

Treat `K` as the covariance of a Gaussian process and suppose a new response at `x` equals the process value plus independent noise of variance `σ²`. The conditional variance at `z` falls by

```
K(z, x)² / (K(x, x) + σ²).
```

The acquisition score is the average of that drop over reference locations:

```
A(x) = E_z[K(x, z)²] / (K(x, x) + σ²).
```

The Stage 8 reference measure is the empirical distribution of the current unlabeled pool. The pool was drawn from the same feature law as the test set, but the test rows are not in the average. When `K(x, x) + σ² = 0` the score is defined to be 0. When the plug-in `σ²` is at most `10⁻⁸`, the implementation marks the score degenerate and uses committee variance instead. That rule was written down before any Stage 8 risk was computed. The plug-in is `SSE / n` of the tie-broken optimal tree on the labeled sample only.

**Rank one.** If the centered committee is a single direction, `K(x, z) = d(x) d(z)`, then

```
E_z[K(x, z)²] = d(x)² E_z[d(z)²],
K(x, x) = d(x)²,
A(x) = E[d²] · K(x, x) / (K(x, x) + σ²).
```

For `σ² > 0` this is a strictly increasing function of `K(x, x)` wherever `K(x, x) > 0`. Local variance and integrated variance reduction then select the same point, up to ties. A committee of two distinct prediction vectors is this case. For `σ² = 0`, `A(x)` equals the constant `E[d²]` at every `x` with `d(x) ≠ 0`, so the argmax falls through to the smallest index. The unit test `test_rank_one_ivr_selects_the_same_point_as_variance` checks the first statement. The piecewise diagnostic is the empirical version: IVR and UNREAL selected the same index in all 10 replications, and the paired regret difference is 0.

**Rank two or higher.** The unit test `test_higher_rank_ivr_can_prefer_the_shared_direction` builds one spike and eight copies of a shared disagreement, with three equally weighted models. Variance selects the spike. With `σ² = 0`, `A` selects a shared point. Disagreement between the two scores is therefore possible, and it is observed: during the curves, Rashomon IVR and Rashomon variance chose different pool indices on 16% of piecewise queries, 36% of Gaussian queries, 39% of heteroskedastic queries, and 48% of tail-jump queries. Different queries are not different excess risks. Section 6 records that the risk intervals still contain 0.

**What the formula does not say.** `A(x)` is the drop in integrated prior variance under a Gaussian model whose covariance is the committee covariance. It is not the expected drop in `J`, and it is not the expected drop in population excess risk of the refit optimal tree. The refit can change the partition. The Gaussian update cannot. Leaf means in the committee are training means from the current labeled sample; they are not a posterior over leaf values. `σ²` is one number. On the heteroskedastic process the true noise scale is `0.25 + 0.75 |X0|`, so the plug-in is the wrong noise model by design. The learning-curve comparison on that process is the check of that assumption.

Computation uses the weighted residual matrix `Q` with rows `√w_t (f_t(x_i) − μ_i)`. Then `K(x_i, x_j) = (Q Qᵀ)_{ij}` and `E_z[K(x_i, z)²]` is `‖Q G Q_i‖` scaled by the reference size, with `G = Qᵀ Q`. The Gram matrix is the size of the committee. Depth-2 committees here are tens of trees, so this is cheap. A depth-3 committee of 20,000 trees, which Stage 7 actually produced, would make `G` about 3·10⁹ entries. Stage 8 does not compress or approximate that case. Depth 3 was left as Stage 7 reported it.

Hypothetical posterior reweighting of a frozen committee, given a fake label, was not implemented as a second acquisition rule. For Gaussian weights it reproduces `A(x)`. For Gibbs weights on a fixed set of `J` values it cannot represent a tree that splits differently after the new label. The oracle refit in the next section is the operation that does represent that change.

## 5. Oracle acquisition-value diagnostics

The diagnostic uses one shared initial labeled set of 20 rows and one pool of 50 for every score. Seeds are `SeedSequence([81542, dgp, rep, stream])` for replications 0 through 9. The confirmation curves use seed 82542 and do not reuse these draws.

Scores, all computed without the true mean and without test rows:

- UNREAL variance at ε = 0.5.
- BREAL weighted variance at β = 1 on that same set.
- Uniform variance over unique pool-prediction signatures of that set.
- Rashomon IVR on that set, with the plug-in `σ²` and the fallback above.
- Variance of 20 randomized bootstrap optimal trees.
- IVR on those 20 trees. Its `σ²` is the residual variance of the deterministic optimal tree on the original labeled sample.
- Variance across the 40 trees of an unweighted random forest.

The oracle then adds each pool row by itself, refits the tie-broken optimal tree at ε = 0, and records population excess risk on 300 test rows drawn from the same feature law. Realized risk uses the dataset's response. Expected risk, on noisy problems, averages four independent responses drawn from the true noise law at that feature vector. The true mean is used only in this evaluation. A query is called informative when its realized risk reduction is at least the 75th percentile of the pool. That cutoff is an evaluation rule.

All 40 replications returned. Every Rashomon acquisition fit in the diagnostic was exact. Mean scoring time was about 0.05 seconds per replication. Mean oracle time was 0.10 seconds on the noiseless problem and 0.22–0.27 seconds on the noisy problems.

Spearman correlations use the realized risk reduction as the target. A constant score, which is what a size-1 committee produces, is omitted from the correlation and kept in the regret. Intervals are paired Student-t intervals across replications. An interval that contains 0 is not evidence that two scores match.

| Problem | Score | Spearman with realized reduction | Realized regret |
| --- | --- | --- | --- |
| piecewise | UNREAL variance | −0.006 [−0.823, +0.812], n = 5 | 0.177 [−0.020, 0.374] |
| piecewise | Rashomon IVR | −0.006 [−0.823, +0.811], n = 5 | 0.177 [−0.020, 0.374] |
| piecewise | bootstrap variance | 0.205 [−0.110, 0.519], n = 9 | 0.145 [−0.036, 0.327] |
| piecewise | bootstrap IVR | 0.225 [−0.112, 0.562], n = 9 | 0.138 [−0.042, 0.319] |
| gaussian | UNREAL variance | 0.150 [−0.034, 0.334] | 0.228 [−0.016, 0.472] |
| gaussian | Rashomon IVR | 0.169 [+0.001, 0.337] | 0.227 [−0.017, 0.471] |
| gaussian | bootstrap variance | 0.219 [+0.070, 0.368] | 0.073 [+0.004, 0.142] |
| gaussian | bootstrap IVR | 0.236 [+0.066, 0.406] | 0.096 [+0.014, 0.178] |
| gaussian | forest variance | 0.173 [−0.021, 0.367] | 0.208 [−0.031, 0.447] |
| hetero | UNREAL variance | 0.120 [−0.054, 0.294] | 0.291 [−0.004, 0.586] |
| hetero | Rashomon IVR | 0.128 [−0.047, 0.304] | 0.254 [+0.015, 0.494] |
| hetero | bootstrap variance | 0.066 [−0.201, 0.333] | 0.182 [+0.009, 0.354] |
| hetero | bootstrap IVR | 0.059 [−0.199, 0.316] | 0.185 [+0.023, 0.347] |
| tail jump | UNREAL variance | −0.039 [−0.188, +0.111] | 1.132 [+0.148, 2.117] |
| tail jump | Rashomon IVR | −0.036 [−0.202, +0.129] | 1.532 [+0.395, 2.669] |
| tail jump | bootstrap variance | 0.159 [−0.069, 0.386] | 0.409 [−0.041, 0.859] |
| tail jump | bootstrap IVR | 0.135 [−0.106, 0.377] | 0.989 [+0.135, 1.843] |

Paired differences, IVR minus the variance score on the same committee, all contain 0:

| Problem | Rashomon Spearman | Rashomon regret | Bootstrap Spearman | Bootstrap regret |
| --- | --- | --- | --- | --- |
| piecewise | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.020 [−0.014, +0.054] | −0.007 [−0.018, +0.004] |
| gaussian | +0.019 [−0.047, +0.085] | −0.001 [−0.004, +0.001] | +0.017 [−0.017, +0.051] | +0.023 [−0.035, +0.081] |
| hetero | +0.009 [−0.028, +0.045] | −0.037 [−0.140, +0.066] | −0.007 [−0.042, +0.028] | +0.004 [−0.069, +0.076] |
| tail jump | +0.002 [−0.037, +0.042] | +0.400 [−0.533, +1.334] | −0.023 [−0.067, +0.020] | +0.580 [−0.256, +1.415] |

The one Spearman comparison whose interval lies entirely above 0 is bootstrap variance minus UNREAL variance on the tail jump: +0.198 [+0.018, +0.377]. The corresponding regret difference, −0.723 [−1.617, +0.171], contains 0. Better rank agreement on ten replications did not produce a regret interval lying entirely below 0.

Top-1 hit rates are low for every score. On the Gaussian cell the mean rate is 0.10 for the Rashomon scores and 0.00 for bootstrap variance. Mean realized regret remains a large fraction of the oracle's risk reduction. On the Gaussian cell the best pool label reduces excess risk by 0.341 on average; UNREAL captures 0.113 of that and bootstrap variance captures 0.268. On the tail jump the best label reduces excess risk by 4.04; UNREAL captures 2.91, Rashomon IVR captures 2.51, and bootstrap variance captures 3.63.

Expected-label Spearman means sit a little higher than realized-label means on the Gaussian cell (about 0.31 to 0.33 for every committee score) and stay near zero for the Rashomon scores on the tail jump. The ordering of the methods does not change. Averaging the oracle over response noise does not reveal a score that the realized labels had hidden.

Signature-uniform variance matches UNREAL closely enough that it is the same method on these samples. The paired Spearman difference on the Gaussian cell is +0.001 [−0.003, +0.005], and the paired regret difference is 0. On the tail jump the regret difference is +0.052 [−0.067, +0.172].

Two draws are enough to see the failure mode the average is summarizing.

- Piecewise replication 1. Rashomon size 1, residual variance 0, initial excess 1.080. UNREAL, BREAL, signature weighting, and Rashomon IVR all return pool index 0 and reduce excess risk by 0. The oracle index reduces it by 0.773. Bootstrap variance returns a different index and also reduces excess risk by 0. IVR cannot repair a committee that has no predictive covariance.
- Tail-jump replication 6. Rashomon size 54. UNREAL variance and bootstrap variance both achieve the oracle reduction, 4.12. Rashomon IVR achieves 0.01. The scores disagreed, and the integrated score took the worse label. Tail-jump replication 5 is the same pattern with the two Rashomon scores tied to each other: both reduce excess risk by 0.48, bootstrap variance reduces it by 3.64, and 3.64 is the oracle.

## 6. Experimental comparisons and learning curves

The confirmation design was frozen with the diagnostic design. It was not resized after the correlations came back.

| Piece | Value |
| --- | --- |
| Seed | 82542, streams separate from 81542, from Stage 6's 1542, and from Stage 7's 71542 |
| Replications | 20, paired across methods |
| Depth, λ, cuts | 2, 0.01, quantiles 0.25, 0.50, 0.75 of the initial 20 plus the pool, then frozen |
| Sizes | 20 labeled, pool 100, budget 20, test 400 |
| Rashomon | ε = 0.5, cap 50,000, time limit 8 seconds |
| Bootstrap | 20 draws, uniform among tied optimal trees, cap 200 |
| Forest | 40 trees, `max_features="sqrt"` |
| Final predictor | one tie-broken optimal tree, for every method |
| Extensions | Rashomon IVR and bootstrap IVR |

The four processes are the Stage 6 piecewise tree, the Stage 6 Gaussian cell (noise standard deviation 0.5), a heteroskedastic version of the same tree mean with noise scale `0.25 + 0.75 |X0|`, and the tail jump of Section 2. The heteroskedastic process asks whether a homoskedastic plug-in `σ²` is the reason IVR would fail. The tail jump asks whether population excess risk that lives on a threshold the grid cannot cut is something a Rashomon committee can point at. Both were specified before the curves were read.

All 80 bundles returned. No method failed a replication. Acquisition fits: 102,400, of which 0 were inexact. Predictor fits: 15,120, of which 0 were inexact. Mean solver time recorded inside a bundle was 1.9 seconds, maximum 5.7 seconds.

Terminal excess risk, mean and 95% Student-t interval. The initial excess matches across methods inside each problem (0.318, 0.503, 0.722, and 8.488).

| Method | piecewise | gaussian | hetero | tail jump |
| --- | --- | --- | --- | --- |
| passive | 0.198 [0.125, 0.270] | 0.251 [0.161, 0.340] | 0.425 [0.310, 0.540] | 5.948 [5.481, 6.415] |
| iGS | 0.186 [0.127, 0.245] | 0.216 [0.158, 0.275] | 0.375 [0.301, 0.449] | 6.529 [6.052, 7.006] |
| RF-QBC | 0.143 [0.111, 0.176] | 0.204 [0.144, 0.264] | 0.334 [0.259, 0.409] | 5.727 [5.263, 6.191] |
| bootstrap, deterministic | 0.143 [0.107, 0.179] | 0.189 [0.142, 0.235] | 0.284 [0.232, 0.336] | 5.714 [5.219, 6.208] |
| bootstrap, randomized | 0.140 [0.108, 0.172] | 0.186 [0.143, 0.229] | 0.315 [0.245, 0.385] | 5.497 [5.115, 5.880] |
| UNREAL | 0.166 [0.114, 0.217] | 0.214 [0.155, 0.274] | 0.347 [0.266, 0.428] | 6.150 [5.476, 6.825] |
| BREAL, β = 1 | 0.165 [0.113, 0.216] | 0.211 [0.152, 0.269] | 0.374 [0.286, 0.462] | 6.206 [5.548, 6.864] |
| Rashomon IVR | 0.163 [0.112, 0.214] | 0.209 [0.153, 0.265] | 0.353 [0.274, 0.432] | 6.301 [5.629, 6.972] |
| bootstrap IVR | 0.142 [0.110, 0.174] | 0.192 [0.146, 0.238] | 0.329 [0.256, 0.402] | 5.730 [5.313, 6.147] |

Paired differences that carry the scientific question are below. Negative means the first method has the smaller excess risk. The figure is `experiments/study3_regression/stage8/output/curves.png`.

**Same committee, two scores.** Rashomon IVR minus UNREAL contains 0 on both budgets on every problem. The largest terminal point estimate is the tail jump, +0.150 [−0.047, +0.348], where IVR is the worse of the two. Bootstrap IVR minus randomized bootstrap variance contains 0 on piecewise, Gaussian, and heteroskedastic data. On the tail jump the terminal interval lies entirely above 0: +0.232 [+0.053, +0.412]. The integrated interval on that comparison contains 0. Changing the score moved queries and did not reduce risk. On the one problem where the terminal interval separates, the integrated score is the one that lost.

**Same score, two committees.** Rashomon IVR minus bootstrap IVR contains 0 on both budgets for piecewise, Gaussian, and heteroskedastic data. On the tail jump the integrated interval lies entirely above 0, +0.646 [+0.064, +1.228], and the terminal interval contains 0 with the same sign, +0.571 [−0.016, +1.158]. UNREAL minus randomized bootstrap is the variance version of the same cross. It contains 0 on the first three problems. On the tail jump both budgets lie entirely above 0, as quoted in Section 2. The committee, not the choice between variance and integrated variance, is what separates.

**Against passive learning and the forest.** Randomized bootstrap beats passive learning on both budgets for piecewise (passive minus bootstrap, terminal +0.058 [+0.003, +0.112], integrated +0.054 [+0.014, +0.093]) and for the Gaussian cell (terminal +0.065 [+0.003, +0.127], integrated +0.089 [+0.023, +0.156]). UNREAL beats passive learning on the integrated curve only, on piecewise and on the Gaussian cell, and the terminal intervals contain 0. Rashomon IVR has the same pattern. On the heteroskedastic process every UNREAL and Rashomon-IVR comparison with passive learning contains 0 on both budgets. On the tail jump, passive learning beats UNREAL's point estimate and the interval contains 0; passive learning is worse than randomized bootstrap on both budgets (terminal +0.451 [+0.223, +0.679]).

Bootstrap IVR beats passive learning on both budgets on the piecewise problem (terminal −0.055 [−0.110, −0.001], integrated −0.058 [−0.100, −0.016]). Randomized bootstrap variance does the same, and the difference between those two methods contains 0. The gain travels with the bootstrap committee.

One integrated interval lies entirely below 0 for bootstrap IVR minus the forest: heteroskedastic integrated −0.033 [−0.066, −0.001], and piecewise integrated −0.011 [−0.019, −0.002]. Both terminal intervals contain 0. A single budget on a single problem is not a practical advantage under the rule Stage 6 froze, and the comparison is not a Rashomon result.

Deterministic and randomized bootstrap do not separate on either budget on any of the four problems. BREAL at β = 1 does not separate from UNREAL, except that on the heteroskedastic process BREAL's terminal excess is higher than randomized bootstrap's: +0.059 [+0.002, +0.116]. The integrated interval contains 0. Gibbs reweighting remains a change of weights without a gain in risk.

## 7. Epsilon sensitivity

The epsilon arm is the Stage 6 Gaussian cell only, seed 83542, 12 paired replications, ε in {0.2, 0.5, 1.0}, UNREAL variance against Rashomon IVR. It is a sensitivity check of a frozen pair. It is not a search over ε, and it is not the confirmation sample from Section 6.

Every fit was exact. Mean IVR committee sizes were 9.9, 13.7, and 44.2, against 9.9, 13.5, and 42.8 for UNREAL. IVR and variance selected different indices on 34%, 35%, and 45% of queries. The paired difference, IVR minus UNREAL, contains 0 on both budgets at every ε:

| ε | Terminal | Integrated |
| --- | --- | --- |
| 0.2 | +0.001 [−0.010, +0.012] | −0.001 [−0.008, +0.005] |
| 0.5 | +0.002 [−0.014, +0.018] | +0.004 [−0.007, +0.015] |
| 1.0 | −0.004 [−0.029, +0.020] | +0.008 [−0.011, +0.026] |

A larger Rashomon set creates more disagreement between the two scores and does not create a risk difference. The plug-in variance never hit the floor on this noisy cell, so the fallback is not what is forcing the scores together. Section 4's rank-one algebra is the reason they stay close when the set is small. At ε = 1 the set is large enough for the scores to diverge on nearly half the queries, and the excess-risk interval still contains 0.

## 8. Committee construction versus the acquisition function

The cross in Section 6 is the ablation. Reading it in one place:

| Comparison | What changed | What the intervals do |
| --- | --- | --- |
| Rashomon IVR vs UNREAL | score only | contain 0 on both budgets, all four problems |
| bootstrap IVR vs bootstrap variance | score only | contain 0, except tail-jump terminal, where IVR is worse |
| Rashomon IVR vs bootstrap IVR | committee only | contain 0 on three problems; tail-jump integrated favors bootstrap |
| UNREAL vs bootstrap variance | committee only | contain 0 on three problems; tail jump favors bootstrap on both budgets |
| signature weights vs UNREAL | committee weights | regret difference 0 on three diagnostic problems |

The queries do change. Rashomon disagreement rates between IVR and variance are 0.16, 0.36, 0.39, and 0.48 across the four curve problems. Bootstrap disagreement rates are 0.23, 0.36, 0.36, and 0.45. Fallback to variance because `σ²` was numerically zero occurred on 36% of Rashomon-IVR queries and 24% of bootstrap-IVR queries on the piecewise curves, and on 0% of queries on the three noisy problems. The noisy problems are the ones where the formula is actually being used, and they are the ones where the risk intervals contain 0 or favor the variance score.

The hypothesis that a covariance score would help a Rashomon committee more than it helps a bootstrap committee is not supported. The hypothesis that the Rashomon committee is the wrong committee on a misspecified partition is supported on the tail jump, for both scores.

## 9. Computational feasibility

The working budget in the brief was about three hours. The depth-2 design finished in a little over a minute of pool time on four workers: the diagnostic pool reported 2.8 seconds, the curves 60.9 seconds, and the epsilon arm 3.4 seconds. That clock is not a reason to claim the method is cheap at the depth Stage 7 had to use.

Stage 7 depth-3 committees ran from about 23,000 to 31,000 trees on the synthetic complexity problem and hit the 50,000 cap on the real-data bridge. One autompg bootstrap replication was still inside the solver more than an hour after that phase began, past the nominal 8-second limit. Stage 8 did not repeat those curves. Integrated variance reduction needs a Gram matrix on the committee. At depth 2 the committees have tens of trees and the Gram matrix is negligible next to the solve. At the Stage 7 sizes the Gram matrix is not a reasonable object, and a signature compression would not have saved it: Stage 7 already found that the number of signatures tracked the number of trees.

Every Stage 8 acquisition fit was certified exact under the Stage 6 definition: optimal, exhausted, not capped, and nonempty. Nothing was dropped. The jsonl checkpoints are the full record, including the fields a failure would have filled. There were no failures.

The oracle is feasible only because an ε = 0 depth-2 refit on 21 rows takes milliseconds. A diagnostic that refit a depth-3 Rashomon set for every pool point and every hypothetical label is the experiment Stage 7's timings rule out. The report treats that as a computational fact about the model class, not as a missing plot.

## 10. Negative findings and counterexamples

1. Rashomon IVR does not reduce excess risk relative to UNREAL variance. Both budgets, four processes, plus three values of ε on the Gaussian cell.
2. Bootstrap IVR does not reduce excess risk relative to bootstrap variance. On the tail jump it increases terminal excess risk.
3. On the tail jump, UNREAL, BREAL, and Rashomon IVR all finish worse than randomized bootstrap. For UNREAL and Rashomon IVR both budgets have intervals lying entirely above 0. This is a case in which enumerating the Rashomon set and querying its disagreement hurts.
4. On the piecewise problem, IVR and UNREAL are the same selection rule in the diagnostic (paired regret 0). Half the replications have a zero residual variance, and the mean committee has two signatures. The integrated criterion is undefined or rank-one exactly where Stage 6 found that small Rashomon sets collapse.
5. Unique-signature weights reproduce UNREAL. Predictive multiplicity, measured by distinct pool predictions, is already almost one tree per signature once ε = 0.5 and the problem is noisy. Collapsing duplicates is not an unused degree of freedom.
6. Rank correlation with the refit tree's risk reduction is weak for every score. Several intervals contain 0. The Gaussian Rashomon-IVR Spearman interval lies just above 0 (lower endpoint +0.001) and the paired difference versus UNREAL contains 0. No score has a top-1 rate that would make it a reliable stand-in for the oracle.
7. One tail-jump draw reverses the hoped-for inequality inside the Rashomon committee: variance hits the oracle reduction and IVR misses it by essentially the whole gap.
8. Heteroskedastic noise was the setting in which a homoskedastic `σ²` should have been most costly. The paired intervals for IVR versus variance still contain 0. The noise model is not what was holding the criterion back on these samples.
9. The Stage 6 advantage rule — both budgets entirely below 0, on more than one process — is empty for Rashomon IVR against every baseline in this experiment. Bootstrap IVR meets both budgets only against passive learning, and only on the piecewise process, where ordinary bootstrap variance does the same.
10. Depth 3, real tables, and the 25-dataset grid were not rerun. Stage 8 does not reopen those conclusions and does not replace them.

## 11. Recommended publication direction

A paper that claims a better regression REAL acquisition is not supported by these experiments.

The defensible write-up is a negative methods result, with the cross as the design. Classification REAL uses the Rashomon set because, for sparse decision trees, disagreement among near-optimal models is a useful committee. For cost-complex regression trees on a frozen quantile grid, that disagreement is a poor proxy for the excess-risk reduction of the refit optimal tree. Replacing local variance with Cohn's integrated variance reduction, which is the natural population-level repair, does not fix the proxy. The same formula on a bootstrap committee does not fix it either, and on a regression function whose jump sits outside the grid the Rashomon queries are actively harmful relative to randomized bootstrap ERM.

The piece that would be new is that negative cross, not the formula. The formula should be cited as Cohn, Ghahramani, and Jordan (1996). The bootstrap comparison should stay in the paper, because a gain that appears on both committees would have been an acquisition result, and a gain that appears on only one committee is a committee result. Stage 8 has the second shape on the tail jump, with the bootstrap committee on the better side, and has no gain on the other three processes.

I would not add another acquisition function until there is a model of how a new label changes the optimal regression tree, rather than another functional of the current committee's predictions. Expected error reduction by refitting is that model, and at depth 2 it is cheap enough to be the oracle. It is not an acceptable acquisition rule in a paper whose baseline already has to be computed without the true mean. Using it as the acquisition would leak the regression function whenever the hypothetical label is drawn from the true noise law, and drawing the hypothetical label from the committee returns the proxy that Stage 8 already measured.

Within-leaf posterior variance was considered and not built. A single interpolated tree has no between-tree variance, and a leaf-size score would break the size-1 tie. That score is ordinary tree uncertainty sampling. It does not use the Rashomon set. The piecewise replication with a size-1 committee is a real failure, and a leaf-size score might have queried a small leaf. It would not have explained the tail jump, where the committees are large and the Rashomon scores still point the wrong way.

## 12. Reproduction commands and test results

From the repository root, with `PYTHONPATH` equal to that root:

```bash
python3 -m pytest src/tests/test_stage2.py src/tests/test_stage3.py \
  src/tests/test_stage4.py src/tests/test_stage5.py src/tests/test_stage6.py \
  src/tests/test_stage7.py src/tests/test_stage8.py -q
```

That command reported 48 passed in 7.85 seconds on December 2, 2026. The Stage 8 tests check the rank-one identity, a rank-two case in which integrated variance reduction and local variance select different points, the explicit covariance sum, signature weights, the residual-variance plug-in, and the fact that scores on the pool do not change when test labels are shifted.

```bash
python3 -u -m experiments.study3_regression.stage8.run_stage8 --phase all
```

Phases can be run alone: `diagnostic`, `curves`, `epsilon`, `summarize`. The runner appends jsonl checkpoints and skips a key that is already present. A clean rerun starts by moving `experiments/study3_regression/stage8/output/*.jsonl` aside. Summaries and the figure are rewritten from the jsonl by `--phase summarize`.

Outputs:

- `experiments/study3_regression/stage8/output/config.json` — the frozen constants.
- `diagnostic.jsonl`, `diagnostic_summary.json` — one-step oracle.
- `curves.jsonl`, `curves_summary.json`, `curves.png` — learning curves.
- `epsilon.jsonl`, `epsilon_summary.json` — the Gaussian ε grid.

Stage 6 and Stage 7 commands are unchanged. Their reports were not edited. The Stage 8 code imports them and does not modify their query functions.
