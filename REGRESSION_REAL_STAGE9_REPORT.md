# Regression REAL — Stage 9 Report

The catalog finished at 11:14 AM Pacific on December 8, 2026. It is an exact enumeration on the four-atom and eight-atom designs. No learning curve was run. Stages 0–8 were not edited.

## 1. Executive summary

Leaf-parameter uncertainty does not explain the gap between regression REAL and randomized bootstrap, and adding it does not produce a better acquisition rule.

Two constructions were derived in closed form and frozen before the catalog was read.

- Tolerance REAL. A structure is eligible when its fitted objective is at most `(1 + ε) J*`. Around that fitted tree, leaf values may move inside the ellipsoid `Σ_l n_l (θ_l − θ̂_l)² ≤ Δ_T`, with `Δ_T = (1 + ε) J* − J(T, θ̂)`. The committee is uniform on eligible structures and uniform inside each ellipsoid. Predictions use the analytical variance of that uniform law, not Monte Carlo.
- Calibrated REAL. The same uniform structural committee, plus the ordinary leaf-mean variance `σ² / n_l`. The single optimal tree with that variance, and no other structure, is the ablation that removes Rashomon enumeration.

The acquisition score in both cases is the law of total variance,

`Var(f(x)) = Var_T(θ̂_leaf(T, x)) + E_T[Var(θ_leaf(T, x) | T)]`.

The first term is regression UNREAL. The second term is the new piece. The deployed predictor remains the tie-broken optimal tree at its fitted means.

On the prespecified catalog the second term never selects a one-step refit with lower population excess risk than structural variance alone. The frozen rule therefore does not start a learning curve. The calibrated single-tree score is blind inside a leaf, and it disagrees with the exact fixed-partition risk reduction when a small leaf carries little population mass. On states where the true tree is already fitted, every extra label leaves excess risk unchanged while the objective ellipsoid can still be large.

The hypothesis is not supported. This is a stopping point for the regression acquisition search, not a prompt for another score.

## 2. Mathematical derivations and assumptions

### The SSE identity

For a fixed partition, the leaf mean `θ̂_l` minimizes the leaf sum of squares. Completing the square gives

```
SSE(T, θ) = SSE(T, θ̂) + Σ_l n_l (θ_l − θ̂_l)².
```

The penalty `λ SST |leaves|` does not depend on `θ`. Therefore

```
J(T, θ) = J(T, θ̂) + Σ_l n_l (θ_l − θ̂_l)².
```

An empty leaf has no term and no mean. The identity does not require Gaussian noise, homoskedasticity, or a correct partition. It is checked against the observations in `test_sse_identity_matches_the_observations`.

### The objective ellipsoid

PySORTD keeps a structure when `J(T, θ̂) ≤ (1 + ε) J*` and stores the fitted means. Allowing other leaf values, the same inequality is the ellipsoid

```
Σ_l n_l (θ_l − θ̂_l)² ≤ Δ_T,    Δ_T = (1 + ε) J* − J(T, θ̂).
```

The optimal fitted tree has `Δ = ε J*`. The slack is zero when `ε = 0` or when `J* = 0`. A perfect fit (`SSE = 0`) with a positive penalty still has slack `ε λ SST |leaves|`: the objective will accept some extra SSE in exchange for nothing, because the penalty is already being paid. That budget is not a sampling variance. A worse structure in the same set has less slack, because part of the tolerance was spent on its fitted objective. On the missing-atom state below, the optimal tree's slack at `ε = 0.5` is `0.135` and `J* = 0.27`.

In coordinates `u_l = √n_l (θ_l − θ̂_l)` the set is the Euclidean ball of squared radius `Δ_T` in `d = |leaves|` dimensions. The uniform distribution on that ball is centered at `θ̂`, has uncorrelated coordinates, and has

```
Var(θ_l) = Δ_T / (n_l (d + 2)).
```

The one-dimensional case is the uniform law on an interval, whose variance is `R² / 3`, and `d + 2 = 3`. A Monte Carlo check in three dimensions agrees with the formula (`test_uniform_ball_second_moment_in_one_and_three_dimensions`). This is a second-moment fact about a uniform ball. It is not a posterior and not a confidence region. A chi-square radius would be a different number, and it was not used.

### What "uniform on the Rashomon set" cannot mean

The `d`-dimensional volume of the ellipsoid is proportional to `Δ_T^{d/2} / √(Π_l n_l)`. Uniform weight on structures ignores that factor. On the coarse four-atom state at `ε = 0.5` the committee contains trees with 1, 2, and 3 leaves. On Design B with unequal counts it contains trees with 3 and 4 leaves. Those ellipsoids live in different dimensions, so there is no single Lebesgue measure under which the union is uniform. Volume weights are well-defined only inside one dimension, and they are not an acquisition rule in this stage. The implemented tolerance committee is uniform on structures, then uniform in each ellipsoid. Those are different measures even when `d` is shared: two ellipses with slacks `0.1` and `1` have different volumes (`test_same_dimension_volumes_ignore_uniform_structure_weights`).

### Calibrated leaf variance

Under a correct partition and homoskedastic noise of variance `σ²`,

```
Var(θ̂_l | T) = σ² / n_l.
```

Chipman, George, and McCulloch (Journal of the American Statistical Association, 1998) get the same rate from a normal prior on the leaf mean, in the flat-prior limit. The plug-in used here is `SSE / n` of the tree in question, and it is set to zero when it falls below `10⁻⁸`. That plug-in equals `σ²` only under the model just stated. Pooled `SSE / n` ties two equal-sized leaves whose true noise variances are `1` and `4`. The true leaf-mean variances are `0.25` and `1`.

### Law of total variance

Both conditional laws are centered at `θ̂`, so

```
Var(f(x)) = Var_T(θ̂_leaf(T, x)) + E_T[Var(θ_leaf(T, x) | T)].
```

The score is this sum. The retrainer returns `θ̂` of the optimal tree and ignores the ellipsoid. A large `Δ` on that tree means the objective would have tolerated other leaf values. It does not mean the refit will draw them.

Scaling every response by `c` scales SSE, `J`, `Δ`, and these variances by `c²`, so the argmax is unchanged. Adding a constant does not change SSE or the leaf deviations. Zero SST makes the penalty zero; if every response is equal then `J* = 0` and every slack is zero.

### Fixed partition, one more label

Hold the partition fixed. Put population mass `p_l` on leaf `l`, and add one homoskedastic label there. The expected integrated excess risk falls by

```
p_l σ² / (n_l (n_l + 1)).
```

The leaf with the largest `σ² / n_l` is not this maximizer. With unit noise, sizes `(1, 5)` and masses `(0.02, 0.98)`, the reductions are `0.010` and `0.0327`. Variance picks the small leaf. Risk reduction picks the large one. This comparison uses no Rashomon set.

The identity stops applying as a risk calculation once the optimal structure is allowed to change. On the missing-atom state, updating the current leaf mean recovers `0.444` of the excess risk and the refit, which changes the tree, recovers `1`.

## 3. Literature and novelty

The calibrated variance is already the leaf-mean posterior of Bayesian CART (Chipman, George, and McCulloch, JASA 1998) and of BART (Chipman, George, and McCulloch, Annals of Applied Statistics, 2010). Active learning that maximizes that predictive variance, or its integrated reduction, is the ALM / ALC pair used for Bayesian trees and Gaussian processes (MacKay; Cohn, Ghahramani, and Jordan, JAIR 1996; Seo, Wallat, Graepel, and Obermayer, 2000; Gramacy's treed-model sampling papers). Restricting the tree prior to a Rashomon set changes the support of the structural mixture. It does not change the leaf calculation.

An ellipsoid description of a convex coefficient Rashomon set is used for sparse generalized additive models (the NeurIPS 2023 GAM paper). That is one convex set in a fixed dimension. A regression-tree objective minimized at the empirical leaf means, with the loss written as within-leaf SSE plus a penalty, is explicit in the contextual-optimization treatment of regression-tree Rashomon sets (arXiv 2610.04385). That paper then uses the empirical distribution of the training responses in the leaf, not a uniform draw from non-optimal leaf values.

Classification REAL enumerates structures. It does not have a continuous leaf mean. The uniform-on-ellipsoid committee is the level set of the regression objective written in the SSE identity. I did not find a paper that uses that uniform law as an active-learning score. The diagnostics below are why it should not be proposed as a method. The formula is not a new uncertainty model.

## 4. Exact diagnostic results

The catalog is 30 states: the four-atom design and Design B, counts and populations fixed in `protocol.py`, `ε ∈ {0, 0.5, 1}`, depth 2, plus a depth-0 stump and a penalty `λ = 1` on one four-atom count vector. `λ = 0.01` is the Stage 6 value. `λ = 1/20` is the Stage 5 Design B value. `λ = 1` is a coarse regime chosen because it is an order of magnitude above `0.01`, not because of a query. Every legal tree is enumerated. The true atom responses and the population weights are used only to score the refit. Bootstrap variance on the four-atom states is the exact multinomial law of the tie-broken optimal tree from Stage 2. It does not depend on `ε`.

The frozen curve rule: run a learning curve only if, at `ε = 0.5`, a parameter-aware mixture selects a refit with strictly lower population excess risk than both structural variance and the single-tree calibrated score. The catalog does not contain such a state. `curve_triggered` is false.

### The true tree is already fitted

On counts `(5, 1, 4, 2)`, `(2, 2, 2, 2)`, and both Design B count vectors, at `λ = 0.01` or `λ = 1/20`, the optimal tree is the true partition, `SSE = 0`, and the initial excess risk is 0. Adding any one atom copy leaves the excess risk at 0. Every method has regret 0. The selections still differ. At `ε = 0.5` on Design B with counts `(3, 1, 2, 1, 3, 1, 2, 1)`, structural variance selects atom 2, calibrated REAL selects atom 3, and the single tree selects atom 0. None of those choices changes the risk. The optimal tree's ellipsoid slack is `7.57` against `J* = 15.14`. The objective is willing to move the leaf means. The refit is not.

At `ε = 0` the slack is 0 and the tolerance score equals the structural score, which is identically zero when the committee has one signature.

### The missing atom

Counts `(4, 2, 2, 0)`, uniform population, `λ = 0.01`. Atoms are `(0,0), (0,1), (1,0), (1,1)` with responses `−2, −2, 1, 3`. Atom 3 is absent. The optimal tree is `[0 leaf | leaf]`, SSE `0`, `J* = 0.27`, initial excess risk `1`. The refit reductions are `(0, 0, 0, 1)`. Querying atom 3 changes the structure and removes the excess risk. Updating the current right-hand mean, without changing the structure, reduces it by `0.444`.

At `ε = 0` the committee has one tree. Structural, tolerance, calibrated, and single-tree scores are all zero. The tie break selects atom 0. Regret is `1`. Bootstrap variance is `(0.0001, 0.0001, 0.811, 0.811)` and the tie break selects atom 2, which also has regret `1`.

At `ε = 0.5` a second tree enters, `[1 [0 leaf | leaf] | leaf]`, objective `0.405`. It is on the boundary: `0.405 / 0.27 − 1 = 0.5`. That tree routes the unseen atom into the leaf of atom 1 and predicts `−2` there. The optimal tree predicts `1`. The two predictions agree on the three observed atoms.

| Score | Values on the four atoms | Selected | Regret |
| --- | --- | --- | --- |
| Structural | 0, 0, 0, 2.25 | 3 | 0 |
| Tolerance | 0.0028, 0.0028, 0.0084, 2.258 | 3 | 0 |
| Calibrated | 0, 0, 0, 2.25 | 3 | 0 |
| Single tree | 0, 0, 0, 0 | 0 | 1 |
| Bootstrap | 0.0001, 0.0001, 0.811, 0.811 | 2 | 1 |

The leaf term is either zero, because every fitted SSE is zero, or about `0.01` against a structural spike of `2.25`. Calibrated REAL equals UNREAL. Tolerance REAL selects the same atom. The single-tree leaf score has nothing to rank, because the fitted tree interpolates. Bootstrap ties the missing atom with its sibling and the index rule picks the sibling.

Counts `(6, 1, 1, 0)` with population masses `(0.7, 0.1, 0.1, 0.1)` repeat the pattern. The oracle reduction is `0.4`, the fixed-structure update recovers `0.2`, and at `ε = 0.5` the three committee scores select atom 3 while the single tree and the bootstrap tie-break do not. The within-leaf tolerance scores are `0.0014, 0.0014, 0.0098` on top of a structural `2.25` at atom 3.

This is a real one-step difference between the `ε = 0.5` Rashomon set and bootstrap. It is a difference in structural disagreement. The parameter layer does not create it, and it sits on the ε boundary of one extra tree. At `ε = 0` the same state is a tie at score zero.

### Unique structure, positive SSE

Depth 0, or `λ = 1` at `ε = 0`, on counts `(5, 1, 4, 2)`. The only tree is the constant fit. SSE is `45.667`, initial excess risk is `4.528`. Every score is constant across atoms, because there is one leaf. The tie break selects atom 0. Refit reductions are `−0.0669, −0.0669, +0.0219, +0.0219`. Adding another copy of response `−2` increases excess risk. Adding a `1` or a `3` reduces it by `0.0219`. The structure does not change, so the fixed-structure update matches the refit. Regret of every constant score is `0.0888`.

Leaf-mean variance cannot prefer one atom inside a shared leaf. The labels that help are the ones that pull the constant toward the larger responses, and they are not marked by `1 / n` or by `Δ / (n(d + 2))`. At depth 0 and `ε = 0.5` the tolerance score is the positive constant `0.641`. The slack is `23.06`. The score is still constant, so the selected atom is unchanged.

At `λ = 1`, depth 2, `ε = 0.5`, four structures are eligible, with 1, 2, 2, and 3 leaves. Structural variance is `(0.658, 1.950, 0.852, 1.269)` and selects atom 1. Tolerance and calibrated REAL also select atom 1. That atom has the harmful reduction `−0.0669`. The single-tree score is the constant `0.317` and selects atom 0, which is the same harmful reduction. Bootstrap variance is constant as well, because its winners are constant predictors. Opening the Rashomon set and adding leaf variance moves the query from one harmful atom to the other. It does not find atoms 2 or 3.

### Fixed-partition formulas, isolated from enumeration

These two comparisons do not depend on a tree search.

- Sizes `(1, 5)`, masses `(0.02, 0.98)`, unit noise. Leaf-mean variances `1` and `0.2`. Risk reductions `0.010` and `0.0327`. The variance score and the risk reduction select different leaves.
- Sizes `(4, 4)`, noise variances `1` and `4`. True leaf-mean variances `0.25` and `1`. A pooled residual variance assigns both leaves `0.625`.

## 5. Simulation results

No learning curve was run. The rule in `protocol.py` requires a parameter-aware mixture to beat both structural variance and the single-tree score on a refit, at `ε = 0.5`, on at least one prespecified state. No state does that. Running the Stage 6 or Stage 8 grids after that result would be the search the brief says to stop.

PySORTD is not installed in this environment. The four-atom and Design B enumerators do not call it. Stage 2 certified the four-atom enumerator against PySORTD on the audited samples. This stage does not add a new solver comparison.

## 6. Structural versus parameter uncertainty

Read the missing-atom row and the coarse row as the ablation.

| Piece removed | Missing atom, `ε = 0.5` | Coarse stump, `λ = 1`, `ε = 0.5` |
| --- | --- | --- |
| Nothing (tolerance or calibrated mixture) | selects the oracle atom | selects a harmful atom |
| Leaf term removed (structural variance) | same oracle atom | same harmful atom |
| All but one tree (calibrated single tree) | score zero, regret `1` | flat score, same regret as the mixture |
| Rashomon set replaced by bootstrap | tie, regret `1` | flat score, same regret |
| `ε` set to 0 | score zero, regret `1` | one tree, same harmful tie-break |

Structural multiplicity is what finds the missing atom, and only after `ε` admits the second tree. The leaf term does not change that selection. On the stump, structural multiplicity and the leaf term agree with each other and point at a label that increases excess risk. The single-tree parameter score is a function of the leaf, so two atoms in one leaf are tied no matter which response would help.

The fixed-partition formula is the right target only while the structure stays put. On the missing atom it accounts for `0.444` of a `1.0` refit gain. A score aimed at `σ² / n_l` is aimed at the smaller number, and on that state the plug-in `σ²` is zero.

## 7. Computational feasibility

The 30-state catalog, including the exact four-atom bootstrap law, finished in under a second. Predictive moments are closed form. No continuous parameter vector is sampled in the method. The Monte Carlo in the unit test checks the ball formula and is not an acquisition rule.

Depth-3 enumeration and the Stage 7 timeout were not approached. Committees here have at most four trees. Nothing was capped, and nothing was dropped. The json record is `experiments/study3_regression/stage9/output/catalog.json`.

## 8. Limitations and counterexamples

1. Tolerance variance on the optimal tree is `ε J* / (n_l (d + 2))`. When the tree interpolates, `J*` is the penalty and the radius is objective budget. Design B carries slack `7.57` with refit reduction identically zero.
2. At `ε = 0`, or at `J* = 0`, the ellipsoid is a point and tolerance REAL is UNREAL.
3. Uniform-on-structures is not uniform on the union of ellipsoids, and the union is not a single dimension. The coarse committee mixes dimensions 1, 2, and 3.
4. `σ² / n_l` picks the small leaf. The fixed-partition risk reduction on masses `(0.02, 0.98)` and sizes `(1, 5)` picks the large leaf.
5. Pooled residual variance ties heteroskedastic leaves of equal size.
6. Inside one leaf, every parameter score is constant. The stump's helpful labels are atoms 2 and 3. Every score selects atom 0 or, once several trees are admitted, atom 1. Both increase excess risk.
7. The missing-atom win for the Rashomon set over bootstrap is structural, sits on the `ε = 0.5` boundary of one tree, and disappears at `ε = 0`. The leaf correction is `0.01` on a spike of `2.25`.
8. The final predictor does not draw from the ellipsoid or from `σ² / n_l`. A committee variance can be large at an `x` whose label does not move the refit tree. Stages 6–8 already measured that gap on continuous designs. This stage does not reopen those curves.
9. The catalog is noiseless at the atom level: every copy of an atom has the same response. Within-leaf residual variance is bias from pooling, or it is zero. The Gaussian fixed-partition formula is reported separately so that case is not confused with the refit.

## 9. Reproduction

From the repository root:

```bash
python3 -m pytest src/tests/test_stage9.py -q
python3 -m experiments.study3_regression.stage9.run_stage9
```

On December 8, 2026, the tests reported 8 passed. The catalog command writes `experiments/study3_regression/stage9/output/catalog.json` and prints `curve_triggered=False`.

This environment does not have SciPy, scikit-learn, or PySORTD installed, so the Stage 2–8 suites were not re-executed. Stage 9 does not modify those modules. The Stage 9 tests cover the SSE identity, the `ε J*` slack, the ball second moment, the variance decomposition, the fixed-partition counterexample, the volume factor, the calibrated `1 / n_l` rate, and the empty-leaf rejection.

## 10. Recommendation

Stop the regression acquisition search.

The question was whether randomized bootstrap wins because the Rashomon committee has structures and not leaf parameters. On these designs the leaf term is either zero, constant on the atoms that share a leaf, or a small addition that does not change the selected refit. The one state where an `ε = 0.5` Rashomon committee beats both the single tree and bootstrap is ordinary structural disagreement about an unseen atom, and it is the disagreement UNREAL already scores. Stages 6–8 found that this kind of disagreement does not produce a paired excess-risk advantage over randomized bootstrap once the features are a frozen quantile grid and the predictor is refit for 20 queries. Stage 9 does not supply a leaf-parameter reason to expect a different result.

A calibrated leaf variance on one tree is Bayesian CART, or ordinary least squares, and it does not require enumeration. It is also the wrong ranking for population risk when leaf size and population mass disagree, and it cannot see which label inside a leaf is the useful one. The objective ellipsoid is a coherent description of the regression Rashomon set once leaf values are freed. It is not a confidence set, and on the catalog it does not find labels that the structural score misses.

Further theoretical work on regression trees and active learning would have to model the refit, including the event that the optimal partition changes. Another functional of the current committee, structural or leafwise, is the object Stages 8 and 9 have now both measured.
