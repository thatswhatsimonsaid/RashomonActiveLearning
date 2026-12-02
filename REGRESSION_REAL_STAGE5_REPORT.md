# Regression REAL — Stage 5: Bootstrap Model Laws and Noise Sensitivity

Stage 5 asks whether uniform Rashomon enumeration supplies acquisition information beyond two bootstrap facts: resampling variability, and the bootstrap's own representation of trees that tie for the optimum. It does not search for a new data-generating process, and it does not replace the Stage 2, Stage 3, or Stage 4 results. Those reports stay as written, including the cells where UNREAL is worse.

The exact half is Design B, depth 2, n = 8, uniform P = Q, and λ in {1/100, 1/25, 1/20, 3/50}. The final retrainer is the Stage 4 rule for every method: lowest objective, then fewer leaves, then structure order. Acquisition ties break toward the smallest atom index. Passive learning is the uniform average over unobserved atoms. The noise half is a separate one-step pilot and is not a Monte Carlo estimate of these population risks.

The saved run finished at 4:52 PM Pacific on December 1, 2026, in 114 seconds. The repository has no GitHub Actions workflows.

## 1. Three bootstrap committee laws

A bootstrap draw contributes one of three distributions over the trees that minimize SSE + λ·SST·(number of leaves).

Law 1, deterministic. The draw contributes the single tie-broken optimal tree. The acquisition score is the variance of that prediction across draws. This is the Stage 4 bootstrap.

Law 2, uniform over optimal structures. The draw contributes one tree drawn uniformly from the optimal structures. Duplicate predictions count separately when the structures differ and the fitted vectors do not. The score is the variance of that mixture. This is the Stage 4 `bootstrap_mixture_index` score. The reported risk is still the structure-order refit of the chosen atom, not an average of tied final models.

Law 3, average then variance. The draw is replaced by the average of its optimal predictions, and the score is the variance of that average. Within-draw disagreement is removed before the variance is computed. Law 3 is not a point on the path that interpolates law 1 and law 2.

The interpolated law is the mixture of the marginals,

Qα = (1−α) Q_deterministic + α Q_uniform.

Its variance at a candidate x is the quadratic

Vα(x) = (1−α) V_det(x) + α V_uniform(x) + α(1−α) (μ_det(x) − μ_uniform(x))².

The audit checks this identity in two ways, on every eligible atom of every count state, at all four penalties. First, V_uniform equals the within-draw optimal-model variance plus the variance of the draw-wise mean. Second, the variance of the equal mixture of the two marginals equals the quadratic at α = 1/2. A failure raises. None did.

On Design B, n = 8, λ = 1/20, the three laws and the two UNREAL endpoints are

| Rule | Exact risk | Decimal |
| --- | --- | --- |
| Law 1, deterministic bootstrap | 401,987,131/754,974,720 | 0.532451114390 |
| Law 2, uniform over tied optima | 73,613,267/150,994,944 | 0.487521403366 |
| Law 3, variance of the averaged prediction | 1,300,944,011/2,642,411,520 | 0.492332099354 |
| Passive | 84,724,752,871/158,544,691,200 | 0.534390349054 |
| UNREAL at ε = 0 | 1,159,871,957/1,761,607,680 | 0.658416723637 |
| UNREAL at ε = 1 | 171,309,889/330,301,440 | 0.518647115193 |

Law 2 is the rule that produced the reported risk 0.487521. The fraction is identical to Stage 4's `bootstrap_mixture_index`, and the same identity holds on the n = 4 cross-check against Stage 4's deterministic, mixture, passive, and UNREAL values. Law 3 is a different number. It sits between law 1 and law 2 and is already below UNREAL at ε = 1.

The same ordering holds at the other three penalties. At ε = 1, UNREAL beats law 1 when λ is 1/25, 1/20, or 3/50, and it loses to law 1 when λ is 1/100. UNREAL loses to law 2 and to law 3 at ε = 1 for every penalty in the grid, including the Stage 4 cell.

| λ | Law 1 | Law 2 | Law 3 | Passive | UNREAL ε = 0 | UNREAL ε = 1 |
| --- | --- | --- | --- | --- | --- | --- |
| 1/100 | 0.379546 | 0.309082 | 0.292127 | 0.379342 | 0.506277 | 0.414300 |
| 1/25 | 0.450362 | 0.398686 | 0.401477 | 0.459771 | 0.584805 | 0.433582 |
| 1/20 | 0.532451 | 0.487521 | 0.492332 | 0.534390 | 0.658417 | 0.518647 |
| 3/50 | 0.596109 | 0.555006 | 0.560344 | 0.602396 | 0.721210 | 0.580481 |

The ε = 0 column is worse than every baseline at every penalty. Enlarging the Rashomon set is what creates the advantage over law 1. It is not enough to beat a bootstrap that keeps the tied optima.

### What the averaged-final-risk claim means

Stage 4 also reported a second risk, in which the final predictor averages every tree tied for the optimum instead of returning the tie-broken tree. Under that definition the Design B, n = 8, λ = 1/20 risks are UNREAL 37,820,168,861/63,417,876,480, bootstrap 2,621,877,395/3,623,878,656, and passive 132,486,953/183,500,800. The favorable set has earliest tolerance 0/1, one component, and length 1 inside [0, 1].

That is strict superiority at every ε in [0, 1], not a statement that the sensitivity analysis merely ran on that interval. It is a different estimand. The acquisition scores in that Stage 4 block still used the tie-broken tree. The dominance comes from averaging the evaluated predictor. The primary comparison in this report keeps the tie-broken final retrainer, and under that retrainer ε = 0 remains unfavorable.

## 2. Epsilon–alpha transitions

Critical α are roots of differences of the quadratics Vα. A root that is rational is exact. A root that is not rational is enclosed by bisection to width at most 2⁻²⁰. Shells whose neighbors share a query are filled in, because a crossing of two non-winners does not move the acquisition. The population risk is then exact on the complement of the remaining shells. The value exactly at α = 0 and exactly at α = 1 is the index tie-break and is computed directly. It can differ from the one-sided limit; on this design the population comparison at those two points agrees with the adjacent interior. Interior checks at piece midpoints reproduce the direct rational risk, and points inside shells fall inside the reported bounds.

At λ = 1/20 the unresolved shells have total length about 0.00208. At ε = 1 the portion that can still change the joint comparison has length about 1.86×10⁻⁵. The components below are certified on their interiors. The gaps between them are unfavorable, not unresolved.

At ε = 0, UNREAL beats neither passive nor Qα, for any α in [0, 1] and any penalty in the grid. The joint area of the unit square is 0 at λ = 1/100.

At ε = 1 and λ = 1/20, UNREAL beats Qα and passive on six components:

| Component | Interval |
| --- | --- |
| 1 | [0, 4,503,881,723,280/59,510,434,247,537) ≈ [0, 0.075682) |
| 2 | [23,825,928,840,205,240,575/288,030,938,709,468,643,328, 86,911/1,048,576) ≈ [0.082720, 0.082885) |
| 3 | [87,221/1,048,576, 87,333/1,048,576) ≈ [0.083180, 0.083287) |
| 4 | [92,633/1,048,576, 23,161/262,144) ≈ [0.088342, 0.088352) |
| 5 | [92,645/1,048,576, 105,377/1,048,576) ≈ [0.088353, 0.100495) |
| 6 | [107,197/1,048,576, 3,620,550,352/35,340,942,865) ≈ [0.102231, 0.102446) |

The set is not an interval. The largest α such that the joint advantage holds for every smaller randomization is the right end of the first component, 4,503,881,723,280/59,510,434,247,537 ≈ 0.075682. The supremum of the favorable set is 3,620,550,352/35,340,942,865 ≈ 0.102446, and the advantage does not persist up to that supremum. There is no joint advantage for α greater than the supremum. In particular there is none at α = 1, which is law 2. No component beats Qα and loses to passive, so the joint set equals the set on which UNREAL beats Qα. The certified length of the union is about 0.088322. The exact sum is `profiles.at_1.joint_length` in the summary JSON.

The same pattern, with fewer pieces, appears at the neighboring penalties. At λ = 1/25 the certified prefix is 56,417/1,048,576 ≈ 0.053803 and the supremum is 21,973/262,144 ≈ 0.083820, in four components. At λ = 3/50 the prefix is 127,735/1,048,576 ≈ 0.121818 and the supremum is 129,633/1,048,576 ≈ 0.123628, in two components. At λ = 1/100 the prefix is 0.

The area of the unit square on which UNREAL beats Qα and passive is 0 at λ = 1/100, about 0.006211 at λ = 1/25, about 0.011939 at λ = 1/20, and about 0.015581 at λ = 3/50. Each of those areas is enclosed by an unresolved margin below 3×10⁻⁶. The area on which UNREAL beats passive, regardless of α, is 0, 0.507196, 0.361077, and 0.427109. The λ = 1/20 passive area reproduces the Stage 4 length 0.361077. The ε-components on which UNREAL beats law 1 and passive are exactly the Stage 4 components, including the five intervals that begin at 131/201 when λ = 1/20 and the ray that begins at 49/27 when λ = 1/100.

The figure `experiments/study3_regression/stage5/output/epsilon_alpha.png` is the λ = 1/20 square. The joint region is the small block at high ε and α below about 0.10, with a ragged right edge. Above the Stage 4 threshold, and past that edge, UNREAL still beats passive on a positive-length set of ε while Qα has already become the better acquisition. A thin passive-only band sits near ε = 0.35. Below that, and inside the Stage 4 gaps, UNREAL beats neither.

## 3. Revised reading of the Stage 4 advantage

Stage 4 established an exact advantage of index-tie-break UNREAL over deterministic bootstrap and over passive, on a subset of ε in (0, 1] whose earliest point is 131/201, for this one cell. That statement stands. It is an advantage over law 1.

It is not an advantage over bootstrap as a procedure. Replacing the tie-break inside each resample by a uniform draw among optimal structures, and nothing else, drops the bootstrap risk from 0.532451 to 0.487521 and puts it below UNREAL's 0.518647. Replacing each resample by the average of its optimal predictions drops the bootstrap risk to 0.492332, also below UNREAL. The acquisition tie-break and the final retrainer are the same in all three comparisons.

The advantage over law 1 survives a limited amount of tie randomization. On this cell that amount is α ≤ 4,503,881,723,280/59,510,434,247,537, about 0.076, and even that initial interval is followed by gaps. The advantage does not survive the uniform representation of tied models, and it does not survive scoring the variance of their average.

Two negative facts from Stage 4 are unchanged and now hold against all three laws: ε = 0 is unfavorable, and λ = 1/100 has no joint advantage anywhere in the unit square.

## 4. Structural mechanisms, and where they fail

The Stage 4 tie probability 10,765,429,171/17,138,581,504 ≈ 0.628140 is the average, over initial count states that still have an unobserved atom, of the fraction of bootstrap draws with more than one optimal tree. The weight of a state is its multinomial mass, and the weight of a draw is the usual multinomial bootstrap weight n!/d! · ∏ c_i^{d_i}. States with all eight atoms observed are excluded, because they contribute no query. For n = 8 that is only the all-ones state. Putting it back in changes the average to 86,243,780,693/137,438,953,472 ≈ 0.627506. The 0.628 figure is not an average over a selected favorable event. It is the acquisition-eligible bootstrap tie rate.

Across eligible atoms and states, weighted by multinomial mass, the within-draw variance is 1,548,863,005,819,072,937,984/2,698,250,784,876,014,082,237 ≈ 0.574 of V_uniform at λ = 1/20. A little more than half of the law-2 score is disagreement among trees that the resample itself declares optimal. The rest is the variance of the draw-wise mean, which is the law-3 score. Law 1 and law 2 select different atoms on 36.3% of the population. Law 2 and law 3 differ on 16.1%. All three agree on 59.6%.

The six Stage 4 states, at λ = 1/20, show both directions. Risks below are the refit excess risks.

The largest positive state, counts (3,0,2,0,0,2,1,0), has eligible risks 137/36, 4, 0, and 415/36 on atoms 1, 3, 4, and 7. Law 1 queries atom 7. Law 2 and law 3 query atom 1, which is also UNREAL's query. Randomizing the tie moves bootstrap onto UNREAL and still misses the zero-risk atom. The variance ranking reverses: law 1 orders the atoms (7, 4, 3, 1) and law 2 orders them (1, 4, 3, 7). Atom 1 has deterministic variance 0.165 and uniform variance 11.64, of which 9.59 is within the draw and 2.05 is between draws. The flip is the within-draw term. Law 2 puts positive weight on nine structures that law 1 never selects, including the true tree `[0 [1 leaf | leaf] | [2 leaf | leaf]]`. The tie-break discards them; the uniform law counts them.

The state (3,0,3,0,0,0,1,1) is the counterexample. Atoms 1, 3, and 4 have refit risk 0, and atom 5 has risk 185/16. All three bootstrap laws query atom 5. UNREAL queries atom 1. Three optimal structures receive law-2 weight and zero law-1 weight, and the variance ranking does not change. Bootstrap representation of the tie does not discover the zero-risk query.

The state (2,0,1,2,0,2,1,0) runs the other way. Law 1 queries atom 7 and law 2 queries atom 4. Both refits have risk 0. UNREAL queries atom 1 and has risk 4. Here the randomized bootstrap avoids the mistake that uniform Rashomon enumeration makes. Law 2 again carries a long list of structures with law-1 weight zero; twenty-one of them are absent from the deterministic winner distribution.

On (1,0,3,0,0,0,1,3), law 1 queries atom 4 (risk 0) and law 2 queries atom 1 (risk 185/16). Law 2 adopts UNREAL's bad query. On (2,0,1,0,0,0,2,3), law 1 queries atom 5 (risk 5/9) and law 2 queries atom 1 (risk 415/36). Same pattern. On (2,1,2,1,0,2,0,0) the three laws and UNREAL all query atom 4, the zero-risk atom. Tie randomization does not move it.

The regime-support partition does not yield a sufficient certificate. States are grouped by which of the four response regimes are present. The groups are defined without looking at who wins. At λ = 1/20 the largest positive contribution against law 1 is the pattern with R00 missing and the other three regimes present, probability 0.0884, contribution about +0.0298. The largest negative contribution is the pattern with all four regimes present, probability 0.621, contribution about −0.0200. The net is the population gap. Against law 2 the same missing-R00 pattern stays positive (about +0.0139), but the pattern that has R00, R01, and R10 and misses R11 flips from about +0.0038 to about −0.0354, and the net becomes negative. No regime pattern is favorable against every law, and no single pattern pays for the complement. The population sign remains a cancellation across query classes, as Stage 4 found, and under law 2 the cancellation goes against UNREAL.

## 5. Noisy-regression pilot

The pilot keeps Designs A and B and adds Y = m(X) + σZ with Z standard normal, at σ in {0, 0.25, 0.75}, n in {8, 20}, depth 2, and λ = 0.05. P_X, Q_X, and C_X are all uniform on the eight atoms. The initial sample is drawn from Q_X. The candidate pool is 32 fresh observation IDs drawn from C_X, so labeled IDs are excluded by construction and several candidates may share an input. The risk is excess squared error of the tie-broken refit against m, averaged uniformly on P_X. It is not error against a noisy label. Methods share the initial sample, the pool, the pool labels, and the refit. UNREAL is evaluated at ε in {0, 0.5, 1}. Bootstrap committees are Monte Carlo of size 64. Each cell has 48 independent replications and a Student-t 95% interval for the mean and for the paired difference. The seed is 1542.

This is not the exact population experiment. A candidate with a repeated input is legal, the bootstrap is a sample rather than the full multinomial, and the reported mean is an average over random initial samples rather than the multinomial mixture. The σ = 0 cells are not estimates of 0.518647.

Ties are structural. A draw is counted as tied when a second tree lies within absolute objective tolerance 10⁻⁸ of the best. At σ = 0 the three relative-gap bands 10⁻⁸, 10⁻⁴, and 10⁻² agree, and the median relative gap from the tied class to the next distinct objective is 0.50 on Design A, n = 8, and 0.33 on Design B, n = 8. Given a tie, the tied trees make different predictions on every Design A and Design B draw at σ = 0 (disagreement rate 1). Noise does not replace those ties by a cloud of near-ties. On Design B, n = 8, the 10⁻⁸ tie rate goes from 0.671 at σ = 0 to 0.609 at σ = 0.25 and 0.586 at σ = 0.75, while the 10⁻² band is only about one percentage point higher. The median gap to the next distinct objective falls from 0.33 to 0.21. At n = 20 the tie rate falls to about 0.09 even at σ = 0, and at σ = 0.75 the 10⁻² band rises to about 0.14 while the exact-tie band stays near 0.09. Larger samples reduce structural ties. They do not remove them, and noise does not remove them either.

Within-structure leaf variance, the variance across resamples of one fixed initial tree, is numerically zero on Design A at σ = 0 and n = 8: a leaf that never mixes the three Design A responses has a resample-invariant mean whenever it is nonempty. It rises with σ, to 0.015 and 0.116 on that cell. On Design B, n = 8, it rises from 0.042 to 0.054 to 0.111. The variance of the tie-broken committee prediction stays larger in every cell (1.06, 1.33, and 1.63 on Design B, n = 8). Most of the acquisition signal is still a change of structure.

Selected paired differences, UNREAL minus the named rule, at ε = 1. A negative number favors UNREAL. Intervals that contain 0 are not a finding.

| Cell | Versus law 1 | Versus law 2 | Versus law 3 | Versus passive |
| --- | --- | --- | --- | --- |
| A, n = 8, σ = 0 | −0.104 [−0.194, −0.015] | −0.021 [−0.094, 0.052] | −0.062 [−0.134, 0.009] | −0.148 [−0.242, −0.055] |
| A, n = 8, σ = 0.25 | −0.075 [−0.154, 0.004] | −0.047 [−0.115, 0.021] | −0.069 [−0.147, 0.010] | −0.160 [−0.252, −0.069] |
| A, n = 8, σ = 0.75 | −0.091 [−0.249, 0.066] | −0.021 [−0.102, 0.061] | −0.014 [−0.116, 0.088] | −0.253 [−0.466, −0.041] |
| B, n = 8, σ = 0 | −0.387 [−0.673, −0.101] | −0.218 [−0.455, 0.018] | −0.442 [−0.723, −0.160] | −0.372 [−0.591, −0.153] |
| B, n = 8, σ = 0.25 | −0.531 [−0.835, −0.227] | −0.225 [−0.494, 0.044] | −0.521 [−0.833, −0.209] | −0.550 [−0.796, −0.303] |
| B, n = 8, σ = 0.75 | −0.353 [−0.641, −0.066] | −0.202 [−0.431, 0.028] | −0.456 [−0.784, −0.128] | −0.532 [−0.825, −0.239] |
| B, n = 20, σ = 0.25 | −0.048 [−0.146, 0.050] | −0.024 [−0.056, 0.008] | −0.024 [−0.056, 0.008] | −0.117 [−0.221, −0.012] |
| B, n = 20, σ = 0.75 | +0.043 [−0.026, 0.112] | +0.026 [−0.040, 0.092] | −0.011 [−0.110, 0.087] | −0.040 [−0.122, 0.042] |

On Design B, n = 8, the advantage over law 1, over law 3, and over passive at ε = 1 is present at all three noise levels. The comparison with law 2 favors UNREAL in the point estimate and the interval includes 0 at every noise level. Design A, n = 8, σ = 0, separates UNREAL from law 1 and from passive, and not from law 2. Design A, n = 20, σ = 0, is a complete tie at excess risk 0: every rule's refit matches m. At n = 20 the paired intervals against the bootstrap laws include 0. One Design B, n = 20, σ = 0.25 comparison against passive excludes 0.

Epsilon still orders Design B, n = 8, at every noise level: the ε = 1 mean is below the ε = 0.5 mean, which is below the ε = 0 mean. That ordering is not general. On Design A, n = 20, σ = 0.25, the ε = 0.5 point estimate is the best of the three UNREAL settings, and none of the paired bootstrap intervals excludes 0.

A paired committee-size check on Design B, n = 8, σ = 0.25, ε = 1, uses 24 replications and the same resamples at sizes 32, 64, and 128. UNREAL stays at 0.465 and passive stays at 0.772, which is the check that those two rules ignore the committee. The bootstrap means move: law 1 is 0.732, 0.754, 0.630; law 2 is 0.531, 0.545, 0.557; law 3 is 0.800, 0.877, 0.909. UNREAL's point estimate is lower at each size. The bootstrap score itself moves by about a tenth, so a committee of this size is a noisy acquisition rule. The check is too small to separate law 2.

## 6. Reproduction and tests

From the repository root:

```bash
PYTHONPATH=. python3 -u experiments/study3_regression/stage5/run_stage5.py
python3 -m pytest src/tests/test_stage2.py src/tests/test_stage3.py src/tests/test_stage4.py src/tests/test_stage5.py -q
```

The runner writes `experiments/study3_regression/stage5/output/stage5_summary.json` and `epsilon_alpha.png`. The n = 4 tests recompute law 1, law 2, passive, both UNREAL endpoints, and the tie probability against Stage 4, check that the alpha step function covers [0, 1] and matches the direct risk on interiors, and check that the noise fitter returns the Stage 4 tree and predictions on three count states. The saved-summary test locks the six Design B headline fractions and the identification of 0.487521 with law 2. The Stage 2, Stage 3, Stage 4, and Stage 5 tests together were 28 passed.

The exact epsilon components against law 1 are asserted equal to the Stage 4 components inside the runner, including the five λ = 1/20 intervals and the λ = 1/100 ray that starts at 49/27.

## 7. Implications for practical regression REAL

On this design, uniform Rashomon enumeration is an acquisition signal beyond deterministic tie-broken bootstrap, on a narrow and non-monotone set of (ε, α), and it is not an acquisition signal beyond a bootstrap that keeps every optimal tree. Two different ways of keeping those trees, drawing one uniformly or scoring the variance of their average, both produce a lower unconditional risk than UNREAL at ε = 1 for every penalty in {0.01, 0.04, 0.05, 0.06}. The joint advantage over the interpolated law persists for all α up to about 0.076 when λ = 0.05, then only on a thin set of gaps, and not past about 0.102. At λ = 0.01 it does not persist for any α.

The practical distinction is the tie convention inside the resample, not the choice of final retrainer. Averaging the final tied ERMs is a different estimand, and under that estimand the Stage 4 dominance on the whole of [0, 1] remains true. It does not say that the Rashomon committee saw something the bootstrap committee did not.

The noise pilot does not reverse this. Structural ties survive σ = 0.75, tied trees disagree in their predictions, and within-leaf variance stays smaller than between-structure variance. Where a paired interval separates UNREAL from a baseline, the baseline is law 1, law 3, or passive, on Design B at n = 8 or on Design A at n = 8 and σ = 0. No cell separates UNREAL from law 2. Nothing here is a general advantage over bootstrap. Any such claim has to name the bootstrap law, the penalty, the epsilon, and the tie convention inside the resample.
