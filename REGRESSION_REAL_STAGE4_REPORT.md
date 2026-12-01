# Regression REAL — Stage 4: Verification of the Favorable Regime

Stage 4 checks the one Design B cell in which Stage 3 found a strict unconditional expected-risk advantage, and it explains the arithmetic of that cell. It does not search for new data-generating processes. Study 0, Stage 2, and Stage 3 are unchanged, including their negative results.

The cell is Design B, depth 2, initial sample size n = 8, λ = 1/20, uniform input population, representative initial sampling Q = P, and ε = 1. The input atoms, with X3 varying fastest, and their noiseless responses are

| Atom | x | y | Regime |
| --- | --- | --- | --- |
| 0 | (0,0,0) | −3 | R00 |
| 1 | (0,0,1) | −3 | R00 |
| 2 | (0,1,0) | −1 | R01 |
| 3 | (0,1,1) | −1 | R01 |
| 4 | (1,0,0) | 1 | R10 |
| 5 | (1,0,1) | 4 | R11 |
| 6 | (1,1,0) | 1 | R10 |
| 7 | (1,1,1) | 4 | R11 |

The realizable depth-2 tree is `[0 [1 leaf | leaf] | [2 leaf | leaf]]`. There are 6,435 count states and 28 depth-2 shapes. The Stage 4 enumerator is independent of the Stage 3 enumerator: it does not import it. Leaf means are integers over 2,520 = lcm(1,…,9). Objectives, entry tolerances, variance scores, and population risks are rational. Ties and threshold comparisons are equalities of integers. The Stage 3 floating-point bands (objective 10⁻⁸, committee slack 10⁻⁷, score tie 10⁻¹²) cannot change a decision on this cell: the smallest positive objective gap is 1/480, the smallest positive variance gap is 10,177,581/274,877,906,944 ≈ 3.70×10⁻⁵, and every tree that misses the ε = 1 committee misses the bound by at least 1/80.

The saved population run finished at 3:16 PM Pacific on December 1, 2026, in 223.4 seconds. The repository has no GitHub Actions workflows, so there is no CI result to wait for.

## 1. Independent verification of the strict advantage

At ε = 1 the unconditional population risks are

| Rule | Exact risk | Decimal |
| --- | --- | --- |
| UNREAL, smallest-index tie-break | 171,309,889/330,301,440 | 0.518647115193 |
| Global bootstrap QBC, same tie-break | 401,987,131/754,974,720 | 0.532451114390 |
| Uniform passive | 84,724,752,871/158,544,691,200 | 0.534390349054 |

UNREAL is strictly below both baselines. The gaps are 24,317,231/1,761,607,680 ≈ 0.013804 against bootstrap and 2,496,006,151/158,544,691,200 ≈ 0.015743 against passive. These are the Stage 3 printed values 0.5186471152, 0.5324511144, and 0.5343903491.

The same enumerator reproduces the Stage 3 n = 4, λ = 1/20, ε = 1 risks exactly: UNREAL 8,835/4,096, bootstrap 4,103/2,048, passive 77,591/43,008. On the shared count states (1,1,1,1,0,0,0,0), (2,0,1,0,1,0,0,0), (4,0,0,0,0,0,0,0), and (1,1,1,1,1,1,1,1), the two enumerators return the same structure texts, the same leaf counts, and objectives and leaf predictions within 10⁻⁹. The 28 shapes are the same set. The all-ones sample has SSE 0, predicts the Design B response, and has objective λ·SST·(number of leaves).

The risk is also the degree-9 population polynomial of Section 6. At the uniform distribution that polynomial returns the three fractions above. Replacing every coordinate by twice the uniform value multiplies the UNREAL risk by 2⁹, which is the homogeneity check for degree n+1 = 9.

At ε = 0 on the same cell, UNREAL is worse than both baselines: 1,159,871,957/1,761,607,680 ≈ 0.658417, against the same bootstrap and passive risks. The advantage is an ε = 1 fact. It is not an ε = 0 fact.

## 2. Exact favorable epsilon intervals

A tree enters the committee at tolerance (objective − optimal)/optimal, and the bound is inclusive: at a threshold the enlarged committee is the one that applies. Each elementary piece is constant on a half-open interval [lo, hi). Adjacent favorable pieces are merged. A component [a, b) is favorable on that half-open interval; the endpoint b is scored with the next committee. The terminal component has no right endpoint, because the model class is finite and the last committee stays in force.

The index rule has 1,323 elementary pieces. On 995 of them UNREAL is strictly below both baselines. Those 995 pieces merge into 5 components. Forty further pieces beat passive and lose to bootstrap. No piece beats bootstrap and loses to passive, so the joint favorable set equals the set on which UNREAL beats bootstrap. Beating passive starts earlier, at 128/369 ≈ 0.346883, and covers length 1,208,688,417,215,628,881/3,347,451,876,411,787,716 ≈ 0.361077 inside [0, 1].

The five joint components are

| Component | Interval | Pieces | Length inside [0, 1] | Smallest simultaneous advantage |
| --- | --- | --- | --- | --- |
| 1 | [131/201, 240/367) | 1 | 163/73,767 ≈ 0.002210 | 524,107/5,284,823,040 |
| 2 | [409/624, 4541/6903) | 1 | 263/110,448 ≈ 0.002381 | 1,185,607/5,284,823,040 |
| 3 | [227/321, 737/1029) | 1 | 998/110,103 ≈ 0.009064 | 1,238,527/5,284,823,040 |
| 4 | [8/11, 239/324) | 4 | 37/3,564 ≈ 0.010382 | 623,479/5,284,823,040 |
| 5 | [583/789, ∞) | 988 | 206/789 ≈ 0.261090 | 145,729/5,284,823,040 |

The earliest favorable tolerance is 131/201 ≈ 0.651741. The total favorable length inside [0, 1] is 739,955,222,048,631,647/2,595,180,467,293,478,064 ≈ 0.285127. The longest contiguous favorable interval inside [0, 1] is the fifth component, from 583/789 to 1, of length 206/789. That component continues for every larger tolerance. The four gaps inside [0, 1] are real. Their simultaneous advantages are negative, with worst values about −1.5×10⁻⁴, −2.2×10⁻³, −2.1×10⁻³, and −2.0×10⁻⁴. The largest simultaneous advantage on a piece that meets [0, 1] is 25,944,031/1,761,607,680 ≈ 0.014727, on [383/389, 299/303). At ε = 1 the piece is [1, 1609/1607), the UNREAL risk is the headline fraction, and the simultaneous advantage is the bootstrap gap 24,317,231/1,761,607,680. The largest advantage of the whole step function is 203,837,899/2,642,411,520 ≈ 0.077141, on the diagnostic ray [480/49, ∞) with 480/49 ≈ 9.796. That ray is outside the claimed regime.

The figure `experiments/study3_regression/stage4/output/design_b_epsilon.png` draws the exact step function on [0, 1] and the two differences. A positive difference means UNREAL is better. The right-hand panel crosses zero at 131/201 and dips below zero on the four gaps; those dips are a few thousandths and are easy to miss on the scale of the ε = 0 deficit.

Every elementary piece, with exact endpoints and both advantages, is in `stage4_summary.json` under `elementary_index`.

## 3. Tie-breaking robustness

The final ERM rule is held fixed in this section: lowest objective, then fewer leaves, then structure order. Passive stays the uniform draw over unobserved atoms. The acquisition tie-break is the only thing that changes.

| Acquisition order | UNREAL at ε = 1 | Paired bootstrap at ε = 1 | Earliest joint tolerance | Favorable length in [0, 1] | Components meeting [0, 1] |
| --- | --- | --- | --- | --- | --- |
| Smallest index | 0.518647115193 | 0.532451114390 | 131/201 | 0.285127 | 5 |
| Uniform among maximizers | 0.506207764401 | 0.528625425340 | 1/3 | 2/3 | 1, namely [1/3, ∞) |
| Reversed index | 0.498085212944 | 0.529441333432 | 1/3 | 2/3 | 1, namely [1/3, ∞) |
| Bit reversal (0,4,2,6,1,5,3,7) | 0.503437114046 | 0.524384976096 | 1/3 | 2/3 | 1, namely [1/3, ∞) |
| X2-major (0,2,4,6,1,3,5,7) | 0.503339739924 | 0.522509065602 | 1/3 | 2,087,915/3,170,622 ≈ 0.658519 | 2 |
| Signature weights, then smallest index | 0.511882886054 | 0.532451114390 | 11/31 | 2,323,876/6,570,729 ≈ 0.353671 | 2 |

Every one of these rules is strictly below both of its paired baselines at ε = 1. The original smallest-index rule is the highest UNREAL risk in the table, and its favorable region starts latest. The strict advantage does not depend on a favorable index order. Uniform randomization among maximizers makes the favorable set the single interval [1/3, ∞).

A separate change averages the post-query squared error uniformly over every tree tied for the global optimum, for UNREAL, bootstrap, and passive alike. Bootstrap's acquisition scores in that run still use one tie-broken tree per resample. Under that common average the ε = 1 risks are UNREAL 37,820,168,861/63,417,876,480 ≈ 0.596364, bootstrap 2,621,877,395/3,623,878,656 ≈ 0.723500, and passive 132,486,953/183,500,800 ≈ 0.721997. The advantage holds, and the favorable set is the whole of [0, 1], including ε = 0. Initial samples have more than one optimal tree with probability 382,055/1,048,576 ≈ 0.364356. This is a different risk definition from the primary result. The primary result keeps the structure-order tie-break, and under that rule ε = 0 remains unfavorable.

One further bootstrap variant does remove the advantage over bootstrap. If each resample contributes every tied optimal prediction with equal weight, and the final ERM tie-break stays the structure order, the bootstrap risk falls to 73,613,267/150,994,944 ≈ 0.487521. That is below the index UNREAL risk. Tied optima occur on bootstrap draws with probability 10,765,429,171/17,138,581,504 ≈ 0.628140, so this within-draw tie is the common case. The advantage over bootstrap is robust to the acquisition index and to averaging the final risk over tied trees. It is not robust to averaging the resampled predictions that form the bootstrap variance.

## 4. Count-state risk decomposition

At ε = 1, with Δ(c) = risk_other(c) − risk_UNREAL(c) and weights the exact multinomial probabilities,

| Comparison | Positive contribution | Negative contribution | P(UNREAL better) | P(other better) | P(tie) |
| --- | --- | --- | --- | --- | --- |
| Bootstrap | 23,714,107/150,994,944 ≈ 0.157052 | −189,260,513/1,321,205,760 ≈ −0.143248 | 595,205/4,194,304 ≈ 0.141908 | 25,719/262,144 ≈ 0.098110 | 3,187,595/4,194,304 ≈ 0.759982 |
| Passive | 20,066,560,877/105,696,460,800 ≈ 0.189851 | −7,886,810,047/45,298,483,200 ≈ −0.174108 | 2,521,629/8,388,608 ≈ 0.300602 | 2,333,939/8,388,608 ≈ 0.278227 | 220,815/524,288 ≈ 0.421171 |

The two contributions sum to the headline gaps. UNREAL beats both baselines on probability 1,161,139/8,388,608 ≈ 0.138419.

The queries differ with probability 2,379,167/4,194,304 ≈ 0.567238. The entire bootstrap gap comes from those states. States with the same query contribute 0 to the bootstrap gap, and they contribute 4,472,423/1,006,632,960 ≈ 0.004443 against passive, because passive still averages the other unobserved atoms. Among disagreements, UNREAL's atom has the lower conditional risk with probability 0.141908, the higher risk with probability 0.098110, and the same risk with probability 686,229/2,097,152 ≈ 0.327219. Most disagreements are risk ties. The unconditional gap is a difference of two contributions near 0.15, not a typical per-state win.

The gross positive bootstrap contribution is spread out. Of 1,056 states with a positive bootstrap gap, the top 174 carry half of that gross contribution and the top 564 carry nine tenths. The single largest state contributes 4,865/6,291,456 ≈ 0.000773, about 0.5% of the gross positive term and about 5.6% of the net. A handful of count states does not account for the advantage. The passive positive contribution is more diffuse: 466 states for half, 1,407 of 2,469 for nine tenths.

The query pairs that dominate the net are geometric. Atoms 4 and 5 are the X2 = 0 slice of {X1 = 1}; atoms 6 and 7 are the X2 = 1 slice. The six largest positive bootstrap contributions are UNREAL querying atom 5 or atom 4 while bootstrap queries an atom in {0,1,2,3}:

| UNREAL query | Bootstrap query | Probability | Contribution to the bootstrap gap |
| --- | --- | --- | --- |
| 5 | 0 | 35,287/4,194,304 ≈ 0.008413 | 1,347,311/75,497,472 ≈ 0.017846 |
| 5 | 2 | 31,297/4,194,304 ≈ 0.007462 | 714,595/50,331,648 ≈ 0.014198 |
| 5 | 3 | 12,985/2,097,152 ≈ 0.006192 | 290,521/25,165,824 ≈ 0.011544 |
| 4 | 0 | 13,293/2,097,152 ≈ 0.006339 | 6,817,433/754,974,720 ≈ 0.009030 |
| 4 | 2 | 665/131,072 ≈ 0.005073 | 1,973,041/251,658,240 ≈ 0.007840 |
| 4 | 1 | 8,757/1,048,576 ≈ 0.008351 | 28,413/4,194,304 ≈ 0.006774 |

The first of these alone exceeds the net gap. The largest negative pairs are the mirror, in which UNREAL queries atom 6, or an atom on X1 = 0, while bootstrap queries atom 4 or 5. UNREAL on 6 and bootstrap on 5 contributes −199,017/8,388,608 ≈ −0.023725 by itself. The net 0.013804 is what remains after these cancellations.

Support patterns move the same way and still cancel. Samples that miss at least one response regime have probability 3,089/8,192 ≈ 0.377075 and contribute +59,482,571/1,761,607,680 ≈ +0.033766 against bootstrap. Samples that see all four regimes contribute −83,727/4,194,304 ≈ −0.019962. The slice that sees exactly one atom of every regime, which contains several of the largest individual states, contributes −203,273/31,457,280 ≈ −0.006462 in total. Those large states are the tail of a pattern that loses in aggregate. Missing the −3 regime is the best single missing-regime slice against bootstrap (+0.026914). Missing the response-4 regime is slightly positive against bootstrap and negative against passive (−0.024533). No one missing-regime indicator is favorable against both baselines by enough to dominate its complement.

## 5. Regularization sensitivity

λ = 1/25 and λ = 3/50 are exploratory. They are not a confirmation sample and they are not a search over λ.

| λ | UNREAL at ε = 0 | UNREAL at ε = 1 | Bootstrap | Passive | Advantage at ε = 1 | Earliest joint tolerance | Length in [0, 1] | Components in [0, 1] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1/100 | 8,493,923/16,777,216 ≈ 0.506277 | 6,950,801/16,777,216 ≈ 0.414300 | 3,183,865/8,388,608 ≈ 0.379546 | 111,375,381/293,601,280 ≈ 0.379342 | no | 49/27 ≈ 1.814815 | 0 | 0 |
| 1/25 | 147,170,929/251,658,240 ≈ 0.584805 | 81,835,877/188,743,680 ≈ 0.433582 | 113,337,329/251,658,240 ≈ 0.450362 | 2,915,772,205/6,341,787,648 ≈ 0.459771 | yes | 100/141 ≈ 0.709220 | 41/141 ≈ 0.290780 | 1, the ray [100/141, ∞) |
| 1/20 | 0.658417 | 0.518647 | 0.532451 | 0.534390 | yes | 131/201 | 0.285127 | 5 |
| 3/50 | 635,244,557/880,803,840 ≈ 0.721210 | 766,934,267/1,321,205,760 ≈ 0.580481 | 25,002,607/41,943,040 ≈ 0.596109 | 1,591,777,781/2,642,411,520 ≈ 0.602396 | yes | 200/297 ≈ 0.673401 | 335,525,240/1,101,454,497 ≈ 0.304620 | 3 |

At λ = 1/100 every method has lower absolute risk than at λ = 1/20, and UNREAL is above both baselines throughout [0, 1]. The first joint advantage is the diagnostic ray starting at 49/27. Raising the penalty from 1/100 to 1/20 increases everyone's risk and increases the baselines more.

The population gap against bootstrap changes by 42,769,843/880,803,840 ≈ 0.048558 between these two penalties. States whose ε = 1 UNREAL query changes, 821 states with probability 89,257/524,288 ≈ 0.170244, contribute +315,876,007/5,284,823,040 ≈ +0.059770 to that change. States whose query stays the same contribute −59,256,949/5,284,823,040 ≈ −0.011213. The sign change is an acquisition change on about one sixth of the sample. Where the selected atom does not change, the higher penalty moves the gap against UNREAL.

Two count states show the two directions.

On counts (2,1,2,1,0,2,0,0) the sample has seen both −3 atoms, both −1 atoms, and atom 5. The whole response-1 regime is missing. At λ = 1/100 the ε = 1 committee is the two optimal trees, `[0 [1 leaf | leaf] | leaf]` and `[1 [0 leaf | leaf] | leaf]`. UNREAL queries atom 6 and the post-query risk is 4. Bootstrap queries atom 4 and the risk is 0. At λ = 1/20 three more trees have entered, at tolerances 1/3, 5/9, and 2/3. UNREAL's variance ranking moves to atom 4, the risk falls to 0, and the remaining gap is against passive, whose uniform draw over atoms 4, 6, and 7 has risk 25/12.

On counts (2,0,1,2,0,2,1,0) the move goes the other way. At λ = 1/25 UNREAL queries atom 4, which refits to the true tree and has risk 0. At λ = 1/20 the committee grows from 19 trees to 21, UNREAL queries atom 1, and the risk is 4. Bootstrap queries atom 7 at both penalties and has risk 0 at λ = 1/20. The trees that enter between the two penalties include the stump, at entry 1/2, and several two- and three-leaf splits whose entries at λ = 1/100 sit above 1. This state is one of the largest negative contributors at λ = 1/20 (contribution −315/262,144 against bootstrap).

On the single largest positive state, counts (3,0,2,0,0,2,1,0), the query does not move. UNREAL queries atom 1 and bootstrap queries atom 7 at λ = 1/100, 1/25, 1/20, and 3/50. What changes is the optimal set. At λ = 1/100 the four optima include the true split pattern. At λ = 1/20 those trees have entry 49/1,427 and the optima are the three trees `[1 [0 leaf | leaf] | leaf]`, `[1 [2 leaf | leaf] | leaf]`, and `[2 [1 leaf | leaf] | leaf]`. The committee grows from 7 trees to 13. The argmax is unchanged.

## 6. Population-risk polynomial and robustness

For each acquisition rule and each count state c the run stores the conditional squared-error vector on the eight atoms. The unconditional risk is

R_A(P, Q; ε) = Σ_c Multinomial(c; Q) · Σ_j P_j · squarederror_j(c).

P and Q are separate arguments. When Q = P the sum is a homogeneous polynomial of degree 9 in the eight probabilities. The monomial form of each gap, evaluated at the uniform point, returns the headline gaps. The implementation checks that identity before any perturbation.

Along every transfer that moves mass t from one atom to another and holds the other six atoms at 1/8, both gaps stay strictly positive for every t in [0, 3/256]. The certificate is a bound on the derivative of the exact univariate: if D(0) exceeds t times Σ_k k|a_k|t^{k−1}, then D stays positive on [0, t]. The smallest such t across the 56 ordered pairs is 3/256. The transfer from atom 6 to atom 0 is already nonpositive at the next grid point 13/1,024, so the radius is sharp to that grid. In 21 of the 56 directions the univariate is still positive at t = 1/8, which puts zero mass on the source atom.

The prespecified transfers agree with the certificate. All 56 transfers of size 1/100 beat both baselines. At size 1/50, 50 of 56 beat both. The six failures all still beat bootstrap and lose to passive: 1→2, 4→0, 6→0, 6→1, 6→2, and 6→3. At size 1/20, 31 of 56 beat both.

A box around the uniform distribution was not certified. The interval enclosure of the expanded degree-9 form is negative at radius 1/1,024, and so is a factored enclosure that bounds each state's monomial and its linear squared-error form on the same box, with the linear form ranged over the exact vertices of the simplex slice. Those enclosures are valid and too loose to prove an open neighborhood. The proved set is the star of 56 segments of radius 3/256.

Nine checks keep P and Q apart. Each of the moves 0→7 and 4→5 at distance 1/50, and 0→4 at distance 1/20, was scored with only Q moved, only P moved, and both moved. All nine beat both baselines. The exact gaps are in `stage4_summary.json` under `polynomial.separated_pq`.

## 7. Mechanistic examples

Eligible queries are the unobserved atoms. Passive averages them. The post-query model is the tie-broken ERM at λ = 1/20.

**A duplicate label decides whether the true tree survives.** Counts (3,0,3,0,0,0,1,1), probability 35/524,288. The sample is three copies of atom 0, three of atom 2, and one each of atoms 6 and 7: one observed atom from each regime, and the optimal tree is the true tree, with SSE 0, SST 327/8, and objective 327/40. The missing atoms are 1, 3, 4, and 5. Querying 1, 3, or 4 keeps the true tree and has population risk 0. Querying 5, the other response-4 atom, produces the 3-leaf tree `[2 [1 leaf | leaf] | leaf]` and population risk 185/16 = 11.5625. Adding that label raises SST from 327/8 to 62; the four-leaf penalty grows with SST, and the recorded optimum is no longer the true tree. UNREAL queries atom 1. Bootstrap puts its largest variance on atom 5. The conditional risks are 0, 185/16, and 185/64. The contributions are 6,475/8,388,608 against bootstrap and 6,475/33,554,432 against passive.

At λ = 1/100 this state's committee is the true tree alone, so every eligible variance is zero and the index rule is what selects atom 1. At λ = 1/20 the committee has eight distinct predictions and atom 1 is a genuine variance maximizer. The same query is lucky under the flat score and selected under the enlarged committee.

**The largest single contribution queries a different duplicate.** Counts (3,0,2,0,0,2,1,0), probability 105/1,048,576. Observed atoms are 0 (three times, −3), 2 (twice, −1), 5 (twice, 4), and 6 (once, 1). Three optimal trees have objective 1,427/120. The ε = 1 committee has 13 trees and 12 predictive signatures. Variance scores rank the missing atoms 1, 4, 3, 7. UNREAL queries atom 1 and refits to `[1 [0 leaf | leaf] | leaf]` with risk 137/36. Bootstrap queries atom 7 and refits to `[2 [1 leaf | leaf] | leaf]` with risk 415/36. Atom 4 would have refit to the true tree and risk 0; neither rule selects it. Passive averages the four risks 137/36, 4, 0, and 415/36, which is 29/6. This is the largest bootstrap contribution, 4,865/6,291,456, and it is still a small piece of the net.

**The mirror, and a penalty that reverses UNREAL.** Counts (2,0,1,2,0,2,1,0), probability 315/1,048,576. UNREAL queries atom 1 and has risk 4. Bootstrap queries atom 7 and has risk 0. Atom 4 also has risk 0. The contribution against bootstrap is −315/262,144. At λ = 1/25 the smaller committee queries atom 4. The extra trees present at λ = 1/20 move UNREAL onto the bad atom. Counts (1,0,3,0,0,0,1,3) are the same kind of failure with the labels reversed: the true tree is optimal, UNREAL queries atom 1 and has risk 185/16, and bootstrap queries atom 4 and has risk 0.

**A missing regime that both active rules resolve.** Counts (2,1,2,1,0,2,0,0), probability 315/1,048,576. Both −3 atoms and both −1 atoms are present, atom 5 is present, and the whole response-1 regime is absent. At λ = 1/20 both rules query atom 4, the true tree is the refit, and the risk is 0. Passive's average over atoms 4, 6, and 7 is 25/12, because atom 6 refits to risk 4 and atom 7 to risk 9/4. The bootstrap contribution is 0. The passive contribution is 2,625/4,194,304. At λ = 1/100 the two-tree committee sends UNREAL to atom 6 instead.

These four states illustrate the cancellation in Section 4. They do not add up to the unconditional gap.

## 8. Sufficient conditions

The requested certificate, for an event E defined from the sample rather than from the winner, is a conditional advantage g_B on E, a conditional disadvantage b_B off E, and the comparison P(E)·g_B > (1−P(E))·b_B. The mean version uses average advantage and average disadvantage. The worst-case version uses the smallest advantage on E and the largest disadvantage off E.

| Event | Probability | Mean advantage vs bootstrap | Mean certificate | Worst-case certificate |
| --- | --- | --- | --- | --- |
| All four regimes observed | 5,103/8,192 | −443/13,824 | no | no |
| All four regimes, with at least one unresolved duplicate | 81,333/131,072 | −1,329/41,312 | no | no |
| At least one regime missing | 3,089/8,192 | 59,482,571/664,258,560 | no | no |
| Committee has two or more predictions at ε = 1 | 2,039,755/2,097,152 | 27,024,131/1,713,394,200 | yes | no |
| True tree is optimal | 405,881/1,048,576 | 60,827/6,957,960 | no | no |

The same pattern holds against passive. The one mean certificate that succeeds is predictive disagreement, and that event has probability 0.972631. Its complement is too small to cancel a modest average advantage, while the worst state inside the event has advantage −185/16. The event is almost the whole sample, so the certificate does not explain why the acquisition differs. The support events fail the mean test. Missing a regime is favorable on average against bootstrap and still not favorable enough to pay for the complement. The true tree being optimal is favorable on average against bootstrap and unfavorable on average against passive.

No structural event examined here meets the requested sufficient condition in a form that explains the acquisition. The population sign is the cancellation in Section 4.

## 9. Failure regimes and limitations

The verified statement is narrow. On this one cell, at ε = 1, index UNREAL has unconditional risk 171,309,889/330,301,440, strictly below bootstrap and passive, and the same ordering survives uniform, reversed, bit-reversed, and X2-major acquisition ties and survives averaging the final risk over tied optima.

The following are unchanged or newly visible limitations.

- At ε = 0 the same cell has UNREAL above both baselines, by about 0.126 and 0.124.
- At λ = 1/100 there is no joint advantage anywhere in [0, 1].
- The favorable set at λ = 1/20 is five components, not an interval, with total length about 0.285. Four gaps inside [0, 1] are unfavorable.
- The net gaps, about 0.014 and 0.016, are the difference of contributions near 0.15. Transfers of size 1/50 already lose to passive in six directions. An open neighborhood of the uniform population was not certified.
- Replacing bootstrap's within-draw tie-break by a uniform mixture of tied predictions drops the bootstrap risk to about 0.4875, below UNREAL.
- Equal weight per predictive signature, the diagnostic in Section 3, lowers the UNREAL risk to 270,521,047/528,482,304 ≈ 0.511883 and lengthens the favorable set. Redundant trees that share a prediction are mildly harmful to the primary, structure-weighted rule. They are not the source of the win. Signature weighting is not adopted as the definition.
- Stage 3's four-atom designs, and Design A, remain unfavorable for index UNREAL inside [0, 1]. This stage does not rerun them.
- The advantage is one query. Nothing here speaks to a second round, to label noise, or to a continuous feature.

## 10. Recommended next experiments

These are recommendations. This stage does not run them. BREAL, observation noise, and the real-data grid should wait until the mechanism above has been reviewed.

The exact fact worth extending is the cancellation between query pairs, not a search for another DGP. UNREAL-on-atom-5 against bootstrap-on-an-X1=0-atom is larger than the net, and UNREAL-on-atom-6 against bootstrap-on-atom-5 is larger in the other direction. A useful next derivation would be a committee-geometry predicate that separates those two classes without taking the predicate to be "the states where UNREAL wins." Section 8 records that the obvious support predicates do not certify the sign.

The bootstrap mixture result should be reviewed before the advantage over bootstrap is treated as robust. The acquisition-index and final-ERM checks are robust. The within-draw prediction mixture is not.

Any population claim beyond the uniform point should stay inside the certified segments of radius 3/256, or should carry a new certificate. The box enclosures in Section 6 are not that certificate.

λ = 1/25 and λ = 3/50 already show an in-unit advantage. They were looked at to see how the committee moves. They should not be read as a tuned penalty.

## Reproduction

```bash
python3 -m pytest src/tests/test_stage2.py src/tests/test_stage3.py src/tests/test_stage4.py
python3 -m experiments.study3_regression.stage4.run_stage4
python3 -m experiments.study3_regression.stage4.characterize
```

The pytest command reports `24 passed in 6.13s`. Ten tests are Stage 2, nine are Stage 3, and five are Stage 4. The Stage 4 tests check the shape catalog, agreement with Stage 3 on shared counts, the exact n = 4 risks, realizability of the full Design B sample, and the committed n = 8 fractions, the five-component merge of the 995 favorable pieces, and the identity between the decomposition and the headline gaps.

`run_stage4` writes `experiments/study3_regression/stage4/output/stage4_summary.json` and `design_b_epsilon.png`. `characterize` recomputes the λ = 1/20 and λ = 1/100 index rules and writes `stage4_patterns.json`: the query-pair contributions, the support-pattern contributions, the concentration counts, the λ = 1/100 query-change split, and the factored box enclosure. Both commands use rational arithmetic and do not call PySORTD.
