# Clustered-UNREAL diagnostics

This note is separate from the locked nine-dataset replication. It does not change ε = 0.10, the committee sizes, the ridge predictor, or any saved trajectory. No new active-learning trajectory was launched.

The question in this phase is whether uniform votes over sampled parameters are the same thing as uniform votes over predictive behaviors. The diagnostics ask that question on reconstructed committees. They do not estimate label efficiency.

## What the saved trajectories contain

Each of the 3,240 trajectory files stores the initial labeled pool rows, the acquisition-stream seed, and, at every query, the chosen pool row, the tie count, and one scalar: the mean fraction of distinct committee pairs that disagree on the unlabeled pool. It does not store member weights, prediction vectors, or cluster ids. Those scalars cannot be inverted into signatures.

The historical committee can still be rebuilt. The labeled set at each budget is the saved initial set plus the saved queries, and the acquisition generator is `acquisition_seed(dataset, replicate, al_seed, head, method)`. Replaying `draw_committee` and `choose_maximum` from that seed reproduced the saved pool row at every checked step. On the CIFAR-10 masked ε = 0.10 committee at 40 labels, the replayed finite-pair disagreement is 0.11762069647457438, the same value stored in the trajectory, and the saved query is pool row 281 with one tie.

A budget of 40 is the first draw, so it does not depend on later queries. Later masked budgets were replayed in order. Dense committees were reconstructed only at 40 labels. A dense replay through 199 labels was not run.

## Scope

Replicate 0 and active-learning seed 0 on CIFAR-10, KMNIST, and Imagewoof. Both heads. Ordinary bootstrap, anchored bootstrap, and Quadratic-UNREAL at ε ∈ {0.05, 0.10, 0.20, 0.50}. Masked ordinary bootstrap, anchored bootstrap, and ε = 0.10 were replayed at 40, 60, 100, 150, and 199 labels. Everything else is the historical committee at 40 labels. The reference set is the fixed pool of 1,000 images. A second cut uses only the still-unlabeled rows. Test images and candidate labels were not inputs.

δ ∈ {0, 0.005, 0.01, 0.02, 0.05} was specified before these runs. δ ∈ {0.10, 0.15} was added after the first CIFAR-10 masked committee had a median Hamming distance of 0.114, which put every prespecified cut on the singleton side of the dendrogram. Those two cuts were not chosen from test accuracy.

## Predictive equivalence, and what this phase measures

McTavish, Boner, Donnelly, Seltzer, and Rudin, *Leveraging Predictive Equivalence in Decision Trees* (ICML 2025), call two trees predictively equivalent when they induce the same decision on every complete input. Equivalent trees can still differ in split order, Gini importance, and behavior under missing features. Their minimal DNF is a canonical representative of that global function. Theorem 3.4 says two trees are predictively equivalent exactly when those forms agree. Inside a TreeFARMS Rashomon set, counting trees rather than functions gives extra weight to functions that have many tree realizations. They show that this moves the Rashomon Importance Distribution.

Clustered-UNREAL uses the same concern and a weaker observation. The signature σ_V(h) is the vector of hard labels on a finite pool V. Hamming distance zero on V is necessary for global equivalence and is not sufficient: two heads can agree on all 1,000 pool images and differ elsewhere. A positive δ is approximate agreement on V. The ICML paper does not define that relaxation, and it does not weight a query-by-committee vote.

Two earlier active-learning constructions already touch the exact case.

- Nguyen, Hoffman, and McCormick, *Unique Rashomon Sets for Robust Active Learning* (arXiv:2503.06770), group trees by identical predictions on the candidate set and keep one tree from each group. Their DUREAL committee keeps every tree, which is frequency weighting. On their benchmarks the frequency-weighted committee was sometimes slightly more accurate. At δ = 0, equal weight per signature produces the same class shares as keeping one copy of each signature. Retaining every sampled member does not change the vote when members of a cluster agree on all of V.
- REALITrees discusses pruning by agglomerative clustering or by the McTavish representation, and does not use it. The argument there is that pruning discards the multiplicity of the Rashomon set. The implemented alternative is a Gibbs weight proportional to empirical risk. Uniform UNREAL in that paper is one weight per tree, which is the weighting this replication already uses.

Equal total weight per approximate cluster, while still averaging the sampled members inside the cluster, is not the Nguyen rule and is not the REALITrees Gibbs weight. It is also not something these diagnostics show to be useful. The claim that should not be made is that exact predictive deduplication of a Rashomon committee is a new active-learning method.

## Clustering

Predictions are integer class labels on V. Identical rows are removed by a lexicographic unique. δ = 0 stops there. For δ > 0, one condensed matrix of integer Hamming counts is built with `scipy.spatial.distance.pdist`, and `scipy.cluster.hierarchy.linkage(..., method="complete")` cuts it at `floor(δ |V|)`. Copies inherit their signature's cluster. The cut guarantees that every pair placed in a cluster disagrees on at most δ of V. It does not guarantee that every pair within δ shares a cluster: an earlier merge can make the complete-link distance to a nearby signature larger than δ. When several diameter-feasible partitions exist, the canonical one is this linkage on the sorted signatures. Linkage on the unsorted multiset can break ties differently. Both versions satisfy the diameter constraint.

Member h in a cluster of size |G_k| receives weight `1 / (K |G_k|)`. The acquisition score is the Shannon entropy of the weighted vote, in nats, the same base as the existing uniform vote entropy. Ties in the diagnostic comparison are the set of scores within 1e-12 of the maximum. The historical replay uses the existing `choose_maximum` generator, and that choice matched the saved row in every replay.

At δ = 0 with no repeated signature, the weights are uniform. If the cut produces one cluster, the weights are uniform again, because every member is in that cluster. More correction is not a monotone change in the vote.

A duplicate signature inside a mixed cluster does change the within-cluster average. Exact deduplication is invariant to that duplication. Tests in `src/tests/test_predictive_equivalence.py` cover the weight identities, the diameter, reproducibility, the uniform-vote reduction, and the duplication cases. Fourteen tests passed locally and on the cluster virtual environment.

## What the committees show

Seventy-two historical committees were scored. Every replayed query matched the saved trajectory.

Exact duplicates are rare. Every masked committee, at every recorded budget and every method, had 1,024 distinct signatures out of 1,024. Every bootstrap committee did too. Dense Quadratic-UNREAL had duplicates in four cells, all at 40 labels:

| Committee | Unique signatures | Ratio | Effective signatures | Median Hamming |
| --- | ---: | ---: | ---: | ---: |
| KMNIST, dense, ε = 0.05 | 6,027 / 8,192 | 0.736 | 2,796 | 0.009 |
| KMNIST, dense, ε = 0.10 | 7,874 / 8,192 | 0.961 | 7,391 | 0.012 |
| KMNIST, dense, ε = 0.20 | 8,184 / 8,192 | 0.999 | 8,176 | 0.017 |
| CIFAR-10, dense, ε = 0.05 | 8,190 / 8,192 | 0.9998 | 8,188 | 0.014 |

The most common signature in the most redundant cell, KMNIST dense ε = 0.05, has frequency 0.0038, and the largest exact-signature group has 31 members. Unique weighting there changes mean vote entropy by 0.00097 nats. The Spearman correlation with the uniform scores is 0.999998, the top 10 candidates are the same, and the selected query does not change.

Approximate agreement is a property of the dense head at small ε, and of KMNIST as labels accumulate. Median pairwise Hamming distance at 40 labels:

- Dense ε = 0.10: CIFAR-10 0.020, KMNIST 0.012, Imagewoof 0.096.
- Masked ε = 0.10: CIFAR-10 0.114, KMNIST 0.094, Imagewoof 0.271.
- Ordinary bootstrap is more dispersed than the matching Quadratic-UNREAL committee in every one of these cells. On Imagewoof masked at 40 labels the ordinary-bootstrap median is 0.567.

Along the masked replay, KMNIST ε = 0.10 tightens from median 0.094 at 40 labels to 0.044 at 199 labels. CIFAR-10 and Imagewoof move the other way, from 0.114 to 0.155 and from 0.271 to 0.374. The unique-signature ratio stays 1 throughout.

Because a single cluster receives the same weights as the uniform committee, the largest entropy changes are at intermediate δ. On CIFAR-10 dense ε = 0.05, δ = 0.02 leaves 165 clusters and δ = 0.05 leaves one. The selected query does not change at either cut. Across all dense Quadratic-UNREAL committees in this sample, no cut changed the argmax set. Spearman correlation with the uniform scores stayed above 0.999.

The argmax set did change in 42 of 504 full-pool committee-by-δ comparisons. Six of those are at a prespecified δ of at most 0.05, and all six are masked KMNIST. The smallest such δ is 0.02, on Quadratic-UNREAL at ε = 0.10 and 150 labels. The other five are at δ = 0.05: ordinary and anchored bootstrap at 199 labels, ε = 0.05 at 40 labels, the same ε = 0.10 committee at 150 labels, and ε = 0.10 at 199 labels. An earlier draft of this paragraph said five comparisons and did not separate δ = 0.02 from δ = 0.05. That count treated the 150-label committee as one cell.

Every one of those six comparisons has a single maximizing row under both weightings. The tie count is 1 on each side, the historical uniform row matches the saved trajectory, and the clustered deterministic row is therefore the row `choose_maximum` acquires. The acquired observation changes, not only the argmax set. At δ = 0.02 the masked KMNIST ε = 0.10 committee at 150 labels moves from pool row 763 to pool row 215. No full-pool comparison in this sample has an argmax-set change with a tie on either side, so the two events do not come apart here. Imagewoof did not change its selected query at any δ through 0.15. The larger exploratory cuts move bootstrap rankings on KMNIST by more. At δ = 0.15, KMNIST dense ordinary bootstrap has mean absolute entropy change 0.243 nats, Spearman 0.957, and top-10 overlap 0.1. That is a real change in the acquisition ranking. It is also a coarser identification of "the same predictive behavior" than the prespecified thresholds, and it is a bootstrap committee rather than a Rashomon committee.

A separate CIFAR-10 ε = 0.10 draw, using a diagnostic seed rather than the historical stream, stayed fully unique at committee sizes 128, 256, 512, 1,024, and 2,048 for the masked head, and at 1,024 and 8,192 for the dense head. Growing the committee did not create exact collisions on that one fit. The KMNIST dense result shows that collisions do occur for some fits, so this size sweep should not be read as a general absence of rare-signature collisions.

Finite-pair disagreement and independent-draw disagreement, `1 − Σ_c p_c(x)^2`, differ in definition. At 1,024 members they were 0.117621 and 0.117506 on the CIFAR-10 masked ε = 0.10 committee at 40 labels. The saved trajectories use the finite-pair number.

## Cost

Masked clustering of 1,024 signatures took about 1.5 seconds and 15 MB. Dense Quadratic-UNREAL, with nearly 8,192 distinct signatures, took about 1 to 4 minutes per reference and peaked near 1.1 GB, because the diagnostic builds the distance matrix twice. One matrix is enough in a trajectory loop. Even then, a dense trajectory of 160 queries is on the order of a few hours of clustering per arm before any other work. A masked trajectory is a few minutes of clustering. Drawing the committee itself was about half a second.

## What this does and does not justify

Exact deduplication on the full pool will not change masked Quadratic-UNREAL or either bootstrap rule in this sample, because every masked signature is unique there. On the dense head, exact duplicates are uncommon and, where they occur, too rare to move the selected query. Restricting the reference to the still-unlabeled rows is different. Masked KMNIST ordinary bootstrap at 199 labels has 833 distinct signatures out of 1,024 on that shrinking set, and ε = 0.10 at 150 labels has 921. Both comparisons have a unique argmax under each weighting, and the acquired row changes. That is exact deduplication of the unlabeled reference, not of the full pool. The masked pilot uses the full pool.

Approximate clustering at the prespecified thresholds changes a Quadratic-UNREAL query only in the masked KMNIST cells above. It does not change a dense Quadratic-UNREAL query in this sample, even when the median Hamming distance is about 0.01 and the dendrogram collapses. The acquisition rankings stay nearly identical until δ is large enough that the comparison is no longer a small predictive neighborhood. At that point bootstrap committees on KMNIST do move, and a still larger δ returns the weights to the uniform vote.

These are results about one reconstructed committee at a time. They are not accuracy results. They do not justify another nine-dataset trajectory study.

A pilot, if one is run later, should be masked only, on KMNIST, CIFAR-10, and Imagewoof, at ε = 0.10, with δ = 0.05 and δ = 0.10, plus the same two cuts on ordinary bootstrap. Unique-UNREAL is not a separate masked arm while every signature is unique. Two representation replicates and two active-learning seeds are enough to see whether the KMNIST query changes accumulate. The predictor, splits, initial sets, and budgets stay as they are. The primary exploratory contrast should be written down before the pilot accuracies are computed: masked KMNIST, δ = 0.05 minus standard ε = 0.10, accuracy AULC, paired at the replicate level. Imagewoof is the control in which these cuts should do nothing. This pilot was not launched.

## Files

- `src/utils/predictive_equivalence.py`
- `src/tests/test_predictive_equivalence.py`
- `experiments/continuous_unreal/clustered_diagnostics.py`
- `experiments/continuous_unreal/plot_clustered_diagnostics.py`
- `experiments/continuous_unreal/clustered_diagnostics/summary.csv`
- `experiments/continuous_unreal/clustered_diagnostics/figures/`

The per-committee JSON files are on the cluster at `results/study_vision_continuous/quadratic_replication/clustered_diagnostics/`. The locked trajectories were only read.
