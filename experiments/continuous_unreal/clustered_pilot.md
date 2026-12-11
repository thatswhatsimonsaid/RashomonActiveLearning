# Exploratory masked cluster-weighting pilot

This pilot is exploratory. It does not change the locked nine-dataset replication, and it is not a second replication. The 3,240 saved trajectories were read and not rewritten. No nine-dataset run was launched.

The prespecified contrast was written into `run_clustered_pilot.py` before any pilot accuracy was computed. It is masked KMNIST, Quadratic-UNREAL at ε = 0.10, δ = 0.05, clustered minus the paired standard method, normalized accuracy AULC on labels 40 through 200, averaged across the two active-learning seeds inside each representation replicate, then averaged across the two replicates. Imagewoof is the negative control.

On that contrast the mean of the two replicate means is **+0.00175 accuracy AULC, or +0.17 percentage points**. The four seeds are +0.29, +0.18, −0.29, and +0.52 percentage points. The spread inside replicate 1 is larger than the mean. The same four seeds change the half-rise label count versus the standard method by 0, 0, +2, and 0 labels. The seed that arrives two labels sooner is the seed whose accuracy area falls. The standard method already leads random by 4.4 to 6.6 percentage points of AULC on these four cells. The clustering increment is a few percent of that gap.

## Protocol

Datasets are KMNIST, CIFAR-10, and Imagewoof. Representation replicates are 0 and 1. Active-learning seeds are 0 and 1. The head is masked. The committee has 1,024 members. Methods are Quadratic-UNREAL at ε = 0.10 and ordinary bootstrap. Anchored bootstrap is not in the pilot. Cuts are δ = 0.05 and δ = 0.10. That is 48 trajectories. Budgets, initial labeled sets, splits, and the ridge predictor are the ones already used in the locked replication. The quadratic training objective and the final prediction model are unchanged.

Clustering uses complete linkage on hard-label signatures over the fixed pool of 1,000 images, including rows that are labeled later. The cut is `floor(δ × 1000)`. Scores are computed only on still-unlabeled rows. Test images, test labels, and hidden candidate labels are not inputs. Every sampled member is kept. A member of cluster G_k receives weight `1 / (K |G_k|)`.

The acquisition seed is the standard method's seed. While the acquired row matches the saved trajectory, the uniform replay is required to match the saved pool row, the saved tie count, and the saved finite-pair disagreement within 1e-8. All 48 jobs passed that check. After the acquired row leaves the saved path, later committees are a new trajectory. A forked generator scores the counterfactual uniform choice without advancing the real stream.

Each step records the cluster count, the cluster-size histogram, the quartiles, total variation, both selected rows, both tie counts, whether the argmax set changed, and whether the acquired row changed. Total variation between the uniform committee Q and the clustered committee Q_δ is

TV(Q, Q_δ) = 0.5 × Σ_k | |G_k| / M − 1/K |.

One cluster, equal cluster sizes, and all singletons each give TV = 0. The quantity is how far equal cluster weight moves the model distribution. It is not an accuracy effect.

## The δ = 0.02 diagnostic count

The diagnostic note counted 42 full-pool committee-by-δ comparisons that changed the argmax set. An earlier draft said five of those were at a prespecified δ of at most 0.05. That draft collapsed two cuts of the same committee into one cell.

The accurate count is six. All six are masked KMNIST, and all six have tie count 1 on both sides, so the acquired row moves with the argmax set:

| Method | Labels | δ | Pool row |
| --- | ---: | ---: | --- |
| Quadratic-UNREAL ε = 0.10 | 150 | 0.02 and 0.05 | 763 → 215 |
| Quadratic-UNREAL ε = 0.05 | 40 | 0.05 | 677 → 585 |
| Quadratic-UNREAL ε = 0.10 | 199 | 0.05 | 934 → 624 |
| Ordinary bootstrap | 199 | 0.05 | 693 → 639 |
| Anchored bootstrap | 199 | 0.05 | 917 → 996 |

The smallest prespecified δ that changes a masked KMNIST query in that sample is **0.02**, on Quadratic-UNREAL at ε = 0.10 and 150 labels. No full-pool comparison in the diagnostic sample changes the argmax set while a tie remains, so the argmax set and the acquired observation do not come apart there. Imagewoof does not change its selected query at any diagnostic δ through 0.15. Exact deduplication on the full pool changes none of these masked committees: all 1,024 signatures are unique.

The first step of the pilot agrees with that table. Masked KMNIST, replicate 0, seed 0, Quadratic-UNREAL, δ = 0.05, 40 labels: 866 clusters, size histogram {1: 724, 2: 127, 3: 14, 4: 1}, TV = 0.129, unique argmax, acquired pool row 677 under both weightings. The weights move and the query does not.

## Where the path leaves the standard query

Twenty-four of the 48 trajectories leave the standard acquired row. The other twenty-four stay on it for all 160 queries.

| Dataset | Method | δ | Trajectories that leave the standard row |
| --- | --- | ---: | --- |
| KMNIST | both | 0.05 and 0.10 | 16 of 16 |
| CIFAR-10 | both | 0.05 | 0 of 8 |
| CIFAR-10 | both | 0.10 | 8 of 8 |
| Imagewoof | both | 0.05 and 0.10 | 0 of 16 |

On KMNIST the first different row is usually between 40 and 55 labels. The two latest are ordinary bootstrap at δ = 0.05, labels 72 and 95. On CIFAR-10 at δ = 0.10 the first different row ranges from label 40 to label 151.

While a trajectory is still on the saved path, the first budget at which the argmax set changes is the same budget at which the acquired row changes. That equality holds in all 48 trajectories. After a path has already left the standard queries, one step separates the two events. KMNIST replicate 1, seed 0, Quadratic-UNREAL, δ = 0.10, 185 labels: the uniform score has two maximizers and the clustered score has one, and both weightings acquire pool row 229. That is the only such step in 48 × 160 = 7,680 queries.

## Clusters and total variation

Equal cluster weight moves the vote only when cluster sizes differ. The figure below uses one vertical scale for the cluster count, so Imagewoof's flat line at 1,024 is visible as a flat line.

![Cluster count and total variation](clustered_pilot_output/figures/fig_clusters_and_total_variation.png)

KMNIST committees are redundant at both cuts. At δ = 0.05, Quadratic-UNREAL spends the trajectory around 140 clusters on average, with mean TV about 0.39. Ordinary bootstrap at the same cut stays near 820–850 clusters, with mean TV about 0.14, and still leaves the standard path. At δ = 0.10, Quadratic-UNREAL collapses to about 3–5 clusters and mean TV 0.35–0.47. That coarser cut does not produce a larger accuracy gain than δ = 0.05.

CIFAR-10 at δ = 0.05 stays at essentially 1,024 clusters. Mean TV is at most 0.00027, and every accuracy curve matches the standard method exactly. At δ = 0.10 the Quadratic-UNREAL committees fall to roughly 500–850 clusters, with mean TV 0.11–0.22.

Imagewoof stays at 1,024 clusters. A few δ = 0.10 Quadratic-UNREAL steps have a TV spike of at most 0.015. None of those steps changes the acquired row, and every accuracy curve matches the standard method to the stored precision.

A small TV is not a small adaptive effect. CIFAR-10 ordinary bootstrap, replicate 1, seed 1, δ = 0.10 has mean TV 0.0032 and maximum TV 0.022. It leaves the standard path at 43 labels, loses 0.81 percentage points of accuracy AULC, and reaches the half-rise target 18 labels later. The same cell's other harmful seed loses 1.24 percentage points and 16 labels.

## Accuracy, label savings, and squared error

Differences below are clustered minus standard. Percentage points are 100 times the normalized AULC. Each heatmap cell is the mean of the two replicate means. Green means the clustered trajectory has higher accuracy area.

![Accuracy AULC difference](clustered_pilot_output/figures/fig_aulc_difference.png)

| Dataset | Method | δ | Replicate means (percentage points) | Mean |
| --- | --- | ---: | --- | ---: |
| KMNIST | Quadratic-UNREAL | 0.05 | +0.23, +0.12 | **+0.17** |
| KMNIST | Quadratic-UNREAL | 0.10 | +0.10, +0.03 | +0.06 |
| KMNIST | Ordinary bootstrap | 0.05 | −0.02, −0.01 | −0.02 |
| KMNIST | Ordinary bootstrap | 0.10 | +0.02, −0.15 | −0.07 |
| CIFAR-10 | Quadratic-UNREAL | 0.05 | 0, 0 | 0 |
| CIFAR-10 | Quadratic-UNREAL | 0.10 | +0.72, +0.04 | +0.38 |
| CIFAR-10 | Ordinary bootstrap | 0.05 | 0, 0 | 0 |
| CIFAR-10 | Ordinary bootstrap | 0.10 | −0.50, −0.32 | −0.41 |
| Imagewoof | both | both | 0, 0 | 0 |

The CIFAR-10 Quadratic-UNREAL entry of +0.38 percentage points is one seed. The four seeds are −0.10, +1.54, +0.24, and −0.17 percentage points. The +1.54 seed ends at accuracy 0.724 against a standard final accuracy of 0.712, and it reaches the half-rise target 4 labels later. Final accuracy and the area can rise while the hitting time gets worse, because the half-rise target is a single threshold.

Ordinary bootstrap is not improved. Its KMNIST means sit within 0.07 percentage points of zero except one replicate at δ = 0.10 (−0.15). Its CIFAR-10 δ = 0.10 means are negative, and two of the four seeds lose more than 0.8 percentage points and at least 16 labels.

Learning curves of the seed-averaged trajectories sit close to the locked standard curves. The visible separation is the mid-budget lift on CIFAR-10 Quadratic-UNREAL at δ = 0.10, which is the same single-seed effect.

![Learning curves](clustered_pilot_output/figures/fig_learning_curves.png)

![First acquired divergence](clustered_pilot_output/figures/fig_first_divergence.png)

Squared error moves with the accuracy sign in the cells that are large enough to read. On the four primary KMNIST seeds, MSE AULC changes by −0.0013, −0.0002, −0.0006, and −0.0017, so squared error is slightly lower, including on the seed whose accuracy area falls. On the two harmful CIFAR-10 bootstrap seeds, MSE AULC rises by +0.0055 and +0.0082.

## Computational overhead

Clustering accounts for a median of 66 seconds of a median 118-second trajectory, about 0.4 seconds per query. The mean is 74 seconds and the maximum is 146 seconds, on the first KMNIST job. The saved standard arms record a median of 39 seconds from their original jobs, which ran separately, so that comparison is not a paired hardware measurement. Masked complete linkage on these committees is inexpensive. The accuracy results are what make a nine-dataset replication unwarranted.

![Runtime](clustered_pilot_output/figures/fig_runtime.png)

## What these runs support, and what they do not

Favorable observations:

- Masked KMNIST committees are predictively redundant at δ = 0.05. Mean TV is about 0.39 for Quadratic-UNREAL, and every trajectory leaves the standard query by label 46.
- The prespecified accuracy contrast is positive at the replicate-mean level, and the four primary seeds have slightly lower squared error.
- Imagewoof behaves as a negative control. Sixteen trajectories, two methods, and two cuts produce no acquisition change and no accuracy change.
- CIFAR-10 at δ = 0.05 is the same kind of null. The cut sits on the singleton side of the dendrogram.
- The argmax set and the acquired row coincide on every shared-path divergence. They come apart once in 7,680 queries, and only after the path has already forked.
- The δ = 0.02 diagnostic query is real, unique, and a change of the acquired image, from pool row 763 to pool row 215.

Unfavorable observations:

- The primary gain of 0.17 percentage points is smaller than the seed spread inside replicate 1. One of the four seeds loses 0.29 percentage points, and its final accuracy falls from 0.866 to 0.863.
- Label savings versus the standard method are 0 or 2 on the primary cell. The +2 belongs to the seed whose accuracy area falls.
- Coarsening KMNIST from δ = 0.05 to δ = 0.10 collapses Quadratic-UNREAL to a handful of clusters and shrinks the accuracy gain.
- CIFAR-10 at δ = 0.10 shows that a changed path can help one seed by 1.5 percentage points and hurt another. The cell mean follows the helpful seed.
- Ordinary bootstrap is not helped. At CIFAR-10 and δ = 0.10 it is harmed, including by a reweighting whose mean TV is 0.003.
- These experiments score active learning of a classification head on a frozen representation. They do not measure end-to-end label efficiency of a jointly trained network.

## Records

Trajectory JSON files, step tables, the primary-contrast file, and the figures are in `experiments/continuous_unreal/clustered_pilot_output/`. Each JSON holds the cluster-size histogram at every budget. The same files remain on the cluster under `results/study_vision_continuous/quadratic_replication/clustered_pilot/`. Slurm array 6146214 completed 48 of 48 tasks.
