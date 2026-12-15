# Findings

The locked nine-dataset replication is the only confirmatory analysis. Every later section is exploratory or methodological. Exploratory estimates are not pooled into the Holm families, and they are not used to revise \(\varepsilon = 0.10\), the checkpoint rule, or the dataset list.

Areas are fractions. Differences quoted in percentage points are those fractions times 100. A positive accuracy difference means Quadratic-UNREAL at \(\varepsilon = 0.10\) is higher. A positive squared-error difference means it is worse on squared error.

## 1. Masked Quadratic-UNREAL improves on random sampling

**Question.** On a masked quadratic head, does uniform sampling of the Rashomon ellipsoid at \(\varepsilon = 0.10\) raise the accuracy area relative to random labeling?

**Evidence.** The locked replication: nine datasets, four representations, five seeds, labels 40 through 200. Seeds are averaged inside a representation. The reported estimate is the equal-weight mean of the nine dataset estimates, with a Welch–Satterthwaite interval and Holm adjustment inside the primary family of four tests.

**Numbers.** Masked \(\varepsilon = 0.10\) minus random is \(+1.48\) percentage points, interval \([+1.20, +1.75]\), unadjusted \(p = 4.0 \times 10^{-8}\), Holm \(p = 1.6 \times 10^{-7}\), about 12.8 degrees of freedom. The prespecified seven-dataset sensitivity, dropping Imagenette and Imagewoof, is \(+1.67\) \([+1.35, +1.99]\), Holm \(p = 3.7 \times 10^{-6}\).

Dataset intervals that exclude zero, all positive, are CIFAR-10 \(+0.90\), SVHN \(+0.94\), MNIST \(+0.96\), and KMNIST \(+5.22\) \([+4.63, +5.81]\). The STL-10, USPS, and Imagewoof masked intervals cover zero. On KMNIST the masked areas are 0.849 for \(\varepsilon = 0.10\) and 0.849 for ordinary bootstrap, against 0.797 for random. On Imagewoof the masked areas are 0.403 and 0.404.

At 200 labels the masked lead over random is \(+1.36\) \([+1.04, +1.69]\), unadjusted. The masked lead over ordinary bootstrap is present at 60 and 100 labels and is gone at 150 and 200.

**Supported.** The masked head at \(\varepsilon = 0.10\) has a higher accuracy area than random, including after the prespecified removal of the two ImageNet-overlapping datasets. The gain is concentrated. KMNIST contributes much of it, and three datasets do not individually exclude zero.

**Not supported.** A uniform gain on every dataset. A claim that the gain is still visible against bootstrap at the end of the budget. A claim about end-to-end label efficiency.

**Assumptions and limitations.** The representation is already supervised. The interval treats representation replicates as the independent units. Seeds are not independent replicates. The pointwise ribbons are not simultaneous over labels.

**Record.** `replication_analysis.md`. Figures `fig_accuracy_masked`, `fig_aulc_heatmap`, `fig_aulc_gap`. Tables `primary_contrasts.tex`, `dataset_contrasts.tex`. Pull request 24, branch `cursor/continuous-unreal-pilot-bdc0`.

## 2. The dense head has a smaller, more fragile accuracy gain

**Question.** Does the same comparison hold for the dense head?

**Evidence.** The same locked trajectories and the same primary family.

**Numbers.** Dense \(\varepsilon = 0.10\) minus random is \(+0.22\) \([+0.06, +0.39]\), unadjusted \(p = 0.011\), Holm \(p = 0.034\), about 15.1 degrees of freedom. After dropping Imagenette and Imagewoof the estimate is \(+0.20\) \([+0.03, +0.37]\), Holm \(p = 0.085\), and it does not survive. Absolute dense areas sit above the masked areas on most datasets. On CIFAR-10 the dense random and \(\varepsilon = 0.10\) areas are 0.724 and 0.726. On Imagewoof they are 0.373 and 0.377, below the masked areas.

**Supported.** On the prespecified nine-dataset family, the dense head at \(\varepsilon = 0.10\) has a small positive accuracy-area difference against random. The masked evidence is stronger than the dense evidence.

**Not supported.** That the dense gain survives the prespecified seven-dataset Holm adjustment. That the dense and masked heads tell the same quantitative story.

**Assumptions and limitations.** The dense committee has 8,192 members because a smaller committee was less stable on CIFAR-10. The dense objective-identity check samples 32 members. The ellipsoid membership check covers the full committee. Dense predictive variance is much smaller than masked predictive variance, so the committee is tighter.

**Record.** Same replication files. Figures `fig_accuracy_dense` and the dense panel of `fig_aulc_gap`. Pull request 24.

## 3. Superiority over ordinary bootstrap is inconclusive

**Question.** Does \(\varepsilon = 0.10\) improve on an ordinary bootstrap query-by-committee of the same head?

**Evidence.** The other two tests in the primary Holm family.

**Numbers.** Masked minus ordinary bootstrap is \(+0.19\) \([+0.01, +0.37]\), unadjusted \(p = 0.043\), Holm \(p = 0.087\), about 5.5 degrees of freedom. The interval excludes zero before adjustment and does not survive Holm. Dense minus ordinary bootstrap is \(+0.09\) \([-0.06, +0.24]\), unadjusted \(p = 0.19\), Holm \(p = 0.19\). On the seven-dataset sensitivity the Holm \(p\)-values are 0.25 and 0.48. On KMNIST, where the masked gain over random is largest, bootstrap matches \(\varepsilon = 0.10\) at area 0.849.

**Supported.** The point estimate favors \(\varepsilon = 0.10\) on both heads. The masked unadjusted interval excludes zero.

**Not supported.** A confirmatory claim that Quadratic-UNREAL beats ordinary bootstrap. The primary family does not establish that.

**Assumptions and limitations.** Ordinary bootstrap can omit a class. Anchored bootstrap, which cannot, is a secondary comparison and is not a substitute for this one. The masked degrees of freedom are low because the dataset estimates disagree.

**Record.** `replication_analysis.md`, `primary_contrasts.tex`, `fig_aulc_gap`. Pull request 24.

## 4. Secondary baselines do not all fall the same way

**Question.** How does \(\varepsilon = 0.10\) compare with anchored bootstrap, margin, and ridge leverage?

**Evidence.** The secondary Holm family of six tests. These tests do not replace the primary family.

**Numbers.** Masked minus anchored bootstrap is \(+0.24\) \([+0.15, +0.34]\), Holm \(p = 0.00064\). Dense minus anchored bootstrap is \(+0.04\), Holm \(p = 0.54\). Masked minus margin is \(-0.26\) \([-0.59, +0.07]\), Holm \(p = 0.20\). Dense minus margin is \(-0.14\) \([-0.25, -0.04]\), Holm \(p = 0.048\), so margin is ahead on the dense head. Masked minus leverage is \(+1.66\), Holm \(p = 0.0013\). Dense minus leverage is \(+0.59\), Holm \(p = 0.00032\). On masked CIFAR-10 alone, margin leads \(\varepsilon = 0.10\) by 0.78 percentage points, and the unadjusted interval for \(\varepsilon\) minus margin is \([-1.12, -0.44]\).

**Supported.** \(\varepsilon = 0.10\) beats ridge leverage on both heads and beats anchored bootstrap on the masked head. Margin is competitive and, on the dense head, ahead after the secondary adjustment.

**Not supported.** That the Rashomon committee dominates every standard acquisition rule. Margin is a single fitted head, and it is not dominated.

**Assumptions and limitations.** The secondary family is larger and was not the primary question. A CIFAR-10-only interval is unadjusted.

**Record.** `secondary_contrasts.tex`, `fig_aulc_gap`. Pull request 24.

## 5. The epsilon sweep does not replace 0.10

**Question.** Is the comparison with random sensitive to the Rashomon radius?

**Evidence.** A Holm family within each head, \(\varepsilon \in \{0.05, 0.10, 0.20, 0.50\}\) against random. The primary method remains 0.10.

**Numbers.** Masked differences against random are \(+1.45\), \(+1.48\), \(+1.37\), and \(+1.25\) percentage points at 0.05, 0.10, 0.20, and 0.50. All four survive the within-head Holm adjustment. Dense differences are \(+0.29\), \(+0.22\), \(+0.19\), and \(+0.25\). The dense point estimate is larger at 0.05 than at 0.10. The study did not substitute 0.05 after seeing that.

**Supported.** On the masked head, every tested radius beats random on accuracy area. The result is not an artifact of one radius.

**Not supported.** A data-driven choice of a new primary radius. The dense ordering is not monotone, and 0.10 was kept because it was specified.

**Record.** `fig_epsilon_masked`, `fig_epsilon_dense`, `epsilon_sweep.tex`. Pull request 24.

## 6. Accuracy and squared error can favor different strategies

**Question.** Does the acquisition rule that raises accuracy also lower the squared score error?

**Evidence.** Squared-error areas were specified and were kept outside both Holm families.

**Numbers.** Against random, the squared-error area is higher for \(\varepsilon = 0.10\) by \(+0.023\) \([+0.020, +0.025]\) on the masked head and \(+0.022\) \([+0.019, +0.026]\) on the dense head. Higher squared error is worse. The accuracy comparison against random goes the other way. In the 40-epoch exploration the two metrics also diverge: on masked CIFAR-10 the accuracy gap over random grew while the squared-error excess over random grew from \(+0.72\) to \(+1.87\) percentage points of squared-error area.

**Supported.** Accuracy and squared-error can rank acquisition rules differently. A reader who cares about calibrated scores does not get the same conclusion as a reader who cares about hard-label accuracy.

**Not supported.** A claim that \(\varepsilon = 0.10\) dominates random on every proper scoring rule. The squared-error comparison was not in the confirmatory family, so it is a specified description, not a second primary test.

**Record.** `fig_mse_masked`, `fig_mse_dense`. Pull request 24. The CIFAR-10 change is in `schedule_sensitivity_results.md` and pull request 41.

## 7. Label budgets

**Question.** Does the accuracy-area gap correspond to fewer labels to reach a fixed target?

**Evidence.** The half-rise target is defined from random’s own rise. It is specified and is not in the Holm families.

**Numbers.** Labels saved against random are \(+9.7\) \([+7.0, +12.4]\) on the masked head and \(+1.1\) \([-4.0, +6.1]\) on the dense head. In the two-seed exploratory studies the half-rise is too noisy to interpret. One KMNIST dense seed moves from \(-62\) to \(+141\) labels and dominates the nested mean. One Imagewoof masked seed moves from \(+38\) to \(-65\).

**Supported.** On the locked masked comparison, \(\varepsilon = 0.10\) reaches the random-defined midpoint with fewer labels. The dense comparison does not establish a saving.

**Not supported.** A half-rise conclusion from the 40-epoch or checkpoint-selection seeds. Those means should not be headlined.

**Record.** `fig_label_efficiency_masked`, `fig_label_efficiency_dense`, `fig_label_savings`, `data/label_savings.csv`. Pull request 24.

## 8. Predictive redundancy is real, and clustering is not a compelling acquisition improvement

**Question.** Are committee members near-duplicates, and does equal cluster weight change the acquired image or the accuracy?

**Evidence.** Seventy-two historical committees were replayed. Every replayed query matched the saved trajectory. The pilot then ran 48 new masked trajectories. Both are exploratory.

**Numbers.** At 40 labels and \(\varepsilon = 0.10\), median Hamming distances are 0.020, 0.012, and 0.096 on dense CIFAR-10, KMNIST, and Imagewoof, and 0.114, 0.094, and 0.271 on the masked head. Ordinary bootstrap is more dispersed in every cell. Imagewoof masked ordinary bootstrap has median Hamming 0.567. Exact duplicates are rare. Every masked and bootstrap committee in the replay has 1,024 unique members. The most redundant dense committee is KMNIST at \(\varepsilon = 0.05\), with 6,027 of 8,192 members unique, and unique weighting does not change its query.

The argmax set changed in 42 of 504 full-pool committee-by-\(\delta\) comparisons. Six of those are at \(\delta \le 0.05\), all masked KMNIST, all with a tie count of 1, so the acquired row changes. The smallest such \(\delta\) is 0.02, moving pool row 763 to 215 at 150 labels and \(\varepsilon = 0.10\). No Imagewoof cut through 0.15 changes the selected query. No dense quadratic cut in the sample changes the argmax set. Finite-pair disagreement and an independent-draw disagreement on CIFAR-10 masked \(\varepsilon = 0.10\) at 40 labels are 0.117621 and 0.117506. Saved trajectories store the finite-pair number.

The prespecified pilot contrast, KMNIST quadratic at \(\delta = 0.05\), is \(+0.17\) percentage points. The four seeds are \(+0.29\), \(+0.18\), \(-0.29\), and \(+0.52\). That increment is smaller than the seed spread. The standard method already leads random by 4.4 to 6.6 percentage points on these four cells. Imagewoof stays on the standard path in all 16 trajectories. CIFAR-10 at \(\delta = 0.05\) is the standard path up to total variation 0.00027. The CIFAR-10 \(\delta = 0.10\) quadratic cell mean of \(+0.38\) is one seed. Ordinary bootstrap is not helped. Twenty-four of 48 trajectories leave the standard row. Clustering takes a median 66 seconds of a median 118-second trajectory.

**Supported.** Masked committees, especially on KMNIST, contain members that are close in Hamming distance, and a sufficiently coarse equal-weight clustering can change the acquired row. Hamming distance zero on this pool would be necessary for global predictive equivalence and would not be sufficient.

**Not supported.** That predictive clustering is a compelling improvement over standard Quadratic-UNREAL. The pilot does not support expanding it. Exact deduplication is not a new method here, because exact duplicates are rare and do not change the query in the checked cell.

**Record.** `clustered_unreal_diagnostics.md`, `clustered_pilot.md`. Diagnostic and clustered figures in `figures/supplement`. Pull requests 37 and 38.

## 9. The locked ProtoPNet features match a fresh forward pass

**Question.** Are the stored prototype similarities the similarities of the selected checkpoint?

**Evidence.** An audit of the 36 locked models on eight pool images. No retraining and no new trajectories.

**Numbers.** The maximum absolute similarity difference is \(2.92 \times 10^{-6}\).

**Supported.** The features used for the locked acquisition are the checkpoint’s prototype similarities, up to that numerical tolerance, on the audited images.

**Not supported.** A full-pool bitwise audit, or a reconstruction of the learned prototype image patches. Those patches were not saved. `fig_example_images` shows official-test inputs at 56 pixels, not prototype patches.

**Record.** `protopnet_provenance.md`. Pull request 38.

## 10. More representation training does not uniformly change the advantage

**Question.** If the ProtoPNet is trained for 40 epochs instead of four, does the accuracy-area advantage of \(\varepsilon = 0.10\) grow?

**Evidence.** Six representations. The contrast was written before the accuracies were known. It is the nested mean of the change in the gap. Four seeds per cell. Exploratory. Not in the Holm family.

**Numbers.** Against random, the change in the gap is \(-3.65\) percentage points on KMNIST masked, \(-0.04\) on KMNIST dense, \(+1.62\) on CIFAR-10 masked, \(-0.22\) on CIFAR-10 dense, \(-0.43\) on Imagewoof masked, and \(-0.88\) on Imagewoof dense. All four KMNIST masked seeds are negative, and the 40-epoch gap stays positive: \(+5.45\) becomes \(+1.80\). All four CIFAR-10 masked seeds are positive: \(+0.35\) becomes \(+1.97\). The Imagewoof masked replicate means are \(+0.70\) and \(-1.57\). The small Imagewoof dense edge disappears. Three of four Imagewoof dense seeds are negative.

Against bootstrap the estimates are \(+0.13\) and \(-0.06\) on KMNIST masked and dense, \(-0.28\) and \(+0.37\) on CIFAR-10, and \(-0.25\) and \(-0.68\) on Imagewoof. Against margin, CIFAR-10 masked changes from \(-1.13\) to \(+0.71\), a change of \(+1.84\). The other margin changes are near zero or negative.

Every initial quadratic head at 40 labels rises. Masked means move from 0.593 to 0.742 on CIFAR-10, from 0.357 to 0.422 on Imagewoof, and from 0.735 to 0.882 on KMNIST. Dense means move from 0.684 to 0.767, from 0.307 to 0.416, and from 0.846 to 0.926.

Hamming distances at 40 labels fall. Masked quadratic means move from 0.0648 to 0.0195 on KMNIST, from 0.1318 to 0.0865 on CIFAR-10, and from 0.2338 to 0.2032 on Imagewoof. Dense committees stay tighter than masked committees. On Imagewoof at 100 and 200 labels the dense-minus-masked Hamming gap stays near \(-0.20\).

Validation curves flatten early on KMNIST. CIFAR-10 is still near its maximum at epoch 40. Imagewoof peaks mid-run. The inherited rule selects the first projection for both Imagewoof replicates and for KMNIST replicate 0, so those active-learning features are not from epoch 39. Official-test accuracy rises on every trained replicate. That rise was scored after selection.

**Supported.** Longer training raises the supervised accuracy of these six ProtoPNets and tightens the committees. It does not uniformly increase UNREAL’s advantage. The masked KMNIST advantage over random shrinks on every seed and remains positive. The masked CIFAR-10 advantage over random grows on every seed.

**Not supported.** A recommendation to train for 210 or 310 epochs under the same checkpoint rule. The Imagewoof curve does not support that, and the study did not run those schedules. A claim that the 40-epoch gaps revise the locked Holm tests.

**Record.** `representation_schedule_sensitivity.md`, `schedule_sensitivity_results.md`. Schedule figures, including `schedule_fig_validation_curves` and `schedule_fig_aulc_schedule_contrast`. Pull requests 40 and 41.

## 11. Choosing the highest-validation checkpoint does not uniformly help

**Question.** If the checkpoint is the embedded file with the highest validation accuracy, rather than the last-only-first rule, do the prototype similarities change, and does the advantage change?

**Evidence.** Fifty-four embedded checkpoints form three representation groups per run. Within a group the backbone, add-on, and prototypes match, and only the final linear layer changes. Similarities change for KMNIST replicate 0 and both Imagewoof replicates. KMNIST replicate 1 and both CIFAR-10 replicates keep the pull-request-41 file and were not rerun. Forty-eight new trajectories cover the three changed cells. Exploratory.

**Numbers.** KMNIST replicate 0 moves from validation 0.980 and official test 0.9421 to 0.984 and 0.9512. Imagewoof replicate 0 moves from 0.534 and 0.5520 to 0.576 and 0.5630. Imagewoof replicate 1 moves from 0.546 and 0.5503 to 0.580 and 0.5699. The third Imagewoof projections are lower and were not selected.

The change in the masked gap against random is \(-1.80\) on KMNIST replicate 0, with seeds \(-1.92\) and \(-1.68\). The gap stays positive, \(+3.42\) to \(+1.62\). Absolute areas rise for every method, and random rises more. Imagewoof replicate 0 masked is \(-0.26\), with seeds \(-2.70\) and \(+2.19\). Imagewoof replicate 1 masked is \(+1.33\), with seeds \(+1.06\) and \(+1.59\). The dense changes against random are \(-0.31\), \(-0.48\), and \(+1.41\). The Imagewoof replicate 0 masked margin change of \(+1.18\) is the mean of \(-1.71\) and \(+4.08\).

The initial quadratic head rises on KMNIST replicate 0. On Imagewoof, six of eight head-by-seed values fall. The largest drop is 3.9 percentage points and the largest rise is 3.3. Higher ProtoPNet validation and official-test accuracy did not raise the Imagewoof quadratic head at 40 labels.

**Supported.** A higher-validation embedded checkpoint can change the frozen similarities. Where it does, the supervised accuracy rises, and UNREAL’s advantage over random does not move in one direction. KMNIST’s masked gap shrinks again. The two Imagewoof replicates move in opposite directions, and replicate 0 changes sign across seeds.

**Not supported.** Selecting checkpoints by official-test accuracy or by the active-learning outcome. Neither was an input. A claim that the last-only rule was the unique cause of the 40-epoch pattern. Three of the six representations did not change under the new rule.

**Record.** `checkpoint_selection_results.md`. Checkpoint figures. Pull request 42.

## 12. What the whole record does and does not say about the central question

The tree result does not automatically transfer. On these frozen prototype similarities, the masked quadratic Rashomon committee beats random labeling on accuracy area, and that comparison survives the primary Holm adjustment and the prespecified dataset sensitivity. The dense comparison is smaller and does not survive that sensitivity. The comparison with ordinary bootstrap remains inconclusive on both heads. Margin remains a serious competitor. Squared error moves against the accuracy comparison. Predictive clustering, extra representation epochs, and a higher-validation checkpoint do not provide a uniform further gain.

The experiments measure active learning of classification heads conditional on frozen supervised representations. They do not measure how many labels would be required to train the ProtoPNet itself.
