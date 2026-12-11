# Experimental limitations

## Scope

The study asks whether a Rashomon committee helps when the model is no longer a sparse decision tree. The implemented method is uniform sampling of a quadratic ellipsoid on a frozen ProtoPNet head. It is not Gibbs-weighted REALITrees, it is not the unique-signature ensemble of the Unique Rashomon preprint, and it is not the last-layer editor from the Proto-RSet paper. A positive masked result does not establish those other methods, and a null bootstrap result does not retract the tree result.

## The representation is already supervised

Every active-learning curve starts from similarities that were trained with the labels of the representation-training split. The pool is held out of that training, but the bulk of the dataset is not. The curves therefore measure which acquisition rule improves a head on a fixed representation. They do not measure end-to-end label efficiency, and they do not measure a ProtoPNet trained only on the queried labels.

SqueezeNet is initialized from ImageNet. Imagenette and Imagewoof overlap that source. The prespecified sensitivity drops both. The other seven datasets are not claimed to be free of every pretraining overlap. STL-10, for example, is a natural-image set.

## Accuracy is not the only score

The confirmatory family uses accuracy area. The same trajectories give a higher squared-error area for \(\varepsilon = 0.10\) than for random. A manuscript that reports only the accuracy result would misrepresent the specified squared-error description. Half-rise savings are interpretable in the locked masked comparison and are not interpretable in the two-seed extensions, where one seed can dominate the mean.

## The bootstrap comparison is unresolved

The masked interval against ordinary bootstrap excludes zero before multiplicity adjustment and does not survive the primary Holm family. The dense interval covers zero. On KMNIST, the dataset with the largest masked gain over random, bootstrap matches \(\varepsilon = 0.10\). The study does not support a claim of superiority over ordinary bootstrap query-by-committee.

## The two heads are not interchangeable

The masked head zeros every cross-class connection. The dense head does not. Masked committees disagree more, the masked accuracy gains are larger, and the dense gain over random does not survive the seven-dataset Holm adjustment. Dense margin beats \(\varepsilon = 0.10\) in the secondary family. Results should be reported by head.

## Committees are finite

Vote entropy uses a finite committee: 1,024 masked members and 8,192 dense members. The saved disagreement is the finite-pair disagreement. An independent-draw check on one cell differed in the fourth decimal. Dense objective identity is checked on 32 members. Ellipsoid membership is checked for the full draw. Smoke rank correlations below 0.95 were recorded and the committee sizes were not increased.

## Predictive clustering was a small, unfavorable-to-mixed pilot

Equal cluster weight can change a masked KMNIST query at \(\delta = 0.02\). The prespecified accuracy contrast is \(+0.17\) percentage points, smaller than the seed spread. Imagewoof does not move. Bootstrap clustering is not helpful. Hamming distance on the 1,000-image pool cannot certify global predictive equivalence. The pilot was not expanded, and its 48 trajectories stay out of the confirmatory analysis.

## Representation training and checkpoint choice

The locked schedule has four epochs because `verify=True` forces that schedule. The 40-epoch run shows that supervised accuracy can rise while the acquisition gap shrinks, grows, or changes sign across seeds. The inherited rule prefers a last-only file over a later projection, so several 40-epoch features come from the first projection. The highest-validation rule changes three of six representations and still does not move the gap in one direction. Official-test accuracy was computed after selection. It was not used to choose the file, and it must not be used that way in a revision.

The 210-epoch and 310-epoch schedules were not run. The Imagewoof validation curve peaks mid-training and then flattens, so those schedules are not indicated by the recorded curves. Their absence is a limitation on any claim about a fully trained ProtoPNet, and it is not a missing favorable result to be filled in.

## Dependence and multiplicity

Seeds share a representation. The analysis averages them before the replicate is treated as a unit. Dataset intervals are unadjusted. The equal-weight mean uses Welch–Satterthwaite degrees of freedom, which fall to about 5.5 for the masked bootstrap comparison. The primary family has four tests. Secondary tests, epsilon tests, squared error, half-rise, and every exploratory contrast are outside that family. Pointwise learning-curve ribbons are not simultaneous over the label axis.

## Artifacts that are absent or easy to miscount

Learned prototype image patches were not saved. The provenance audit covers eight pool images, not the full pool. Raw trajectory JSON for the 3,240 locked runs lives on the cluster and is not in git. A filename glob that counts every `seed*.json` picks up 162 three-query smoke trajectories and will overstate the confirmatory sample if those files are added to 3,240. Diversity JSON, geometry JSON, and `stability.json` are diagnostics, not trajectories. The 4-epoch controls inside the schedule comparison are a subset of the 3,240, not a second sample. Three checkpoint-selection cells were not rerun because the similarities did not change.

## What a revision would have to prespecify

A later confirmatory experiment would need a new analysis plan written before its outcomes: the head, the baseline, the epsilon, the training schedule, and the checkpoint rule. The present exploratory signs are not that plan. In particular, the mixed 40-epoch and checkpoint results are not a reason to keep only the cells where the gap grew.
