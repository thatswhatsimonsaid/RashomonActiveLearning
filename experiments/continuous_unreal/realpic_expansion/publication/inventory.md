# Figure inventory

Every file is written by `build_realpic_figures.py`. PDF and PNG are a pair. Presentation files are 13.333 by 7.5 inches.

## manuscript/fig_accuracy_primary_masked

masked official-test accuracy for the primary comparison, including margin. REALPIC is the thick line. Bands are pointwise 95% intervals across representation means.

Seeds are averaged inside each representation before the interval is formed. The intervals are not simultaneous over labels. Y-axis limits are chosen from the displayed curves and bands for that dataset.

## manuscript/fig_accuracy_matched_masked

masked official-test accuracy with the y-axis matched to the other architecture for each dataset.

Use this pair to compare architectures. A dataset has one shared range. Datasets still use different ranges.

## manuscript/fig_accuracy_relative_masked

masked accuracy minus REALPIC, in percentage points. The horizontal line is zero. Bands use paired representation-level differences.

A negative value means the competitor is below REALPIC. This sign is the opposite of the confirmatory forests.

## manuscript/fig_reference_agreement_masked

masked agreement with the quadratic head fit on all 1,000 pool labels, measured on the official test set.

Agreement is recorded after the query is chosen. It is not an acquisition score. The axis is that fraction, shown as a percentage.

## manuscript/fig_squared_error_masked

masked squared-score error of the ridge minimizer on the labels that rule acquired.

Squared-error areas stay outside both Holm families. The band is the pointwise representation-level interval.

## manuscript/fig_diversity_masked

masked predictive diversity at the recorded checkpoints. Circles use the acquisition committee on the unlabeled pool. Diamonds at 500 use a side-stream committee on all 1,000 pool images.

Random, margin, leverage, and core-set draw no committee, so they are absent. Gaussian-head BALD and Rashomon-BALD are present here and absent from the every-query disagreement figure. Bootstrap on the dense head uses 1,024 members rather than 8,192.

## manuscript/fig_disagreement_masked

masked mean pairwise hard-label disagreement on the unlabeled pool, for vote-entropy scores only.

Gaussian-head BALD and Rashomon-BALD do not store this field. Their Hamming distance is in the diversity figure at five checkpoints. The series stops at 499 labels because the final evaluation does not score a query. The value is not interpolated.

## manuscript/fig_epsilon_traces_masked

masked epsilon sensitivity traces. REALPIC at 0.10 is the thick line.

These are the four launched radii. The prespecified epsilon family compares each radius with random. A contrast against 0.10 is exploratory.

## manuscript/fig_accuracy_primary_dense

dense official-test accuracy for the primary comparison, including margin. REALPIC is the thick line. Bands are pointwise 95% intervals across representation means.

Seeds are averaged inside each representation before the interval is formed. The intervals are not simultaneous over labels. Y-axis limits are chosen from the displayed curves and bands for that dataset.

## manuscript/fig_accuracy_matched_dense

dense official-test accuracy with the y-axis matched to the other architecture for each dataset.

Use this pair to compare architectures. A dataset has one shared range. Datasets still use different ranges.

## manuscript/fig_accuracy_relative_dense

dense accuracy minus REALPIC, in percentage points. The horizontal line is zero. Bands use paired representation-level differences.

A negative value means the competitor is below REALPIC. This sign is the opposite of the confirmatory forests.

## manuscript/fig_reference_agreement_dense

dense agreement with the quadratic head fit on all 1,000 pool labels, measured on the official test set.

Agreement is recorded after the query is chosen. It is not an acquisition score. The axis is that fraction, shown as a percentage.

## manuscript/fig_squared_error_dense

dense squared-score error of the ridge minimizer on the labels that rule acquired.

Squared-error areas stay outside both Holm families. The band is the pointwise representation-level interval.

## manuscript/fig_diversity_dense

dense predictive diversity at the recorded checkpoints. Circles use the acquisition committee on the unlabeled pool. Diamonds at 500 use a side-stream committee on all 1,000 pool images.

Random, margin, leverage, and core-set draw no committee, so they are absent. Gaussian-head BALD and Rashomon-BALD are present here and absent from the every-query disagreement figure. Bootstrap on the dense head uses 1,024 members rather than 8,192.

## manuscript/fig_disagreement_dense

dense mean pairwise hard-label disagreement on the unlabeled pool, for vote-entropy scores only.

Gaussian-head BALD and Rashomon-BALD do not store this field. Their Hamming distance is in the diversity figure at five checkpoints. The series stops at 499 labels because the final evaluation does not score a query. The value is not interpolated.

## manuscript/fig_epsilon_traces_dense

dense epsilon sensitivity traces. REALPIC at 0.10 is the thick line.

These are the four launched radii. The prespecified epsilon family compares each radius with random. A contrast against 0.10 is exploratory.

## manuscript/fig_runtime_total

Median trajectory time with the interquartile range. The parenthetical count is the committee size.

Pointwise rules and core-set draw no committee. Bootstrap uses 1,024 members on both heads. Other committee rules use 1,024 masked members and 8,192 dense members.

## manuscript/fig_runtime_per_query

Seconds per recorded step as the labeled pool grows. The band is the interval across dataset means.

The committee size in the title is REALPIC's. Component sizes differ by rule and are printed on the total-time figure.

## manuscript/fig_log_volume_normalized

Change in log volume from 40 labels, divided by the head dimension. The band is the interval across the nine dataset means.

The recorded series is the undivided change. Dividing by 160 or 1,600 puts the two heads on one axis and is not a new estimand.

## manuscript/fig_interaction

Launched two-by-two of sampling law and score. Points are absolute 40-to-500 accuracy areas.

Vote entropy is REALPIC and Gaussian query-by-committee. BALD is Rashomon-BALD and Gaussian-head BALD. The interaction contrast is in interaction.csv and is not in a Holm family.

## manuscript/fig_efficiency_conventional_masked

masked conventional rules. The denominator is REALPIC. The target is still defined by the paired random curve. Boxes are jointly attained seeds. Points are the nine dataset means.

A ratio below 1 means the method reached the random-defined target with fewer labels than REALPIC. Joint attainment drops seeds that miss, so the box is a selected subset. The lower row is the prespecified nonattainment rate and does not treat 501 as a label count.

## manuscript/fig_efficiency_conventional_dense

dense conventional rules. The denominator is REALPIC. The target is still defined by the paired random curve. Boxes are jointly attained seeds. Points are the nine dataset means.

A ratio below 1 means the method reached the random-defined target with fewer labels than REALPIC. Joint attainment drops seeds that miss, so the box is a selected subset. The lower row is the prespecified nonattainment rate and does not treat 501 as a label count.

## manuscript/fig_efficiency_committee_masked

masked committee rules. The denominator is REALPIC. The target is still defined by the paired random curve. Boxes are jointly attained seeds. Points are the nine dataset means.

A ratio below 1 means the method reached the random-defined target with fewer labels than REALPIC. Joint attainment drops seeds that miss, so the box is a selected subset. The lower row is the prespecified nonattainment rate and does not treat 501 as a label count.

## manuscript/fig_efficiency_committee_dense

dense committee rules. The denominator is REALPIC. The target is still defined by the paired random curve. Boxes are jointly attained seeds. Points are the nine dataset means.

A ratio below 1 means the method reached the random-defined target with fewer labels than REALPIC. Joint attainment drops seeds that miss, so the box is a selected subset. The lower row is the prespecified nonattainment rate and does not treat 501 as a label count.

## manuscript/fig_efficiency_epsilon_masked

masked epsilon rules. The denominator is REALPIC. The target is still defined by the paired random curve. Boxes are jointly attained seeds. Points are the nine dataset means.

A ratio below 1 means the method reached the random-defined target with fewer labels than REALPIC. Joint attainment drops seeds that miss, so the box is a selected subset. The lower row is the prespecified nonattainment rate and does not treat 501 as a label count.

## manuscript/fig_efficiency_epsilon_dense

dense epsilon rules. The denominator is REALPIC. The target is still defined by the paired random curve. Boxes are jointly attained seeds. Points are the nine dataset means.

A ratio below 1 means the method reached the random-defined target with fewer labels than REALPIC. Joint attainment drops seeds that miss, so the box is a selected subset. The lower row is the prespecified nonattainment rate and does not treat 501 as a label count.

## manuscript/fig_aulc_difference_masked

masked prespecified 40-to-500 accuracy area, competitor minus REALPIC.

Red means the competitor is below REALPIC. Green means it is above. A cell is a dataset mean, not a new test. The confirmatory analysis remains the equal-weight area contrast.

## manuscript/fig_aulc_ratio_masked

masked ratio of 40-to-500 accuracy areas, competitor over REALPIC.

A ratio below 1 means REALPIC has the larger area. This is the prespecified ratio, drawn per dataset.

## manuscript/fig_aulc_difference_dense

dense prespecified 40-to-500 accuracy area, competitor minus REALPIC.

Red means the competitor is below REALPIC. Green means it is above. A cell is a dataset mean, not a new test. The confirmatory analysis remains the equal-weight area contrast.

## manuscript/fig_aulc_ratio_dense

dense ratio of 40-to-500 accuracy areas, competitor over REALPIC.

A ratio below 1 means REALPIC has the larger area. This is the prespecified ratio, drawn per dataset.

## manuscript/fig_forest_primary

Confirmatory primary family. Positive means REALPIC has the larger 40–500 area.

The four confirmatory tests. Holm values are the stored family values.

## manuscript/fig_forest_new_methods

Confirmatory new-method family. Positive means REALPIC has the larger 40–500 area.

Holm adjustment is within this family only.

## manuscript/fig_forest_secondary

Prespecified secondary family. Positive means REALPIC has the larger 40–500 area.

Anchored bootstrap, margin, and leverage. Holm adjustment is within this family only.

## manuscript/fig_sensitivity_seven

Prespecified sensitivity, dropping Imagenette and Imagewoof.

It does not replace the nine-dataset family.

## manuscript/fig_forest_epsilon_versus_random

Each launched radius minus random, Holm-adjusted within the head.

This family does not replace epsilon 0.10.

## manuscript/fig_windows_versus_random

REALPIC minus random on the prespecified windows. Not in the confirmatory family.

The stored windows are 40–100, 40–200, and 200–500. The 40–500 contrast is the confirmatory primary family. The late ordinary-bootstrap intervals include zero.

## manuscript/fig_windows_versus_bootstrap

REALPIC minus ordinary bootstrap on the prespecified windows. Not in the confirmatory family.

The stored windows are 40–100, 40–200, and 200–500. The 40–500 contrast is the confirmatory primary family. The late ordinary-bootstrap intervals include zero.

## supplementary/fig_endpoint_difference_100_masked

Exploratory accuracy difference at 100 labels, masked head.

This is not the confirmatory area. The 40-to-500 AULC analysis is unchanged.

## supplementary/fig_endpoint_absolute_100_masked

Exploratory absolute accuracy at 100 labels, masked head.

Color shows the accuracy level. It is not a comparison with REALPIC.

## supplementary/fig_endpoint_difference_100_dense

Exploratory accuracy difference at 100 labels, dense head.

This is not the confirmatory area. The 40-to-500 AULC analysis is unchanged.

## supplementary/fig_endpoint_absolute_100_dense

Exploratory absolute accuracy at 100 labels, dense head.

Color shows the accuracy level. It is not a comparison with REALPIC.

## supplementary/fig_endpoint_difference_200_masked

Exploratory accuracy difference at 200 labels, masked head.

This is not the confirmatory area. The 40-to-500 AULC analysis is unchanged.

## supplementary/fig_endpoint_absolute_200_masked

Exploratory absolute accuracy at 200 labels, masked head.

Color shows the accuracy level. It is not a comparison with REALPIC.

## supplementary/fig_endpoint_difference_200_dense

Exploratory accuracy difference at 200 labels, dense head.

This is not the confirmatory area. The 40-to-500 AULC analysis is unchanged.

## supplementary/fig_endpoint_absolute_200_dense

Exploratory absolute accuracy at 200 labels, dense head.

Color shows the accuracy level. It is not a comparison with REALPIC.

## supplementary/fig_endpoint_difference_500_masked

Exploratory accuracy difference at 500 labels, masked head.

This is not the confirmatory area. The 40-to-500 AULC analysis is unchanged.

## supplementary/fig_endpoint_absolute_500_masked

Exploratory absolute accuracy at 500 labels, masked head.

Color shows the accuracy level. It is not a comparison with REALPIC.

## supplementary/fig_endpoint_difference_500_dense

Exploratory accuracy difference at 500 labels, dense head.

This is not the confirmatory area. The 40-to-500 AULC analysis is unchanged.

## supplementary/fig_endpoint_absolute_500_dense

Exploratory absolute accuracy at 500 labels, dense head.

Color shows the accuracy level. It is not a comparison with REALPIC.

## supplementary/fig_accuracy_comprehensive_masked

masked accuracy for every launched rule. Y-axis scales differ across datasets.

REALPIC remains the thick line. Line style separates rules whose curves lie close together, including Gaussian query-by-committee and continuous BREAL.

## supplementary/fig_accuracy_relative_comprehensive_masked

masked accuracy of every launched rule minus REALPIC, in percentage points. The orange line is zero.

Bands are paired representation-level differences. Y-axis scales differ across datasets.

## supplementary/fig_efficiency_representations_conventional_masked

masked representation-level label-efficiency ratios against REALPIC. Points are included only when both curves reached the random-defined target.

This is a selected subset. The nonattainment rate in the manuscript figure is the unrestricted description. A representation with no jointly attained seed is omitted rather than filled in.

## supplementary/fig_efficiency_representations_committee_masked

masked representation-level label-efficiency ratios against REALPIC. Points are included only when both curves reached the random-defined target.

This is a selected subset. The nonattainment rate in the manuscript figure is the unrestricted description. A representation with no jointly attained seed is omitted rather than filled in.

## supplementary/fig_efficiency_representations_epsilon_masked

masked representation-level label-efficiency ratios against REALPIC. Points are included only when both curves reached the random-defined target.

This is a selected subset. The nonattainment rate in the manuscript figure is the unrestricted description. A representation with no jointly attained seed is omitted rather than filled in.

## supplementary/fig_accuracy_comprehensive_dense

dense accuracy for every launched rule. Y-axis scales differ across datasets.

REALPIC remains the thick line. Line style separates rules whose curves lie close together, including Gaussian query-by-committee and continuous BREAL.

## supplementary/fig_accuracy_relative_comprehensive_dense

dense accuracy of every launched rule minus REALPIC, in percentage points. The orange line is zero.

Bands are paired representation-level differences. Y-axis scales differ across datasets.

## supplementary/fig_efficiency_representations_conventional_dense

dense representation-level label-efficiency ratios against REALPIC. Points are included only when both curves reached the random-defined target.

This is a selected subset. The nonattainment rate in the manuscript figure is the unrestricted description. A representation with no jointly attained seed is omitted rather than filled in.

## supplementary/fig_efficiency_representations_committee_dense

dense representation-level label-efficiency ratios against REALPIC. Points are included only when both curves reached the random-defined target.

This is a selected subset. The nonattainment rate in the manuscript figure is the unrestricted description. A representation with no jointly attained seed is omitted rather than filled in.

## supplementary/fig_efficiency_representations_epsilon_dense

dense representation-level label-efficiency ratios against REALPIC. Points are included only when both curves reached the random-defined target.

This is a selected subset. The nonattainment rate in the manuscript figure is the unrestricted description. A representation with no jointly attained seed is omitted rather than filled in.

## supplementary/fig_log_volume_by_epsilon

Dimension-normalized log-volume change for the four launched radii. Division by the head dimension is a display choice.

The recorded series is the undivided change from the volume at 40 labels. Rules other than these four use the epsilon 0.10 volume and are on the manuscript figure.

## supplementary/fig_runtime_components_realpic

REALPIC seconds per recorded step, split into fit, committee, score, and evaluate.

The manuscript total adds these four recorded fields. Stacked medians are not the median of the sum, so this figure shows means.

## supplementary/fig_forest_epsilon_versus_realpic

Exploratory contrast of the other launched radii against REALPIC at epsilon 0.10.

The prespecified epsilon family compares each radius with random. This figure does not replace that family.

## presentation/primary/fig_accuracy_masked

Masked official-test accuracy for VREAL at ε = 0.10, random, and ordinary bootstrap. The orange line is solid, random is dashed, and ordinary bootstrap is dash-dot.

Bands are the stored pointwise 95% intervals across the ten representation means. Seeds were averaged inside each representation before that interval was stored. The intervals are not simultaneous over labels. Each dataset has its own y-axis. That axis is the same as the dense slide except for MNIST and KMNIST, where a shared axis would flatten one head.

## presentation/primary/fig_accuracy_dense

Dense official-test accuracy for the same three rules, with the same line styles and the same pointwise intervals.

## presentation/primary/fig_aulc_baselines

Side-by-side dataset means of the normalized 40–500 accuracy area, VREAL at ε = 0.10 minus random and minus ordinary bootstrap, in percentage points. The two heads share one color scale centered at zero. Green means VREAL has the larger area. Red means the baseline has the larger area.

A cell is the paired dataset mean already stored as the opposite difference. The equal-weight mean of the nine cells is the locked primary point estimate. The slide does not recompute that test or its Holm adjustment.
