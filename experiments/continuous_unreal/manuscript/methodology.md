# Methodology

This note is the self-contained methods record for the vision Rashomon study. The confirmatory experiment is the locked nine-dataset replication. The later sections are exploratory or methodological and were not added to that analysis.

The central question is whether the benefit of Rashomon Ensemble Active Learning extends beyond decision trees. The tree method, REALITrees, enumerates a Rashomon set of sparse decision trees and weights those trees with a Gibbs posterior. This study does not do that. It asks a narrower question: on a frozen prototypical-part representation, does uniform sampling of the exact Rashomon ellipsoid of a regularized quadratic classification head acquire more useful labels than the competing rules below?

## 1. What was taken from ProtoPNet and from Proto-RSet

The representation is a vanilla ProtoPNet with cosine prototype activation. Each image is 56 pixels on a side. The backbone is SqueezeNet 1.0, initialized from the torchvision ImageNet-1K weights. There are 16 prototypes per class. With ten classes the prototype tensor has shape (160, 512, 1, 1), and the class-identity matrix is the 160 by 10 indicator that assigns 16 prototypes to each class. The add-on has two layers and the latent-dimension multiplier is zero. `class_specific` is false, so the cluster cost takes a maximum over all prototypes and prototype projection searches every image. The separation cost is included. Its coefficient is 0.08. The cluster coefficient is −0.8, the L1 coefficient on the final linear layer is 10⁻⁴, and the orthogonality coefficient is 0.01. Training, projection, and validation batch sizes are 95, 75, and 95.

The original ProtoPNet activation is a log of a distance, and the original experiments use VGG, ResNet, or DenseNet with 10 prototypes per class. This study uses cosine activation, SqueezeNet, and 16 prototypes per class. Those are intentional departures from the 2019 architecture.

The trainer is the Proto-RSet vanilla-cosine trainer at commit `5e224c7c688b90012ffed921c93513740b8db749`, imported from `/homes/simondn/VREAL/dependencies/proto_rset`. The git submodule `third_party/proto-rset` records the same commit and is not the path the training jobs imported. The CVPR Proto-RSet paper’s second stage, real-time editing of the last layer inside a Rashomon set, is not run. The masked head below uses the same structural idea as that paper’s positive-reasoning mask: a prototype contributes only to its own class. It is not the Proto-RSet editor.

Intentional changes relative to the released trainer defaults:

- `verify=True` on the locked replication forces the architecture above and a four-epoch schedule. The released `verify=False` defaults are VGG-16, 10 prototypes per class, a warm-up of 5 epochs, 10 post-projection phases, 10 joint epochs and 20 last-only epochs per phase, and a maximum of 310 epochs.
- The trainer’s default seed 1234 is replaced, on this path only, by the low 32 bits of the training stream defined below.
- Weights & Biases is disabled.
- The minimum checkpoint-save threshold is 0. The pinned default is 0.3. None of the 36 selected locked validation accuracies lie in (0, 0.3], so that threshold did not choose the locked files.
- The validation batch size is 95 because an unset validation-batch variable copies the training batch size.
- Separation is included. A settings note that says separation is skipped does not describe this trainer.

Warm epochs train the add-on, the prototypes, and the head, and do not train the backbone. Joint epochs train the backbone, the add-on, the prototypes, and the convolutional offset, and do not train the head. Last-only epochs train only the head. A projection epoch moves prototype locations and does not train the head. Joint learning rates, with Adam and a multiplier of 1, are 0.003 for the add-on and the prototypes and 0.0001 for the backbone features, with weight decay 10⁻³. A step schedule multiplies those rates by 0.1 every five joint epochs, at the end of the epoch. The last-only head learning rate is 10⁻⁴.

The locked checkpoint rule ranks a last-only file above a projection file, then ranks by the validation accuracy written in the filename. Six of the 36 locked checkpoints are projection files: CIFAR-10 replicate 1, STL-10 replicate 2, SVHN replicate 0, KMNIST replicates 0 and 2, and Imagewoof replicate 3. Active learning does not use the ProtoPNet’s final linear layer. It uses `similarity_score_to_each_prototype`.

## 2. The frozen visual representation

Each dataset is split once per representation replicate. The unlabeled pool has 1,000 images, 100 per class. The checkpoint-validation set has 500 images, 50 per class. The remainder is the representation-training set. Evaluation is the full official test split. The split, the representation training, the initial labeled set, the acquisition stream, and the pool shuffle are distinct SHA-256 streams under the prefix `vreal-replication-v1`.

The locked schedule has four epochs. Representation supervision uses the training split and the labels of that split. The pool labels are hidden from representation training and from acquisition. They are revealed only when a query selects an image, and they are used again only for the official-test score.

This is active learning of a classification head on a frozen supervised representation. It is not an estimate of end-to-end label efficiency, because the representation was trained with the labels of the training split before any query was made.

## 3. Masked and dense classification heads

Let \(s(x) = \Phi(x) w\) be the vector of class scores and let \(e_y\) be the one-hot label. Both heads minimize the same regularized quadratic objective,

\[
f(w) = \frac{1}{N}\sum_{n=1}^{N}\lVert s(x_n) - e_{y_n}\rVert^2 + \lambda \lVert w\rVert^2,
\]

with \(\lambda = 10^{-4}\). This is a squared Euclidean penalty. It is not the cross-entropy regularizer used by an earlier continuous-UNREAL draft, and it is not the cross-entropy objective implemented in the masked-head module for a different experiment.

The masked head partitions the coordinates by the prototype class identity. Class \(c\) has its own block \(w_c\) and its own feature matrix \(\Phi_c\), the similarities to the prototypes assigned to class \(c\). The blocks do not interact. The normal equation for class \(c\) is

\[
\left(\frac{1}{N}\Phi_c^\top\Phi_c + \lambda I\right) w_c = \frac{1}{N}\Phi_c^\top z_c,
\]

where \(z_c\) is the vector of one-hot targets for class \(c\).

The dense head uses one shared feature matrix for every class. Its weight matrix has shape \((p, C)\), with \(p = 160\) prototype similarities and \(C = 10\) classes. The Gram matrix is shared across classes and the class targets are not.

## 4. The Rashomon ellipsoid

The Hessian of \(f\) is constant. For a masked block it is

\[
H_c = \frac{2}{N}\Phi_c^\top\Phi_c + 2\lambda I.
\]

Because the Hessian does not depend on \(w\),

\[
f(w) = f^\star + \tfrac12 \delta^\top H \delta
\]

everywhere, with \(\delta = w - w^\star\) and \(f^\star = f(w^\star)\). The Rashomon set \(\{w : f(w) \le (1+\varepsilon) f^\star\}\) is therefore the ellipsoid

\[
\tfrac12 \delta^\top H \delta \le \varepsilon f^\star,
\]

equivalently \(\delta^\top S \delta \le 2\) with \(S = H / (\varepsilon f^\star)\).

For the dense head the same identity holds as a sum over classes. The set is the product ellipsoid \(\sum_c \delta_c^\top S \delta_c \le 2\), of dimension \(d = pC\).

## 5. Exact independent uniform parameter sampling

Each committee member is an independent draw from the uniform distribution on that ellipsoid. The draw is a whitened Gaussian direction, using \(H^{-1/2}\), and a radius \(\sqrt{2}\, U^{1/d}\), where \(U\) is uniform on \((0,1)\) and \(d\) is the dimension of the ellipsoid being sampled. There is no rejection sampling. The mean quadratic form of this uniform law is \(2d/(d+2)\).

The variance of a predictive score \(x^\top \delta_c\) under that law is

\[
\frac{\varepsilon f^\star}{d+2}\, x^\top (G + \lambda I)^{-1} x,
\]

where \(G\) is the Gram matrix of the block. This variance is a diagnostic. Acquisition does not rank the pool by it.

The masked Quadratic committee has 1,024 members. The dense Quadratic committee has 8,192 members. A short-run rank correlation on CIFAR-10 dense, at 8,192 members, had a minimum replicate Spearman of 0.9495 and was left at that size. Three other smoke checks fell below 0.95 and were also left unchanged: SVHN masked 0.947, Fashion-MNIST masked 0.944 and dense 0.941, and MNIST dense 0.913.

## 6. Vote-entropy acquisition

At a labeled set of size \(n\), the method fits \(w^\star\), draws the committee, and predicts a hard label for every unlabeled pool row from every member. The acquisition score is the entropy, in nats, of the empirical distribution of those hard labels. The next query is an exact maximum. Ties are broken uniformly among the rows that attain that maximum. One image is labeled per query. The budget runs from 40 labels through 200 labels, so each full trajectory has 160 queries.

## 7. Competing acquisition methods

All methods except random read the same frozen similarities and, where a fit is required, use the same quadratic objective.

- Random ignores the features and draws uniformly from the remaining pool.
- Ordinary bootstrap query-by-committee draws 1,024 training rows with replacement and refits the head. A draw can omit a class.
- Anchored bootstrap first keeps one row from each observed class, then draws \(n\) further rows with replacement. The fit has length \(n+C\).
- Margin scores the pool by the fitted head and queries the smallest gap between the best and second-best score.
- Ridge leverage queries the largest \(x^\top (G+\lambda I)^{-1} x\).

The primary method is Quadratic-UNREAL at \(\varepsilon = 0.10\). The epsilon sweep also records 0.05, 0.20, and 0.50. Bootstrap committees have 1,024 members for both heads.

## 8. The locked experiment

Nine datasets are used: CIFAR-10, STL-10, SVHN, Fashion-MNIST, Imagenette, MNIST, KMNIST, USPS, and Imagewoof. Each has four representation replicates and five active-learning seeds. Both heads and nine acquisition methods are run. The product is

\[
9 \times 4 \times 5 \times 2 \times 9 = 3{,}240
\]

full trajectories. A short smoke pass, three queries on seed 0, is stored separately and is not part of this count.

Seeds are averaged inside a representation replicate. The dataset estimate is the mean of the replicate means. A replicate is included when at least three of its five seeds finish. A dataset is included when at least two replicates finish. In the locked run every cell finished, so every dataset uses four replicates and every replicate uses five seeds.

The dataset interval is a Student-t interval on the four replicate means, with three degrees of freedom, and it is not adjusted for the nine datasets. The equal-weight mean across datasets is a Welch–Satterthwaite \(t\) interval. Its variance is the average of the dataset-mean variances, and its degrees of freedom follow the Welch formula from those variances and the per-dataset replicate counts.

The primary Holm family has four tests: \(\varepsilon = 0.10\) against random, and \(\varepsilon = 0.10\) against ordinary bootstrap, for each head. The secondary Holm family has six tests: the same method against anchored bootstrap, margin, and ridge leverage, for each head. The epsilon sweep is a separate Holm family within each head, against random. It does not replace \(\varepsilon = 0.10\). A prespecified sensitivity drops Imagenette and Imagewoof because those images overlap ImageNet, which was used to initialize SqueezeNet. That sensitivity is not a license to drop any other dataset after seeing the outcome.

The accuracy area under the learning curve is the trapezoid from 40 labels to 200 labels, divided by \(200-40\). A positive paired difference means \(\varepsilon = 0.10\) has the higher accuracy area. The same trapezoid is computed for the squared score error. A positive squared-error difference means \(\varepsilon = 0.10\) has the higher squared error, which is worse. The half-rise target of a method is the label count at which its accuracy first reaches the midpoint between random’s accuracy at 40 labels and random’s accuracy at 200 labels. If random does not rise, the target is random’s accuracy at 200 labels. The horizon is that label, or 201 if the target is never met. Labels saved are the random horizon minus the method horizon.

Pointwise ribbons on the locked learning curves are Student-t intervals across the four representation means, degrees of freedom 3, critical value 3.182. They are not simultaneous over the label axis.

## 9. Exploratory and methodological extensions

These extensions were specified as exploratory or as checks. Their outcomes are not in the Holm families.

Predictive-equivalence diagnostics replayed 72 historical committees. They did not acquire new trajectories. Complete-linkage clustering cuts the committee at \(\lfloor \delta |V|\rfloor\) and gives each cluster equal weight, split across its members. The prespecified cuts were \(\delta \in \{0, 0.005, 0.01, 0.02, 0.05\}\). Two larger cuts, 0.10 and 0.15, were added after the CIFAR-10 masked median Hamming distance put every prespecified cut on the singleton side. Hamming distance zero on the 1,000-image pool is necessary for global predictive equivalence and is not sufficient.

The clustered-UNREAL pilot ran 48 new masked trajectories at \(\varepsilon = 0.10\), with \(\delta \in \{0.05, 0.10\}\), on KMNIST, CIFAR-10, and Imagewoof, two replicates and two seeds, for the quadratic committee and for ordinary bootstrap. The prespecified contrast was the KMNIST quadratic comparison at \(\delta = 0.05\).

The provenance audit compared prototype similarities of the locked checkpoints with a fresh forward pass. It did not retrain.

The 40-epoch sensitivity retrained six representations: KMNIST, CIFAR-10, and Imagewoof, replicates 0 and 1. The schedule was warm 5, then three cycles of joint 5, project 1, and last-only 5, then two trailing joint epochs, 40 epochs in total. Early stopping was disabled for that process. The inherited checkpoint rule was unchanged. Active learning used the same four methods, both heads, and the same two seeds. The primary contrast, written before the accuracies were known, is the nested mean of the change in the accuracy-area gap, \(\varepsilon = 0.10\) minus a baseline, from 4 epochs to 40 epochs. A positive value means the advantage grew.

The checkpoint-selection check inventoried every saved embedded file. Among project and last-only files it selected the highest filename validation accuracy, then the later epoch, then the filename. The phase did not break a tie. Official-test accuracy and active-learning outcomes were not inputs. Only the three representations whose prototype similarities changed were re-featurized and re-acquired. The other three stayed on the 40-epoch files and were not rerun.

The 210-epoch and 310-epoch schedules were not run.
