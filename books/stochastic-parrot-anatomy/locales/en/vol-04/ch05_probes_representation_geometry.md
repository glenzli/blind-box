# Chapter 5. Probes and Representation Geometry

Suppose two coordinates in a layer encode word form and position. A probe can read word form from the first coordinate even if the rest of the model always reads only the second. First measure what can be read out, then use downstream evidence to determine what the model uses.

## 5.1 The Statistical Target of a Probe

Start with activation-label pairs from a frozen model.

$$
\mathcal D_P=\{(h_i,y_i,g_i)\}_{i=1}^{n},
\qquad h_i\in\mathbb R^d,
$$

Here $g_i$ denotes a group such as a template, document, or entity. A binary linear probe learns the following function.

$$
p_\phi(y=1\mid h)=\sigma(w^\top h+b)
$$

It minimizes regularized cross-entropy. The target of study is generalization risk on the specified split and distribution.

$$
R_P(\phi)=\mathbb E_{(H,Y)\sim P_{\mathrm{test}}}
[\ell(p_\phi(\cdot\mid H),Y)].
$$

Here $P_{\mathrm{test}}$ is a prespecified test distribution. To test transfer to new sentences or templates, split by the corresponding group $g_i$. A successful probe test supports transfer to new templates only when tokens from the same template stay on one side of the split.

## 5.2 Decodability and Use

If the trained probe $f\in\mathcal F$ has substantially lower risk than the baseline in an independent evaluation, there is evidence that the class contains a useful readout. The ideal risk for the class is the following infimum.

$$
\inf_{f\in\mathcal F}R_P(f)
$$

A finite independent test set estimates the risk of the fitted $f$. Too little training data or insufficient optimization can leave $R_P(f)$ above the infimum for the same readout class. A class with insufficient capacity may raise the infimum itself. With a poor score on one test, also consider variation in the test sample. A high-capacity probe may reconstruct the task through its own computation. Establishing use downstream also calls for inspecting downstream readouts, intervening on the direction, and testing behavior across conditions.

## 5.3 Probe Capacity and Learning Curves

A more powerful probe can extract more information and can also memorize more data. Choose the capacity to suit the question.

- For linear decodability, use a linear probe.
- To ask whether information can be extracted, compare readouts of increasing capacity.
- To study how hard the information is to read out, report sample complexity or description length.

At a minimum, plot held-out performance against training sample count $n$ and compare linear, low-rank, MLP, random-feature, and surface-only baselines.

## 5.4 Control Tasks and Selectivity

One of Hewitt and Liang's control tasks assigns a fixed random label to each word type, shared by all instances of the type. Good control-task performance may show that the probe can identify word types and memorize their mapping. Interpret it in light of the randomized label assignment and the overlap of word types between train and test. If the tasks use the same accuracy measure, report the following difference.

$$
\operatorname{Sel}=A_{true}-A_{ctrl}.
$$

The granularity of control labels, reuse of examples, and probe capacity can all change $A_{ctrl}$. Report both accuracies and several random control assignments so the scope of the selectivity measure stays clear.

If word form predicts the label, build baselines that see only a bag of words, length, position, or the original embedding. Compare with the same layer in an untrained model to see whether the trained representation makes the specified label easier to read out. Compare neighboring layers or random subspaces to test dependence on the site or direction. Match readout capacity across controls and record the label frequency in the natural distribution when comparing accuracy.

## 5.5 Calibration, Class Imbalance, and Uncertainty

Accuracy can hide class imbalance and confidence. Report balanced accuracy, AUROC, AUPRC, cross-entropy, and calibration as appropriate to the question. Use an independent-group bootstrap to obtain intervals on the test set.

Picking the best score after scanning many layers, positions, and directions introduces a winner's curse. Use a discovery set to select the layer and evaluate once on the final test set. Reusing test results for the search leaves its uncertainty out of the intervals.

## 5.6 Minimum Description Length

MDL probing operationalizes how briefly the labels can be encoded from the representations. Choose the following block boundaries.

$$
0=t_0<t_1<\cdots<t_K=n,
$$

Write $H_{a:b}=(h_a,\ldots,h_b)$ and $Y_{a:b}=(y_a,\ldots,y_b)$. The online code length is approximated by the expression below.

$$
L_{online}(Y\mid H)
=t_1\log_2|\mathcal Y|
-\sum_{k=1}^{K-1}
\log_2 p_{\phi_k}
(Y_{t_k+1:t_{k+1}}
\mid H_{t_k+1:t_{k+1}}),
$$

Here $\phi_k$ is trained only on the first $t_k$ samples. If the probe encodes each block's labels as conditionally independent, use the following product.

$$
p_{\phi_k}(Y_{a:b}\mid H_{a:b})
=\prod_{i=a}^{b}p_{\phi_k}(y_i\mid h_i).
$$

If using a sequential encoder, replace the product with the joint conditional probability it returns. A shorter code reflects better cumulative predictions as the training sample grows, and can depend on both data efficiency and prediction quality after sufficient training.

The result depends on the block schedule, optimizer, and probe class. MDL measures readout complexity under the specified procedure. Establishing the Kolmogorov complexity of a concept inside the model is a separate question.

## 5.7 Directions and Subspaces

The difference-of-means direction takes the following form.

$$
v_{mean}=\mathbb E[H\mid Y=1]
-\mathbb E[H\mid Y=0]
$$

The two class means can be affected by differences in templates and vector scales. Fisher LDA also accounts for within-class scatter. In a two-class setting with invertible within-class covariance, its direction is proportional to the inverse covariance applied to the difference of means. Classifier directions, PCA, and partial least squares each have different objectives.

For a multiclass or continuous variable, test whether its readouts are concentrated in a low-dimensional subspace. If a basis is given by the columns of $V\in\mathbb R^{d\times k}$, principal angles compare the spans of the two bases. A change of basis within a subspace preserves the family of linear readouts from it.

A claim about a direction should at least show stability across templates, subjects, languages, and positions. State sign, normalization, and centering conventions.

## 5.8 Representation Similarity and CKA

For centered representations $X\in\mathbb R^{n\times p}$ and $Y\in\mathbb R^{n\times q}$ of the same $n$ stimuli in two systems, linear CKA is as follows.

$$
\operatorname{CKA}(X,Y)
=\frac{\|X^\top Y\|_F^2}
{\|X^\top X\|_F\,\|Y^\top Y\|_F}.
$$

The equation requires $\|X^\top X\|_F>0$ and $\|Y^\top Y\|_F>0$. If one centered representation is all zeros, linear CKA is undefined. Report the degenerate representation explicitly. CKA is invariant to isotropic scaling and orthogonal transformations and can change under more general invertible linear transformations. CCA, Procrustes, RSA, and CKA ignore different symmetries. Choose the measure according to which differences matter.

Similarity also depends on the stimulus set. High CKA on one dataset can fall in another domain and can coexist with different downstream functions. Repeat across independent stimulus sets and relate the similarities to behavioral differences.

## 5.9 Testing Geometry Beyond the Visualization

If t-SNE or UMAP separates two classes in the plot, check in the original space how many neighborhoods were preserved, or train a capacity-matched readout and test it on new data. Redraw with different random seeds and settings, and check whether length or position can explain the original separation. Cluster sizes and distances in the plot depend on the projection. Base the interpretation on measurements in the original space.

## 5.10 Identifiability and Probe Equivalence

If position and word form always vary together in the original data, readouts along different directions may predict the same labels. Construct new sentences with the same word form at different positions to see which direction still works. More examples from the original distribution may leave the explanations just as hard to distinguish.

Quantitative checks include the following.

- Angles between directions and agreement on predictions across probe seeds.
- Direction stability as regularization changes.
- Disagreement on counterfactual data.
- Sensitivity to null directions.
- Reproducibility of the subspace, allowing individual vectors to differ.

A claim that “the model has a $Y$ direction” is strong only if the direction remains identifiable under allowed equivalences and makes independent predictions about function.

## 5.11 Amnesic and Causal Probing

Project out the probe subspace.

$$
h'=(I-P_V)h
$$

Measure the change in behavior to look for evidence of use. The operation raises several issues.

- **Completeness.** Is the target attribute still decodable for the declared target and readout class?
- **Selectivity.** Are nontarget attributes retained as much as possible?
- **Off-manifold states.** Does $h'$ resemble an activation from ordinary model execution?
- **Redundancy.** Can other directions recover the target information?
- **Downstream compensation.** Does the original model read the information through a different nonlinearity?

After intervening, retrain probes to measure how much of the target attribute can still be read out. Train groups of probes for other attributes to measure their loss of decodability. Canby and colleagues found a trade-off between removing the target attribute and retaining other attributes in the methods and models tested. These are the experiment's measures of completeness and selectivity, respectively. [Canby et al. (2025)](https://aclanthology.org/2025.ijcnlp-long.47/)

Baselines include random subspaces of the same dimension, interventions that remove only directions associated with surface confounds, and operations that restore the removed component or add a matched control. Match interventions by the magnitude or distribution of the actual displacement $\|P_Vh\|$. Every nonzero orthogonal projection has operator norm one, so that norm cannot distinguish displacement sizes.

## 5.12 From Probes to Mechanisms

To test whether the model uses the decoded information, measure the following.

1. The probe decodes $Y$ on data held out by group.
2. Matched control tasks test whether memorization or surface cues explain readout performance.
3. The direction is stable across random seeds and a reasonable range of regularization.
4. Downstream weights or Jacobians are sensitive to the subspace.
5. Small, selective interventions change the target behavior as their dose varies.
6. Matched controls do not produce the same effect.
7. Effects on new templates match the preregistered predictions.

Satisfying these checks usually gives evidence that the model uses the representational subspace. The complete upstream and downstream circuit still needs to be traced link by link.
