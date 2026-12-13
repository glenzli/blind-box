# Chapter 9. Superposition, SAEs, and Sparse Representations

Two sparse dictionaries can reconstruct the same set of activations equally well. Suppose one uses a single feature for days of the week and the other separates weekdays and weekends. To choose between them, see whether the features can be aligned and how manipulating them changes the model's behavior.

## 9.1 What the Linear Toy Model Explains

Suppose a latent feature vector $f\in\mathbb R^m$ is sparse and the representation is given by the following expression.

$$
x=Wf,
\qquad x\in\mathbb R^d,
\quad m>d.
$$

Sparsity can sometimes distinguish more candidate features than there are coordinates. Take three pairwise noncollinear rays in a plane. Give each ray a nonnegative coefficient and allow at most one coefficient to be nonzero at a time. Any nonzero output identifies the ray and its coefficient. If several coefficients can be nonzero, a third ray lying between two others can also be produced by adding features on its two sides. The output then leaves the feature combination undetermined.

This is a toy model for generating testable hypotheses about Transformers. Real activations may lack a fixed linear generative dictionary, features can depend on context, and attention and MLPs jointly perform dynamic nonlinear computations.

## 9.2 Basic SAE Parameterizations

For centered activations $x-b_{dec}$, a ReLU SAE can be written as follows.

$$
f=\operatorname{ReLU}
(W_{enc}(x-b_{dec})+b_{enc}),
$$

$$
\hat x=W_{dec}f+b_{dec}.
$$

A typical training objective is given below.

$$
\mathcal L
=\mathbb E\|x-\hat x\|_2^2
+\lambda\mathbb E\|f\|_1.
$$

A TopK SAE keeps the highest-scoring coordinates for each example. In common nonnegative implementations, at most $k$ coordinates per example are nonzero. JumpReLU learns a threshold for each latent and can activate different numbers of latents on different inputs. Even with the same average $L_0$, the distributions of active counts per example can differ. Specify dictionary width, training budget, and evaluation data in comparisons. [Gao et al. (2025)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/42ef3308c230942d223c411adf182c88-Abstract-Conference.html) · [Rajamanoharan et al. (2024)](https://arxiv.org/abs/2407.14435)

Report the hook site, activation preprocessing, dictionary width $m$, sparsity mechanism, decoder constraints, distribution of training tokens, handling of dead features, and reconstruction data type.

## 9.3 Scale Degeneracy

With a positively homogeneous activation, if a latent and its decoder column can be rescaled independently, set the following quantities.

$$
f_i'=cf_i,\qquad d_i'=d_i/c,\qquad c>0.
$$

The resulting relation is as follows.

$$
f_i'd_i'=f_id_i,
$$

Reconstruction is therefore unchanged, while the sparsity contribution transforms as follows.

$$
\mathbb E|f_i'|=c\,\mathbb E|f_i|.
$$

With no decoder norm constraint, taking $c\to0$ makes the coordinate's penalty arbitrarily small while growing the decoder column. The objective remains defined, but the penalty can be reduced by rescaling and no longer enforces the intended sparsity. A common fix is to constrain the decoder norm as follows.

$$
\|d_i\|_2=1
$$

A scale-invariant penalty is another option. Check that scale conventions coincide before comparing latent activation magnitudes.

## 9.4 Minimal Nonuniqueness

Even with decoder norms fixed, an SAE has at least permutation symmetry. For any permutation matrix $P$, apply the following transformation.

$$
f'=Pf,\qquad
W'_{dec}=W_{dec}P^\top
$$

This gives the same reconstruction. Feature matching can account for the symmetry, which leaves semantic content unchanged.

More consequential sources of nonuniqueness include the following.

- Related features can be combined along different directions.
- A broad feature can split into several context-specific subfeatures.
- A common feature can absorb a rare feature.
- Several near-duplicate decoder columns can share examples.
- Important information can remain in the dense reconstruction error.

Identifying a sparse dictionary may require additional conditions on the generative process, sparsity, dictionary incoherence, and sample coverage. Check whether they apply to real LLM activations.

## 9.5 Encoders, Decoders, and Latents Are Distinct Objects

The encoder for latent $i$ produces a preactivation score. A gate then determines whether the latent contributes a write. The decoder column $d_i$ gives its write direction, which can differ from the encoder direction in a nonorthogonal dictionary. To find trigger conditions, inspect natural examples actually selected by the encoder. To study output function, compare decoder directions and behavior after ablation, and check whether neighboring latents or the reconstruction error recover the relevant signal.

## 9.6 Basic Metrics for Reconstruction and Sparsity

Common activation-fidelity measures include explained variance

$$
\operatorname{EV}
=1-\frac{\mathbb E\|x-\hat x\|_2^2}
{\mathbb E\|x-\mathbb E x\|_2^2}
$$

and cosine similarity. This EV uses prediction by the evaluation mean as its zero baseline and can be negative when reconstruction is worse. EV requires positive total variance, while cosine similarity requires both vectors to be nonzero. Report the rate and handling of degenerate examples, as well as mean $L_0$ and the distribution of firing frequencies.

SAEBench also evaluates the ease of interpreting features, how well they can be separated, and performance on applications. Chanin used three comparisons: holding the SAE fixed and changing evaluation seeds, validating the scores on synthetic data with known structure, and testing across training trajectories whether the scores distinguish dictionaries of different quality. Some common measures fared poorly on these checks. Read low reconstruction error or a high proxy score alongside intervention results on the target task. [SAEBench (ICML 2025)](https://proceedings.mlr.press/v267/karvonen25a.html) · [Chanin's Preprint (2026)](https://arxiv.org/abs/2605.18229)

## 9.7 Preserving Mechanisms

Let the external input be $a\sim\mathcal D_{\mathrm{eval}}$, the original activation at the site $x(a)$, and its SAE reconstruction $\hat x(a)$. On the same input, replace the internal activation with its reconstruction and measure the following difference.

$$
\Delta L_{recon}
=\mathbb E_{a\sim\mathcal D_{\mathrm{eval}}}
\left[
L(M_{x(a)\leftarrow\hat x(a)};a)-L(M;a)
\right].
$$

Also report next-token KL, argmax agreement, retention of the target behavior, and the response to specified interventions. Small mean squared error can coexist with large behavioral error if the reconstruction error lies along a direction to which the Jacobian is sensitive.

The following first-order approximation is one check.

$$
\Delta S_{\mathrm{err}}(a)
:=S(M;a)-S(M_{x(a)\leftarrow\hat x(a)};a)
\approx
\nabla_xS(M;a)^\top(x(a)-\hat x(a)),
$$

Evaluate the gradient at the original activation $x(a)$. If $S=L$, then $\Delta S_{\mathrm{err}}(a)$ is exactly the negative of the corresponding per-example replacement-minus-original loss increment. For another score $S$, that sign relation does not generally hold. If the difference is defined in the opposite order, negate the linear term too. Verify the effect by rerunning the model. When the error node contributes substantially to the target, completeness requires accounting for it alongside the SAE latents.

## 9.8 Dead, Split, Absorbed, and Composite Features

- **Dead.** The feature rarely activates on training or validation data.
- **Split.** A coarse pattern is distributed across several conditional features.
- **Absorbed.** A broad attribute is usually represented by a general latent that fails to fire on some positive examples. A more specialized latent may carry the same attribute on those examples along with its other information.
- **Duplicate.** Several decoder directions and their firing sets overlap substantially.
- **Composite.** A latent mixes multiple mechanistic variables in different contexts.

To distinguish new features from subdivisions of old ones in a wider dictionary, align activations from the two dictionaries on the same inputs. Check whether the group of finer features reproduces the effect of the older feature when taken together.

## 9.9 Monosemanticity and Automated Explanations

Use the activation prediction and counterexample tests from Chapter 6. Also check whether nearby latents share the same pattern and whether the reconstruction error preserves the relevant signal. In a dictionary comparison, match sparsity, evaluation data, and the explanation budget, and compare with original model neurons, random directions, and supervised directions. Natural-language scoring tends to favor patterns that are easy to name. After a high explanation score, still verify the decoder write's function and repeat the control interventions. [Validating Automated Explanations in Chapter 6](ch06_neurons_features_automated_explanations.md#66-separate-discovery-and-validation-for-automated-explanations)

## 9.10 Task-Level Causal Evaluation

For a known causal variable $Y$ and target behavior $S$, test whether SAE features have the following properties.

1. They support sparse readout of $Y$.
2. They change $Y$ in matched counterfactuals while altering few other attributes.
3. Removing them reduces the relevant behavior.
4. Inserting them shifts behavior in a consistent direction.
5. They outperform neurons, PCA, probe directions, and supervised dictionaries.
6. The effects persist on held-out templates.

[MIB (ICML 2025)](https://proceedings.mlr.press/v267/mueller25a.html) reports that supervised DAS outperformed the unsupervised SAEs tested at causal-variable localization, and SAE features did not outperform neurons on those models and tasks. This narrows the scope of claims about SAE superiority. Their value on other tasks is an empirical question.

## 9.11 Feature Matching Across Seeds

For two SAEs with nonnegative latent coefficients, let $D^{(1)},D^{(2)}$ be the decoder matrices with unit columns. Match feature directions without discarding the sign, for example with the following measure.

$$
C_{ij}=\langle d_i^{(1)},d_j^{(2)}\rangle
$$

Use maximum-weight bipartite matching with unmatched items allowed, then compare firing correlations and intervention effects on common inputs. Forced matching pairs features that have no suitable counterparts. In ReLU and JumpReLU encoders, $d\mapsto-d$ generally cannot be offset by reversing the sign of the latent, and the columns correspond to opposite interventions. Use $|\langle d_i,d_j\rangle|$ when the target is an unoriented one-dimensional subspace. Matching by decoder cosine alone can pair directions whose triggers differ.

Report the fraction matched one to one, and compare firing behavior on natural inputs and intervention responses for matched features. For unmatched features, also check whether they lie in a common subspace, so a split is not counted as disappearance. Nelson and colleagues analyze identifiability under stated conditions and report improved stability across training runs. [Nelson et al. (ICML 2026)](https://proceedings.mlr.press/v306/nelson26a.html)

## 9.12 Transcoders and Cross-Layer Transcoders

An SAE reconstructs a state $x$. A transcoder predicts module output $y=F(x)$ from module input $x$.

$$
f=\phi(W_{enc}x+b),
\qquad
\hat y=W_{dec}f+b_y.
$$

The objective combines output reconstruction and sparsity, so a latent is closer to an input-conditional contribution of the module. A cross-layer transcoder allows early features to predict several later MLP outputs for use in a sparse cross-layer attribution graph.

The replacement introduces stronger assumptions. It may bypass intermediate steps from the original model. Low output error establishes how well it predicts results, while alignment with natural nodes in the original network calls for comparing intermediate intervention responses and paths through the errors.

## 9.13 Steering and Control

One option is to intervene along a decoder direction.

$$
x'=x+\alpha d_i
$$

Another is to change latent $f_i$ directly. Such interventions can affect topic, refusal, or style. Evaluate positive and negative directions, dose curves, matched random or neuron directions, language quality, and nontarget behaviors.

Labeling a feature and using it for steering measure different properties. Easy-to-name features need not control behavior best, and an effective steering direction may work through a very large norm and wide-ranging side effects.
