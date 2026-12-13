# Chapter 3. Gradients and Input Attribution

Nudge a token's vector. In which direction does the target candidate's score move? Replace the word. How much does the score change? The first question concerns the gradient at the current point. The second requires specifying a finite change. When the results disagree, start with the scale and path of the perturbation.

## 3.1 Targets, Coordinates, and Units of Explanation

Backpropagation starts with a scalar $S$. To compare two candidates, use $z_a-z_b$ to keep normalization over the full vocabulary out of the target. For a complete continuation, specify whether you sum or average token log likelihoods. An internal activation, a task loss, or a verifier's score can also serve as a target. Each answers a different question.

Define the input unit as well. It can be an embedding coordinate, a token, a span, an image patch, or an internal feature. In a nonlinear method, separately attributing coordinates and summing the results may differ from treating a group of coordinates as a single unit.

## 3.2 Vanilla Gradients and Local Sensitivity

For a continuous representation $e\in\mathbb R^d$, use the following gradient.

$$
g(e)=\nabla_e S(e).
$$

Suppose $S$ is twice continuously differentiable on an open set containing the segment $\{e+t\delta:0\le t\le1\}$. Restrict the function to the segment as a function of one variable. For some $t^*\in(0,1)$, set $e^*=e+t^*\delta$ to obtain the following Taylor expansion.

$$
S(e+\delta)-S(e)
=g(e)^\top\delta
+\frac12\delta^\top H(e^*)\delta.
$$

The gradient controls the first-order term. A large gradient indicates rapid local change along a direction. A zero gradient can result from saturation or a local extremum. With substantial curvature, a finite replacement can even have the opposite sign from the first-order prediction.

Under a change of coordinates $e'=Ae$, the gradient transforms according to $g'=A^{-\top}g$. Coordinate-wise saliency depends on the basis. The inner product $g^\top\delta$ gives the first-order effect of a specified perturbation.

## 3.3 Gradient × Input

A first-order contribution relative to a zero baseline is often written as follows.

$$
a_i=e_i\frac{\partial S}{\partial e_i}.
$$

For a token embedding, the sum is often expressed as $A_{token}=e^\top\nabla_e S$. For small positive $\alpha$, subtracting the score of the shrunken embedding from the original score gives $S(e)-S((1-\alpha)e)\approx\alpha A_{token}$. Zeroing an embedding moves a finite distance. Deleting the token also changes positions and context.

A zero embedding still occupies a sequence position. Scaling the entire input to LayerNorm may be approximately canceled by normalization. Scaling just one component of a residual vector generally has a different effect. Compare actual token replacements, several baselines, and norm-matched perturbations.

## 3.4 Integrated Gradients and Path Completeness

Given baseline $e'$ and an absolutely continuous path $\gamma:[0,1]\to\mathbb R^d$, take $\gamma(0)=e'$ and $\gamma(1)=e$. When the coordinate integrals exist, the path attribution is as follows.

$$
\operatorname{PI}_i
=\int_0^1
\frac{\partial S(\gamma(\alpha))}{\partial e_i}
\frac{d\gamma_i(\alpha)}{d\alpha}
\,d\alpha.
$$

The straight-line path $\gamma(\alpha)=e'+\alpha(e-e')$ gives Integrated Gradients.

$$
\operatorname{IG}_i(e;e')
=(e_i-e_i')
\int_0^1
\frac{\partial S(e'+\alpha(e-e'))}{\partial e_i}
\,d\alpha.
$$

If the composite $S\circ\gamma$ is absolutely continuous and the chain rule

$$
\frac{d}{d\alpha}S(\gamma(\alpha))
=\nabla S(\gamma(\alpha))^\top\gamma'(\alpha)
$$

holds almost everywhere, the fundamental theorem for absolutely continuous functions yields the following identity.

$$
\sum_i\operatorname{PI}_i=S(e)-S(e').
$$

On the straight-line path, $\operatorname{PI}_i=\operatorname{IG}_i(e;e')$, so IG also satisfies the completeness identity. The identity allocates the gap between endpoint scores to the coordinates. Changing the baseline or path can change the allocation.

With the same coordinates, baseline, and path, two implementations of the same differentiable function give identical analytic gradients. When the path meets nondifferentiable points, check the automatic differentiation convention and integration error separately. Linear interpolations of text vectors also generally lack a direct decoding into a natural token sequence.

## 3.5 Numerical Integration and Uncertainty

Approximate IG with $m$ points.

$$
\widehat{\operatorname{IG}}_i
=(e_i-e_i')\frac1m
\sum_{k=1}^{m}
\frac{\partial S(e'+k(e-e')/m)}{\partial e_i}.
$$

Report the completeness residual as follows.

$$
r_{IG}=S(e)-S(e')-
\sum_i\widehat{\operatorname{IG}}_i,
$$

As $m$ increases, check both the total residual and whether individual coordinate estimates stabilize. Take $S(e_1,e_2)=e_1^2-e_2^2$ along the straight line from $(0,0)$ to $(1,1)$. The exact attributions are $(1,-1)$. Using just the right endpoint ($m=1$) gives $(2,-2)$. The coordinate errors cancel, so the total residual is still zero.

A finite composition of affine layers and ReLUs is continuous and piecewise linear along a segment, hence absolutely continuous. Quantization, discrete TopK, or hard conditional routing can cause jumps in $f:=S\circ\gamma$. The classical gradient is undefined at a jump, and integration of gradients in the interior omits the jump size. Completeness can therefore fail.

If $f$ is of bounded variation, its distributional derivative on the open interval $(0,1)$ decomposes into absolutely continuous, jump, and singular continuous parts. Write $J\subset(0,1)$ for the set of interior jump points and $D^cf$ for the singular continuous part.

$$
f(1-)-f(0+)
=\int_0^1 f'(\alpha)\,d\alpha
+\sum_{\alpha\in J}\bigl(f(\alpha+)-f(\alpha-)\bigr)
+D^cf((0,1)).
$$

If a hard gate switches at an endpoint, recovering the actual endpoint difference from the one-sided limits also requires adding $f(0+)-f(0)$ and $f(1)-f(1-)$. On a path with finitely many subdivision points and absolutely continuous pieces, the singular continuous term vanishes. Where the chain rule holds, $f'(\alpha)=\nabla S(\gamma(\alpha))^\top\gamma'(\alpha)$. Thus $r_{IG}$ can reflect quadrature error, interior jumps, endpoint differences, and singular continuous variation. Adding integration points addresses only quadrature error.

Expected Gradients, due to Erion and colleagues, averages over a baseline distribution $e'\sim D_0$ to reduce reliance on one arbitrarily chosen baseline.

$$
\operatorname{EG}_i(e)
=\mathbb E_{e'\sim D_0}
[\operatorname{IG}_i(e;e')].
$$

Specify what reference population $D_0$ represents. See [Erion et al. (2021)](https://www.nature.com/articles/s42256-021-00343-w).

## 3.6 SmoothGrad and Average Neighborhood Sensitivity

SmoothGrad computes the following average.

$$
\bar g(e)=\frac1M\sum_{m=1}^{M}
\nabla S(e+\epsilon_m),
\qquad
\epsilon_m\sim Q.
$$

Averaging over random perturbations can smooth the visualization. It estimates the mean gradient in a neighborhood defined by $Q$. The covariance determines which directions are smoothed. Adding isotropic Gaussian noise in embedding space may fail to generate inputs whose meanings are similar.

Report $Q$, the noise scale, and the sample count. Check whether results are stable at another scale and whether the model still performs the original task under noise.

## 3.7 Occlusion and Finite Replacement

For an ablation or replacement $R_i$, define the following difference.

$$
\Delta_i^{R}=S(x)-S(R_i(x)).
$$

The difference is the result of a finite counterfactual. Token deletion shifts positions and can change grammar. A mask token may have been rare in training a generative model. Filling in the span with a language model introduces another stochastic model.

A stronger design uses several $R_i$, such as deletion, replacement with a word of the same type, span resampling, and a neutral token that preserves length. Report the conclusion for each operation. A single average would hide which operation produced the observed importance.

## 3.8 Interactions and Shapley Allocation

The finite-difference interaction between two factors is as follows.

$$
I_{ij}=S(x)-S(x_{-i})-S(x_{-j})+S(x_{-\{i,j\}}).
$$

Shapley values average the increment to the coalition value $v(A)$ over all insertion orders.

$$
\phi_i
=\sum_{A\subseteq N\setminus\{i\}}
\frac{|A|!(|N|-|A|-1)!}{|N|!}
\bigl(v(A\cup\{i\})-v(A)\bigr).
$$

This allocates credit subject to a set of allocation axioms. Identifying a unique physical cause is a separate question. For text, the conditional distribution given a “missing token” and the choice of feature groups determine $v(A)$. Exact computation is exponentially expensive, and sampling error should be reported when estimating it.

## 3.9 Internal Gradient Attribution

For an internal activation $a$, a common expression is as follows.

$$
A_i=a_i\frac{\partial S}{\partial a_i}
$$

Alternatively, use a first-order approximation to the change from the corrupt value $a_r$ to the clean value $a_c$.

$$
\widehat\Delta S
=(a_c-a_r)^\top\nabla_aS(a_r).
$$

A first-order approximation can identify sites worth testing first. If replacement moves the state far from the reference point, particularly by changing attention routing or the LayerNorm scale, the approximation error can increase. Run actual replacements at a sample of sites to check the preliminary ranking.

The parameter gradient $\nabla_\theta S$ measures the effect of a parameter perturbation at the current model. To infer what deleting a training example would do, also specify the retraining or optimization path. Common approximations make assumptions about the Hessian and the stability of the training solution.

## 3.10 Sanity Checks and Baselines

If parameter randomization barely changes the attribution map, check whether the map is mainly driven by input edges, positions, or vector norms. You can also retrain the same kind of model with randomized labels to see whether the original task's pattern disappears. The two checks change model parameters and training data, respectively. [Adebayo et al. (2018)](https://proceedings.neurips.cc/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html)

To see whether the map predicts finite interventions, sample high-attribution sites, low-attribution sites, and norm-matched controls. Replace the values and compare effect sizes and signs on new examples. Preserve both signs when plotting attribution to see whether effects cancel. If changing the baseline or adding integration points changes the ranking, report that dependence.

## 3.11 Faithfulness, Sensitivity, and Completeness

Suppose two integration paths have the same endpoints and each satisfies the completeness conditions above. The coordinate attributions sum to the same value on both paths, even though gradients along the paths and individual coordinate attributions can differ. To see whether the attributions predict the model's response to an intervention, carry it out on examples from the target distribution. [Intervention Design in Chapter 7](ch07_interventions_patching.md)
