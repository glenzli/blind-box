# Chapter 2: Learning Conditional Distributions

Training observes one actual token at each position. Many positions update a common set of parameters, and the resulting model can assign probability to several continuations of the same prefix. To see what those probabilities fit, start with the positions included in the loss and their weights.

## 2.1 Autoregressive Likelihood and Weighted Empirical Risk

Let $i$ index a training record with token sequence $x^{(i)}_{1:T_i}$. The autoregressive model assigns this prefix probability

$$
q_\theta(x^{(i)}_{1:T_i})
=\prod_{t=1}^{T_i}
q_\theta(x^{(i)}_t\mid x^{(i)}_{<t}).
$$

Let $w_{it}\ge0$, with at least one positive weight. The empirical negative log-likelihood with position weights is

$$
\widehat R_n(\theta)
=-\frac{1}{W}
\sum_{i=1}^n\sum_{t=1}^{T_i}
w_{it}\log q_\theta
(x^{(i)}_t\mid x^{(i)}_{<t}),
\qquad
W=\sum_{i,t}w_{it}.
$$

$w_{it}$ can incorporate a padding mask, source or quality weights, or a loss mask that selects only the answer region. Omit zero-weight terms. To compare answers that end exactly at a specified point, include the termination event as in [Chapter 3](ch03_logits_sequence_probability.md#35-variable-length-answers-include-a-termination-event).

When all positions have equal weight, minimizing this loss is equivalent to maximizing the product of record-prefix probabilities. To interpret the product as the joint likelihood of the full dataset, record the conditions for factorization, such as independence. The weighted log loss remains usable as an objective when records share a document. In code, summing log-softmax values avoids underflow from multiplying small probabilities.

## 2.2 Population Risk and Empirical Risk

If an idealized training position $(X,Y)$ comes from $P_{\mathrm{train}}$, the population log risk is

$$
R(\theta)
=\mathbb E_{(X,Y)\sim P_{\mathrm{train}}}
[-\log q_\theta(Y\mid X)].
$$

$R$ averages over the target population. $\widehat R_n$ is calculated from the finite observed data and actual weights. Suppose an empirical minimum exists and the optimizer finds

$$
\widehat\theta\in\arg\min_\theta\widehat R_n(\theta),
$$

Finite sampling and data selection can still put the empirical and population optima at different points. For deployment on another input population, define and measure risk there. The training loss reflects how well the model fits the selected observations. An independent validation loss helps assess performance on the evaluation population.

## 2.3 The Population Optimum of Log Loss

Let $P_X$ be the input marginal of $P_{\mathrm{train}}$. Fix a discrete context $x$ such that $P_X(x)>0$, and assume a finite vocabulary. Write $p(\cdot\mid x)$ for the data's conditional distribution and $q(\cdot\mid x)$ for a proposed prediction. The conditional expected log loss is

$$
R_x(q)
=-\sum_y p(y\mid x)\log q(y\mid x).
$$

**Theorem 2.1 (Strict propriety of log loss).** For any predictive distribution $q(\cdot\mid x)$,

$$
R_x(q)
=H(p(\cdot\mid x))
+D_{\mathrm{KL}}(p(\cdot\mid x)\Vert q(\cdot\mid x)).
$$

It follows that $R_x(q)\ge H(p)$, with equality exactly when $q(\cdot\mid x)=p(\cdot\mid x)$.

**Proof.** If $p(y\mid x)>0$ and $q(y\mid x)=0$ for some outcome, both cross-entropy and KL are $+\infty$ and the identity holds. Otherwise, add and subtract $-p_y\log p_y$ over the terms with $p_y>0$ to obtain

$$
R_x(q)
=-\sum_yp_y\log p_y
+\sum_yp_y\log\frac{p_y}{q_y}.
$$

The first term is entropy and the second is KL. For finite distributions, KL is nonnegative and is zero exactly when $p=q$. See [Appendix A.12](APPENDIX_PROBABILITY.md) for the proof.

The theorem explains why log loss encourages reporting the data's conditional distribution. Keep four qualifications in view.

1. The conclusion is about $P_{\mathrm{train}}$, the distribution induced by training selection.
2. The conclusion concerns an expectation over the population of one-hot observations.
3. The model must be able to represent $p$ to attain $q=p$.
4. Optimization must reach the corresponding population optimum. Actual training generally approximates it.

## 2.4 A Restricted Model Family Yields a KL Projection

For parameter space $\mathcal T$, the representable conditional distributions form the set

$$
\mathcal Q=\{q_\theta:\theta\in\mathcal T\},
$$

When the population optimum exists, it satisfies

$$
q^*\in\arg\min_{q\in\mathcal Q}
\mathbb E_{X\sim P_X}
D_{\mathrm{KL}}\bigl(P(\cdot\mid X)\Vert q(\cdot\mid X)\bigr).
$$

The entropy term is independent of $q$. Minimizing cross-entropy therefore amounts to minimizing KL with weights from $P_X$. If no single $q\in\mathcal Q$ represents the entire conditional distribution $x\mapsto p(\cdot\mid x)$ almost everywhere under $P_X$, every attained optimum differs from the data distribution on some inputs.

Input frequency weights this projection. A KL improvement on common contexts can offset a loss on rare ones. A lower overall loss can coincide with unchanged or worse performance on a subgroup, fact type, or long context.

Here “projection” means KL minimization. The solution can be nonunique or unattained. For example, suppose that at a single input the true binary distribution puts all its mass on the first class, and the model predicts using finite logits $(z,0)$. As $z\to+\infty$, the loss approaches zero. It stays strictly positive for each finite $z$.

## 2.5 One-Hot Observations Can Come From a Diverse Population

At a training position only $Y=y$ is observed, and its label is usually one-hot. For logits $z$, the single-example cross-entropy derivative is

$$
\frac{\partial\ell}{\partial z_k}
=q_\theta(k\mid x)-\mathbf 1\{k=y\}.
$$

If logits are treated as independently adjustable coordinates, one negative-gradient update raises the observed token's score relative to the others. Actual training updates shared parameters. A single update can affect many positions, and gradients from different records jointly influence those parameters.

- One position records what was observed there.
- The example population determines how possible realizations are weighted.
- Shared parameters let some contexts borrow information from others.
- Capacity and optimization determine which subtle conditions the model can distinguish.

If a complete prefix never repeats, its direct frequency cannot estimate its conditional distribution. The model assigns nondegenerate probabilities largely by sharing structure across contexts.

## 2.6 Empirical Optimization with Shared Parameters

If each context $x$ had its own free probability parameters, the empirical conditional frequencies would minimize its empirical log loss. Modern language models share a weight across many contexts.

Reducing one example's loss can therefore change many other conditional distributions. Architecture and weight tying determine the functions the model can represent. Regularization changes their relative costs under the objective.

An overparameterized model can also have several parameter vectors realizing the same or nearly the same $q$. A well-determined predictive distribution can leave the parameter vector unidentified.

## 2.7 Teacher Forcing Changes the Training Input Distribution

During training, step $t$ is usually conditioned on the actual prefix in the data.

$$
q_\theta(x_t\mid x_{<t}).
$$

During free generation, step $t$ reads the model's generated prefix $\widehat X_{<t}$. Under sampling, that prefix is a random variable. If early outputs depart from familiar training paths, later steps can encounter rarely covered contexts. To locate a degradation, score both the data prefix and the generated prefix and find the first step where results diverge. Check whether truncation or retrieval errors also changed the prefix during the run.

## 2.8 Data Mixtures Enter Through the Expected Gradient

If source $s$ has population risk $R_s(\theta)$ and mixture weight $\lambda_s$, then

$$
R(\theta)=\sum_s\lambda_sR_s(\theta),
\qquad
\nabla R(\theta)=\sum_s\lambda_s\nabla R_s(\theta),
$$

Interchanging the gradient and expectation requires suitable differentiability and integrability. Raising $\lambda_s$ increases that source's weight in the expected gradient. The associated capability need not improve proportionally: source gradients can reinforce one another, conflict, or concentrate on regions the model already fits.

If training changes $\lambda_s(t)$ over time, the optimization path also depends on order. With the same final token proportions, different curricula and optimizer states can still yield different parameters.

## 2.9 Pretraining, SFT, and Preference Learning Fit Different Targets

Autoregressive pretraining mainly minimizes the NLL of corpus tokens. Supervised fine-tuning often puts an instruction and an ideal response into a template and computes loss only over the answer region.

$$
\mathcal L_{SFT}
=-\sum_{t\in\mathcal A}
\log q_\theta(y_t\mid x,y_{<t}).
$$

This changes the input condition, data population, and loss mask together. Preference optimization compares responses to the same prompt. One standard form of DPO is

$$
-\log\sigma\!\left(
\beta\left[
\log\frac{q_\theta(y^+\mid x)}{q_{\mathrm{ref}}(y^+\mid x)}
-
\log\frac{q_\theta(y^-\mid x)}{q_{\mathrm{ref}}(y^-\mid x)}
\right]
\right).
$$

Here $\sigma$ is the logistic function and $\beta>0$. The finite log ratios assume both policies give positive probability to both candidates. This objective redistributes sequence probability using a reference model and a preference-collection protocol. Both conditions matter when interpreting the fit.

Volume I covers the training engineering. The methods target different statistical objects, so interpreting post-training probabilities as unbiased estimates of the original web distribution would require separate justification.

## 2.10 Smoothing and Regularization Change the Objective or Solution Space

For label smoothing with $K$ classes and $0\le\varepsilon\le1$, the one-hot target becomes

$$
p^{(\varepsilon)}
=(1-\varepsilon)e_y+
\varepsilon\frac{\mathbf 1}{K}.
$$

Averaging targets within each context gives the optimal unconstrained prediction $(1-\varepsilon)p(\cdot\mid x)+\varepsilon\mathbf 1/K$. Smoothing changes the population target of prediction. Whether deployment calibration improves requires a separate measurement.

Weight decay acts on parameter updates. Dropout trains with random masks in the forward pass. Data augmentation changes the inputs or labels seen in training. To compare these methods, identify which component of the loss, data, or optimization process has changed.

## 2.11 Training Risk Leaves Off-Support Behavior Unidentified

Suppose training inputs lie in $S$. If models $q_1,q_2$ agree for all $x\in S$ and can differ arbitrarily for $x\notin S$, their training population risks are equal.

$$
R(q_1)=R(q_2).
$$

Likelihood on the training distribution cannot distinguish them. Off-support predictions depend on function classes, transfer from pretraining, regularization, and optimization choices.

Even infinitely many $P_{\mathrm{train}}$ samples and exact optimization would leave arbitrary out-of-distribution tasks without a guarantee. More data from the same distribution reduce estimation error while leaving missing support and misspecified objectives possible.

## 2.12 What an Improvement in Loss Establishes

Use the same validation set, normalization, tokenizer, visible prefixes, scoring positions, and weights. Under these conditions, lower NLL means a higher weighted mean log probability of the observed tokens. To test improvements in factual answering or tool use, define their outcomes and evaluation conditions separately. For a comparison of given candidates, first turn [token scores into sequence probabilities](ch03_logits_sequence_probability.md).
