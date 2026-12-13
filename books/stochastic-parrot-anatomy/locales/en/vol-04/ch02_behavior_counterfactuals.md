# Chapter 2. Behavior and Counterfactuals: Establish What the Model Did First

To test whether the model uses syntax to pick the recipient, swap the names or change only which name appeared last. If the two changes have different effects on the scores, any internal explanation must account for the difference.

## 2.1 A Frozen System and a Scalar Behavior Metric

Let $G$ denote the system including serialization, the model's forward pass, and the decoder. For input $x$, define the target scalar as follows.

$$
S(x,\omega)=s(G(x;\omega)),
$$

Here $\omega$ includes sampling randomness, tool returns, or other external state. To study model logits, stop before sampling so $\omega$ drops out. To study the final behavior of an agent, include external state in the design.

For a stochastic system, also specify the conditional law of the environment.

$$
\omega\mid X=x\sim P_\Omega(\cdot\mid x),
\qquad
\bar S(x)
:=\mathbb E_{\omega\sim P_\Omega(\cdot\mid x)}
[S(x,\omega)].
$$

If all external conditions are fixed, $P_\Omega(\cdot\mid x)$ can be a point mass. Even if the conditions vary, $\bar S(x)$ equals the deterministic score if the target is entirely unaffected by them. When studying sampling or a tool policy, the distribution of external conditions enters the estimand and should be specified alongside the input distribution.

Some common low-noise metrics are as follows.

$$
S_{a,b}(x)=z_a(x)-z_b(x),
$$

$$
S_y(x)=\sum_{t=1}^{|y|}
\log p(y_t\mid x,y_{<t}),
$$

A format constraint can also have a continuous score. Compute the sequence score $S_y$ using fixed candidate prefixes and specify whether $p$ is the model distribution or the renormalized decoding distribution. To measure the probability of generating exactly $y$ and stopping, also include the termination condition. A binary success indicator from a single sample discards information about the margin.

## 2.2 The Target Population Quantity

A behavioral claim should correspond to a population quantity under $\mathcal D_{\mathrm{eval}}$, for example the following mean.

$$
\mu=\mathbb E_{x\sim\mathcal D_{\mathrm{eval}}}[\bar S(x)]
$$

Another option is a conditional difference.

$$
\Delta=\mathbb E[\bar S(X)\mid C=1]
-\mathbb E[\bar S(X)\mid C=0].
$$

The finite-sample mean estimates a population quantity. If templates, entities, and languages form a hierarchy, sample at the appropriate levels or report effects by stratum. A thousand entities in one template do not constitute a thousand independent observations of a mechanism.

## 2.3 Minimal Pairs and Paired Effects

A minimal pair is designed to change only the factor of interest.

$$
(x_i^+,x_i^-),\qquad
\delta_i=\bar S(x_i^+)-\bar S(x_i^-).
$$

For a deterministic system, compute each paired difference directly. For a stochastic system, repeat the run under the specified environment law on each side and use the mean to estimate $\bar S$. Even when both sides use matched simulation conditions or a shared source of randomness, each pair is one paired unit. In the equation below, $\widehat\delta_i$ is the measured paired difference.

$$
\widehat\Delta=\frac1n\sum_{i=1}^n\widehat\delta_i,
\qquad
\widehat{\operatorname{SE}}(\widehat\Delta)
=\frac{\operatorname{sd}(\widehat\delta_1,\ldots,\widehat\delta_n)}{\sqrt n},
$$

The standard error in the formula requires at least two differences from the same sampling protocol, with pairs that can be treated as independent and differences of finite variance. If examples share templates, documents, or entities, use group resampling or a mixed-effects model at the actual sampling level. For handpicked demonstrations, report the differences and their sample mean. Generalizing to natural inputs requires defining a sampling population and collecting a separate sample.

Replacing one word can change token count, frequency, tone, and position. Design the pair to match as many causally relevant factors as possible while changing the target factor, even when that means making more than a minimal string edit.

## 2.4 Validity of Counterfactuals

Let $C$ be the target attribute and $Z$ the observed variables. We want to compare the following scores.

$$
S\bigl(x(C\leftarrow1,Z)\bigr)
-S\bigl(x(C\leftarrow0,Z)\bigr).
$$

In natural language, $C$ and $Z$ are often hard to vary independently. Changing “doctor” to “nurse” changes token identity, frequency, and social meaning. Several strategies help.

- Use multiple entities and templates, and make substitutions in both directions.
- Match token length, frequency, and position.
- Check meaning and grammar by hand.
- State which accompanying changes cannot be controlled.
- Repeat the experiment using a different way of constructing examples.

A readable counterfactual may still be unlike what the model encountered in training. Check perplexity, consult the base model's judgment, or have people rate naturalness. These are indirect ways of assessing the match.

## 2.5 Positive Examples, Negative Examples, and Challenge Sets

For the name task, keep both examples that fit the prediction and examples that do not. Then form two tests. Rephrasing the sentence while keeping the recipient should preserve the name preference. Changing the recipient in a closely matched sentence should shift the preference. Hold out new templates, entities, or languages for the final comparison and check whether each prediction holds. Keep the problems the original model got wrong, or the collected features will describe only the cases that succeeded.

## 2.6 Invariance and Equivariance

If a transformation $g$ should preserve the answer, test for invariance.

$$
F(gx)\approx F(x).
$$

If the output should change according to $\rho(g)$, test for equivariance.

$$
F(gx)\approx\rho(g)F(x).
$$

For example, permuting multiple-choice labels should preserve the content the model chooses and permute its label. Report exact match together with the error between candidate logits aligned under $\rho(g)$.

A failure of invariance can expose a shortcut. Locating it in the model requires further evidence. A test of invariance may also pass because several errors cancel.

## 2.7 Factorial Design and Interactions

If the behavior may depend on both semantics $A$ and format $B$, use a $2\times2$ factorial design. The interaction is as follows.

$$
\Delta_{AB}
=S_{11}-S_{10}-S_{01}+S_{00}.
$$

$\Delta_{AB}\ne0$ means the effects cannot be described by additive main effects. For higher-order designs, account for the rapid increase in sample size and define the primary comparisons before seeing the outcomes.

An internal circuit may be active only for certain combinations of factors. Averaging away the interaction can produce an “average mechanism” that occurs in none of the individual cases.

## 2.8 Behavioral Signatures

Derive a behavioral signature from a mechanistic hypothesis before looking at the internal graph and choosing examples. For example, the claim that an induction mechanism supports the continuation of repeated patterns predicts the following.

1. After `A B ... A`, the logit for `B` rises.
2. Breaking the first `A B` pair weakens the effect.
3. Moving the second `A` changes the effect systematically.
4. The effect disappears when there is too little context.
5. The effect varies with token frequency and spacing in ways that can be estimated.

Hold out these behavioral predictions to test the internal explanation. A circuit that accounts for its discovery examples but fails to predict behavior on new inputs is supported only on the original examples.

## 2.9 Prompts, Decoding, and Randomness

The system prompt, few-shot examples, reasoning budget, temperature, top-$p$, and stop rules are all experimental factors. Choose metrics at two levels.

- **Model level.** Logits, hidden states, or teacher-forced likelihood under a fixed prefix.
- **System level.** The distribution of final behavior over repeated runs under a fixed sampling protocol.

For a stochastic output, estimate the following probability.

$$
\pi(x)=\Pr_{\omega}[Y(x,\omega)=1]
$$

Take repeated independent samples and report intervals. With two prompts and one draw from each, the contrast will typically be too noisy to attribute to an internal mechanism.

## 2.10 Controls for Automatically Generated Tests

If you use a model to write comparison sentences, first check for repeated templates and answer leakage. Then compare with baselines that use only surface information such as position and word length. Audit a stratified sample of the generated data, set aside another group of examples made by people or rules, and record the generation prompts and filtering. If a model scores the answers, also test changes in order and whether answer provenance is shown to diagnose bias in the grader.

## 2.11 Non-Identifiability from Black-Box Behavior

Suppose two internal mechanisms $H_1,H_2$ satisfy the following condition on the support of the test distribution.

$$
F_{H_1}(x)=F_{H_2}(x),
\qquad x\in\operatorname{supp}(\mathcal D_{\mathrm{eval}}),
$$

If $F_H(x)$ denotes the full observable output or output distribution under the protocol, purely behavioral data cannot tell the mechanisms apart. If $F_H$ is a single score, then it is that score that cannot distinguish them. Keeping the raw output or measuring another behavior may reveal differences hidden by the score.

Behavioral experiments support the following parts of a mechanistic investigation.

1. Rule out hypotheses that conflict with the observed behavior.
2. Generate inputs on which the remaining hypotheses disagree.
3. Define an unambiguous outcome variable for internal interventions.
4. Test whether internal hypotheses predict behavior on examples held out from discovery.
