# Chapter 6. Neurons, Features, and Automated Explanations

A unit responds strongly to “2026-07-19.” Does it still activate if the same string appears as a file number? What if the input says “July nineteenth”? These comparisons help determine whether the “date unit” follows the meaning, the character format, or a cue the two share.

## 6.1 Define the Unit and the Sampling Population

For unit $u$, input $x$, and position $p$, record the following.

$$
a_u(x,p).
$$

$u$ can be an MLP neuron, a residual direction, a projection of a head result, or an SAE latent. For each, specify normalization, sign, position selection, and whether several tokens are aggregated.

Draw a sample from a specified corpus distribution $D_A$. Inspect examples with the highest positive values, the lowest values, and values near zero. Record quantiles and firing frequency. Group repeated passages from the same document. To study the activations' effect on a task, keep examples on which the model succeeds and fails. Taking only the top $k$ by activation shows the tail of the distribution.

## 6.2 Selection Bias in Top Examples

Suppose a unit responds to both a common pattern $A$ and a rarer pattern $B$ with larger amplitudes. The top $k$ might be almost entirely $B$, while a random sample of positive activations is mostly $A$. An explanation needs to separate the following.

- **Trigger coverage.** Which input conditions activate the unit?
- **Activation magnitude.** How strongly does it activate under each condition?
- **Population prevalence.** How common is each condition in the corpus?
- **Behavioral effect.** What does the activation do to the target?

A screenshot of ranked activations gives only part of this evidence.

## 6.3 Labels as Falsifiable Predictions

Before calling $u$ a “date unit,” turn the name into predictions about unseen examples. Will it respond to new date formats? Will it remain relatively quiet for file numbers with the same length and position? Record each group's expected ranking and any known exceptions. If you also claim the unit changes answers about dates, specify in advance how inserting or removing the activation should change candidate scores.

## 6.4 Polysemanticity and Distributed Representations

A neuron can activate on several patterns that are hard to unify. Possible reasons include superposition, contextual gating, omitted clusters of examples, or a human label at the wrong level of detail. You can cluster examples with high activation, though the cluster count and embedding model affect the results.

Conversely, an attribute may be distributed along a direction.

$$
v=\sum_i\alpha_i e_i
$$

It may also be distributed in a subspace without a selective individual neuron. Failing to find an effect from ablating one neuron leaves open whether the information is present elsewhere. Being able to name a neuron leaves open whether that coordinate is the most natural basis for the feature.

## 6.5 Input-Side and Output-Side Semantics

For MLP neuron $i$, ask two questions.

- Input side. When does $u_i=\phi(w_{in,i}^\top h+b_i)$ increase?
- Output side. What does $u_iw_{out,i}$ write to the residual stream?

For direction $q$ in the same residual space, the direct projection of the write is as follows.

$$
e_i^{direct}=u_iq^\top w_{out,i}.
$$

A unit can activate when $A$ occurs and write in a direction that lowers the score of some output class. To measure actual suppression, recompute the downstream computation or intervene. Likewise, for an SAE feature, separately study what excites the encoder and what the decoder writes.

## 6.6 Separate Discovery and Validation for Automated Explanations

Give the explainer some examples with high, intermediate, and low activation and ask for competing accounts. Look for counterexamples on which those accounts make different predictions. Revise the explanation during validation, then lock it down for a single pass on the unseen test set. If generation and grading share a model and template, use a second grader or manual review to see whether the same bias inflates both the explanations and their scores.

## 6.7 Estimators for Automated Explanations

Let explanation $E$ predict $\hat a_E(x,p)$ for an example. Possible measures include the following.

- Spearman rank correlation.
- AUROC or AUPRC for activation quantiles.
- Calibration error.
- Top-$k$ precision and recall estimated from random samples.
- Paired effects on synthetic positive and negative examples.
- Worst-group performance on counterexamples.

A simulation score depends on the activation threshold, class proportions, and grader error. Compare automated explanations with rules based only on token identity, frequency, position, or character format, or with a nearest-neighbor retrieval baseline.

This round tests whether the explanation predicts activations. Use the independent test in Section 6.10 to estimate how writes affect model behavior.

## 6.8 Counterexample Search and Competing Explanations

A unit's highest-activation examples all contain Python code. Compare an unindented line of Python with indented code in another language, matching token counts and measurement positions where possible. A “Python unit” should respond more strongly to the former. An “indentation unit” should respond more strongly to the latter. Add indented Python and unindented code in another language to complete the four combinations. If indentation changes activation in only one language, consider an interaction between the two cues. You can also vary the colon, line break, or document style separately to see whether they produce the same pattern.

For each pair of hypotheses, construct examples on which they make opposite predictions. If $X$ comes from a prespecified comparison distribution and both directions of disagreement have positive probability, measure the following difference.

$$
\Delta_{E_i,E_j}
=\mathbb E[a_u(X)\mid E_i\text{ predicts high},E_j\text{ predicts low}]
-\mathbb E[a_u(X)\mid E_i\text{ predicts low},E_j\text{ predicts high}].
$$

If samples with conflicting predictions cannot be matched for length, position, or other variables, those variables can contribute to the difference. If you find no separating examples, the current design leaves the two labels indistinguishable. If several constructions produce the same ranking, check whether it holds on natural examples.

## 6.9 Concept Activation Vectors

TCAV-style methods learn $v_C$ from human-defined concept examples and controls, orienting the direction toward the concept. The original method takes the directional derivative of the target class logit along $v_C$ on examples of that class and reports the fraction of derivatives that are positive. Let $S$ denote the logit and $\mathcal D_{\mathrm{eval}}$ the target class distribution.

$$
\operatorname{TCAV}_{C}
=\Pr_{x\sim\mathcal D_{\mathrm{eval}}}
[\nabla_hS(x)^\top v_C>0].
$$

This brings concept supervision into internal analysis. Controls include several random comparison sets, independent concept data, a correction for layer selection, and joint analysis of related concepts.

TCAV measures sensitivity along a concept direction. Derivatives can be positive in several directions on the same example, so the corresponding proportions can overlap. To see what changing those directions does, perform the relevant interventions. [Kim et al. (2018)](https://proceedings.mlr.press/v80/kim18d.html)

## 6.10 From a Semantic Account to Functional Validation

To argue that $u$ participates in behavior $B$, test whether its activation on natural inputs predicts the target score. Then trace what triggers it and what reads its write. When you ablate or scale it, compare with other matched units and record changes to language quality and other behaviors. If the effect appears only after a substantial extra activation, report it as a control result at that dose. Claims about ordinary forward passes still need to be tested on new sentence forms and relevant model versions.

## 6.11 Suppression, Negative Values, and Inactivity

Research often emphasizes high positive activations, though suppression matters too. A linear direction can have positive and negative projections. A ReLU or TopK SAE latent can have a nonnegative coefficient and a decoder vector that lowers the target logit.

“Inactive” can mean below threshold, truncated by TopK, a negative preactivation, or a decrease from baseline. Report the firing threshold and censoring rule before interpreting an algorithmic zero as absence of the concept.

## 6.12 Coverage and Scaling

Report four counts together when measuring the coverage of automated explanations.

- All units analyzed.
- Units with enough firing examples.
- Units whose explanations pass the prediction threshold.
- Units that also pass a functional intervention test.

Showing only the best features overstates progress. Publish the distribution of scores, types of failure, and resource costs. From [neuron descriptions and simulation by Bills et al. (2023)](https://openai.com/index/language-models-can-explain-neurons-in-language-models/) to [agent-based search over competing hypotheses by Marin-Llobet and Ferrando (2026)](https://arxiv.org/abs/2605.01555), automated explanation shows that discovery and iterative counterexample search can scale. The share of large-model computation that natural language can explain remains open.
