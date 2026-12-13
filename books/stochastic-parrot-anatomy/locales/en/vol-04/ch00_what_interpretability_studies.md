# Chapter 0. What Does Interpretability Study?

“Xiaolin and A-Lan moved chairs together. A-Lan handed the folding chair to …” Suppose we require the model to choose one of the two names. It chooses Xiaolin. It may have identified the actor and recipient, or it may have avoided the most recently mentioned name. Change the sentence to “A-Lan waited for Xiaolin to free a hand, then handed the folding chair to …” and the second rule instead picks A-Lan. Start with an example that distinguishes the two accounts, then look at internal tensors.

## 0.1 Specify the Experiment Behind the Image

We can represent an experiment as follows.

$$
\mathfrak E=(M,\theta,\tau,\mathcal D_{\mathrm{eval}},S,\mathcal U,\mathcal I).
$$

- $M_\theta$ is the frozen model and checkpoint. Record the numerical precision and implementation version.
- $\tau$ specifies the tokenizer, chat template, and truncation rules. For generation or tool behavior, also specify the decoding and environment protocols.
- $\mathcal D_{\mathrm{eval}}$ is the input distribution to which the claim applies.
- $S$ is a scalar metric, such as the logit gap between two candidate tokens.
- $\mathcal U$ specifies the internal units and hook sites available for analysis.
- $\mathcal I$ specifies the permitted ablations, replacements, projections, or resampling operations.

In the name-selection example, if each candidate is a single token, compare the next-token logits. If a name spans several tokens, decide in advance which position or candidate sequence to compare. Changing the template can also invalidate an internal explanation that worked for the original.

## 0.2 Four Questions and the Evidence They Need

| Question | Typical method | Claim the evidence can support |
|---|---|---|
| On which inputs does the model make this choice? | Behavioral controls and stratified statistics | A pattern of behavior in the given sample |
| Where can the relevant information be read out? | Probes evaluated on independent test data and tests of automated explanations | A specified readout predicts an attribute, or a specified explanation predicts activations |
| What happens if we change this component? | Ablation, activation patching, and directional intervention | The effect of a specified operation on the target behavior |
| How do the components work together to perform the computation? | Circuits and causal abstraction | The proposed structure explains part of the computation over the target distribution and interventions tested |

For example, activations at layer twelve may let us predict whether the model is about to generate French. If projecting out a direction then reduces French generation, we have a result from an internal intervention. A mechanistic explanation also calls for tracing which components write to that direction, which downstream components read it, and whether these connections predict what happens on new examples.

## 0.3 Targets and Scope of Explanation

Choose the target to suit the question. To study competition between names, use a logit gap or the log likelihood of a candidate continuation. To study whether the whole assistant executes a tool, repeat the run and estimate the execution rate. An internal study might first predict an activation and then check whether it predicts later behavior.

A single prompt, a family of templates, an input distribution, and several independently trained models define different scopes of generalization. Replacing a few names in one template tests generalization within that template.

## 0.4 Explanations as Partial Models

In this section, $E$ is an explanation that makes predictions about the target. A behavioral rule can predict which name is chosen. A circuit can also predict what happens after removing an attention head.

If $F_M(x)$ and $F_E(x)$ are the target outputs of the original model and the explanatory model, respectively, define the behavioral error as follows.

$$
L_{\mathrm{beh}}(E;\mathcal D_{\mathrm{eval}})
=\mathbb E_{x\sim\mathcal D_{\mathrm{eval}}}
\bigl[d(F_E(x),F_M(x))\bigr].
$$

If the explanation also predicts what happens under intervention, measure its intervention error separately. Let $\Pi_{\mathcal I}(\cdot\mid x)$ specify how to sample an intervention given the input.

$$
L_{\mathrm{int}}(E;\mathcal D_{\mathrm{eval}},\Pi_{\mathcal I})
=\mathbb E_{\substack{x\sim\mathcal D_{\mathrm{eval}}\\
I\sim\Pi_{\mathcal I}(\cdot\mid x)}}
\bigl[d(F_E(I_E,x),F_M(I_M,x))\bigr].
$$

Here $d$ compares the same target in both models. $I_E$ and $I_M$ implement the same abstract operation in their respective models. Activation patching may require a source sentence matched to the current sentence, so the sampling rule may depend on $x$.

A replacement model can have low $L_{\mathrm{beh}}$ and high $L_{\mathrm{int}}$. It fits the input-output behavior while missing how the mechanism responds to intervention.

## 0.5 Faithfulness, Completeness, and Intelligibility

Faithfulness concerns what an explanation reproduces on the specified inputs and interventions. Completeness asks whether omitted components account for relevant effects. A small circuit can perform well under ordinary execution and still omit components that take over when a primary route is disrupted. Larger graphs contain more components to understand. Vary the size of the candidate graph and report faithfulness, completeness, and how easy the graph is to understand.

## 0.6 Identifiability: Can We Distinguish the Explanations?

Suppose two explanations $E_1,E_2$ give the same predictions for every input-intervention pair $(x,I)$ covered by the study protocol.

$$
F_{E_1}(I,x)=F_{E_2}(I,x),
$$

The two explanations are indistinguishable in this research setup. Evidence for a unique mechanism would require a comparison on which they can disagree.

Several constraints can prevent identification.

1. **Limited data.** The test never encounters inputs on which the hypotheses differ.
2. **Limited interventions.** The experiment ablates nodes but leaves paths and combinations untested.
3. **Parameter symmetries.** Permuting, rescaling, or changing the basis of hidden coordinates can preserve the function.
4. **Redundant mechanisms.** Multiple paths back one another up over the natural input distribution.
5. **Nonunique choices of analysis.** Different probes, SAEs, or pruning thresholds give different coordinates.
6. **An overly expressive alignment class.** With arbitrary alignment functions, almost any representation can be mapped to the target concept.

After specifying $\mathcal H$, the input distribution, and the family of interventions, identical predictions define equivalence classes. With a finite sample, report which hypotheses remain compatible with the data given the estimation error and a prespecified tolerance. The relation “differs by at most $\varepsilon$” need not be transitive, so it does not directly define equivalence classes. Restricting the alignment maps and using interventions for which alternatives predict different outcomes can narrow the set of remaining hypotheses.

## 0.7 Naming Internal Objects

Suppose a neuron activates in sentences containing the Chinese character 不 (“not”). It could be following the character, the meaning of negation, or a position in the sentence. Compare 没有打开 (“did not open,” which lacks the character) with the personal name 孔不平 (Kong Buping, which contains it). The examples can separate the predictions about the literal character and its meaning. To claim the unit affects how the model handles negation, specify which behavior you expect to change after altering its activation.

## 0.8 Causal Effects and Naturally Occurring States

Fix the input, model, and execution configuration. Replace internal state $a$ with $a'$ and recompute downstream operations in the original computation graph. The measured difference in $S$ is the causal effect of that replacement. To trace the path through which a naturally occurring input change exerts an effect, also specify how inputs are paired, whether the replacement value can naturally co-occur with the remaining states, and whether other paths were changed. To argue that a concept has only this representation, look for a test that distinguishes the candidate representations.

## 0.9 Recording an Experiment

Use this table to record the question, operation, and basis for judging a result.

| Field | What to record |
|---|---|
| Hypotheses | Two accounts that make different predictions |
| Internal object | Layer, position, tensor shape, and where the hook sits relative to the surrounding operations |
| Operation | The rule for observing, training, differentiating, or assigning values |
| Estimand | The target population quantity, for example $\mathbb E_{x\sim\mathcal D_{\mathrm{eval}}}[\Delta S(x)]$ |
| Estimator | How it is computed from the sample and how uncertainty is reported |
| Controls | Random baselines, alternative explanations, and side effects |
| Scope | Which inputs and interventions the observations cover and when the explanation fails |

The estimand is the population quantity of interest. The estimator is the rule for computing an estimate from a finite sample. Include the estimand and the method for aggregating examples alongside a heatmap so readers can compare or reproduce the results.

If you think an attention head sends the recipient's name to the answer position, record where it reads and where it writes. How should its routing change when the name changes? If you replace only its write to a particular downstream head, which candidate score should change? Use gradients and weights to find candidates, then test the predictions on sentences held out from the search. Keep cases where the predictions fail. [Statistical Controls in Chapter 12](ch12_evaluation_case_studies_open_problems.md#126-statistical-controls-and-search-bias)
