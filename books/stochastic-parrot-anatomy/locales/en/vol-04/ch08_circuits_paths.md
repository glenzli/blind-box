# Chapter 8. Circuits, Paths, and Attribution Graphs

To connect candidate attention heads into a circuit, determine which head writes the name, which sends it to the answer position, and which takes over when the main path is blocked. A circuit study uses a smaller computational subgraph to account for these roles, then checks whether it predicts the original model's response to new inputs and interventions.

## 8.1 Circuits Relative to a Task

Let the original computation graph be $G=(V,E)$ and the target behavior be $(\mathcal D_{\mathrm{eval}},S)$. Define the candidate circuit as follows.

$$
C=(V_C,E_C),\qquad C\subseteq G
$$

Include a rule $R$ for the rest of the graph, such as zeroing, mean replacement, resampling, freezing, or using a replacement model. A set of nodes defines an executable experiment only after $R$ is specified.

A study can produce graphs of several sizes. A smaller graph may be easier to read. A larger one may reproduce backup paths when the main path is disrupted. Report how faithfulness depends on graph size and which edges survive a change in threshold or baseline.

## 8.2 Keeping and Removing the Circuit

Let $S_M,S_C,S_{base}$ be the scores for the original model, the model with only the circuit kept, and the baseline model. Define normalized keep fidelity as follows.

$$
F_{keep}
=\frac{\mathbb E_{x\sim\mathcal D_{\mathrm{eval}}}
[S_C(x)-S_{base}(x)]}
{\mathbb E_{x\sim\mathcal D_{\mathrm{eval}}}
[S_M(x)-S_{base}(x)]},
$$

The ratio is stable only when the denominator is bounded away from zero and scores point in a consistent direction. Report the raw differences and the per-example distribution as well. The damage from removing the circuit is given by the following difference.

$$
F_{remove}
=\mathbb E_{x\sim\mathcal D_{\mathrm{eval}}}
[S_M(x)-S_{M\setminus C}(x)].
$$

A keep ratio near one and small output errors on individual examples support the sufficiency of $C$ under the rule used for the rest of the graph. Cancellation across examples can make the ratio close to one, and over-recovery can make it exceed one. A large removal effect shows that deleting $C$ in the specified way disrupts the target behavior. For example, if two independent paths can do the task, keeping just one can preserve the score, while removing it lets the other do the work. The timing of the backup path's contribution still requires a more specific test.

In their GPT-2 Small IOI study, Wang and colleagues used another test of completeness. Choose $K\subseteq C$ and compare scores after removing the same $K$ from the original model and from the candidate circuit. This can expose paths left out of the circuit that take over in the original model. Even when some sampled sets $K$ revealed little error, a search over combinations turned up substantial discrepancies. See [Wang et al. (2023), Section 4.1](https://arxiv.org/html/2211.00593#S4.SS1).

## 8.3 QK/OV Composition

An attention head's QK circuit determines selection, and OV determines the read and write. There are several forms of composition across layers.

- Q-composition. An earlier component writes in a direction used by a later query.
- K-composition. It writes to the marker used by a later key.
- V-composition. Its write is read by a later value projection.
- Residual/logit composition. Several modules add or cancel along a common output direction.

Matrix products identify potential paths. Activations and path interventions show which paths are active on particular inputs. A high composition score in the weights is a candidate for a behavioral circuit.

## 8.4 Induction Heads as a Worked Method

On `... A B ... A`, one form of induction decomposes into the following steps.

1. An upstream component writes information about the previous token into the current position.
2. At the current `A`, the induction head attends to earlier positions preceded by A.
3. The OV path copies information about `B` from the earlier pair.
4. The residual write raises the logit of `B`.

Olsson and colleagues decomposed this copying path in two-layer attention-only models and used ablation to test the relevant heads' contribution to in-context learning in the small attention-only models studied. In larger models, the evidence drew more on behavioral measurements and changes observed together during training. Keep those sources of evidence distinct when generalizing from repeated-pattern copying to in-context learning more broadly. [Olsson et al. (2022)](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)

When a similar algorithm appears across training runs or model sizes, attention heads can be matched by function even if their indices change.

## 8.5 Edge and Path Patching

To test a circuit edge, record exactly which input the sender writes to at the receiving component. Using the protocol of Chapter 7, compare the effects of single-edge, joint-edge, and whole-node replacements. If the individual edges matter but their combined effect is small, check whether they carry substitutable information to the same receiver. Report how the edge was isolated, the order of recomputation, and which runs supplied the other inputs. [The Path Intervention Protocol in Chapter 7](ch07_interventions_patching.md#78-path-patching-and-state-consistency)

## 8.6 Causal Scrubbing and High-Level Hypotheses

Given a high-level computation graph $H$ and a mapping from model nodes to its variables, causal scrubbing resamples variations in inputs that $H$ treats as irrelevant. If the target behavior survives scrubbing, the model's invariance to those changes is compatible with $H$.

For example, if the hypothesis retains only the roles of the named people and ignores the objects, sample inputs with the same roles and different objects. If behavior changes, first check alignment and whether the mixed activations are typical in natural execution. Then investigate what the hypothesis missed. If the behavior survives, compare with a hypothesis of similar complexity that assigns the roles incorrectly. Do the comparison on intervention pairs held out from alignment selection.

## 8.7 Automated Circuit Discovery

Replacing edges one at a time directly measures effects but requires many forward passes. AtP* uses gradients to narrow the candidates first. ACDC starts with the full graph and tests deleting edges in succession according to how well behavior is retained. Other approaches learn a sparse mask or work in an SAE or transcoder representation before building the graph. Saturation can affect gradient approximations, learned masks can be specific to search sentences, and edgewise search can miss joint effects. After choosing thresholds, compare candidate graphs on independent examples and actual interventions. [AtP*](https://arxiv.org/abs/2403.00745) · [ACDC](https://arxiv.org/abs/2304.14997)

## 8.8 Faithfulness, Completeness, and Minimality

Evaluate the same candidate circuit using the natural behavior error and intervention error from Chapter 0. Before computing intervention error, check how each abstract operation corresponds between the original and candidate graphs. If the candidate omits the target of an operation, record it as a coverage gap and report the proportion of such interventions. For operations defined on both graphs, report mean error and also break it down by intervention group, such as joint ablation and source replacement. [The Two Faithfulness Errors in Chapter 0](ch00_what_interpretability_studies.md#04-explanations-as-partial-models)

The distribution of marginal loss after deleting each edge gives one measure of minimality.

$$
m_e=L_{\mathrm{beh}}(C\setminus\{e\})-L_{\mathrm{beh}}(C).
$$

This measure tests the local effects of removing edges individually. If two candidate paths back one another up, removing either one alone may have little effect, while removing both disrupts the behavior. When deleting edges in succession, measure again on the modified graph and use joint interventions to check for conditional interactions the search missed.

## 8.9 Replacement Models and Error Nodes

A sparse replacement model can approximate the original MLP or residual. Write $y$ for the original module output and decompose the replacement and error as follows.

$$
\hat y=\sum_k f_kd_k,
\qquad
\varepsilon=y-\hat y.
$$

An attribution graph that omits $\varepsilon$ silently removes unexplained computation. Represent the reconstruction error as an explicit node and measure its effect on the target and on intervention responses.

Assess the replacement model along at least the following axes.

- Activation reconstruction.
- Added loss and argmax agreement with the original model.
- Preservation of the target behavior.
- Intervention responses in the original and replacement models.
- Positive and negative contributions from error nodes.

Two models that match in ordinary output can still disagree under interventions on their mechanisms.

## 8.10 Attribution Graphs

For a forward pass on a fixed prompt, take the input features, internal sparse features, attention interactions, and logits as nodes. Draw edges using local attribution and prune by effect on the target. What remains is a candidate account of information flow in that single run.

Start by finding out what the graph holds fixed. With frozen attention weights, changing a feature in the graph can leave the original routes in place even if the model would reroute in response. Check which modules were reconstructed, whether only first-order effects are included, where reconstruction errors are retained, and which effect ranks edges for pruning. A graph drawn for one target token explains the run associated with that score.

The Circuit Tracing methods report published in 2025 shows how to build local attribution graphs for a large model. The later QK analysis again works with replacement models and local graphs. Account for replacement error, input-dependent attention, and the graph's local scope when interpreting the results. [Circuit Tracing Methods Report (2025)](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) · [QK Analysis of Attention (2025)](https://transformer-circuits.pub/2025/attention-qk/index.html)

## 8.11 From Local to Global

A local graph holds many nonlinear states fixed, which tends to make it easier to obtain a sparse graph. A global circuit has to explain when features activate, how QK routing changes with the input, and when backup paths take over.

Combining local graphs requires more than taking a union. Define a conditional frequency of edge occurrence as follows.

$$
p_e(c)=\Pr_{x\sim\mathcal D_{\mathrm{eval}}}
[e\in C(x)\mid c(x)=c]
$$

Estimate the distribution of effects as well, then formulate a rule predicting which inputs activate the edge. If an edge changes sign with context, identify the conditions under which each sign appears. Averages can cancel this difference.

To extend local graphs to more inputs, test the conditional rules on new data and look for shared properties among the inputs on which predictions fail.

## 8.12 Thresholds, Search, and Uncertainty

Vary the sparsity threshold to obtain a path of circuits.

$$
(|E_C(\lambda)|,L_{beh}(C_\lambda),L_{int}(C_\lambda)).
$$

Reporting the whole curve shows whether the conclusion hinges on a particular threshold. Repeat the search with data bootstraps and changes to the patch baseline, attribution method, and random seed.

Edge stability can be measured by selection frequency. A high frequency establishes reproducibility under the sampled perturbations to the analysis. An infrequently selected edge can belong to one of several equivalent backup paths.

## 8.13 Circuit Nonuniqueness and Identifiability

Varying the node basis, the rule for the rest of the graph, or the error tolerance can give several candidate circuits. Even if $C_1,C_2$ satisfy the following conditions over the test distribution and intervention family,

$$
L_{\mathrm{beh}}(C_1)\approx L_{\mathrm{beh}}(C_2),
\qquad
L_{\mathrm{int}}(C_1)\approx L_{\mathrm{int}}(C_2),
$$

compare their predictions for each example and intervention. Two graphs can fail on different halves of the sample and have the same average loss even though their error sets are disjoint. If the graphs make different predictions, design a new counterfactual to test them. The graphs belong to the same observational equivalence class when they predict the same results over the defined observations and family of interventions. Report the following where applicable.

- Stable components shared across candidate graphs.
- Redundant components that can substitute for one another.
- Branches governed by input conditions.
- Unexplained computation still carried by error nodes.

A mechanistic conclusion can concern a class of circuits that make the same behavioral and intervention predictions.
