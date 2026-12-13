# Notation and Terminology

Use this glossary alongside Volume IV and when reading papers. Symbols refer to the experimental setup stated in the volume.

## General Notation

| Symbol | Meaning |
|---|---|
| $M_\theta$ | A model with weights frozen at $\theta$ |
| $\tau$ | Tokenization, serialization, chat template, and truncation rules |
| $\mathcal D_{\mathrm{eval}}$ | The input distribution to which an interpretability claim applies. It can differ from the training distribution or deployment traffic. |
| $S$ | A scalar behavior metric or internal target |
| $\mathcal U$ | Set of internal units open to observation or intervention |
| $\mathcal I$ | The permitted family of interventions |
| $x_{\ell,p}$ | Residual state at layer $\ell$ and position $p$ |
| $A_{p,j}^{h}$ | Weight attention head $h$ at target position $p$ assigns to source $j$ |
| $u_{a,b}$ | Direction projecting the residual onto the difference between the two vocabulary readout vectors for candidates $a,b$ |
| $F_M,F_E$ | Target outputs of the original model and the explanatory or replacement model |
| $I$ | An intervention with an explicit assignment rule |
| $\Delta_I$ | Change in the target under the specified intervention |

## Internal Objects

| Term | Meaning and scope in this volume |
|---|---|
| parameter / weight | A parameter saved after training and held fixed across inputs |
| activation | A tensor value produced by an input at a specified layer, position, and point in the forward pass |
| residual stream | The $d_{\mathrm{model}}$-dimensional state that Transformer sub-layers read and write |
| hook site | Point in the computation graph at which a tensor can be read or modified. Specify whether it precedes or follows normalization and addition. |
| attention pattern | Normalized weights assigned by a query to the source positions |
| head result | Vector written to the residual stream after mixing values and applying the output projection |
| QK / OV | QK computes query-key scores. OV maps the values read to a write in the residual stream. |
| neuron | Architectural coordinate in an MLP's intermediate layer. A concept can be distributed or have a different basis. |
| direction | A vector specifying a direction in representation space, together with a projection convention |
| subspace | Space spanned by a set of directions, allowing a change of basis within the space |
| feature | Unit of analysis specified through a neuron, direction, probe, SAE, or transcoder |
| latent | Hidden coordinate learned by an analysis method, such as a coordinate in an SAE's code |
| read/write | A downstream weight is sensitive to a direction, or an upstream module contributes activation along it, respectively. |
| Jacobian | Matrix of local derivatives of one internal variable with respect to another |

## Behavior and Attribution

| Term | Meaning and scope in this volume |
|---|---|
| logit gap | Difference between two candidate logits, often used as a continuous behavior metric |
| minimal pair | A pair of inputs designed to vary only the factor of interest. Check natural-language inputs for accompanying changes. |
| behavioral signature | A set of predictions about external behavior derived in advance from a mechanistic hypothesis |
| invariance / equivariance | The output remains unchanged under an input transformation, or transforms along with it under the specified representation, respectively. |
| saliency | A measure of a site's effect based on local sensitivity of a target to the input or activation |
| Gradient × Input | A local first-order approximation to contribution along a direction of scaling relative to zero |
| Integrated Gradients | Gradient attributions integrated along a straight line from a baseline to the input |
| attribution completeness | The attribution terms sum to the endpoint score difference. See Section 3.4 for the conditions under which path gradients have this property. |
| occlusion | A finite counterfactual that deletes, masks, or replaces an input unit |
| Shapley value | An axiomatic allocation of effects for a specified coalition value function. Identifying a unique physical cause takes additional evidence. |
| direct logit attribution | Attribution from a residual summand directly to a target logit gap. First-order attribution uses $u^\top J_{\operatorname{Norm}_f}(x_L)c$. For an additive decomposition with the observed normalization denominator, include the frozen linear transformation in the readout direction. |

## Readouts, Geometry, and Explanations

| Term | Meaning and scope in this volume |
|---|---|
| probe | An auxiliary readout that predicts a research label from frozen activations |
| decodability | Whether an attribute can be read out by a specified probe class on a specified test distribution |
| control task | A comparison task that randomizes labels under a specified rule to test whether the probe can exploit type memorization under the given data split |
| selectivity | In probe comparisons, the gap between scores on the real and control tasks. In causal projection, the extent to which nontarget attributes are preserved. |
| MDL probing | Use of online code length to operationalize the sample complexity of a readout |
| CKA / CCA | Measures of representational similarity with different invariances |
| probe equivalence | Several readout directions give nearly the same predictions on observational data and are thus hard to distinguish. |
| amnesic probing | Causal probing that projects out a probe subspace and measures behavior and remaining decodability |
| input-side semantics | The input conditions that activate a unit |
| output-side effect | What the unit writes downstream through its decoder or output weight |
| automated interpretation | Using another model to generate explanations of internal units and scoring them on independent examples |
| simulation score | How well a natural-language explanation predicts unit activations. Downstream mechanisms require separate evidence. |
| polysemantic | A unit responds to multiple patterns that are hard to unite under a single rule. |
| monosemanticity | How well a unit can be described by a relatively unified and predictive rule, a matter of degree |

## Interventions and Circuits

| Term | Meaning and scope in this volume |
|---|---|
| ablation | A specified intervention that deletes information from a component using zero, the mean, resampling, projection, or a similar operation |
| activation patching | Replacing an internal state in a base run with its value from a source run |
| causal tracing | Scanning for sites that recover a target behavior score under a specified perturbation and restoration protocol |
| path patching | An intervention using multiple runs that allows a sender's effect to flow only via specified receivers or paths |
| steering | Changing an activation along an internal direction or through a feature decoder |
| off-manifold | The intervened state deviates from the support of the natural activation distribution. Assess deviation with a distance appropriate to the setting. |
| necessity | How much removing a component under a specified ablation rule damages the target behavior |
| sufficiency | How well retaining only candidate components reproduces the original target behavior under a specified rule for the rest of the graph |
| causal abstraction | The low-level model's interchange interventions agree with a constrained high-level causal model. |
| identifiability | Given observations, a hypothesis class, and a family of interventions, whether mechanisms that predict the same observations are unique up to the stated equivalence |
| circuit | A computation subgraph defined relative to a behavior and a rule for treating the rest of the model graph |
| edge | A specified path carrying a node's contribution to a downstream node input |
| causal scrubbing | Resampling differences treated as irrelevant by a high-level hypothesis and checking whether behavior survives |
| replacement model | An auxiliary model approximating an activation or module output |
| attribution graph | A local graph organizing features, edges, error nodes, and logit effects relative to a fixed target |
| behavioral faithfulness | How well an explanatory model reproduces the original model's outputs under natural execution |
| intervention faithfulness | Whether explanatory and original models respond similarly to corresponding internal interventions |
| circuit completeness | Whether a candidate circuit covers the computation relevant to a target, measured under specified keep, remove, or error protocols |
| minimality | Deleting an element of a candidate circuit substantially reduces the declared measure of faithfulness. |

## Sparse Representations and Stability

| Term | Meaning and scope in this volume |
|---|---|
| superposition | Hypothesis that several sparse features can share limited representation dimensions through nonorthogonal directions |
| SAE | Model that learns a dictionary of activations under reconstruction and sparsity objectives, often with an overcomplete dictionary |
| encoder direction | Linear direction in which the encoder scores a latent before activation. Biases and gates also affect whether it fires. |
| decoder direction | Direction in the original space along which a latent contributes to reconstruction |
| scale degeneracy | Inverse rescaling of a latent and its decoder can preserve reconstruction while changing the sparsity penalty. |
| permutation symmetry | Reordering latents and permuting the decoder accordingly preserves reconstruction. |
| dead feature | Latent that almost never crosses its firing threshold on the target data |
| feature splitting | A broad pattern is shared among several conditional latents. |
| feature absorption | A general latent fails to fire on some positive examples, and a more specialized latent carries the signal associated with the relevant attribute on those examples. |
| reconstruction error | Difference between the original activation or module output and the sparse reconstruction |
| transcoder | Replacement model that uses sparse latents to predict a module's output from its input |
| cross-layer transcoder | Transcoder allowing early features to predict the outputs of several later modules directly |
| feature matching | Aligning features across runs by decoder directions, firing behavior, and intervention signatures |
| functional role | A component's role as specified by behavioral signatures, input conditions, output directions, and intervention effects |
| cross-seed stability | Reproducibility of functions or subspaces across seeds under the same training recipe |
| cross-scale stability | Reproducibility of mechanisms across model sizes after explicitly aligning roles |

## Reasoning Processes and Monitoring

| Term | Meaning and scope in this volume |
|---|---|
| chain of thought (CoT) | A sequence of stepwise reasoning tokens generated before the answer and usually available to later computation. A user-visible summary can be generated separately. |
| trace intervention | Measuring answer changes after truncating, replacing, or reordering process tokens |
| CoT causal sensitivity | Counterfactual dependence of the final answer on specified factors in a trace |
| factor disclosure | Whether the CoT acknowledges an external cue that actually affected behavior |
| process completeness | Whether the key steps needed to solve a task can be recovered from the trace or by the monitor |
| monitor | Auxiliary system that predicts a behavioral property from CoT, actions, outputs, or activations |
| monitorability | Detection performance as determined by the particular agent, monitor, observations, data, and target |
| internal monitor | A probe or classifier predicting risk, state, or future behavior from activations |
| obfuscation pressure | Prompt or training pressure to hide, compress, or rephrase a monitorable process |
| lead time | Time or steps between the monitor's reliable warning and the target behavior |

The same English word can have different definitions in different papers. In particular, give the paper's operational definitions of `completeness`, `faithfulness`, `feature`, and `causal` when citing it.
