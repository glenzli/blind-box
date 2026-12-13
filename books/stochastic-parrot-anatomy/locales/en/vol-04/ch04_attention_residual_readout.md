# Chapter 4. Attention, the Residual Stream, and the Logit Lens

An attention head assigns 80 percent of its weight to the first word. If that position's value is zero, its contribution to the write is still zero. The second word can dominate the write with just 20 percent of the weight. After looking at the heatmap, ask what each position sent and what downstream components read.

## 4.1 Three Different Research Questions

For head $h$ at target position $p$, ask three separate questions.

1. **Routing.** Which source positions $j$ get weight?
2. **Content.** What do the values at those positions carry?
3. **Effect.** How does the head result change target $S$, directly or indirectly?

Under the bias-free value projection convention of Chapter 1, the head write is as follows.

$$
o_p^h=\sum_j c_{p\leftarrow j}^{h},
\qquad
c_{p\leftarrow j}^{h}
=A_{p,j}^{h}W_O^hW_V^h r_j.
$$

$A_{p,j}^h$ concerns routing. $c_{p\leftarrow j}^h$ includes both routing and the linear value write. The full effect also passes through downstream nonlinearities.

## 4.2 Choosing Estimators for Attention Patterns

Common measures for studying an attention pattern include the following.

- The mass $\sum_{j\in J}A_{p,j}^h$ assigned to the target source set $J$.
- Pattern entropy $-\sum_jA_{p,j}^h\log A_{p,j}^h$, with $0\log0:=0$.
- The hit rate for the top-weighted source.
- Average weight conditional on relative position or syntactic relation.
- The difference between patterns on paired inputs.

Align averages by effective sequence length and mask. Correctly masked padding has zero mass, but including it in an average can still dilute weights on valid positions. BOS and separators can legitimately receive high weights, so summarize them separately from entity positions. Reporting distributions across examples shows differences an average heatmap can hide.

A high-weight source can have a small $W_Vr_j$ or write in a direction irrelevant to the target after $W_O$. A large value can matter even with a small weight.

## 4.3 The QK and OV Decomposition

For positions allowed by the attention mask, if no position-dependent transformation follows the query and key projections and biases are ignored, the pre-normalization score can be written as follows.

$$
s_{p,j}^h
=r_p^\top (W_Q^h)^\top W_K^h r_j/\sqrt{d_h}.
$$

With RoPE, if $q_p=R_pW_Q^hr_p$ and $k_j=R_jW_K^hr_j$, use the following expression.

$$
s_{p,j}^h
=r_p^\top(W_Q^h)^\top R_p^\top R_jW_K^hr_j/\sqrt{d_h}.
$$

Other relative position mechanisms can add a separate $b_{p,j}$ or change the kernel. The fixed matrix $(W_Q^h)^\top W_K^h$ therefore defines the full source-selection bilinear form only in the simplified model without positional transformations. $W_O^hW_V^h$ defines the linear map that reads and writes to the residual stream. The QK/OV decomposition helps pose the following questions.

- Which upstream feature does the query depend on?
- How does the key mark candidate positions?
- Does OV copy a token, suppress a candidate, or write relation information?
- Which downstream component reads the write?

The QK and OV weights and their singular vectors can suggest what a read-write path is capable of. To see whether it is used on natural text, measure activations on actual inputs.

## 4.4 Source Contributions and the Pitfalls of Norms

One option is to compute the norm of the source contribution.

$$
\|c_{p\leftarrow j}^h\|_2
$$

Another is to project it directly onto the target unembedding difference $u$ without normalization.

$$
\widetilde d_{p\leftarrow j}^h
=u^\top c_{p\leftarrow j}^h.
$$

If the final readout includes $\operatorname{Norm}_f$, first-order DLA at the current final residual $x_{L,p}$ is given by the following expression.

$$
d_{p\leftarrow j}^{h,(1)}
=u^\top J_{\operatorname{Norm}_f}(x_{L,p})
c_{p\leftarrow j}^h.
$$

When normalization is omitted, or its frozen linear part is absorbed into $u$, $\widetilde d$ gives the direct logit attribution. The norm measures the size of a write. The first-order attribution estimates its influence along the direct readout direction on the current logit gap. A large write can be suppressed later, and a write with a small direct projection can have a large indirect effect by altering downstream attention.

LayerNorm and RMSNorm couple residual coordinates. Normalizing the individual writes before summing them generally yields a different logit from summing and then normalizing. Report whether normalization is frozen, a local linear approximation is used, or the model is rerun.

## 4.5 Functional Labels Make Claims About Distributions

Labels such as previous-token, induction, name-mover, and delimiter heads summarize behavior. Testing such a label calls for the following checks.

- Measure patterns on new templates, new entities, and cases where the model fails.
- Check whether the value write is consistent with the claimed function.
- Predict the head's output or its effect on the target logit.
- Use matched heads, positions, and weight entropy as baselines.
- Use ablation or activation patching to test the effect on behavior.
- Test whether other tasks use the same head.

A head can have different functions on different inputs. Several heads can perform the same function or substitute for one another. Include an input condition when labeling a head, such as “copies a name at the answer position under $\mathcal D_{\mathrm{eval}}$.”

## 4.6 Attention Rollout and Flow

Let $A^\ell$ be the layer $\ell$ attention matrix averaged over heads, with the same sequence positions in each matrix. Rollout can use $\alpha\in[0,1]$ to mix it with the identity, as in the example below.

$$
\widetilde A^{\ell}=\alpha A^{\ell}+(1-\alpha)I,
\qquad
R^{L\leftarrow0}
=\widetilde A^{L-1}\cdots\widetilde A^0.
$$

Rollout multiplies the matrices across layers to accumulate path weights in the simplified graph. Abnar and Zuidema also propose attention flow, in which edge weights serve as capacities and maximum flow is computed between a higher-layer position and input positions. Both methods build the graph from the weights on the given input and leave out the following operations. [Abnar and Zuidema (2020)](https://aclanthology.org/2020.acl-main.385/)

- Value and output projections.
- Differences in sign and direction among heads.
- MLP paths.
- Normalization and gating.
- Changes in the attention weights after altering the input or intervening.

Rollout thus approximates flow through the structure. It can correlate with ablation or gradient measures. Decomposing the output into contributions that sum to it requires more than such correlations.

## 4.7 Residual Decomposition

Under the convention of no additional write-back bias, decompose the final residual as follows.

$$
x_L=x_0+
\sum_{\ell=0}^{L-1}
\sum_h o_{\ell}^{h}
+\sum_{\ell=0}^{L-1}m_{\ell}.
$$

If the implementation adds an attention output bias, count it as part of the corresponding layer's write. Whether module writes can be added directly depends on the residual update equations. Parallel pre-norm blocks can have an exact additive decomposition. In post-norm, normalization acts on the combined vector.

The decomposition identifies the summands in the final vector. Assigning causal credit requires additional evidence. If an early head only prepares a feature for a later MLP, its direct projection can be close to zero.

## 4.8 The Logit Lens

The logit lens passes an intermediate residual state directly through final normalization and unembedding.

$$
z_{\ell}^{lens}=W_U\operatorname{Norm}_f(x_\ell)+b_U.
$$

Applying the final readout to intermediate states shows how target token rank, the score gap, and the candidate distribution change across layers. Plot examples on which the original model succeeds and fails. An intermediate layer can contain relevant information in coordinates the final head cannot read.

## 4.9 The Tuned Lens and Readout Capacity

The classic tuned lens learns an affine translator $T_\ell(x)=A_\ell x+b_\ell$ for each layer, then applies the model's final normalization and vocabulary projection. Some variants also keep the last Transformer block. See [Belrose et al.](https://arxiv.org/abs/2303.08112)

$$
z_\ell^{tuned}=W_U\operatorname{Norm}_f(T_\ell(x_\ell))+b_U.
$$

A tuned lens can predict the final distribution more accurately by introducing an auxiliary model. Report the following details.

- Whether $T_\ell$ is affine, low-rank, or nonlinear.
- Training corpus, distillation objective, and regularization. If using KL, state its direction, for example $D_{\mathrm{KL}}(p_{\mathrm{final}}\Vert p_{\mathrm{tuned}})$ with the final distribution as reference.
- Improvement over identity, mean, and random translators.
- Held-out domains and token positions.
- Whether the translator only adjusts scales and rotations across layers or performs more complex computation.

Higher readout capacity makes it easier for an external model to extract information and weaker as evidence that the original model had explicitly formed the same prediction.

## 4.10 Nonuniqueness of Attention Readouts

With values fixed, several patterns $A'$ may satisfy the following equality.

$$
\sum_jA'_jv_j\approx\sum_jA_jv_j.
$$

If two positions have identical value vectors, moving some weight between them leaves their mixture unchanged. Recording the original attention weights is still informative. To find out which route the model relies on, choose a replacement under which the two candidate routes make observably different predictions.

To use $A'$ as an attention distribution, ensure nonnegative weights, unit row sums, and compliance with the mask. Replacing the distribution directly is a valid internal intervention. To treat it as a candidate for natural execution, check whether the target model's queries and keys can produce it on valid inputs.

## 4.11 From Observation to Causal Validation

Suppose the head sends the recipient's name to the answer position. After swapping names, its route should follow the new name and its write should favor the new candidate. Test both predictions on sentences held out from discovery. Then replace only the head's contribution to a specified downstream component. Compare the effect with matched heads and positions in the same layer and inspect other candidate scores as well. Editing the input and editing an internal key answer different questions. [Node and Path Interventions](ch07_interventions_patching.md)

## 4.12 Limits of Multimodal Readouts

Cross-attention weights can show alignment between text positions and visual tokens. A visual token can correspond to a patch, a region, or a compressed representation of multiple regions. Interpolating the heatmap to pixels makes it look smoother. The effect of a pixel-level intervention still needs its own test.

If you think the model answered based on an object, manipulate the relevant image region or patch a visual feature associated with the object and measure the change in the answer. Attention alignment alone establishes where the two co-occurred under the tested inputs.
