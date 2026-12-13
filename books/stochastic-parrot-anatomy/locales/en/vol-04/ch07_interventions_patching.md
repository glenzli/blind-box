# Chapter 7. Ablation, Patching, and Causal Tracing

You can zero the write of an attention head or replace it with its write on another sentence. The first experiment asks what happens when the write disappears. The second asks what happens when the head sends different content. We can expect different results because the two experiments change different conditions.

## 7.1 The Forward Graph as a Deterministic Structural Model

For a fixed model configuration and input, with forward-pass randomness controlled, write the internal nodes in topological order.

$$
U_k=f_k(\operatorname{pa}(U_k);\theta),
$$

The target is $S=g(U_1,\ldots,U_K)$. Applying the following intervention to node $U_j$

$$
\operatorname{do}(U_j\leftarrow u)
$$

replaces its structural equation with the fixed value $u$ and recomputes the downstream nodes under the original model.

In a model's internal graph, the edges are available to the researcher, unlike in a typical observational study. The researcher still decides what counts as a node and what value to assign to it. Taking $U_j$ to be a residual vector, a single head result, a projection, or an SAE latent defines different interventions.

## 7.2 Effects on One Example and on a Distribution

For input $x$, the individual effect of a node intervention is as follows.

$$
\Delta_I(x)=S(M_{I}(x))-S(M(x)).
$$

If the intervention resamples from a control group, first average this difference under the declared conditional sampling rule or take an expectation over the joint distribution of inputs and sources. For a fixed intervention, the distribution-level average effect is as follows.

$$
\tau_I(\mathcal D_{\mathrm{eval}})
=\mathbb E_{x\sim\mathcal D_{\mathrm{eval}}}[\Delta_I(x)].
$$

Report means, quantiles, rates of agreement in sign, and cluster bootstrap intervals. A mean near zero can conceal positive and negative effects that cancel. Showing just the examples with the largest recovery introduces substantial selection bias.

Even with a deterministic model, the study covers a finite sample from $\mathcal D_{\mathrm{eval}}$. Generalizing to other examples still requires accounting for sampling uncertainty.

## 7.3 Ablation and the Meaning of Its Baseline

Common ablations include the following.

- Zero ablation with $u\leftarrow0$.
- Mean ablation with $u\leftarrow\mathbb E_{x\sim\mathcal D_{\mathrm{eval}}}[U(x)]$.
- Resampling with $u\leftarrow U(x')$, where $x'$ comes from a matched control.
- Shuffling within a batch or group.
- Projecting out the subspace contribution $P_Vu$.
- Edge ablation, which blocks only the contribution from the sender to the receiver.

Setting the write to zero at the residual addition removes a summand. Mean ablation keeps the average write, even if that exact value never appears under natural execution. Resampling from another sentence gives a real activation that can also carry other properties of that sentence. Choose according to whether you want to remove the entire write or a particular piece of information it carries.

## 7.4 Clean/Corrupt Activation Patching

Construct a clean input $x_c$ and a corrupt input $x_r$ such that the target score satisfies $S_c>S_r$. Cache the clean value $u_c$ at site $u$ and use it in the corrupt run as follows.

$$
u_r\leftarrow u_c.
$$

The raw recovery is the following difference.

$$
\Delta^{patch}_u
=S(M(x_r;\operatorname{do}(u\leftarrow u_c)))-S_r.
$$

A common normalized recovery ratio is as follows.

$$
R_u=\frac{S_{patched}-S_r}{S_c-S_r}
$$

If the original gaps of two pairs are $1$ and $0.01$, recovering $0.02$ produces ratios of $2\%$ and $200\%$, respectively. Report the raw scores, unnormalized effects, and distribution of the denominator. If filtering out sentences with $S_c\le S_r$, report what fraction was removed and limit the conclusion to the remaining examples. Averaging per-pair ratios and dividing two averages assign different weights to the pairs.

## 7.5 The Corruption Is Half the Experiment

If the comparison sentence changes the subject, length, and answer position, score recovery alone cannot tell you which change was repaired. Try both directions of replacement between two equal-length sentences with different correct answers that the original model gets right. Compare with a control changing only the surface form. If predictions for many unrelated words also deteriorate after the corruption, check first whether the comparison input was disrupted too much.

## 7.6 Operational Definitions of Necessity and Sufficiency

For candidate component set $C$, let $M_{\setminus C}$ be the model with $C$ removed according to the specified rule, $M_C$ the model with the other intervenable components replaced under the same baseline, and $M_{base}$ the reference model with all intervenable components treated under that rule. Define the following quantities.

$$
N_C=\mathbb E_{x\sim\mathcal D_{\mathrm{eval}}}
[S(M(x))-S(M_{\setminus C}(x))],
$$

$$
Q_C=\mathbb E_{x\sim\mathcal D_{\mathrm{eval}}}
[S(M_C(x))-S(M_{base}(x))].
$$

$N_C$ quantifies behavioral loss under the specified ablation. $Q_C$ quantifies recovery from the baseline. To claim $C$ suffices to reproduce the behavior under this setup, compare $M_C$ with the full model, including tails of the error distribution. Backup paths can preserve performance after removing a single component. If adding a direction produces a control effect, check separately whether the direction participates during ordinary execution.

Necessity and sufficiency are relations involving $(C,\mathcal D_{\mathrm{eval}},S,I)$.

## 7.7 Total, Direct, and Path-Specific Effects

Ordinary node patching lets a replacement propagate along all downstream paths and measures the total intervention effect. If the change at sender $A$ is allowed to affect the output only through receiver $B$, the experiment studies a path-specific effect.

With the same baseline and assignment rule, compare a joint intervention with the two individual ones. The difference is as follows.

$$
\Delta(A\cup B)-\Delta(A)-\Delta(B)
$$

A substantial departure from zero indicates a nonadditive interaction under this protocol. LayerNorm, softmax, and gates can all produce such dependencies. Direct and indirect effects need a precise definition in terms of blocked edges and the caching protocol.

## 7.8 Path Patching and State Consistency

A common path-patching procedure has the following steps.

1. Cache the sender in the clean and corrupt runs.
2. Create an intermediate run with the clean sender value.
3. Carry only the induced change at the designated receiver's input into the final run.
4. Keep the other sender-to-receiver edges at their corrupt-run values.
5. Compare the target score.

Implementations hold different receiver inputs fixed, may recompute attention weights, and can include the residual identity path. Report those choices in a computation graph or pseudocode.

Combining nodes from different runs can yield a state that no natural input would produce. The path-specific result establishes a transmission effect in that artificial combination. Identifying an effect along a naturally occurring path requires further evidence.

## 7.9 Causal Tracing

Causal tracing restores clean activations one layer and position at a time and plots recovery of the target score in a heatmap. For factual recall or entity information, recovery sites can be a starting point for tracing a candidate path.

A peak supports recovery at that site under the given corruption. Several further claims would require independent tests.

- The fact is stored permanently or uniquely in that layer.
- The layer performs factual retrieval on its own.
- Other prompts, relations, or languages use the same path.
- Editing the layer's parameters has only local effects.

Scanning layers and positions compares many candidates. Retest the peaks on an independent set of pairs.

## 7.10 Activation Steering and Dose Response

Modify the state along direction $v$.

$$
h'=h+\alpha v
$$

Then estimate the dose-response curve.

$$
g(\alpha)=\mathbb E_{x\sim\mathcal D_{\mathrm{eval}}}
[S(M_{\alpha v}(x))].
$$

Plot both positive and negative doses. When comparing vectors, match the actual displacement $\|\alpha v\|$ to random controls in the same layer and position. To report its size relative to a nonzero original state, use $\|\alpha v\|/\|h\|$. If the score rises only at high doses while language quality or other tasks deteriorate, report those outcomes together. To study the direction's role during an ordinary forward pass, use its natural activations and downstream readout to inform a further ablation.

## 7.11 Defining and Diagnosing Off-Manifold States

Let $X\sim\mathcal D_{\mathrm{eval}}$ and denote the support of the site's natural activation distribution as follows.

$$
\mathcal M_{\mathrm{eval}}
=\operatorname{supp}\bigl(\operatorname{Law}(u(X))\bigr).
$$

An arbitrary intervention value $u'$ can lie far from $\mathcal M_{\mathrm{eval}}$. For high-dimensional data there is no uniformly reliable distance. Common diagnostics include the following.

- Mahalanobis or nearest-neighbor distance to nearby natural activations.
- Shifts in norms, means, and covariance.
- Downstream next-token loss or a proxy for hidden-state density.
- Widespread changes in nontarget logits.
- Agreement across several in-distribution resampling schemes.

An SAE reconstruction or a generative projection gives another model's approximation to the manifold. Its suitability still needs to be assessed.

Marginals can miss a problem. Suppose two sites always switch on or off together on natural examples. A value from an on-state at one site and an off-state at the other can come from two real runs without ever co-occurring. Match source examples, inspect the joint state with unchanged sites, use small interventions, and repeat under several replacement rules to see how sensitive the conclusion is to such departures.

## 7.12 Causal Abstraction and Interchange Interventions

Let $U(x)$ be a candidate site in the low-level model and $Z_H(x_H)$ a variable that the high-level hypothesis $H$ computes naturally from input $x_H$. Align the inputs with $\alpha_X$ and map low-level outputs to the high-level output space with $\alpha_O$. An interchange intervention runs the source at each level, obtaining $U(x_s)$ at the low level and $Z_H(\alpha_X(x_s))$ at the high level. Patch each source value into its own base run. If you also train an internal alignment readout $\alpha_U$, independently check whether $\alpha_U(U(x_s))$ matches the high-level variable. Defining the high-level reference with the fitted readout weakens the test when that check is missing.

Choose a comparison function $d_O$ for high-level outputs and fix a tolerance $\epsilon\ge0$. The agreement criterion for one pair is as follows.

$$
d_O\!\left(
\alpha_O\bigl(M_{U\leftarrow U(x_s)}(x_b)\bigr),
H_{Z\leftarrow Z_H(\alpha_X(x_s))}
\bigl(\alpha_X(x_b)\bigr)
\right)
\le \epsilon.
$$

Let $(X_b,X_s)\sim\Pi_{\mathrm{pair}}$ be the prespecified distribution of base-source pairs and define the following measure.

$$
\operatorname{IIA}_\epsilon
=P_{(X_b,X_s)\sim\Pi_{\mathrm{pair}}}
\left[
d_O\!\left(
\alpha_O(M_{U\leftarrow U(X_s)}(X_b)),
H_{Z\leftarrow Z_H(\alpha_X(X_s))}(\alpha_X(X_b))
\right)\le\epsilon
\right].
$$

A high $\operatorname{IIA}_\epsilon$ means the two models' intervention responses agree under this pairing distribution, alignment, and tolerance. Separately report results on pairs where the high-level variable changes, agreement under natural execution, and baselines with a constant output or an incorrect high-level graph. For discrete outputs, take $d_O(a,b)=\mathbf 1\{a\ne b\}$ and $\epsilon=0$. If the alignment was adjusted, estimate the final interval on independent pairs held out from selection.

## 7.13 Identifiability Under Intervention

Mechanistic hypotheses that give the same output for all tested interventions remain indistinguishable. Scanning more nodes may leave them that way. Design an intervention on which their predictions differ.

Common obstacles to identification include the following.

- Redundant paths render every single-site ablation ineffective.
- A patch changes several attributes together.
- Looking only at the final token hides intermediate differences.
- The alignment function has the capacity to fit all interchange pairs.
- The intervention set omits combinations or replacements in the reverse direction.

When reporting an effective intervention, list the main alternative hypotheses that remain consistent with the data.
