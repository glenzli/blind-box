# Chapter 1. What We Look At Inside a Model

“Zero the attention in layer six” could mean zeroing the attention head's write vector or zeroing the residual state after adding it. The first operation preserves the state entering the layer. The second erases it. This chapter places the internal quantities that can be read or replaced back in the computation graph.

## 1.1 The Forward Computation Graph and Index Conventions

Denote the residual state for batch example $b$, position $p$, and layer $\ell$ as follows.

$$
x_{b,\ell,p}\in\mathbb R^{d_{\mathrm{model}}}.
$$

Suppressing the batch index, a pre-norm decoder block has the following form.

$$
r_{\ell,p}=\operatorname{Norm}^{A}_{\ell}(x_{\ell,p}),
$$

$$
x'_{\ell,p}=x_{\ell,p}+a_{\ell,p},
\qquad
a_{\ell,p}=\operatorname{Attn}_{\ell}(r_{\ell,\le p})_p,
$$

$$
s_{\ell,p}=\operatorname{Norm}^{M}_{\ell}(x'_{\ell,p}),
$$

$$
x_{\ell+1,p}=x'_{\ell,p}+m_{\ell,p},
\qquad
m_{\ell,p}=\operatorname{MLP}_{\ell}(s_{\ell,p}).
$$

The residual input $x_{\ell,p}$, normalized attention input $r_{\ell,p}$, attention write $a_{\ell,p}$, and post-addition state $x'_{\ell,p}$ each have their own hook site in the same layer. Record MLP inputs and writes separately as well. “Replace the activation at layer $\ell$” leaves the affected path unspecified.

## 1.2 The Residual Stream as a Communication Space

Sub-layers read and write the same $d_{\mathrm{model}}$-dimensional residual stream. Ignoring dropout, expand it as follows.

$$
x_{L,p}=x_{0,p}+
\sum_{\ell=0}^{L-1}
\bigl(a_{\ell,p}+m_{\ell,p}\bigr).
$$

The equation expresses the final vector as a sum. An early write $c$ may have little direct effect on the final readout while changing other summands through subsequent queries, gates, or normalization.

Several modules can write to a direction, and several downstream modules can read it. Residual coordinates can therefore share semantic functions. For a direction $v$, ask which components write to $v$, which are sensitive to $v$, and for which inputs the two are connected.

## 1.3 Three Objects in an Attention Head

Consider a standard self-attention head without projection bias or extra position transformations. Omitting the layer index, the query, key, and value for head $h$ are as follows.

$$
q_p^{h}=W_Q^h r_p,\qquad
k_j^{h}=W_K^h r_j,\qquad
v_j^{h}=W_V^h r_j.
$$

The score, attention pattern, and write are given below.

$$
s_{p,j}^{h}
=\frac{(q_p^h)^\top k_j^h}{\sqrt{d_h}}+M_{p,j},
\qquad
A_{p,j}^{h}=\operatorname{softmax}_j(s_{p,j}^{h}),
$$

$$
o_p^h=W_O^h\sum_j A_{p,j}^h v_j^h.
$$

The QK scores tell you which source positions the head favors. The value and output projections tell you what each position contributes to the write. Routing, writes, and changes in a target logit can be three different measurements even for the same head.

## 1.4 MLP Neurons and Gated Features

Write an ordinary MLP as follows.

$$
m=W_{out}\phi(W_{in}s+b_{in})+b_{out}.
$$

The activation and write of intermediate unit $i$ are as follows.

$$
u_i=\phi(w_{in,i}^{\top}s+b_i),
\qquad
c_i=u_iw_{out,i}.
$$

In a gated MLP such as SwiGLU, the unit contribution takes a form closer to this.

$$
u_i=\operatorname{SiLU}(w_{g,i}^{\top}s)
(w_{v,i}^{\top}s),
$$

If the implementation fuses the branches into one operation, first check whether the hook caches one branch, the product $u_i$, or the contribution after the output projection.

## 1.5 Features, Directions, and Subspaces

A “feature” can refer to an original neuron, a direction in residual space, a subspace derived from probes or paired differences, or a coordinate learned by an SAE or transcoder. For a direction $v$, also specify how it is scored in a single forward pass. One option follows.

$$
f_v(x)=v^\top(x-\mu),
$$

Centering, the scale of $v$, and token position all affect the result. In a nonorthogonal dictionary, the encoder score and the inner product with the decoder direction generally differ.

## 1.6 Coordinate Symmetry and Identifiability

Suppose the residual coordinates undergo an invertible change of basis $x'=Ax$. Linear maps that read from and write to the residual stream transform accordingly.

$$
W'_{in}=W_{in}A^{-1},\qquad
W'_{out}=AW_{out}.
$$

Preserving the whole model's input-output function also requires transforming other operations that act on those coordinates. Normalization, elementwise nonlinearities, and tied weights constrain the transformations the original architecture can accommodate. A simple exact symmetry permutes the intermediate units in an MLP, along with the corresponding input-weight rows, biases, and output-weight columns. The unit indices change and the model function stays the same.

This gives three kinds of identification.

- **Architectural location.** A head or neuron has a fixed index in the implementation.
- **Functional identifiability.** Behavioral or intervention signatures still identify the component after allowed equivalence transformations.
- **Semantic identifiability.** A specified concept hypothesis outperforms alternative accounts under held-out conditions.

Across seeds, neuron numbers are usually uninformative. Compare explicitly aligned directions, subspaces, or functional signatures.

## 1.7 Normalization Changes the Intervention

RMSNorm takes the following form.

$$
\operatorname{RMSNorm}(x)
=g\odot
\frac{x}{\sqrt{d^{-1}\|x\|_2^2+\varepsilon}}.
$$

Adding $\alpha v$ before normalization usually changes the denominator, affecting coordinates that were left untouched. Even when a perturbation happens to preserve the norm, adding it before and after normalization defines two different operations. LayerNorm also subtracts the mean, which makes it invariant to adding the same constant to every coordinate of a vector.

Record whether the replacement changes the whole vector or a projection, whether it matches the original norm, and whether normalization statistics are recomputed. When comparing cached values, record the precision of the original tensor and the tensor written back.

## 1.8 Logits, Readouts, and Direct Logit Attribution

The final logits are given by the following expression.

$$
z=W_U\operatorname{Norm}_f(x_L)+b_U.
$$

Let $W_{U,a}$ and $W_{U,b}$ be the transposes of rows $a,b$ of the output matrix. For candidates $a,b$, define the following direction.

$$
u_{a,b}=W_{U,a}-W_{U,b},
\qquad
S=z_a-z_b.
$$

Linearizing normalization at the current final residual $x_L$ gives the following local direct logit attribution for a residual contribution $c$.

$$
\operatorname{DLA}^{(1)}_{a,b}(c;x_L)
=u_{a,b}^{\top}J_{\operatorname{Norm}_f}(x_L)c
=\bigl(J_{\operatorname{Norm}_f}(x_L)^{\top}u_{a,b}\bigr)^{\top}c.
$$

Treating normalization as the identity reduces this to $u_{a,b}^{\top}c$. Another common decomposition uses the denominator observed in a single forward pass. Write $\operatorname{Norm}_f(x)=g\odot Cx/\sigma(x)+b$, where $C$ is the centering operator for LayerNorm and RMSNorm uses $C=I$. If $x_L=\sum_i c_i$, the attribution of each summand on this pass is $u_{a,b}^{\top}(g\odot Cc_i)/\sigma(x_L)$. Summing those terms and adding the constant $u_{a,b}^{\top}b+b_{U,a}-b_{U,b}$ from the normalization offset and output biases gives the original logit gap. Removing a summand can change the denominator and downstream paths. The exact decomposition for this pass, the first-order derivative, and the effect of deleting a term and rerunning the model are distinct quantities.

## 1.9 Weights, Activations, Gradients, and Jacobians

- A weight $\theta$ is fixed across inputs.
- An activation $u(x)$ belongs to a particular forward pass.
- A gradient $\nabla_u S$ gives local sensitivity near the current point.
- A Jacobian $J_{v\leftarrow u}=\partial v/\partial u$ describes how small perturbations propagate.

Given an upstream perturbation $\delta u$, the first-order downstream change is as follows.

$$
\delta v\approx J_{v\leftarrow u}\delta u.
$$

Weights, activations, and gradients describe different quantities. Saturation can drive a local gradient close to zero even when a finite replacement has a substantial effect. Changing the units of a coordinate can change the gradient's numerical value. Specify the target and the coordinate system or scale of intervention when reporting importance.

## 1.10 Token Position and Generation Time

The same channel in the same layer denotes different nodes at different positions. During autoregressive generation, distinguish the prompt positions in prefill from the position added at decode step $t$. The KV cache contains past keys and values. Patching a cache at a given step and rerunning a complete prefix can define different experiments.

A minimal set of coordinates takes the following form.

$$
u=(\text{module},\ell,p,h,i,t,\text{hook convention}),
$$

Omit indices that do not apply. “Feature 42 in layer 12” usually needs position and sequence conditions to be reproducible.

## 1.11 Hooks, Caches, and Numerical Consistency

Run three checks before interpreting the model.

1. **Identity hook.** Reading a value and writing it back unchanged should leave the output unchanged within tolerance.
2. **Recomputation check.** Cached local computations should reconstruct the module output.
3. **Batch invariance.** Running one example on its own or in a batch should give the same result within numerical tolerance.

Record whether the run uses fused attention, dropout, quantization, tensor parallelism, and randomized kernels. If a hook alters the execution path, first check whether the research tool itself can account for the observed difference.

## 1.12 Objects in Other Architectures

A vision-language model may use image patches or visual tokens, a vision encoder, a connector, cross-attention, and a shared decoder. A visual token can combine several resampled regions. Diffusion models have time conditioning, latent feature maps, cross-attention, and states at each denoising step. In a mixture of experts (MoE), also record the router scores, chosen experts, and combination weights.

To transfer these methods, first draw a computation graph of the target architecture showing where interventions can be made. Then choose the layers, positions, and components to inspect.
