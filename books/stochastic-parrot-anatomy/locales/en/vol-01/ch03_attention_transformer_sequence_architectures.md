# Chapter 3: Attention and the Transformer

When translating a long sentence, both a subject near the beginning and a place name that just appeared can matter to the current word. Attention scores the visible positions and combines the information read from them according to the scores. The Transformer puts these computations for many positions into matrix operations, allowing parallel processing of a known sequence.

## 3.1 Notation and Content-Based Addressing

Let $B$ be the batch size, $n$ the sequence length, and $d$ the model width. A batch of input representations is

$$
X\in\mathbb R^{B\times n\times d}.
$$

When the batch dimension is irrelevant, we omit it and write one sequence as

$$
X=(x_1,\ldots,x_n)^\top\in\mathbb R^{n\times d}.
$$

At each position, a query is matched against the keys of all visible positions. The resulting scores determine the weights on the values. The vectors used for matching come from learned projections, and one position can read several sources at once.

An early encoder-decoder attention mechanism appears in Bahdanau and colleagues' machine translation model. At each step, its decoder reads different encoder positions. In self-attention, queries, keys, and values come from the same sequence. See the [original paper](SOURCE_NOTES.md#user-content-ref-bahdanau-2015).

## 3.2 Single-Head Scaled Dot-Product Attention

Use dimensions $d_h$ for each attention head's queries and keys and $d_v$ for its values. Linear projections of the input give

$$
Q=XW_Q\in\mathbb R^{n\times d_h},\qquad
K=XW_K\in\mathbb R^{n\times d_h},\qquad
V=XW_V\in\mathbb R^{n\times d_v}.
$$

Write the corresponding rows of $Q,K,V$ as column vectors $q_i,k_j,v_j$. The score and weight of key $j$ for query $i$, and the query's output, are

$$
s_{ij}=\frac{q_i^\top k_j}{\sqrt{d_h}}+M_{ij},
\qquad
a_{ij}=\frac{e^{s_{ij}}}{\sum_{r=1}^{n}e^{s_{ir}}},
\qquad
z_i=\sum_{j=1}^{n}a_{ij}v_j.
$$

The matrix form is

$$
\operatorname{Attn}(Q,K,V)
=
\operatorname{softmax}_{\mathrm{row}}
\left(\frac{QK^\top}{\sqrt{d_h}}+M\right)V.
$$

The matrix $QK^\top\in\mathbb R^{n\times n}$ relates pairs of positions, and the output is $Z\in\mathbb R^{n\times d_v}$. If a row has at least one visible position and its visible scores are finite, then $a_{ij}\ge 0$ and $\sum_j a_{ij}=1$. The output of this step lies in the convex hull of the visible value rows. If the implementation also uses dropout on the weights, or follows the weighting with an output projection or residual addition, analyze the final output separately.

### 3.2.1 Why Divide by $\sqrt{d_h}$?

For a scaling calculation, assume that each $q_{ir}$ and its corresponding $k_{jr}$ are independent with mean $0$ and variance $1$, and that the products $q_{ir}k_{jr}$ are pairwise uncorrelated across coordinates. Then

$$
\operatorname{Var}(q_i^\top k_j)
=\sum_{r=1}^{d_h}\operatorname{Var}(q_{ir}k_{jr})
=d_h.
$$

Under these assumptions, division by $\sqrt{d_h}$ gives the scaled dot-product scores variance $1$, removing this growth with head dimension. Actual saturation depends on the differences between scores within the same row. After training, query and key components can be correlated, including queries and keys projected from a common input.

### 3.2.2 Numerically Stable Masked Softmax

A mask can be represented by $-\infty$, a Boolean tensor, or visibility ranges maintained inside a kernel. Assume the visible set $\mathcal V_i$ of row $i$ is nonempty and its scores are finite. Subtracting the largest visible score before taking exponentials prevents overflow.

$$
m_i=\max_{j\in\mathcal V_i}s_{ij},
\qquad
a_{ij}=
\begin{cases}
\dfrac{e^{s_{ij}-m_i}}
{\sum_{r\in\mathcal V_i}e^{s_{ir}-m_i}},&j\in\mathcal V_i,\\[8pt]
0,&j\notin\mathcal V_i.
\end{cases}
$$

A fully masked row, such as some queries at left-padding positions in causal attention, has no maximum over visible scores. Applying ordinary softmax to an entire row of $-\infty$ may produce `NaN`. An implementation must skip invalid queries, explicitly define a zero output for such a row, or ensure at least one visible key for every row that needs an output. Padding, causality, and local-window constraints jointly determine visibility. Normalizing the full row and then zeroing masked entries loses probability mass.

Attention weights are mixing coefficients in the current forward pass. They can help show where information is combined. Semantic importance and causal explanations require more evidence, as discussed in Volume IV.

![Example attention weights](../../../vol-01/chapter_03/images/attention_alignment_heatmap.png)

## 3.3 Causal Masks and Padding Masks

An autoregressive language model at position $i$ can read only positions $j\le i$:

$$
M^{\mathrm{causal}}_{ij}=
\begin{cases}
0,&j\le i,\\
-\infty,&j>i.
\end{cases}
$$

If position $j$ is padding, no valid query should read it. A common combination is

$$
M=M^{\mathrm{causal}}+M^{\mathrm{pad}},
$$

A position barred by either mask is invisible. During training, losses at all positions can be computed simultaneously because the mask prevents information from leaking back from future positions inside the matrix. Generation still waits for the previous token to be chosen before building the next input. These are different computations.

![How a causal mask prevents attention to future positions](../../../vol-01/chapter_03/images/causal_mask_demo.png)

Bidirectional encoders such as BERT usually dispense with a causal mask but still mask padding. An encoder-decoder model reads bidirectionally in its encoder, uses causal self-attention in its decoder, and reads the encoder output through cross-attention.

Two tokens are enough to check full-sequence attention against incremental attention with a cache. With $d_h=d_v=1$, the three columns after projection are

$$
Q=\begin{pmatrix}0\\1\end{pmatrix},\qquad
K=\begin{pmatrix}0\\\log 3\end{pmatrix},\qquad
V=\begin{pmatrix}2\\6\end{pmatrix}.
$$

The first row can read only the first value and has weights $(1,0)$. The second row can read both, and the scores $(0,\log 3)$ normalize to weights $(1/4,3/4)$. Thus the two outputs are $2$ and $\tfrac14\cdot2+\tfrac34\cdot6=5$. If the first token is processed separately and its key and value are cached, the incremental step only needs the query, key, and value for the second token. Although this query tensor has just one row, it is still at the second position in the original sequence. It should read both keys and still output $5$. Treating the local row number as the sequence position incorrectly masks out the second key, producing $2$. See [Volume II, Section 2.9](../vol-02/ch02_prefill_forward_pass.md#29-prefix-cache-reuse) for the conditions under which a full forward pass can check cache reuse.

## 3.4 Multi-Head, Multi-Query, and Grouped-Query Attention

Let $H_q$ be the number of query heads and $H_{kv}$ the number of key-value heads. Usually $H_qd_h=d$, and we assume that keys and values both have dimension $d_h$ per head. After projection, reshape to

$$
Q\in\mathbb R^{B\times H_q\times n\times d_h},
\qquad
K,V\in\mathbb R^{B\times H_{kv}\times n\times d_h}.
$$

Let $g:\{1,\ldots,H_q\}\to\{1,\ldots,H_{kv}\}$ assign each query head to its KV group. Then

$$
Z^{(r)}=
\operatorname{Attn}
\left(Q^{(r)},K^{(g(r))},V^{(g(r))}\right),
$$

$$
\operatorname{MHA}(X)
=\operatorname{Concat}
\left(Z^{(1)},\ldots,Z^{(H_q)}\right)W_O.
$$

With equally sized groups in GQA, $H_{kv}$ divides $H_q$, so each group has $H_q/H_{kv}$ query heads. The map $g$ covers all three variants below.

| Architecture | $H_{kv}$ | KV sharing |
| --- | ---: | --- |
| Multi-Head Attention | $H_q$ | One independent KV head per query head |
| Grouped-Query Attention | $1<H_{kv}<H_q$ | One KV head shared by a group of query heads |
| Multi-Query Attention | $1$ | One KV head shared by every query head |

Ignoring biases, the attention projections have parameter count

$$
P_{\mathrm{attn}}
=2dH_qd_h+2dH_{kv}d_h.
$$

For $H_qd_h=d$, this equals $2d^2+2dH_{kv}d_h$. Standard MHA further sets $H_{kv}=H_q$, giving $4d^2$. Fewer KV heads reduce both the parameters in the $K,V$ projections and, proportionally, the KV cache described in Chapter 6. The number of queries and the output width stay the same.

A naive implementation materializes scores or probabilities as a tensor of shape $B\times H_q\times n\times n$. The arithmetic cost of attention is $O(Bn^2d)$. Algorithms such as FlashAttention use tiling and online softmax to reduce high-bandwidth memory reads and writes while computing the same dense attention function. The arithmetic cost still grows quadratically in $n$. In finite precision, a different reduction order can produce different rounding.

For example, when $32$ query heads share $8$ KV heads, the cache stores a quarter as many sets of keys and values. The computation still produces separate scores for all $32$ query heads.

For MQA, GQA, and I/O-aware exact attention, see [Shazeer, 2019](SOURCE_NOTES.md#user-content-ref-shazeer-mqa-2019), [Ainslie et al., 2023](SOURCE_NOTES.md#user-content-ref-ainslie-gqa-2023), and [Dao et al., 2022](SOURCE_NOTES.md#user-content-ref-dao-flashattention-2022), respectively.

## 3.5 MLPs, the Residual Stream, and Normalization

Attention mixes information across positions. A position-wise MLP transforms the feature dimensions. One common form of a pre-norm decoder block is

$$
U_\ell=X_\ell+
\operatorname{Attn}_\ell(\operatorname{Norm}_{\ell,1}(X_\ell)),
$$

$$
X_{\ell+1}=U_\ell+
\operatorname{MLP}_\ell(\operatorname{Norm}_{\ell,2}(U_\ell)).
$$

Successive sublayers read from $X_0,U_0,X_1,\ldots$ and add their outputs back. This update path is called the residual stream. Some architectures apply dropout, scaling, or gating to a component before adding it back.

The original 2017 Transformer used post-norm, applying LayerNorm after each sublayer's output was added to the residual. The two equations here use pre-norm and omit the cross-attention sublayer of the original encoder-decoder architecture. Check both distinctions when comparing papers or configurations. See the [original architecture](SOURCE_NOTES.md#user-content-ref-vaswani-2017).

For one token vector $x\in\mathbb R^d$, let $\mu(x)=d^{-1}\sum_{j=1}^d x_j$ and take $\varepsilon>0$. LayerNorm and RMSNorm can be written, respectively, as

$$
\operatorname{LN}(x)
=\gamma\odot
\frac{x-\mu(x)\mathbf 1}
{\sqrt{d^{-1}\sum_{j=1}^{d}(x_j-\mu(x))^2+\varepsilon}}
+\beta,
$$

$$
\operatorname{RMSNorm}(x)
=\gamma\odot
\frac{x}{\sqrt{d^{-1}\sum_{j=1}^{d}x_j^2+\varepsilon}}.
$$

LayerNorm centers and scales. RMSNorm scales by the root mean square. Whether $\gamma,\beta$ are present, the value of $\varepsilon$, and the placement of normalization before or after the sublayer all affect training. The term “Transformer” leaves these choices unspecified.

Modern decoders often use gated MLPs. A common form of SwiGLU is

$$
\operatorname{SwiGLU}(x)
=\left(\operatorname{SiLU}(xW_g)\odot xW_u\right)W_d,
\qquad
\operatorname{SiLU}(z)=z\sigma(z),
$$

where $W_g,W_u\in\mathbb R^{d\times d_{ff}}$ and $W_d\in\mathbb R^{d_{ff}\times d}$. Ignoring biases, it has $3dd_{ff}$ parameters. A standard two-layer FFN has $2dd_{ff}$ parameters. If the standard FFN takes $d_{ff}=4d$, a SwiGLU width $d_{ff}$ near $8d/3$, rounded to a hardware-friendly multiple, gives a similar parameter budget. This choice matches budgets. Architectures can use other widths.

For RMSNorm and gated FFNs, see [Zhang and Sennrich, 2019](SOURCE_NOTES.md#user-content-ref-zhang-rmsnorm-2019) and [Shazeer, 2020](SOURCE_NOTES.md#user-content-ref-shazeer-glu-2020).

## 3.6 Position Information and Relative Offsets in RoPE

With no positional encoding, position-dependent bias, or position-dependent mask, fully visible self-attention is equivariant to position permutations. Permuting the inputs permutes the rows and columns of the score matrix together, and row-wise softmax and weighted summation permute the outputs accordingly. A fixed causal mask already encodes order through visibility and generally breaks equivariance to arbitrary permutations. Absolute position embeddings add an explicit position vector to the content. The original Transformer's sinusoidal encoding uses frequencies $\theta_i=10000^{-2i/d}$.

$$
\operatorname{PE}(p,2i)=\sin(p\theta_i),
\qquad
\operatorname{PE}(p,2i+1)=\cos(p\theta_i).
$$

RoPE rotates each two-dimensional query-key subspace. Position vectors are not added to the residual stream. Assume the number of rotated coordinates is even. If only part of the head is rotated, the derivation applies to that even-dimensional subspace. Set

$$
R_i(p)=
\begin{bmatrix}
\cos(p\theta_i)&-\sin(p\theta_i)\\
\sin(p\theta_i)&\cos(p\theta_i)
\end{bmatrix},
$$

and assemble the $R_i(p)$ into a block diagonal matrix $R(p)$. If

$$
q_p=R(p)\widetilde q_p,
\qquad
k_s=R(s)\widetilde k_s,
$$

the group properties of rotation matrices give

$$
q_p^\top k_s
=\widetilde q_p^\top R(p)^\top R(s)\widetilde k_s
=\widetilde q_p^\top R(s-p)\widetilde k_s.
$$

For fixed unrotated content vectors, the explicit dependence introduced by the position rotation enters the dot product only through the relative offset $s-p$. Content vectors in deeper layers are still influenced by preceding layers and masks. Relative position biases and ALiBi instead add distance-dependent terms to the attention scores.

Position interpolation or frequency scaling can adapt position encodings to longer inputs. To test whether such an extension preserves access to information at distant positions, move the relevant evidence around in an input and measure the answers again. Chapter 10 uses this evaluation for long contexts.

For the original construction of RoPE, see [Su et al., 2021](SOURCE_NOTES.md#user-content-ref-su-rope-2021).

![How sinusoidal position encodings vary with position](../../../vol-01/chapter_03/images/positional_encoding.png)

## 3.7 From Embeddings to Logits: Tensor Shapes Throughout

Let the vocabulary size be $|V|$ and the token embedding matrix $E\in\mathbb R^{|V|\times d}$. A decoder-only model can be summarized as follows.

```text
token ids [B, n]
-> token/position representation [B, n, d]
-> [norm -> causal attention -> residual
    -> norm -> gated MLP -> residual] x L
-> final norm [B, n, d]
-> vocabulary projection [B, n, |V|]
-> logits
```

For example, with $B=2,n=3,d=8,H_q=H_{kv}=2,d_h=4$, the main tensors in one layer have these shapes.

| Tensor | Shape |
| --- | --- |
| $X$ | $[2,3,8]$ |
| Reshaped $Q,K,V$ | $[2,2,3,4]$ |
| Scores $QK^\top$ for each head | $[2,2,3,3]$ |
| Weighted result for each head | $[2,2,3,4]$ |
| After concatenation | $[2,3,8]$ |
| After the attention output projection | $[2,3,8]$ |
| Logits | $[2,3,\lvert V\rvert]$ |

Treating the final hidden state $h_i\in\mathbb R^d$ as a column vector, the unembedding gives

$$
\ell_i=W_Uh_i+b,
\qquad
W_U\in\mathbb R^{|V|\times d}.
$$

If the input embedding table is $E\in\mathbb R^{|V|\times d}$, weight tying can set $W_U=E$. Otherwise the input embedding and output projection are independent. In a batched tensor with hidden state on the last axis, the equivalent operation is to multiply by $W_U^\top$ on the right. Turning logits into probabilities involves softmax and may involve temperature and sampling. Volume III explains these operations systematically, and Volume II follows their use in one generation.

## 3.8 Encoders, Decoders, and Cross-Attention

The three backbones have different information flows.

| Architecture | Visible context | Typical objectives |
| --- | --- | --- |
| Encoder-only | Bidirectional within the input | Masked recovery, classification, representation learning |
| Decoder-only | Left context or a specified prefix | Next-token prediction, open-ended generation |
| Encoder-decoder | Bidirectional encoder, causal decoder | Conditional generation, translation, summarization |

In cross-attention, queries come from the current decoder state $Y\in\mathbb R^{m\times d}$ and keys and values come from the encoder output $H\in\mathbb R^{n\times d}$:

$$
Q=YW_Q,
\qquad
K=HW_K,
\qquad
V=HW_V.
$$

The score matrix therefore has shape $m\times n$. Decoder self-attention handles the causal constraint. Cross-attention usually reads all valid source positions, masking padding in the source sequence. An encoder can be used for retrieval, and decoder hidden states can also serve as representations. The actual capabilities depend on the data and objectives as well as the architecture.

## 3.9 MoE and Conditional Computation

A mixture of experts usually replaces some per-token MLPs with $E$ experts. For token representation $x$, the router computes gate weights $p_e(x)$ and selects the indices $S(x)$ of the $k$ experts with the highest weights, where $1\le k\le E$.

$$
p_e(x)=\frac{\exp(w_e^\top x)}{\sum_{j=1}^{E}\exp(w_j^\top x)},
\qquad
S(x)=\operatorname{TopK}\{p_e(x)\}_{e=1}^{E}.
$$

One option renormalizes the weights within the selected set. Its output is

$$
y=\sum_{e\in S(x)}
\frac{p_e(x)}{\sum_{j\in S(x)}p_j(x)}E_e(x).
$$

For $k=1$, this version gives the selected expert weight $1$. The Switch Transformer's top-1 router retains the selected expert's original weight from the softmax over all experts. Its output is therefore $y=p_e(x)E_e(x)$. These are two distinct gating schemes.

MoE increases total parameter capacity while selecting only $k$ experts for each token. An implementation must also address three issues.

1. If there is a per-batch capacity limit for each expert, excess assignments must be dropped, rerouted, or accommodated by a larger buffer.
2. Top-$k$ selection can produce uneven loads. For top-1 routing, one auxiliary term is

   $$
   \mathcal L_{\mathrm{bal}}
   =E\sum_{e=1}^{E}f_e\bar p_e,
   $$

   In this Switch Transformer loss, $f_e$ is the fraction of tokens whose highest gate weight selects expert $e$, and $\bar p_e$ is the average gate weight for expert $e$ across the batch. Counting only tokens processed after the capacity cap changes the meaning of the formula. Models can also use other balancing strategies.
3. Routing to a remote expert requires moving representations and returning results across devices. All-to-all communication is common. Communication costs can differ even for similar active FLOPs.

Report total parameters, active parameters per token, routing load, and communication cost separately.

For top-1 sparse experts, capacity, and the balancing term, see [Fedus, Zoph, and Shazeer, 2021](SOURCE_NOTES.md#user-content-ref-switch-transformer-2021).

## 3.10 State Space Sequence Models Beyond Attention

A continuous-time linear state space model can be written as

$$
\dot h(t)=Ah(t)+Bx(t),
\qquad
y(t)=Ch(t)+Dx(t).
$$

Take $\Delta>0$ and hold $x_t$ constant on the $t$-th interval of length $\Delta$. Read the state at the end of the interval. Integration over that interval gives the exact zero-order hold discretization.

$$
\bar A=e^{\Delta A},
\qquad
\bar B=\int_0^\Delta e^{\tau A}B\,d\tau,
$$

$$
h_t=\bar A h_{t-1}+\bar Bx_t,
\qquad
y_t=Ch_t+Dx_t.
$$

The recurrence looks serial, but its affine state updates compose:

$$
(A_2,b_2)\circ(A_1,b_1)
=(A_2A_1,A_2b_1+b_2).
$$

The operation is associative, so a parallel scan can compute the states for the full sequence during training. A selective state space model further makes the step size, input map, or readout map depend on $x_t$, allowing the current content to control what is retained or forgotten. Inference updates a finite-dimensional state recurrently.

Attention explicitly retains historical keys and values that can be read by content. An SSM compresses the history into its state. The approaches differ in memory, parallelization, and hardware behavior. Hybrid architectures can use both in different layers. Their relative advantages depend on length, hardware, and task.

For selective SSMs and structured state space duality, see [Gu and Dao, 2023](SOURCE_NOTES.md#user-content-ref-gu-mamba-2023) and [Dao and Gu, 2024](SOURCE_NOTES.md#user-content-ref-dao-gu-mamba2-2024).

![Information flow in a selective state space model](../../../vol-01/chapter_03/images/mamba_ssm_flow.svg)

The [Transformer mathematics appendix](../appendices/learning-notes/a.10_transformer_math.md) gives element-wise derivations. Chapter 4 uses the attention and masks developed here to compare what each position predicts when trained on different data.
