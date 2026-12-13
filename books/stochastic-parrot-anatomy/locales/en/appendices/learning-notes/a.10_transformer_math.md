# Appendix A.10 Attention Matrices and Backpropagation

Given queries, keys, and values, attention turns dot products into weights, then takes a weighted mean over the visible values. The backward pass differentiates both operations. We start with one head, then show how gradients accumulate when several query heads share keys and values.

## A.10.1 The Forward Operator and Visibility Sets

Take one example and one attention head. Let

$$
Q\in\mathbb R^{n_q\times d_h},
\qquad
K\in\mathbb R^{n_k\times d_h},
\qquad
V\in\mathbb R^{n_k\times d_v}.
$$

Take positive integer dimensions. For each query row $i$, specify a nonempty visibility set $\mathcal V_i\subseteq\{1,\ldots,n_k\}$. Define

$$
S_{ij}=\frac{q_i^\mathsf Tk_j}{\sqrt{d_h}}
\quad (j\in\mathcal V_i),
\tag{A.10.1}
$$

$$
A_{ij}=
\begin{cases}
\dfrac{\exp(S_{ij}-m_i)}
{\sum_{r\in\mathcal V_i}\exp(S_{ir}-m_i)},
&j\in\mathcal V_i,\\[8pt]
0,&j\notin\mathcal V_i,
\end{cases}
$$

$$
m_i=\max_{j\in\mathcal V_i}S_{ij},
\tag{A.10.2}
$$

and

$$
O=AV\in\mathbb R^{n_q\times d_v}.
\tag{A.10.3}
$$

Each row of $A\in\mathbb R^{n_q\times n_k}$ is nonnegative and sums to $1$, so each output row is a convex combination of visible value rows. The mask is a discrete part of the model definition and is held fixed when differentiating. For an empty $\mathcal V_i$, (A.10.2) is undefined. Fully masked rows need an explicit convention beyond ordinary softmax.

In full-sequence self-attention, Q, K, and V come from different projections of the same sequence, with $n_q=n_k$. Incremental self-attention can generate queries only for new positions while reading historical K and V, so $n_q$ may be smaller than $n_k$. Cross-attention takes queries and keys and values from different sequences. An encoder–decoder is a common example.

## A.10.2 Assumptions Behind the Scaling Factor

Suppose a query–key pair has coordinates satisfying

$$
\mathbb E[q_r]=\mathbb E[k_r]=0,
\quad
\operatorname{Var}(q_r)=\sigma_q^2,
\quad
\operatorname{Var}(k_r)=\sigma_k^2,
$$

Assume $q_r$ and $k_r$ are independent, and the products $q_rk_r$ are pairwise uncorrelated across $r$. Independence gives $\mathbb E[q_r k_r]=0$ and $\mathbb E[q_r^2 k_r^2]=\sigma_q^2\sigma_k^2$. Adding the variances yields

$$
\operatorname{Var}(q^\mathsf Tk)
=\sum_{r=1}^{d_h}
\operatorname{Var}(q_rk_r)
=d_h\sigma_q^2\sigma_k^2.
\tag{A.10.4}
$$

Dividing by $\sqrt{d_h}$ gives variance $\sigma_q^2\sigma_k^2$ in this scale model. The moment and independence conditions suffice for this derivation, without a Gaussian assumption. For trained queries and keys, the variance depends on the actual coordinate distributions and dependence.

## A.10.3 Backpropagation Through a Softmax Row

Let $L$ be a scalar loss differentiable in $O$, with upstream gradient

$$
G_O=\frac{\partial L}{\partial O}
\in\mathbb R^{n_q\times d_v}.
$$

The matrix differential of $O=AV$ gives

$$
\boxed{
G_V=A^\mathsf TG_O
\in\mathbb R^{n_k\times d_v}}
\tag{A.10.5}
$$

$$
\boxed{
G_A=G_OV^\mathsf T
\in\mathbb R^{n_q\times n_k}.}
\tag{A.10.6}
$$

For row $i$, exclude the invisible coordinates. Using the softmax Jacobian $\operatorname{diag}(a_i)-a_ia_i^\mathsf T$, define

$$
c_i=\sum_{r\in\mathcal V_i}A_{ir}(G_A)_{ir},
$$

Then

$$
\boxed{
(G_S)_{ij}=
\begin{cases}
A_{ij}((G_A)_{ij}-c_i),&j\in\mathcal V_i,\\
0,&j\notin\mathcal V_i.
\end{cases}}
\tag{A.10.7}
$$

Every row satisfies

$$
\sum_j(G_S)_{ij}=0,
$$

This reflects softmax invariance to adding a constant to a row. If an attention row is very concentrated, the Jacobian can be small in some directions. Residual paths and other heads can still carry gradients, so this alone gives no conclusion about a zero gradient for the full Transformer.

## A.10.4 Gradients for Q, K, and V

After defining $G_S$ to be zero at invisible positions, write (A.10.1) as an equation on full matrices.

$$
S=\frac{QK^\mathsf T}{\sqrt{d_h}}
$$

Hold the mask fixed. The matrix differentials yield

$$
\boxed{
G_Q=\frac{G_SK}{\sqrt{d_h}}
\in\mathbb R^{n_q\times d_h}}
\tag{A.10.8}
$$

$$
\boxed{
G_K=\frac{G_S^\mathsf TQ}{\sqrt{d_h}}
\in\mathbb R^{n_k\times d_h}.}
\tag{A.10.9}
$$

Together with (A.10.5), these are the gradients of the attention core with respect to Q, K, and V. Ignoring projection biases, Volume I uses a weight convention matching its row-oriented input. In self-attention, if

$$
X\in\mathbb R^{n\times d},
\quad
W_Q,W_K\in\mathbb R^{d\times d_h},
\quad
W_V\in\mathbb R^{d\times d_v},
$$

$$
Q=XW_Q,
\qquad K=XW_K,
\qquad V=XW_V,
\tag{A.10.10}
$$

then

$$
G_{W_Q}=X^\mathsf TG_Q,
\quad
G_{W_K}=X^\mathsf TG_K,
\quad
G_{W_V}=X^\mathsf TG_V,
$$

$$
G_X=G_QW_Q^\mathsf T+G_KW_K^\mathsf T+G_VW_V^\mathsf T.
\tag{A.10.11}
$$

The [batch affine formula in A.6](a.6_backpropagation.md#a63-batch-formulas-with-examples-in-rows) stores a weight as $d_{\mathrm{out}}\times d_{\mathrm{in}}$ and uses $W^\mathsf T$ in the forward pass. Set its $W$ to $W_Q^\mathsf T$ here to recover the same formula. The difference is how the weights are stored. Keep the convention consistent within an equation. In cross-attention, queries and keys and values come from different inputs, so sum only the gradients for branches that share an input.

## A.10.5 Batch, Multi-Head, and GQA Shapes

Volume I uses

$$
Q\in\mathbb R^{B\times H_q\times n_q\times d_h},
$$

$$
K\in\mathbb R^{B\times H_{\mathrm{kv}}\times n_k\times d_h},
\qquad
V\in\mathbb R^{B\times H_{\mathrm{kv}}\times n_k\times d_v}.
$$

Standard MHA has $H_{\mathrm{kv}}=H_q$, MQA has $H_{\mathrm{kv}}=1$, and GQA lies between them. Each query head $r$ uses the KV head selected by $g(r)$ and applies (A.10.1)–(A.10.9) independently. In the backward pass, sum the contributions to $G_K,G_V$ from all query heads sharing a KV head.

Concatenate the head outputs to get shape $B\times n_q\times(H_qd_v)$, then apply the output projection. Reshape and transpose change the indexing while preserving the values. The backward pass must use the inverse reindexing, keeping head and sequence axes distinct.

## A.10.6 Causality and Complexity

For full-sequence autoregressive self-attention, index the two axes by the same sequence positions. Use the visibility set

$$
\mathcal V_i=\{j:j\le i\}
$$

and remove padding positions. Apply the formulas only to valid queries with nonempty visibility sets. In an incremental step, the causal mask compares the sequence positions of queries and keys. With three historical positions, the single query is at position four and can see the first four valid keys, even though it occupies the first row of Q in the current computation. Training can compute rows in parallel, and each row still depends only on its visible positions.

The main arithmetic cost for one head is

$$
O(n_qn_kd_h+n_qn_kd_v),
$$

A straightforward implementation also materializes $O(n_qn_k)$ entries for $S,A$. Tiled algorithms such as FlashAttention use online softmax to reduce transfers to and from high-bandwidth memory and recompute local statistics in the backward pass. In exact real arithmetic they compute the same attention function. Dense attention retains its arithmetic cost. In finite precision, different tile layouts and reduction orders can change rounding.

For positional encodings and the full layer, see [Volume I, Chapter 3](../../vol-01/ch03_attention_transformer_sequence_architectures.md).

## A.10.7 Sources

- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762), 2017.
- Dao et al., [*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*](https://arxiv.org/abs/2205.14135), 2022.
