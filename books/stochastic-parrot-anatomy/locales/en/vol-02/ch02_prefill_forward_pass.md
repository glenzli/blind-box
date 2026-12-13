# Chapter 2: Prefill, Layer States, and the KV Cache

A batch can contain prompts of different lengths. After prefill, reading the last tensor column may land on padding for a shorter prompt. To retrieve each prompt's first logits, check the column index, the valid positions for that example, and the logical length of each layer's cache.

## 2.1 The Prefill Interface

Let the batch size be $B$ and the padded row length $n$. A minimal interface is as follows.

```text
prefill(
    input_ids: int[B, n],
    attention_mask,
    position_descriptor,
    model_snapshot,
    numerical_config,
    cache_config
) -> PrefillResult {
    next_logits: float[B, |V|],
    kv_cache,
    valid_lengths: int[B],
    cache_metadata
}
```

`model_snapshot` must resolve to immutable weights and adapters. `numerical_config` determines at least weight, activation, and cache precision and the critical kernels. `cache_config` specifies KV layout and position conventions. The logical interface can keep physical device memory addresses private.

**Preconditions 2.1**

1. The rectangular embedding lookup in this chapter requires every ID read, including padding, to be in the input vocabulary. An implementation that uses a padding sentinel must map it to a valid padding ID or skip the lookup.
2. The token-validity mask $G\in\{0,1\}^{B\times n}$ matches the valid positions. Each example has at least one valid token from which to retrieve the first logits.
3. Position descriptors are defined for all valid positions.
4. The input, output, and tokenizer vocabularies agree on their mappings, including special token IDs.
5. Training-only dropout is disabled in the reference inference configuration.

A violated precondition should lead to a failure before entering the model or the first layer. Falling through could yield a plausible-looking answer with undefined semantics.

## 2.2 State at the Start of a Layer

Let the model width be $d$ and the number of layers $L$. The residual stream after embedding has shape

$$
R_0\in\mathbb R^{B\times n\times d}.
$$

Write the logical state at the start of layer $\ell$ as

$$
\mathcal M_\ell=(R_\ell,G,M,P,C_{<\ell}),
$$

Here $G[b,i]=1$ marks position $i$ of example $b$ as valid, $P$ contains position descriptors, and $C_{<\ell}$ holds the cache already written for lower layers. With positions numbered from zero, the attention bias $M$ for valid query rows can be written as

$$
M[b,i,j]=
\begin{cases}
0,&G[b,i]=G[b,j]=1,\ j\le i,\\
-\infty,&G[b,i]=1\text{ 且其余情形}.
\end{cases}
$$

Invalid query rows skip softmax and their outputs are discarded. A kernel that materializes those rows needs a separate sentinel rule to avoid an all-$-\infty$ softmax. Layer $\ell$ leaves the logical K/V data of lower layers intact. The cache manager can move physical pages while keeping the tokens and positions they represent.

The execution template here uses a common pre-norm decoder layer with grouped-query attention. Other architectures can substitute different normalization, position encoding, or MLP mechanisms while specifying their reads and writes just as precisely.

## 2.3 Tensors Through the Attention Sublayer

Let $H_q$ be the number of query heads, $H_{kv}$ the number of KV heads, and $d_h$ the head dimension. Assume $H_{kv}\mid H_q$. After normalization,

$$
\widehat R_\ell=\operatorname{Norm}_\ell(R_\ell)
\in\mathbb R^{B\times n\times d}.
$$

Linear projections followed by reshaping give

$$
Q_\ell\in\mathbb R^{B\times H_q\times n\times d_h},
$$

$$
K_\ell,V_\ell\in
\mathbb R^{B\times H_{kv}\times n\times d_h}.
$$

After applying the position mechanism, denote the queries and keys used in dot products by $\widetilde Q_\ell,\widetilde K_\ell$. For zero-based query head $0\le h<H_q$, define

$$
g(h)=\left\lfloor\frac{hH_{kv}}{H_q}\right\rfloor
$$

to identify its shared KV head. The score tensor is

$$
S_\ell[b,h,i,j]
=\frac{\langle\widetilde Q_\ell[b,h,i,:],
\widetilde K_\ell[b,g(h),j,:]\rangle}{\sqrt{d_h}}
+M[b,i,j].
$$

The causal mask contributes $-\infty$ when $j>i$. The padding mask contributes $-\infty$ at invalid keys. A valid query must have a nonempty visible set, and scores included in normalization must be finite real numbers. Check empty masks at construction time. Handle any NaN or positive infinity produced in computation as a numerical error.

Stable softmax subtracts the largest finite score in each row.

$$
A_\ell[b,h,i,j]
=\frac{\exp(S_\ell[b,h,i,j]-m_{bhi})}
{\sum_{k:\,S_\ell[b,h,i,k]>-\infty}
\exp(S_\ell[b,h,i,k]-m_{bhi})},
$$

Here $m_{bhi}$ is that row's largest finite score. Then

$$
O_\ell[b,h,i,:]
=\sum_j A_\ell[b,h,i,j]V_\ell[b,g(h),j,:].
$$

Concatenate the query heads and apply the output projection before updating the residual stream.

$$
U_\ell=R_\ell+\operatorname{OutProj}_\ell
(\operatorname{ConcatHeads}(O_\ell)).
$$

Kernels such as FlashAttention can avoid materializing all of $S_\ell$ and $A_\ell$. The tensor relations above still define their logical result. Optimization must preserve the mask, position, and head-sharing semantics. See [Sources](SOURCES.md#the-transformer-forward-pass-and-kv-data) for the underlying algorithms.

## 2.4 The MLP Sublayer and End-of-Layer State

One common gated MLP has the form

$$
G_\ell=\phi(\operatorname{Norm}(U_\ell)W_{g,\ell})
\odot(\operatorname{Norm}(U_\ell)W_{u,\ell}),
$$

$$
R_{\ell+1}=U_\ell+G_\ell W_{d,\ell}.
$$

The MLP applies the same weights independently at each position. The attention sublayer has already exchanged information across positions. An execution trace records the residual at the start of the layer, the attention update, the MLP update, and the residual at the end. All have shape $B\times n\times d$ and are added in a fixed order.

At the end of layer $\ell$, the logical state changes as follows.

$$
(R_\ell,G,M,P,C_{<\ell})
\longmapsto
(R_{\ell+1},G,M,P,C_{\leq\ell}).
$$

The newly added $C_\ell$ consists of that layer's keys and values at valid prompt positions.

## 2.5 Where the KV Cache Is Written

This volume uses the following cache contract.

```text
LayerCache[l][b] = {
    keys:   K_used_by_attention[H_kv, n_b, d_h],
    values: V_used_by_attention[H_kv, n_b, d_h],
    position_descriptors[n_b],
    layout_metadata
}
```

If the position mechanism rotates keys before attention, `keys` here denotes the rotated keys. An implementation that caches keys before rotation and transforms them at read time must record that difference in `layout_metadata`. Both contracts are valid. A cache from one cannot be reused directly under the other.

For example $b$ with valid length $n_b$, each layer's cache after prefill must satisfy

$$
\operatorname{len}(K_\ell^{(b)})
=\operatorname{len}(V_\ell^{(b)})=n_b.
$$

A physical implementation can page or quantize the cache, or allocate noncontiguous blocks for different sequences. For each example, logical slots are numbered $0,\ldots,n_b-1$ in valid token order. The slot also records the token's model position descriptor.

**Cache invariants 2.2**

1. Every layer has the same logical token length for a given sequence.
2. Each layer's K/V batch size, number of KV heads, and head dimension match the model configuration.
3. The mapping from cache slots to tokens and positions remains fixed during an attention read.
4. Padding remains invisible as historical positions.
5. The cache's model, adapters, position mechanism, precision, and layout version are compatible with the current decode call.

## 2.6 Prefill Pseudocode

The pseudocode keeps logical tensors separate from the physical cache.

```text
function prefill(input_ids, valid_mask, positions, model, cache_manager):
    assert_input_contract(input_ids, valid_mask, positions, model)
    attention_bias = build_attention_bias(
        valid_mask, positions, model.attention_rule
    )
    residual = embedding_lookup(model.embedding, input_ids)
    cache = cache_manager.allocate(
        batch_lengths(valid_mask), model.cache_layout
    )

    for l in 0 .. model.num_layers - 1:
        x = norm_l(residual)
        q, k, v = project_qkv_l(x)
        q_used, k_used = apply_position_l(q, k, positions)

        for b in 0 .. batch_size - 1:
            idx = valid_token_indices(valid_mask[b])
            cache.write_sequence(
                batch_index=b,
                layer=l,
                logical_slots=0 .. length(idx) - 1,
                position_descriptors=positions[b, idx],
                keys=k_used[b, :, idx, :],
                values=v[b, :, idx, :]
            )

        attn = causal_attention(
            q_used, k_used, v, attention_bias, valid_mask
        )
        residual = residual + output_projection_l(attn)
        residual = residual + mlp_l(norm_after_attn_l(residual))

    final = final_norm(residual)
    h_last = gather_last_valid_position(final, valid_mask)
    next_logits = unembedding(h_last)

    assert_cache_invariants(cache, valid_mask, model)
    return next_logits, cache, valid_lengths(valid_mask)
```

A fused kernel can carry out several steps at once. If two rows have validity masks `[1,1,0,0]` and `[1,1,1,1]`, read the first logits from columns $1$ and $3$ respectively, using zero-based indices.

## 2.7 The Prefix Conditioning the First Logits

After $L$ layers and the final normalization, the representation of the last valid prompt position for example $b$ is $h_b\in\mathbb R^d$. The vocabulary projection gives

$$
z_1^{(b)}=W_Uh_b+b_U\in\mathbb R^{|V|},
\qquad W_U\in\mathbb R^{|V|\times d}.
$$

These are the raw scores for the next position, conditioned on all and only the example's valid input tokens. At this point:

- The first output token still awaits selection.
- The cache contains only prompt positions.
- `next_logits` and the cache represent the same conditioning prefix.
- A service can expose prompt log probabilities by also reading logits at prompt positions. The first-step interface stays the same.

This is the prefill stage of [Convention 0.2 in the introduction](ch00_from_input_to_output.md#03-stages-and-their-outputs).

## 2.8 A Worked Tensor Shape Ledger

Use the following synthetic model.

```text
B = 1, n = 12, d = 8, L = 2
H_q = 2, H_kv = 1, d_h = 4, |V| = 20
```

Take the 12 tokens from [Chapter 1's fixture](ch01_text_tokens_context.md#16-an-input-fixture-you-can-work-out-by-hand). The logical shapes in each layer are:

| Object | Shape |
|---|---|
| Residual at the start of the layer $R_\ell$ | `[1, 12, 8]` |
| query | `[1, 2, 12, 4]` |
| Keys and values | `[1, 1, 12, 4]` each |
| Scores, if materialized | `[1, 2, 12, 12]` |
| Attention output before concatenation | `[1, 2, 12, 4]` |
| Residual at the end of the layer $R_{\ell+1}$ | `[1, 12, 8]` |

Together, the two layers' caches store

$$
2\times L\times n\times H_{kv}\times d_h
=2\times2\times12\times1\times4=192
$$

scalars. The first factor of 2 counts keys and values. Position 11 supplies the `[8]` vector projected to the first `[20]` logits. This ledger is independent of the parameter values. Use it to check reshaping, KV head mapping, and cache length.

## 2.9 Prefix Cache Reuse

If the token prefix of request $R'$ exactly matches the first $k$ tokens of cached request $R$, the system can reuse the K/V data at the first $k$ positions when all the following conditions hold.

1. The model weights, adapters, and layer configuration are the same.
2. Position numbering and positional transformation parameters agree.
3. The attention mask has the same semantics over the prefix.
4. Cache precision and layout are compatible.
5. The modality inputs affecting the prefix agree, and the reuse boundary stays outside any modal span that requires joint computation.
6. The cache tenant and access policy permit reuse.

A prefix hash can find cache candidates. Check immutable metadata before reusing a candidate. For instance, two requests can use the same token ID as an image placeholder and obtain different visual embeddings from different images or preprocessing configurations. Cross-user caches also have to prevent hit timing and cached contents from revealing private prefixes.

The system treats prefill as already complete for the first $k$ tokens and continues the forward pass on the suffix. The results should satisfy the declared numerical comparison criteria. If the entire prompt hits the cache, K/V data alone generally cannot supply the first logits. Reuse separately stored first logits, or reuse through the penultimate token and compute the last position.

To test whether reuse is correct, run a full forward pass and an incremental continuation for the same input, then compare results at the same position. The Model Engineering Wiki demonstrates both paths with a small model and compares cached continuation in a full model. [Checking a KV cache against a full forward pass](https://glenzli.com/books/ai-stuffs/position-cache/#cache-equivalence)

## 2.10 Numerical Reproducibility and Layer-by-Layer Checks

In a real-arithmetic abstraction, fixed parameters and inputs uniquely determine the tensors. Actual devices use low-precision multiplication, parallel reductions, approximations, and kernel selection. The following checks can locate the first layer where results diverge.

```text
for each layer l:
    compare shape and finite-value mask
    compare cache logical lengths and positions exactly
    compare residual checksum or sampled tensor values
    compare max_abs_error and relative_error against declared tolerance
compare final raw logits and top-ranked IDs
```

A digest quickly detects differences. A bitwise mismatch between floating-point tensors can have no effect on behavior. Conversely, matching the final top-1 token still leaves room for differences in the distribution or later samples.

A repeatable experiment fixes at least the model snapshot, adapters, three input tensors, numerical precision, device and kernel software versions, policy on nondeterministic reductions, cache layout, and comparison tolerance. Establish a baseline with a single batch and prefix reuse disabled, then enable batching and cache optimizations one at a time.

## 2.11 Prefill Failure Conditions

| Failure | Violated invariant | Typical symptom |
|---|---|---|
| Last rectangular column read for a right-padded example | First-step conditioning prefix | First logits for a short example come from padding |
| A layer skips a KV write | Equal logical lengths across layers | Shape error or silent misalignment at first decode |
| Position IDs restart at zero after reuse | Token-to-position mapping | Output changes on a cache hit |
| GQA query head mapped to the wrong KV head | Compatibility with model configuration | Logits diverge from the first layer |
| Padding keys left unmasked | Valid-position semantics | A result changes with batch composition |
| Reuse from a different adapter | Snapshot consistency | The prefix computation is contaminated |
| Fully masked query row passed to softmax | At least one finite score | NaN propagates to the logits |

The first logits are ready. The next step is [selecting the first token](ch03_logits_and_next_token.md).
