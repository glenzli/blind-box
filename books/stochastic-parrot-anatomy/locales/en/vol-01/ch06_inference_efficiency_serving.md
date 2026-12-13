# Chapter 6: Inference Efficiency and Model Serving

While one user uploads a long document, another user's answer may already be halfway through generation. The first request has to process the whole input. The second needs accelerator time for successive tokens as the answer arrives. A serving scheduler has to share compute between these workloads while keeping them from blocking each other more than necessary.

![Optimization layers in inference serving, from models to online requests](../../../vol-01/chapter_05/images/inference_speed_stack.svg)

## 6.1 Prefill and Decoding Are Different Workloads

With a cache miss, a decoder-only Transformer's **prefill** computes the input tokens' keys and values. The logits at the last valid input position can select the first output token. A **decoding** step usually feeds the newly selected token into the model, updates the cache, and computes the distribution for the next token. Chunked prefill and prefix reuse change how the input computation is scheduled. Speculative decoding can sometimes confirm several output tokens in one iteration.

| Stage | Tokens processed per iteration | Common resource characteristics | Main user-facing metric |
| --- | ---: | --- | --- |
| Prefill | Part or all of the input | Larger matrices and long-sequence attention | Time to first token, TTFT |
| Decoding | Usually one new token per request | Repeated reading of weights and KV, iteration scheduling | Inter-token latency / TPOT |

From the same point of observation, let $t_a,t_f,t_l,t_e$ denote request arrival, first token returned, last token returned, and request completion, respectively. Let $N_o$ be the number of output tokens. The TTFT below is defined only when a first token is actually returned.

$$
\operatorname{TTFT}=t_f-t_a,
\qquad
\operatorname{E2E}=t_e-t_a,
$$

$$
\operatorname{TPOT}=\frac{t_l-t_f}{N_o-1}
\quad(N_o>1).
$$

Finalization can take time after the last token and before the connection closes, so record $t_l$ separately. If streaming messages contain several tokens each, state whether a timestamp refers to a message or a token. Token throughput is the number of output tokens in an observation window divided by its wall-clock duration. Request **goodput** counts completed requests in that window that meet the latency or quality SLO, divided by wall-clock duration. Also report length distributions, concurrency, latency percentiles, and the failure rate.

## 6.2 Per-Layer Compute: Why the Stages Have Different Bottlenecks

Consider a dense decoder of width $d$ with MLP intermediate width $d_{ff}$. Set $H_qd_h=d$ and start with standard MHA and SwiGLU. Count one multiply-accumulate as one MAC and ignore biases, normalization, and lower-order terms.

### 6.2.1 Prefill

For length $T$, the query, key, value, and output projections take about $4Td^2$ MACs, and the three SwiGLU matrices take about $3Tdd_{ff}$ MACs. If attention computes all $T\times T$ scores and the weighted combination of values, the two together take about $2T^2d$ MACs. Adding these major matrix operations gives an estimate for one layer of

$$
C_{\mathrm{prefill}}^{(\ell)}
\approx4Td^2+3Tdd_{ff}+2T^2d.
$$

Causal attention uses only the lower triangle. Kernels that exploit that structure lower the constant in the quadratic term, while the order remains $\Theta(T^2d)$. If $d$ and $d_{ff}$ are large and $T$ is still on the order of the width or smaller, the linear projections can dominate compute. Quadratic scaling alone does not establish the runtime bottleneck at a given length.

### 6.2.2 Decoding

With a populated KV cache, feed one new token to the model and let $T$ be the length of the context it can read, including itself. This step computes logits for the following output token. Its approximate per-layer cost is

$$
C_{\mathrm{decode}}^{(\ell)}
\approx4d^2+3dd_{ff}+2Td.
$$

The first two terms process only the new token. Its attention query still takes dot products with all historical keys and combines the values, so that term grows linearly in $T$. With GQA or MQA, the query and output projections still cost about $2d^2$, while key and value projections fall from $2d^2$ to

$$
2dH_{kv}d_h.
$$

During decoding with a small batch, each step uses only a few new tokens but reloads many model weights. Arithmetic intensity,

$$
I=\frac{\text{number of operations}}{\text{bytes moved from high-bandwidth memory}}
$$

is consequently low, and memory bandwidth often limits performance before the device reaches peak FLOPs. A larger batch can serve more tokens for the same read of the weights, raising $I$ at a cost in queueing and tail latency.

These expressions compare matrix arithmetic. Estimating elapsed time also requires measuring bytes moved for weights and cache, communication between devices, and queueing for scheduling.

## 6.3 GPU Memory for the KV Cache

Recomputing the full prefix at every autoregressive decoding step recalculates past keys and values. The KV cache saves the existing states at each layer so a new token computes only its own keys and values and looks up the rest. Ignoring block metadata, alignment, and temporary workspace, its memory in bytes is approximately

$$
M_{\mathrm{KV}}
\approx2LBTH_{kv}d_hb,
$$

where $L$ is the number of layers, $B$ the number of concurrent sequences, $T$ the cached length of each sequence, $H_{kv}$ the KV head count, $d_h$ the head dimension, and $b$ the bytes per element. The initial factor $2$ counts keys and values.

For example, with $L=32,B=1,T=8192,H_{kv}=8,d_h=128,b=2$,

$$
M_{\mathrm{KV}}
=2\times32\times8192\times8\times128\times2
=2^{30}\ \text{bytes}=1\ \text{GiB}.
$$

Keeping other quantities fixed and using MHA with $H_{kv}=32$ gives $4$ GiB. At concurrency $B=16$, the two amounts are about $16$ GiB and $64$ GiB, respectively. Model weights, activations, allocator reservations, and communication buffers are additional.

The formula assumes equal cached request lengths. If requests have lengths $T_i$, there is no prefix sharing, and only actual elements count, replace $BT$ with $\sum_{i=1}^B T_i$. For block alignment, duplicated storage, or shared prefixes, account for actual occupancy separately.

![Context length and KV-cache memory use](../../../vol-01/chapter_03/images/kv_cache_memory_curve.png)

## 6.4 Paged KV Management

Reserving a contiguous region of GPU memory for the maximum possible length of each request leaves much of it unused when outputs finish early. Growing contiguous allocations just as needed can cause external fragmentation and require copying. Paging divides logical token positions into fixed-size blocks and uses a per-request block table to map them to noncontiguous physical blocks.

A growing request only needs another physical block. Internal fragmentation in the last block is less than one block. Several branches with the same prefix can point their logical pages to the same read-only physical block and allocate a new block on the first divergent write. The page in PagedAttention is a KV memory-management abstraction. Attention visibility is determined separately.

The scheduler must handle the following state:

```text
waiting -> prefill -> decode -> finished
             |          |
             +-> preempted / swapped / recompute <-+
```

When physical blocks run out, it can reject a new request, pause and swap out KV, reclaim the blocks and later recompute the prefix, or preempt a low-priority request. Each option trades off throughput, latency, and extra computation. For PagedAttention and vLLM, see [Kwon et al., 2023](SOURCE_NOTES.md#user-content-ref-kwon-pagedattention-2023).

## 6.5 Continuous Batching and Scheduling

GPUs benefit from large matrix operations, but requests arrive at different times and can have unknown input and output lengths. Static batching waits for the entire batch, so long requests can hold up short ones. **Continuous batching** rebuilds the active batch each decoding iteration. Finished requests leave, and waiting requests enter as resources permit.

In each iteration, a scheduler usually enforces both a token budget and a KV block budget and considers:

- request priority, wait time, and service level
- input length, current context, and maximum output limit
- competition between prefill and decoding for compute
- batching compatibility of adapters, quantized artifacts, and parallel topologies
- cancellation, timeouts, client disconnections, and streaming backpressure
- whether preemption keeps, swaps out, or recomputes KV

If a long prefill occupies the whole device at once, it can block interactive requests that are decoding. **Chunked prefill** splits the input into token blocks and budgets those tokens alongside decoding tokens in each iteration. It improves fairness across iterations, at the possible expense of more scheduling steps and kernel launches.

A policy that raises overall throughput can worsen the latency of a long or low-priority request, or raise P99 latency. Tie scheduling results to request arrivals and length distributions. A peak at one batch size cannot describe that behavior.

## 6.6 Quantization and Low Precision

### 6.6.1 Affine Quantization

For integer codes $q_{\min}<q_{\max}$, if real zero must be represented exactly, extend the observed range to $[x_{\min},x_{\max}]$ so it includes zero. In other words, choose the smaller of the observed minimum and zero as $x_{\min}$, and the larger of the observed maximum and zero as $x_{\max}$. If $x_{\min}<x_{\max}$, one can take

$$
s=\frac{x_{max}-x_{min}}{q_{max}-q_{min}},
\qquad
z=\operatorname{clip}\left(
\operatorname{round}\left(q_{min}-\frac{x_{min}}s\right),
q_{min},q_{max}\right),
$$

$$
q=\operatorname{clip}
\left(\operatorname{round}(x/s)+z,q_{min},q_{max}\right),
\qquad
\widehat x=s(q-z).
$$

Here $z$ is also constrained to be a representable code in the integer interval. With rounding to nearest and no clipping, the error satisfies $|x-\widehat x|\le s/2$. Outside the range covered by the grid, the error also includes the clipping distance. For example, if the observed range is $[1,2]$ and one simply divides its width $1$ by $255$ and clips the zero point to the unsigned lower bound $0$, the representable range becomes $[0,1]$. Computing the scale using $[0,2]$ covers this calibration range.

Only an all-zero tensor yields a constant interval after the extension. In that case, choose any positive scale and code every element as $z$ for exact reconstruction. If an implementation handles constant tensors separately, a nonzero constant $x_c$ can also be represented by a same-sign code difference $q_c-z$ with $s=x_c/(q_c-z)>0$, or stored on its own. Symmetric quantization fixes the zero point and bases the scale on the maximum absolute value. Asymmetric quantization can use more of the integer range for a shifted distribution.

### 6.6.2 Granularity and Quantized Objects

Scales can be computed for a whole tensor, one output channel, or groups of weights. Finer granularity generally lowers local error while increasing scale metadata, addressing, and kernel complexity. Distinguish these approaches.

| Scheme | Object in low precision | Main benefits and risks |
| --- | --- | --- |
| Weight-only | Model weights | Reduces storage and weight bandwidth while keeping activations at higher precision |
| Weights and activations | Weights and matrix inputs | Can use integer or low-precision tensor cores, with more difficult activation outliers |
| KV quantization | Keys and values in the cache | Directly reduces memory under long contexts and concurrent requests. Errors enter later attention across layers and positions. |
| Quantization-aware training | Simulated quantization during training | Can adapt to quantization error and requires additional training and artifact management |

Saying a model is 4-bit leaves key details open: the quantized object, group size, calibration data, accumulation precision, and kernel. Smaller files do not guarantee faster execution. On a device without a suitable kernel, unpacking and dequantization can offset bandwidth savings.

Verification should at least compare task quality, long-context stability, extreme logits, throughput, TTFT, TPOT, and measured peak GPU memory. GPTQ, SmoothQuant, and AWQ exemplify different post-training approaches to weight-only or weight-and-activation quantization. See the [volume sources](SOURCE_NOTES.md).

![Trade-offs among quantization precision, model quality, and resource consumption](../../../vol-01/chapter_05/images/quantization_tradeoff.png)

## 6.7 Speculative Decoding That Preserves the Target Distribution

Let $p$ be the target model's next-token distribution at the current prefix and $q$ the cheaper draft distribution, both on the same finite vocabulary. These are the distributions actually used in decoding, for example after their respective temperature and truncation operations and renormalization. The draft first proposes $x\sim q$, so the sampled $x$ satisfies $q(x)>0$. The exact correction for one step is as follows.

1. Accept $x$ with probability

   $$
   a(x)=\min\left(1,\frac{p(x)}{q(x)}\right)
   $$

2. If it is rejected, resample from the residual distribution

   $$
   p_{\mathrm{res}}(v)
   =\frac{[p(v)-q(v)]_+}{\sum_u[p(u)-q(u)]_+}
   $$

   where $[z]_+=\max(z,0)$. If the denominator vanishes, $p=q$ and rejection has probability zero, so the residual distribution need not be defined.

Why does this preserve $p$? The probability that candidate $v$ appears through acceptance is

$$
\mathbb P(\text{propose }v\text{ and accept})=\min(q(v),p(v)).
$$

When $q(v)>0$, multiply by the acceptance probability. When $q(v)=0$, this path has zero mass.

The total probability of rejection is $\sum_u[p(u)-q(u)]_+$. When positive, multiplying it by $p_{\mathrm{res}}(v)$ adds back $[p(v)-q(v)]_+$. The two contributions sum to exactly $p(v)$.

For example, on vocabulary $(A,B,C)$, take $q=(0.75,0.25,0)$ and $p=(0.50,0.25,0.25)$. Acceptance supplies $(0.50,0.25,0)$. Rejection carries the remaining $0.25$, all of it assigned to $C$. Thus the output gives $C$ the positive probability specified by the target even though the draft never proposes it.

The actual algorithm asks the draft for $\gamma$ tokens at once, evaluates $p_i$ for the candidate prefixes in parallel with the target, and corrects them from left to right. At the first rejection, it samples from the residual and discards the remaining proposals. As long as the preceding proposals were accepted, the current proposal is still a next-token draw from the matching $q_i$ at the same prefix. If all are accepted and no stopping condition has been reached, draw one extra token from the target distribution at the next position. The conditional distribution at every emitted position matches direct target sampling. The full sequence uses the same stopping rule, such as stopping on an end token.

A heuristic such as accepting any sufficiently high score for speed loses this equality of distributions. The gains depend on draft cost, accepted length, verification batch size, and hardware utilization. If candidates are often rejected, drafting can cost more than it saves. See [Leviathan et al., 2023](SOURCE_NOTES.md#user-content-ref-leviathan-speculative-2023). Medusa, EAGLE, and multi-token prediction heads change how candidates are generated. Their verification rules need their own analysis to establish whether they exactly preserve the target distribution.

## 6.8 Parallelism Across Devices and Communication Costs

A large model may not fit on a single accelerator. The parallelization strategies split different objects.

| Strategy | What is split | Typical communication and constraints |
| --- | --- | --- |
| Data parallelism | Requests and model replicas | Route requests. Each replica keeps its weights. |
| Tensor parallelism | Rows or columns of a layer's matrices | Per-layer all-reduce or all-gather, sensitive to interconnect latency |
| Pipeline parallelism | Consecutive groups of layers | Send activations between stages. Small batches can leave pipeline bubbles. |
| Expert parallelism | MoE experts | All-to-all token dispatch and collection can create hotspots. |
| Context or sequence parallelism | Long sequences or KV | Ring or collective communication as required by attention |

Data-parallel inference needs no gradient synchronization. KV, adapters, and request queues must still be placed across replicas. Tensor parallelism reduces the weights stored per device and adds repeated communication across several layers for each token. With insufficient interconnect bandwidth, several devices can be slower than one.

An MoE has more total parameters than it uses for each token, but a routed token has to reach the device hosting its expert. Uneven expert loads and tail latency in all-to-all communication affect iteration time, so active FLOPs alone cannot predict throughput.

## 6.9 Separate Prefill and Decoding, and Prefix Reuse

Prefill is often arithmetically intensive, while decoding is often demanding on memory bandwidth and scheduling. Serving systems can assign them to separate resource pools. A disaggregated deployment must transfer every layer's KV. If the transfer time approaches the queueing time saved, the benefit disappears. Both sides must also agree on the model version, adapter, KV precision, positional encoding, and cache layout.

KV computed for the same prefix can be reused across a shared system prompt, a long document prefix, or branches of generation. For reuse, verify the inputs and configuration that affect the tensors, such as token IDs, positions, attention masks, model versions, and adapters. With image or audio inputs, also verify the media representations and preprocessing. Cache access must respect the applicable data-isolation permissions.

![Efficiency trade-offs among long-sequence attention methods](../../../vol-01/chapter_03/images/attention_efficiency_frontier.svg)

## 6.10 Correctness and Recovery in Online Systems

During a rolling update, a follow-up request in the same conversation that is routed to an incompatible [deployment version](ch12_model_data_lifecycle.md) must rebuild its KV cache. After an interrupted stream, resuming the same output requires continuing with the relevant model configuration, the committed token prefix, and the sampling state, and rebuilding equivalent KV when necessary. Deduplicate retransmitted token events by request identifier and token sequence number. If the service chooses to generate another answer from scratch, mark it as new output so it is not appended to the half-answer already delivered.

## 6.11 Why One Long Input Slows Other Requests

Replay the same requests with chunked prefill enabled and disabled, holding arrival times, model, and decoding configuration fixed. Once the long request enters the queue, record both its time to first token and the inter-token latency of short requests already decoding. If their pauses grow, runtime records can distinguish queueing delay, compute and scheduling from chunking prefill, and the cost of restoring or recomputing evicted KV.

The [volume sources](SOURCE_NOTES.md) collect the cited work on FlashAttention, PagedAttention and vLLM, GPTQ, SmoothQuant, AWQ, and exact speculative decoding.
