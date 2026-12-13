# Introduction: From Input to Output, a Map of Execution

Start by sending a question.

> In one sentence, explain why the sky usually looks blue.

The application first adds message roles, and the tokenizer converts the result to integers. At the end of prefill, the model supplies the first raw logits. The decoder then selects a token. Text can appear on screen once detokenization produces bytes safe to send. A tool call adds a separate execution path through an external system.

## 0.1 A Request Is a Structured Object

A request includes at least the following versioned objects.

```text
Request = {
    request_id,
    messages,
    model_snapshot,
    template_version,
    tokenizer_version,
    generation_config,
    runtime_limits,
    tool_catalog?,
    client_metadata?
}
```

`messages` holds structured messages that still await prompt rendering. `generation_config` determines temperature, sampling truncation, stopping criteria, and the output limit. `runtime_limits` governs timeouts, queues, resources, and cancellation. `tool_catalog` declares the tool interfaces visible to this call. A mutable model alias alone cannot uniquely identify `model_snapshot`.

**Definition 0.1 (Execution instance).** An execution instance consists of the request object, the resolved versioned artifacts, the initial random-source state, and an identifier for the runtime environment. Identical user text in two interfaces can belong to different execution instances.

## 0.2 Five Kinds of State

The execution path exposes several kinds of state.

| State | Typical contents | Primary owner |
|---|---|---|
| Application state $A$ | Messages, templates, retrieval results, tool descriptions, truncation policy | Application runtime |
| Model state $M$ | Token IDs, positions, hidden states, KV cache, raw logits for the next step | Inference engine |
| Decoding state $D$ | Selected tokens, counters, constraint automata, random-number cursor, stop matcher | Decoder |
| Transport state $S$ | Unsent bytes, event sequence numbers, backpressure, connection and cancellation state | Streaming service |
| External state $W$ | Files, databases, remote APIs, devices, and their transaction state | Tool executor and external system |

Text-only generation typically updates $A,M,D,S$. If external objects include billing, access logs, or product memory, a text-only request may also change $W$. A write tool brings a specific external business object into the execution path. These five kinds of state help locate the first divergence.

## 0.3 Stages and Their Outputs

A decoder-only text generation run has the following stages.

| Stage | Input | Main output | What is still pending |
|---|---|---|---|
| Request normalization | Network bytes, API parameters | Validated request object | Model input |
| Context rendering | Messages, templates, tool schemas | Text, control symbols, or explicit token segments | Final input tensors |
| Tokenization | Rendered input, tokenizer | `input_ids`, masks, position IDs | Neural network computation |
| Prefill | Input tensors, model parameters | First-step logits, prompt KV cache | Selection of an output token |
| Token selection | Logits, processors, decoding state | One token ID | The token may still need to enter the cache or reach the interface |
| Decode | Previously selected token, old cache | New cache, next-step logits | Selection of the following token |
| Streaming | Tokens, detokenization and stop state | Ordered byte events | The client may still need to draw them |
| Termination and cleanup | Stop reason, resource handles | Terminal event, usage, released resources | External side effects may persist |

The table distinguishes selecting a token from using it to compute the next step. This volume uses the following convention.

**Convention 0.2 (Decoding step order).** The selection of output token $t$ proceeds as follows.

1. The KV cache represents the prompt $x_{1:m}$ and the processed outputs $y_{1:t-1}$.
2. The current logits $z_t$ score the next token conditional on that same sequence.
3. The decoder uses $z_t$ to select $y_t$.
4. If $y_t$ triggers termination, the model can skip processing it. Otherwise, `decode_one(y_t)` writes it to the cache and produces $z_{t+1}$.

After prefill, the cache length is $m$. Selecting the first token leaves it short of $m+1$. Only the next model call brings it to $m+1$. An engine can pipeline these actions while preserving their logical dependencies.

## 0.4 A Minimal Event Timeline

An individual component can use monotonically increasing event numbers. The following is one valid ordering for a text-only run.

```text
e00 request.accepted
e01 request.normalized
e02 context.rendered
e03 input.tokenized
e04 prefill.started
e05 prefill.completed          # cache covers prompt; logits_1 ready
e06 token.selected(step=1)
e07 stream.delta(seq=0)?
e08 decode.completed(step=1)   # cache now includes y_1; logits_2 ready
...
eNN generation.finished(reason=...)
eNN+1 resources.released
```

Time differences within a single clock domain can measure latency. Per-component numbers establish local order, while explicit parent-child links or correlation records establish cross-component dependencies. In asynchronous systems, `stream.delta` can overlap the next device computation. See [Sources](SOURCES.md#distributed-event-correlation) for the standards behind passing trace and span identifiers across services.

A minimal event record contains the following fields.

```text
Event = {
    trace_id,
    event_id,
    parent_event_id?,
    component,
    event_type,
    monotonic_time,
    payload_schema_version,
    payload
}
```

Long-term logs can hold versions, shapes, lengths, digests, and authorized samples in place of sensitive text and full tensors. A record is sufficient if it can locate the first divergence.

## 0.5 Three Execution Boundaries

An output can cross three distinct boundaries.

1. **Application boundary.** The user interface, message permissions, templates, retrieval, tool catalog, and service configuration.
2. **Model boundary.** Concrete input tensors enter a parameterized forward computation that produces logits, a noise prediction, or a vector field.
3. **External boundary.** The executor reads, writes, sends, or moves external objects.

The model can propose sending an email, and the runtime can parse and authorize that proposal. Whether the email has been sent depends on the commit state reached by the external service under its documented contract. Acceptance may only place the request in a queue. Chapter 6 distinguishes acceptance, commitment, and an unknown outcome.

## 0.6 Four Levels of Reproducibility

Matching parameters establishes only part of the execution. This volume distinguishes four targets.

1. **Input reproduction.** The normalized request, rendered bytes, and token IDs match.
2. **Model reproduction.** Raw logits or update tensors match within declared tolerances at each step.
3. **Selection reproduction.** Processor order, the random algorithm, and random-number consumption match, yielding the same tokens or state updates.
4. **System reproduction.** Queueing, streamed events, cancellation outcomes, and tool results also match.

Reproduce one layer at a time by fixing the upstream input and comparing downstream results. The same tokens and weights can yield different logits at different precisions. Even with fixed logits, changing the order of top-p and temperature can change the candidate set. Conversely, different logits can lead to the same final sequence. Reproducing a system trace also requires control over external dependencies such as tool results.

**Proposition 0.3 (Abstract determinism in a fixed environment).** Fix the request, all runtime artifacts, the initial state, and the random source. Let $\omega_{\mathrm{env}}$ record the external events observed by the runtime, such as scheduling grants, clock readings, cancellations, and transport outcomes, along with their order of delivery. If the state transitions for normalization, numerical computation, selection, stopping, and transport are fixed and deterministic, the logical text-only trace is unique.

**Proof.** The initial state is fixed. Given the current state and the external events delivered at a step, the deterministic transition yields a unique next state and a unique set of logical events for that step. If a step reads pseudorandom numbers, its current state already fixes the state of the random source. Induction over the steps establishes uniqueness of the logical trace.

A different cancellation or transport event can lead to a different terminal state. Bit-for-bit replay on a GPU service also depends on its numerical and scheduling conventions.

## 0.7 Invariants Used in This Volume

The following invariants recur throughout the volume.

1. `input_ids` must be traceable to the exact template and tokenizer artifacts.
2. Every layer's KV cache contains the same set of logical positions, and keys and values have equal lengths.
3. At the start of a step in Convention 0.2, the cached sequence matches the prefix on which the current logits are conditioned.
4. Processors read and update decoding state only in the declared order.
5. The streamed bytes sent so far form a safe prefix of the detokenized selections.
6. `finished`, `cancelled`, and `failed` are terminal states. No ordinary deltas may be sent after termination.
7. A tool proposal can execute only after parsing, validation, and authorization.
8. Once a write crosses its commit boundary, canceling the model request leaves the external commit in place.

## 0.8 Locating a Failure

When two final outputs differ, compare intermediate results in execution order to find the first difference.

```text
request object
-> rendered bytes/control symbols
-> token IDs and positions
-> prefill logits
-> processed candidate distribution
-> selected token
-> cache after decode
-> emitted bytes
-> client display
```

<a id="09-阅读路线与学习目标"></a>

If the raw logits match and the candidate sets differ, start with the processors. If the selections match and the displayed text differs, check detokenization, stop matching, and transport in that order. For a tool call, compare the proposal, authorization, execution, commitment, and return of the result. The external commit can precede the displayed text. [The three traces in Chapter 7](ch07_end_to_end_traces.md) show the comparisons in order.
