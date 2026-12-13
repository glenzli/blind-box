# Chapter 4: The Decoding Loop, Streaming, and the Termination State Machine

Selecting a token may send bytes to the interface or stop the loop immediately. If the client cancels at that point, the device might already be computing the next step. Follow the model computation, text delivery, and request termination separately.

## 4.1 The Request Lifecycle

The diagram shows the allowed transitions for a text request.

```text
CREATED -> QUEUED -> PREFILLING -> DECODING -> DRAINING -> FINISHED
CREATED / QUEUED / PREFILLING / DECODING / DRAINING -> FAILED
CREATED / QUEUED / PREFILLING / DECODING / DRAINING
    -> CANCEL_REQUESTED -> CANCELLED
```

The runtime can register cancellation while the device continues its current computation to a safe cleanup point. The states have the following meanings.

| State | Established fact | Permitted next actions |
|---|---|---|
| `CREATED` | The request object exists | Validate, reject, or enqueue |
| `QUEUED` | No model execution slot is occupied yet | Schedule prefill, cancel, or time out |
| `PREFILLING` | Computation of the prompt cache is underway | Complete, fail, or register cancellation |
| `DECODING` | Next-step logits are ready or being computed | Select, decode, or register cancellation |
| `DRAINING` | Token selection has stopped. Safe bytes or a terminal event still need handling | Queue the terminal event, handle connection failure, or register cancellation |
| `CANCEL_REQUESTED` | Cancellation is accepted and resources may still be active | Clean up at a safe point |
| `FINISHED` | A normal finish reason is final | Read the result only |
| `CANCELLED` | The cancellation outcome is final | Read partial results or metadata only |
| `FAILED` | The error state is final | Read the error or partial results only |

`FINISHED`, `CANCELLED`, and `FAILED` are mutually exclusive and irreversible. Ordinary text deltas cannot be sent after the request enters one of these terminal states.

## 4.2 State at the Start of a Step and the Off-by-One Convention

Let $x_{1:m}$ be the prompt and $y_{1:t-1}$ the already-selected output. Just before selection $t$, define the following state.

```text
StepState_t = {
    cache,                  # covers x[1:m] + y[1:t-1]
    raw_logits_t,           # next-token logits for the same prefix
    decoder_state_t,
    detokenizer_state_t,
    stop_buffer_t,
    stream_sequence_number,
    lifecycle = DECODING
}
```

Normalizing the raw logits over the full vocabulary gives the base model's conditional distribution

$$
p_\theta(y_t\mid x_{1:m},y_{1:t-1}).
$$

The actual decision also incorporates the processors and selector from Chapter 3. After choosing $y_t$, there are two paths.

1. If EOS, a stop string, a length limit, cancellation, or an error terminates the request, there is no need to compute $z_{t+1}$.
2. If generation continues, `decode_one` appends the K/V data for $y_t$ to logical slot $m+t-1$ and returns $z_{t+1}$. With consecutive numbering from zero, the position ID equals the logical slot number. Other position rules use the cache's next position descriptor.

There can be $1$ more selected tokens than output tokens in the cache. If the current token terminates the run, that difference remains when computation ends. The trace should distinguish `token.selected(t)` from `decode.completed(t)`.

## 4.3 A Complete Single-Path Loop

The reference loop uses EOS, byte-level stop strings, grammar constraints, length limits, and runtime signals. The output count includes selected control tokens, and the context limit applies to the sum of the prompt length and the number of selected outputs.

```text
function generate(request):
    stream = init_ordered_stream()
    resources = new_resource_owner()
    try:
        normalized = normalize_request(request)
        transition(CREATED, QUEUED)
        inputs = assemble_input(normalized)
        check_cancel_or_deadline()
        transition(QUEUED, PREFILLING)
        logits, cache = prefill(inputs, resources)
        decoder = init_decoder_state(normalized.generation_config)
        text = init_incremental_detokenizer()
        stopper = init_stop_matcher(normalized.stop_sequences)
        transition(PREFILLING, DECODING)

        selected_count = 0
        if grammar_requires_termination(decoder.grammar_state):
            finish_reason = "grammar_complete"
        else:
            finish_reason = limit_reason(selected_count, inputs.valid_length, normalized)
        while finish_reason is none:
            check_cancel_or_deadline()
            token, decision_record = propose_selection(logits, decoder)
            register_selection_or_raise(token, decision_record)
            decoder.consume_selection(token, decision_record)
            selected_count += 1

            if token_is_eos(token):
                finish_reason = "eos"
                break

            safe_bytes, stop_hit = stopper.push(text.push(token))
            stream.enqueue_delta_if_active(safe_bytes)
            if stop_hit:
                finish_reason = "stop_sequence"
            elif grammar_requires_termination(decoder.grammar_state):
                finish_reason = "grammar_complete"
            else:
                finish_reason = limit_reason(
                    selected_count, inputs.valid_length + selected_count, normalized
                )
            if finish_reason is not none: break

            check_cancel_or_deadline()
            logits, cache = decode_one(token, cache, position=cache.next_position)
            record decode.completed(cache.logical_length)

        check_cancel_or_deadline()
        transition(DECODING, DRAINING)
        if finish_reason == "stop_sequence":
            text.discard_pending_after_stop()
            stopper.discard_from_first_match()
        else:
            safe_bytes, final_stop_hit = stopper.push(text.finish())
            stream.enqueue_delta_if_active(safe_bytes)
            if final_stop_hit:
                finish_reason = "stop_sequence"
                stopper.discard_from_first_match()
            else:
                stream.enqueue_delta_if_active(stopper.flush_unmatched_suffix())
        check_cancel_or_deadline()
        return stream.finish_once(FINISHED, finish_reason)
    catch CancelRequested:
        discard_pending_output()
        return stream.finish_once(CANCELLED, "cancelled")
    catch ExecutionError as error:
        discard_pending_output()
        return stream.finish_once(FAILED, error.reason)
    finally:
        resources.release_once_at_safe_point()
```

Before the first selection, check whether the grammar already requires termination, as it can when the empty string is valid and the protocol delivers as soon as it reaches an accepting state. Otherwise, `limit_reason` checks the output budget first and then the context limit. Take the valid 12-token prompt from Chapter 7 and set its output budget to zero. The reference loop still completes prefill, the logical cache length stays at 12, and there are zero selected tokens and ordinary deltas. With no immediate grammar completion, cancellation, or timeout, the only terminal event has sequence number 0 and reason `max_output_tokens`. On normal termination, any tail the detokenizer emits still passes through stop matching. If a stop string has already matched, discard everything from the start of the match, including any incomplete character tail.

One coordinator decides cancellation, deadlines, selection registration, delta enqueueing, and terminal enqueueing. `propose_selection` prepares only a candidate and its proposed next random state. The selection history and random cursor advance only once registration succeeds. If cancellation was registered first, `register_selection_or_raise` raises `CancelRequested`. If the deadline came first, it raises `ExecutionError` with reason `deadline_exceeded`. Neither case increments the selected count. Once cancellation is registered, no new deltas are enqueued. Previously enqueued deltas are delivered in order. Enqueueing skips empty byte fragments. A missed deadline enters `FAILED` with reason `deadline_exceeded`. An error keeps the enqueued safe prefix and discards the uncommitted tail. `finish_once` checks registered cancellation and the deadline as part of the same decision that finalizes the state and appends the terminal event. A late cancellation leaves a finalized state intact. If the connection closed, the server can retain the final state locally. Model resources are released when device execution reaches a safe point. For a stop sequence of token IDs, hold any suffix that could still form the sequence before detokenizing it.

## 4.4 Model Transitions in Single-Token Decode

After the $t$th token is selected, if generation continues, the model gets one new position.

```text
new_input_id : int[B_active, 1]
position     : int[B_active, 1]
old_cache    : per-sequence lengths m_b+t_b-1
```

The active batch contains only requests still generating in this iteration. At layer $\ell$, compute the query, key, and value at the new position for each example $b$. That query reads the old and current K/V at this layer in the same sequence. The current key and value are written to logical position $m_b+t_b-1$. Examples can have different cache lengths, so page tables or sequence IDs must preserve ownership. After all layers finish, the new hidden state is projected to next-step logits.

With $L$ layers, $H_{kv}$ KV heads, and head dimension $d_h$, selecting and processing an ordinary token adds

$$
2LH_{kv}d_h
$$

scalars to the logical cache. Total cache size grows linearly with processed context length. Volume I covers physical paging, continuous batching, and device parallelism. These optimizations must preserve logical token order and cache invariants. See [Sources](SOURCES.md#cache-management-and-continuous-batching) for serving systems.

## 4.5 Incremental Detokenization

The detokenizer maintains its own byte state.

```text
DetokenizerState = {
    token_history_suffix,
    undecoded_bytes,
    normalization_or_cleanup_state
}
```

For instance, the Chinese character 蓝 (“blue”) is encoded in UTF-8 as the three bytes `E8 93 9D`. If successive tokens produce `E8 93` and `9D`, the first cannot yet display the character. Some tokenizers also use neighboring tokens to decide how to handle spaces. With the same cleanup rules and normal termination, combining all deltas with the flushed tail should agree with batch detokenization.

$$
\operatorname{concat}(\text{all detokenized chunks},\text{flushed suffix})
=\operatorname{Decode}(y_{1:T})
$$

This comparison concerns detokenization before stop matching and transport. Use the same control-token filtering rules on both paths.

## 4.6 Matching Stop Strings Across Token Boundaries

Stopping conditions can operate at the token or byte and text level.

- EOS or a special end token: terminates on selection and is usually hidden.
- Stop token sequence: matched against the token ID stream.
- Stop byte or text sequence: matched against the byte stream after incremental detokenization.
- Grammar acceptance: determined by the constraint automaton.
- Length, deadline, cancellation, and errors: determined by the runtime.

A stop string must be a nonempty, valid UTF-8 string. The detokenizer reads bytes in order and passes each complete valid character's encoding to the stop matcher. The buffer retains the longest suffix that could still extend to a stop string. Earlier bytes are safe to send. Invalid encoding or an incomplete character at normal draining ends the request with `text_decode_error`. Once a match is found, the remaining bytes are discarded. [UTF-8 encoding rules](https://www.rfc-editor.org/rfc/rfc3629.html#section-3)

The following fixture is small enough to check by hand.

```text
token 101 -> bytes "AB"
token 102 -> bytes "CD"
stop sequence = "BCD"
```

After selecting token 101, `A` can be sent and `B` stays in the stop buffer. After token 102 is selected, the buffer holds `BCD`, a complete match. None of those three stop bytes are sent, so the final response is `A`. If the service had sent `AB` after the first selection, hiding the stop string would require a client rollback.

Several stop strings can match within the same newly received byte block. The reference rule examines stream positions in byte order and takes the first-ending match. For a shared end position, it takes the longest match, then uses configuration order for any remaining ties. This finds the same stopping point whether bytes arrive together or in several chunks.

## 4.7 An Ordered Streaming Protocol

Model selection, server transmission, and client rendering have separate timelines. A minimal protocol can send:

```text
response.start(request_id, model_snapshot)
response.delta(sequence_no=0, bytes=...)
response.delta(sequence_no=1, bytes=...)
...
response.completed(sequence_no=N, finish_reason, usage)
```

The protocol has the following invariants.

1. `sequence_no` increases strictly and is unique within each request.
2. Delta concatenation follows sequence numbers regardless of network arrival order.
3. At most one terminal event occurs, after all ordinary deltas.
4. If replay is permitted after reconnecting, the client deduplicates by `(request_id, sequence_no)`.
5. An interrupted connection must not be recorded as model EOS.

Client rendering may also combine multiple deltas in one frame, so a visible pause does not establish the time between model selections. Record queue, prefill, decode, stop-buffer, and transmission timings separately.

## 4.8 Backpressure and Buffer Limits

When the client reads slower than the model generates, the service has three basic options.

1. Pause further decoding for the request.
2. Continue generation and buffer the output at the server.
3. Cancel or fail once the buffer limit is exceeded.

The first limits memory use at the cost of utilization. The second preserves model throughput and requires a bounded buffer. The third needs a finish or error reason distinct from a model stop. Network buffering must have a bound. Any dropped delta invalidates a claim that the full text was returned.

If the scheduler suspends a request or swaps out its KV data, the logical `StepState` remains the same. Resume from the same token, position, decoding state, and RNG cursor. Physical preemption preserves the current generation.

## 4.9 Precise Cancellation Semantics

Cancellation has at least three distinct moments.

1. **Requested.** The client or system controller sends a cancellation signal.
2. **Observed.** The gateway or scheduler marks the request `CANCEL_REQUESTED`.
3. **Effective.** No new model steps are scheduled, and the final state becomes `CANCELLED`. Device resources still in use are released at a safe point.

An application generally cannot roll back an individual GPU kernel at an arbitrary instruction. A kernel already running during prefill or decode may finish after cancellation. Discard its result and send no more generated text once cancellation is final. A connection disconnect can also have different semantics from cancellation. The service may continue for caching, billing, or background work, and the protocol must specify what happens.

A deadline is a separate termination reason driven by time policy. An implementation may share safe points and cleanup with user cancellation, while preserving `deadline_exceeded` instead of relabeling it `cancelled`. Text-only cancellation affects computation and returned bytes. Previously triggered external effects persist according to [the commit boundary in Chapter 6](ch06_tools_runtime_boundary.md#67-reads-writes-and-unknown-outcomes).

## 4.10 Finish Reasons and Resource Cleanup

Use an enumeration for finish reasons.

```text
eos
stop_sequence
grammar_complete
max_output_tokens
context_limit
cancelled
deadline_exceeded
content_interrupted
model_error
text_decode_error
transport_error
```

`transport_error` records a failure in the return channel. The model computation may still have succeeded. `content_interrupted` marks an interruption at the policy layer, which has its own reason distinct from EOS. Usage fields must say whether they count tokens selected, processed, or returned. Stop strings and EOS can make those counts differ.

Release the cache, batch slot, RNG state, stream buffer, and tracing handles exactly once. A cleanup failure can be logged in the background. A terminated output stream stays closed.

## 4.11 Two Minimal Reproduction Experiments

**Experiment A: A stop string across tokens.** Use tokens 101 and 102 and the stop string `BCD` from Section 4.6. Assert this event order.

```text
selected(101) -> delta("A") -> decode(101)
-> selected(102) -> stop_hit("BCD") -> completed(stop_sequence)
```

Under Section 4.3's ordering, the returned bytes are exactly `A`. Token 102 is not cached and no further token is selected. Now use successive tokens producing `E8 93` and `9D` to match the stop string 蓝 (“blue”). Neither step sends a delta and the second reports `stop_sequence`. A configuration containing only `93 9D` as a stop string should be rejected.

**Experiment B: Cancellation during decode.** Inject a cancellation after `decode.started(step=3)` and before `decode.completed(step=3)`. Allow the device to finish the current step, then assert the following.

1. There is no `token.selected(step=4)` event.
2. The final state is `CANCELLED`.
3. No deltas follow the terminal state.
4. The cache and batch slot are eventually released exactly once each.
5. The prefix already sent remains intact and no spurious rollback event is sent.

## 4.12 Failure Conditions and Observations

| Failure | Violated invariant | Observable result |
|---|---|---|
| EOS goes through ordinary detokenization and is displayed | Control-token termination order | Control text appears in the interface |
| Stop matcher checks only one token | Cross-token matching | Stop string leaks or fails to stop the run |
| Selection is marked as a cache write | Shared conditioning prefix | Off-by-one next position |
| Two terminal updates race | Mutually exclusive terminal states | Both completed and canceled appear |
| Unbounded backpressure buffer | Bounded resource use | Slow clients exhaust memory |
| Disconnect logged as EOS | Meaning of the finish reason | Transport failure is attributed to a model decision |
| Reconnection skips sequence-number deduplication | Stream order | The client displays duplicate fragments |
