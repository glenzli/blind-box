# Chapter 7: Three Complete Execution Traces

Follow three requests. The text trace uses preset scores for step-by-step token selection. The image trace gives tensor shapes at each step and a two-dimensional update you can compute by hand. The calendar trace compares approval records and receipts from a simulated service.

Save the [offline replay script](../../../vol-02/examples/replay_traces.py) as `replay_traces.py` and run `python3 replay_traces.py` in its directory. The script uses only the Python standard library and prints JSON in the terminal.

Start with `text.cache_final_length`. The last row of the [token selection table](#74-trace-one-token-by-token-decode) selects EOS, ID `18`. Generation ends there and the cache length stays at `16`. Next, use `diffusion.z1` to verify [the intermediate vector in two-dimensional denoising](#78-trace-two-a-two-dimensional-numerical-kernel), then use `calendar.timeout_reconciliation.if_commit_recovered` to check [the result when a response is lost after commit](#715-trace-three-failure-injection).

## 7.1 The Trace Record Format

All three traces share one event envelope.

~~~json
{
  "trace_id": "trace-text-001",
  "event_id": "e05",
  "parent_event_id": "e04",
  "component": "decoder",
  "event_type": "token.selected",
  "logical_step": 1,
  "payload": {}
}
~~~

Sequential IDs give one valid ordering for each synthetic trace. Recovering the timing of an asynchronous system also requires each component's local sequence numbers and cross-component dependencies. Tensor events record shape, dtype, and logical position, and can include a digest. Tool events also record commit status.

## 7.2 Trace One: Fixed Artifacts

User request:

> Why is the sky blue?

Use [the synthetic template and tokenizer in Chapter 1](ch01_text_tokens_context.md#16-an-input-fixture-you-can-work-out-by-hand). Extend the original 14-entry vocabulary with the following tokens.

| ID | token |
|---:|---|
| 14 | 空气分子 |
| 15 | 使蓝光 |
| 16 | 比红光更易散射 |
| 17 | 。 |
| 18 | EOS |
| 19 | reserved |

Fix the model and decoding configuration as follows.

~~~text
model_id = toy-decoder-v1
B = 1, L = 2, d = 8
H_q = 2, H_kv = 1, d_h = 4
vocabulary_size = 20
dtype = float32
strategy = greedy
processor_order = [
    control_token_mask,
    minimum_length_eos_mask,
    grammar_mask,
    repetition_transforms,
    temperature_disabled,
    truncation_disabled
]
minimum_output_tokens = 1
max_output_tokens = 8
model_context_limit = 32
stop_sequences = []
~~~

This trace uses preset logits as the forward pass output. At the first step, use the three entries in Section 7.3. At each later step, use the highest entry listed in Section 7.4. Unlisted scores are $-1$. Disabled processors such as grammar masking and penalties leave the scores unchanged. This makes the greedy inputs directly replayable. Check the tensor shapes against the synthetic model configuration.

## 7.3 Trace One: From Request to First Token

### Stage A: Determine the Input

The template renders to the following.

~~~text
<bos><system>简洁回答</system><user>天空为什么是蓝色？</user><assistant>
~~~

The tokenizer returns the following.

~~~text
input_ids      = [[1, 2, 7, 3, 4, 8, 9, 10, 11, 12, 5, 6]]
attention_mask = [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]
position_ids   = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]]
~~~

The valid length is $m=12$. These are the input events.

| Event | Component | Key payload |
|---|---|---|
| e00 request.accepted | gateway | Request ID and immutable model ID |
| e01 context.rendered | application | template v1、rendered byte length |
| e02 input.tokenized | tokenizer | The three tensors above, tokenizer v1 |
| e03 prefill.started | scheduler | batch slot、logical length 12 |

### Stage B: Prefill Tensors

The embedding output shape is [1,12,8]. The ledger for each layer is as follows.

| Object in the layer | Layer 0 | Layer 1 |
|---|---|---|
| residual in | [1,12,8] | [1,12,8] |
| Q | [1,2,12,4] | [1,2,12,4] |
| K/V | [1,1,12,4] each | [1,1,12,4] each |
| Scores, logical shape | [1,2,12,12] | [1,2,12,12] |
| residual out | [1,12,8] | [1,12,8] |

After prefill, the cache holds the following.

~~~text
layer 0: K[1,1,12,4], V[1,1,12,4], positions 0..11
layer 1: K[1,1,12,4], V[1,1,12,4], positions 0..11
next_logits: [1,20]
~~~

The three largest first-step raw logits are as follows.

| token ID | token | raw logit |
|---:|---|---:|
| 14 | 空气分子 | 4.20 |
| 15 | 使蓝光 | 3.80 |
| 17 | 。 | 1.10 |

The control mask excludes 0, 1, 2, 3, 4, 5, 6, and 19. The minimum-length mask temporarily excludes EOS, ID 18. The other processors leave the top three unchanged. Greedy decoding selects 14.

| Event | Component | Key payload |
|---|---|---|
| e04 prefill.completed | model | cache length 12、raw logits [1,20] |
| e05 token.selected | decoder | step 1、ID 14、greedy argmax |
| e06 stream.delta | transport | Seq 0, UTF-8 bytes for “空气分子” |

After e05 and before the first decode, one output token has been selected and the cache length is still 12. See [the start-of-step convention in Chapter 4](ch04_decode_loop_streaming.md#42-state-at-the-start-of-a-step-and-the-off-by-one-convention).

## 7.4 Trace One: Token-by-Token Decode

Token 14 enters the two-layer model as the new input at position 12. Each layer's new Q has shape [1,2,1,4], and new K and V each have shape [1,1,1,4]. Attention reads the previous 12 positions and the new one, giving logical scores of shape [1,2,1,13]. Afterward, the cache length is 13 and the second-step logits are available.

The complete selection ledger is as follows.

| Selection step $t$ | Cache length at start | Raw top-1 | Logit | Selection | Decode? | Cache length after decode |
|---:|---:|---:|---:|---|---|---:|
| 1 | 12 | 14 | 4.20 | 14 空气分子 | Yes | 13 |
| 2 | 13 | 15 | 5.00 | 15 使蓝光 | Yes | 14 |
| 3 | 14 | 16 | 4.70 | 16 比红光更易散射 | Yes | 15 |
| 4 | 15 | 17 | 5.30 | 17 。 | Yes | 16 |
| 5 | 16 | 18 | 6.00 | 18 EOS | No | 16 |

Each ordinary token gives the following sequence of events.

~~~text
token.selected(step=t)
stream.delta(sequence_no=t-1)
decode.started(consuming=y_t, position=cache_length)
decode.completed(new_cache_length=cache_length+1)
~~~

Selecting EOS immediately stops the loop. It stays out of the displayed text and requires no cache update for a further step. The final output, meaning “Air molecules scatter blue light more readily than red light,” is:

> 空气分子使蓝光比红光更易散射。

Here are the terminal events.

~~~text
e21 token.selected(step=5, id=18)
e22 generation.draining(finish_reason=eos)
e23 response.completed(sequence_no=4, output_tokens_selected=5,
                       output_tokens_returned=4)
e24 resources.released(cache_final_length=16)
~~~

## 7.5 Trace One: Replay Assertions

Check the full input tensors against Stage A, then check the raw scores, selected sequence, and per-layer cache lengths against the selection ledger. The stream should have four ordered text deltas and one terminal event. Resources are released once. The last selected token is EOS, so $5$ tokens are selected and $4$ are both returned and cached.

If input IDs match but e04 logits differ, check the model and numerical path. If raw logits match but the selections differ, check processors and tie-breaking. If the tokens match but bytes differ, check the tokenizer decoder and transport.

## 7.6 Trace Two: Fixed Artifacts

Text-to-image request:

> A train station on a rainy night, a red umbrella left on a bench, documentary photography.

Fixed configuration:

~~~text
text_encoder_id = toy-text-encoder-v2
denoiser_id = toy-latent-denoiser-v3
vae_id = toy-vae-v1
prediction_type = epsilon
latent_shape = [1,4,64,64]
latent_dtype = float32
image_shape = [1,3,512,512]
schedule = [999,749,499,249,0]
sampler = ddim-v1
eta = 0
guidance_scale = 5.0
seed = 314159
prng = Philox4x32-10
normal_transform = box-muller-v1
negative_prompt = ""
~~~

These teaching identifiers let you check interfaces and shapes. The trace starts at counter 0 and illustrates initializing the latent with Philox and Box–Muller. Bit-for-bit replay also requires the integer-to-float mapping, draw order, and numerical implementation. Section 7.8 gives a two-dimensional input that is directly replayable.

## 7.7 Trace Two: Conditioning, Denoising, and Pixels

Apply the same template to the positive prompt and the empty negative prompt separately, tokenize them, and pad to 12 positions. The empty prompt still includes the template's control tokens. Batch the negative and then positive rows to form IDs and attention masks of shape [2,12] each. The mask is 1 at real tokens and 0 at padding. The encoder produces [2,12,768], which splits into the following rows.

~~~text
conditional_embedding   c_pos: [1,12,768]
unconditional_embedding c_neg: [1,12,768]
~~~

The initial state is $z_{999}$, of shape [1,4,64,64]. For one CFG network evaluation, the runtime constructs:

~~~text
latent_batch:    [2,4,64,64]  # same z_t duplicated
condition_batch: [2,12,768]   # c_neg followed by c_pos
timestep_batch:  [2]
epsilon_batch:   [2,4,64,64]
~~~

Split the output into $\epsilon_{neg},\epsilon_{pos}$ and combine them as follows.

$$
\widehat\epsilon
=\epsilon_{neg}+5.0(\epsilon_{pos}-\epsilon_{neg}),
$$

The DDIM scheduler then updates the whole latent of shape [1,4,64,64].

| Event | State input | Network output | Scheduler output |
|---|---|---|---|
| d00 condition.encoded | Text IDs and attention mask, both [2,12] | Embeddings [2,12,768] | Not applicable |
| d01 latent.initialized | Seed and counter | Not applicable | $z_{999}$ |
| d02 denoise.updated | $z_{999},999$ | $\epsilon$ [2,4,64,64] | $z_{749}$ |
| d03 denoise.updated | $z_{749},749$ | Same shape | $z_{499}$ |
| d04 denoise.updated | $z_{499},499$ | Same shape | $z_{249}$ |
| d05 denoise.updated | $z_{249},249$ | Same shape | $z_0$ |
| d06 vae.decoded | $z_0$ [1,4,64,64] | Pixels [1,3,512,512] | Not applicable |
| d07 image.encoded | postprocessed pixels | PNG bytes | result object |
| d08 response.completed | Image reference | Not applicable | FINISHED |

There are four batched denoiser forward passes, each returning two branch predictions. The latent at time index 0 goes straight to the VAE. Each step updates the whole latent, so the preview at d03 replaces the image at d02. A preview API can send whole-frame replacement events or objects labeled by step ID.

## 7.8 Trace Two: A Two-Dimensional Numerical Kernel

The full latent is unwieldy for hand calculation. Use a two-dimensional DDIM fixture to check the scheduler.

~~~text
alpha_bar[2] = 0.25
alpha_bar[1] = 0.64
alpha_bar[0] = 1.00
z_2 = (1.0, -1.0)
epsilon_2 = (0.2, -0.1)
epsilon_1 = (0.1, -0.2)
sigma = 0
~~~

At step 2, recover

$$
\widehat z_0^{(2)}
=\frac{z_2-\sqrt{0.75}\,\epsilon_2}{0.5}
\approx(1.653590,-1.826795).
$$

The deterministic DDIM update to time 1 is

$$
z_1
=0.8\widehat z_0^{(2)}+0.6\epsilon_2
\approx(1.442872,-1.521436).
$$

Now use $\epsilon_1$.

$$
\widehat z_0^{(1)}
=\frac{z_1-0.6\epsilon_1}{0.8}
\approx(1.728590,-1.751795).
$$

Since $\bar\alpha_0=1$, the final value is $z_0=\widehat z_0^{(1)}$. Compare the three vectors against the declared tolerance. A mismatch isolates the scheduler or parameterization before any analysis of image semantics.

## 7.9 Trace Two: Replay Assertions

The image trace preserves the batch order of the two conditions, evaluates the network at the first four schedule entries, and decodes at endpoint $0$. With $\eta=0$, the reference sampler consumes Gaussian noise only at initialization. Compare both values of $\widehat z_0$ and the intermediate $z_1$ to find where a scheduler discrepancy enters.

## 7.10 Trace Three: The Request and ToolSpec

Fixed runtime:

~~~text
clock = 2026-07-19T14:00:00+08:00
timezone = Asia/Shanghai
subject = user-42
tenant = workspace-42
capabilities = [calendar.read, calendar.write:cal_42_primary]
~~~

The first and second model calls also fix the following.

~~~text
model_id = toy-tool-decoder-v1
template_id = toy-tool-template-v1
tokenizer_id = toy-tool-tokenizer-v1
L = 2, d = 16
H_q = 4, H_kv = 2, d_h = 4
vocabulary_size = 256
dtype = float32
strategy = greedy_with_json_grammar
~~~

User request:

> Remind me tomorrow at 9:00 a.m. to bring my passport (带护照). Let me confirm before you submit it.

The runtime exposes only calendar.create_event@v1 to the model.

~~~json
{
  "name": "calendar.create_event",
  "version": "v1",
  "side_effect_class": "write",
  "input_schema": {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "properties": {
      "calendar_id": {"type": "string", "enum": ["primary"]},
      "title": {"type": "string", "minLength": 1, "maxLength": 80},
      "local_date": {"type": "string", "format": "date"},
      "local_time": {
        "type": "string",
        "pattern": "^(?:[01][0-9]|2[0-3]):[0-5][0-9]$"
      },
      "duration_minutes": {"type": "integer", "minimum": 1, "maximum": 1440}
    },
    "required": [
      "calendar_id", "title", "local_date",
      "local_time", "duration_minutes"
    ],
    "additionalProperties": false
  }
}
~~~

## 7.11 Trace Three: The First Model Call

The template serializes the system instructions, ToolSpec, the local date and time zone when the request arrived, and the user message. The runtime also retains the original reference clock to verify which date “tomorrow” denotes.

~~~text
model_call_id = mc_01
input_token_count = 86
input_ids_shape = [1,86]
residual_shape = [1,86,16]
per_layer_kv_shape = K/V [1,2,86,4]
raw_logits_shape = [1,256]
prefill_cache_length = 86
generated_proposal_tokens = 27
finish_reason = tool_proposal_complete
~~~

The model's raw argument bytes parse to:

~~~json
{
  "calendar_id": "primary",
  "title": "带护照",
  "local_date": "2026-07-20",
  "local_time": "09:00",
  "duration_minutes": 10
}
~~~

The state is still PROPOSED. No calendar event has occurred at this point.

| Event | Component | State or result |
|---|---|---|
| t00 model.started | model runtime | model call mc_01 |
| t01 proposal.generated | decoder | proposal p_01、27 tokens |
| t02 proposal.parsed | JSON parser | PARSED |
| t03 schema.validated | validator | Draft 2020-12、VALIDATED |

## 7.12 Trace Three: Normalization, Authorization, and Confirmation

After structural validation, the normalizer checks that the date exists and resolves the time against the reference clock and time zone. It resolves `primary` to the user's main calendar `cal_42_primary` in the current workspace, producing the Invocation.

~~~json
{
  "invocation_id": "inv_01",
  "tool": "calendar.create_event@v1",
  "normalized_arguments": {
    "calendar_id": "cal_42_primary",
    "title": "带护照",
    "start": "2026-07-20T09:00:00+08:00",
    "duration_minutes": 10
  },
  "subject": "user-42",
  "required_capability": "calendar.write:cal_42_primary"
}
~~~

Authorization advances the state to AUTHORIZED while awaiting confirmation. The interface shows “Create ‘带护照’ (Bring passport) in the main calendar on July 20, 2026, from 09:00 to 09:10 in Asia/Shanghai. This will create the event. It will neither set nor verify a reminder.” Approval advances the state to PREPARED.

~~~text
confirmation_id = confirm_01
expires_at = 2026-07-19T14:05:00+08:00
invocation_digest = H(Encode(tenant, subject, tool, normalized_arguments, expires_at))
expected_invocation_digest = 97b96baccb335fb75de816d78b6f99ea00377acc0f0426e3e48e6fa2872363a5
decision = approve
~~~

This example encodes the fields in order in a JSON array, sorts object keys, and removes extra whitespace and the trailing newline. Chinese characters are encoded directly in UTF-8. `H` uses SHA-256. Before execution, recompute the digest for the actual call and check expiration and current authorization. Changing the time requires renewed approval with the new arguments.

| Event | State | Key payload |
|---|---|---|
| t04 invocation.normalized | VALIDATED | reference clock、timezone、resolved calendar ID |
| t05 authorization.allowed | AUTHORIZED | subject、capability、scope |
| t06 confirmation.requested | AUTHORIZED | invocation digest、expires_at |
| t07 confirmation.approved | PREPARED | matching digest |

## 7.13 Trace Three: Execution and Commit

The runtime generates an idempotency key.

~~~text
scope = workspace-42/user-42/cal_42_primary
tool_version = calendar.create_event@v1
idempotency_key = req-42:create-event:1
request_digest = H(Encode(tenant, tool_version, normalized_arguments))
~~~

The successful trace makes one external write. The external service returns the following.

~~~json
{
  "status": "ok",
  "event_id": "evt_6K2",
  "committed_at": "2026-07-19T14:00:04+08:00",
  "start": "2026-07-20T09:00:00+08:00"
}
~~~

Under the fixture's service contract, this result confirms that the event committed. The receipt's `committed_at` identifies when it committed, and the runtime learns that fact when it reads the receipt.

| Event | State | Side effect |
|---|---|---|
| t08 invocation.started | EXECUTING | Unconfirmed |
| t09 external.commit_confirmed | COMMITTED | Yes, evt_6K2 exists |
| t10 result.encoded | OBSERVED | Yes, the runtime has encoded the receipt as a tool message |

If the runtime processes cancellation after learning of the commit at t09 and before the second model call, it can skip the summary and mark the request CANCELLED. Before t10, the tool state remains COMMITTED. After t10, it is OBSERVED. The event is committed in either case, and a recovery query can use `evt_6K2` to locate it.

## 7.14 Trace Three: The Second Model Call

The runtime renders the original message, model Proposal, and tool result again.

~~~text
model_call_id = mc_02
input_token_count = 132
input_ids_shape = [1,132]
residual_shape = [1,132,16]
per_layer_kv_shape = K/V [1,2,132,4]
raw_logits_shape = [1,256]
tool_call_id = p_01
tool_result_status = ok
tool_result_event_id = evt_6K2
~~~

The engine can reuse a cache for an exactly matching prefix after rerendering if it satisfies Section 2.9. The new assistant call and tool message still enter the second model call. This tool reports the calendar event creation and supplies no reminder settings in its result.

The second call returns:

> I added “带护照” (Bring passport) to the main calendar on July 20, 2026, from 09:00 to 09:10. This operation created the event without setting a separate reminder.

| Event | Component | Result |
|---|---|---|
| t11 model.started | model runtime | mc_02、132 input tokens |
| t12 text.delta | transport | Ordered natural-language fragments |
| t13 response.completed | runtime | finish reason EOS |
| t14 trace.closed | tracing | external commit = true |

The summary comes from the tool result. Event t09 records when the runtime learned that the calendar had committed the write.

## 7.15 Trace Three: Failure Injection

The same fixture should exercise four failure paths.

1. **Unexpected field.** Make the fixture return a field outside the schema. Assert that validation ends in VALIDATION_REJECTED, before authorization or execution.
2. **Confirmation mismatch.** Use a confirmation digest different from the digest of the pending call. Assert that the authorization layer rejects the old confirmation and requires renewed approval before execution.
3. **Timeout, followed by proof of no commit.** Record OUTCOME_UNKNOWN locally. Once reliable evidence establishes that the write did not commit, mark the attempt FAILED_BEFORE_COMMIT. Retry with the same key if authorization, confirmation, and the remaining budget allow it.
4. **Response lost after commit.** Record OUTCOME_UNKNOWN after the local timeout. Query with the same key and verify that `evt_6K2` committed, then enter COMMITTED. Count reconciliation as a separate read. The original write executes only once.

## 7.16 State Across the Three Traces

| Question | Text trace | Diffusion trace | Tool trace |
|---|---|---|---|
| What is returned over time? | Safe bytes appended in sequence | A replaceable whole-image preview | Commit status and text generated afterward |
| How can it be verified independently? | Selected tokens, cache, and event numbers | Latents, pixels, and file bytes | Call digest, external receipt, and later model input |
| When does it end? | After EOS and draining safe bytes | After the schedule ends and the media is encoded | After the runtime confirms tool state and the request terminates separately |

## 7.17 Finding the First Divergence

For traces $A,B$ with the same recording contract, first align model calls, logical steps, and event types. Then compare in a consistent topological order.

~~~text
for each aligned event key in stable topological order:
    assert event is present in both traces
    compare event type and parent relation after identity mapping
    compare immutable artifact IDs
    compare discrete state exactly
    compare tensors under declared tolerance
    compare RNG counter before random choice
    compare external commit status and business result
    stop at the first failed comparison
~~~

Use the first divergence as the starting point for investigation. With parallel branches, dependency edges show whether a later difference follows from it. Independently created external resources may have different server IDs, so align their operations and results. When comparing generation paradigms, use each one's state, update, and termination contract.

The text example fixes the scores for each step and follows one greedy path. With sampling, which paths and stopping conditions would you need to estimate the chance of the reader seeing that sentence? [The Volume III introduction](../vol-03/ch00_why_probability.md) distinguishes the base model's probabilities, the decoding result, and what the system delivers.
