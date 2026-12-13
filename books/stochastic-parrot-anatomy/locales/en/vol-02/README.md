# Volume II: How a Generation Unfolds

What happens between pressing Send and seeing the first words? This volume follows one request through the actual input, model computation, token selection, and streaming. Three synthetic traces then let you check text generation, image denoising, and a calendar write that requires confirmation.

Following the model computation calls for tensor shapes, attention masks, and softmax. If you need a refresher, see [the attention example in Volume I](../vol-01/ch03_attention_transformer_sequence_architectures.md) and [the derivation of stable softmax](../appendices/learning-notes/a.7_softmax_crossentropy.md).

Use [the offline replay in Chapter 7](ch07_end_to_end_traces.md) to check three things. In the text trace, distinguish the tokens selected, the tokens written to the cache, and the text actually sent. In the image trace, count state updates and model evaluations from the schedule. In the tool trace, identify which external receipt establishes that the write committed.

## Scope

See [Volume I](../vol-01/README.md) for system design, [Volume III](../vol-03/README.md) for probability, and [Volume IV](../vol-04/README.md) for interpretability.

## Chapters

### From Request to Streamed Text

0. [From Input to Output: A Map of Execution](ch00_from_input_to_output.md)
1. [Text, Tokens, and the Actual Context](ch01_text_tokens_context.md)
2. [Prefill: Layer States and the KV Cache](ch02_prefill_forward_pass.md)
3. [From Logits to the Next Token](ch03_logits_and_next_token.md)
4. [The Decoding Loop, Streaming, and the Termination State Machine](ch04_decode_loop_streaming.md)

### Other Generation Methods and External Commits

5. [How Autoregression, Diffusion, and Flow Differ in Execution](ch05_iterative_generation.md)
6. [Tool Calls: Schemas, Authorization, and Commit Boundaries](ch06_tools_runtime_boundary.md)

### Step-by-Step Verification

7. [Three Complete Execution Traces](ch07_end_to_end_traces.md)

You can start directly with the [text trace](ch07_end_to_end_traces.md#72-trace-one-fixed-artifacts), the [diffusion trace](ch07_end_to_end_traces.md#76-trace-two-fixed-artifacts), or the [tool trace](ch07_end_to_end_traces.md#710-trace-three-the-request-and-toolspec).

Reference material: [Notation and Glossary](GLOSSARY.md) · [Sources](SOURCES.md)

## The Decoding Step Convention

Before selection $t$, the cache holds the prompt and the first $t-1$ output tokens. After selection, the next forward pass writes the new token only if generation continues. Prefill supplies the first logits. On-screen text still depends on detokenization, stop matching, and transport. [State at the start of a step and termination order](ch04_decode_loop_streaming.md#42-state-at-the-start-of-a-step-and-the-off-by-one-convention)
