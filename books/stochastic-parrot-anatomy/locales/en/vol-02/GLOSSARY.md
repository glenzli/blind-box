# Notation and Glossary

Use this glossary to check inputs, state, and event records in Volume II.

## Inputs and Model State

| Symbol or term | Meaning in this volume |
|---|---|
| request object | Structured input containing messages, the model artifact, template and tokenizer, generation settings, limits, and an optional tool catalog |
| rendered input | The deterministic bytes or token segments produced by a chat template from structured messages and tool descriptions |
| tokenizer artifact | A versioned combination of normalization, pre-tokenization, vocabulary, segmentation model, special tokens, and post-processing rules |
| token | A discrete ID in a fixed tokenizer vocabulary. It need not correspond to a whole character or word |
| context | The valid token sequence actually sent to the model after rendering, tokenization, and budgeting |
| input IDs | Integer tensor of vocabulary IDs, usually of shape [B,n] |
| attention mask | Input identifying valid positions and allowed attention edges. Padding tokens require explicit masking |
| position descriptor | Position IDs or equivalent position or rotation parameters |
| residual stream | The main representation updated through attention, MLPs, and residual connections in Transformer layers |
| hidden state | A representation vector at a batch entry, position, and layer |
| raw logits | Scores produced directly by the model's vocabulary projection, before runtime processors |

## Prefill and Decode

| Symbol or term | Meaning in this volume |
|---|---|
| prefill | A causal forward pass over all prompt positions that establishes each layer's KV data and produces the first logits |
| KV cache | Keys and values stored by logical token position in each layer for subsequent attention reads |
| logical cache length | Number of valid tokens represented by the cache, distinct from physical page count or allocated capacity |
| decode step | A model call that consumes a selected token, appends its K/V data, and produces the next raw logits |
| selection step | Application of processors to current logits and selection of a token, before its corresponding decode step |
| $z_t$ | Raw logits conditioned on the prompt and $y_{1:t-1}$, used to select $y_t$ |
| processed logits | Logits after applying masks, penalties, and temperature in a versioned order |
| candidate set | Tokens retained by processors and truncation. The actual greedy selection distribution has nonzero mass only on the winner |
| decoder state | Token history, counts, grammar and stop automata, RNG cursor, and step number |
| processor order | Ordered list of logit processors. Changing the order can change candidates and selections |
| grammar state | State of the structured-output constraint automaton at the current byte prefix |
| RNG counter | The stream, subsequence, and counter state that locates a random draw |

## Streaming and Termination

| Symbol or term | Meaning in this volume |
|---|---|
| incremental detokenizer | Decoder that preserves byte and cleanup state across tokens and emits displayable deltas |
| stop matcher | State machine that finds stop sequences across boundaries in a token or incremental byte stream |
| safe prefix | Bytes that can no longer form part of a stop string and can be sent irreversibly |
| stream delta | An incremental byte event with a monotonically increasing per-request sequence number |
| backpressure | Pressure on scheduling or buffering when a client consumes output more slowly than the service produces it |
| finish reason | Versioned enumeration of termination causes such as EOS, stop sequence, length, cancellation, deadline, and error |
| DRAINING | Lifecycle state in which token selection has ended and safe bytes or the terminal event remain to be sent |
| terminal state | FINISHED, CANCELLED, or FAILED. No ordinary deltas can be sent afterward |

## Other Iterative Generation

| Symbol or term | Meaning in this volume |
|---|---|
| latent state | The whole tensor repeatedly updated in continuous diffusion or flow and eventually decoded into media |
| denoising step | Sampler update of the whole continuous or discrete state at one diffusion timestep |
| scheduler | Algorithm combining a model prediction, the current state, and time parameters to produce the next diffusion state |
| prediction type | Whether the output parameterizes noise, a sample, a score, velocity, or another quantity |
| guidance | Mechanism that combines conditional and baseline predictions to alter the scheduler input |
| NFE | Number of function evaluations. In the ODE example, it counts vector-field evaluations. Each can batch multiple condition-dependent predictions |
| integration step | One continuous-state update by an ODE solver, using one or more vector-field evaluations |
| discrete diffusion | Updates of a whole discrete sequence or grid by perturbation and reverse transitions on a finite state space |
| mask set $M_k$ | Positions still uncommitted or subject to revision in masked generation round $k$ |

## Tool Execution

| Symbol or term | Meaning in this volume |
|---|---|
| ToolSpec | Interface specifying the name, version, schema, side-effect class, required capability, and retry policy |
| Proposal | Tool name and raw argument bytes produced by the model. A proposal alone has no side effects |
| Invocation | Call normalized, validated, authorized, and bound to a principal by the runtime for execution |
| capability | Permission granted by the runtime for a principal, resource, and operation scope |
| confirmation digest | Digest of the normalized Invocation bound to the user's approval |
| idempotency key | Key identifying the same logical write intent within a scope and tool version |
| accepted | The service has accepted the request. Whether the target operation committed depends on the service contract and subsequent evidence |
| commit boundary | The moment at which the tool protocol treats the target side effect as committed business state |
| OUTCOME_UNKNOWN | The attempt ended without evidence of the commit outcome. Reconciliation can update its status |
| tool result | A structured result or error from the executor that is encoded for a subsequent model call |
| trace | An execution record grouped by trace ID that preserves local order and cross-component dependencies |

## Core Notation

- $x_{1:m}$: prompt tokens.
- $y_{1:t-1}$: output tokens selected before selection $t$.
- $s_k$: complete state of an iterative generator at step $k$.
- $u_k=f_\theta(s_k,k,c)$: model output for the current state and condition.
- $s_{k+1}=F(s_k,u_k,k,\xi_k)$: sampler or runtime update.
- $c$: fixed or versioned conditioning representation.
- $\xi_k$: optional explicit random input at this step.

A decode step, denoising step, integration step, and reasoning step written in output text count different things. State the state space and update kernel before comparing step counts.
